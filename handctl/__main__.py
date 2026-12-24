"""CLI di handctl.

  python -m handctl download-model          scarica il modello MediaPipe
  python -m handctl run [--dry-run]          riconoscimento + comandi
  python -m handctl collect LABEL -s 20      registra esempi di un gesto
  python -m handctl train                    addestra il classificatore personale
  python -m handctl bench                    misura FPS e latenza
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_cfg(path: str) -> dict:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / path
    with open(p) as f:
        return yaml.safe_load(f) or {}


def model_path(cfg: dict) -> Path:
    p = Path(cfg.get("tracker", {}).get("model", "models/hand_landmarker.task"))
    return p if p.is_absolute() else ROOT / p


# ------------------------------------------------------------------ disegno
CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
        (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw(cv2, frame, hands, states, fps, lat_ms, log, armed=True):
    for o in hands:
        pts = o.image[:, :2].astype(int)
        for a, b in CONN:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, tuple(p), 4, (0, 140, 255), -1, cv2.LINE_AA)
        st = states.get(o.handedness)
        if st:
            act = st.stab.active if st.stab else None
            txt = f"{o.handedness}: {st.label} {st.conf:.2f} [{st.source}]" + (f"  >> {act}" if act else "")
            x, y = pts[:, 0].min(), max(pts[:, 1].min() - 12, 20)
            cv2.putText(frame, txt, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, txt, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if act else (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:5.1f} fps  {lat_ms:5.1f} ms" + ("" if armed else "  [DISARMATO]"),
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    for i, l in enumerate(log[-6:]):
        cv2.putText(frame, l, (10, frame.shape[0] - 15 - 22 * (len(log[-6:]) - 1 - i)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)


def open_pipeline(cfg):
    from .tracker import Camera, HandTracker
    c, t = cfg.get("camera", {}), cfg.get("tracker", {})
    cam = Camera(c.get("index", 0), c.get("width", 1280), c.get("height", 720), c.get("fps", 60))
    trk = HandTracker(model_path(cfg), t.get("num_hands", 2), t.get("det_conf", 0.6),
                      t.get("presence_conf", 0.6), t.get("track_conf", 0.6), t.get("gpu", False),
                      t.get("smooth_min_cutoff", 1.5), t.get("smooth_beta_px", 0.01),
                      t.get("smooth_beta_world", 20.0), t.get("swap_hands", True))
    return cam, trk


def iterate(cam, trk, mirror=True):
    import cv2
    seq = -1
    while True:
        frame, t, seq = cam.read(seq)
        if frame is None:
            if cam.ended:
                return
            continue
        if mirror:
            frame = cv2.flip(frame, 1)
        t0 = time.perf_counter()
        hands = trk.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t)
        yield frame, t, hands, (time.perf_counter() - t0) * 1000, (time.monotonic() - t) * 1000


# ------------------------------------------------------------------ comandi
def cmd_download(args, cfg):
    from .gaze import FACE_MODEL_URL
    from .tracker import MODEL_URL
    face = ROOT / (cfg.get("gaze", {}) or {}).get("face_model", "models/face_landmarker.task")
    for url, dst in ((MODEL_URL, model_path(cfg)), (FACE_MODEL_URL, face)):
        if dst.exists() and not args.force:
            print(f"gia' presente: {dst}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"scarico {url}\n  -> {dst}")
        urllib.request.urlretrieve(url, dst)
        print(f"ok ({dst.stat().st_size / 1e6:.1f} MB)")


def _notify(msg: str) -> None:
    import shutil
    import subprocess
    if shutil.which("notify-send"):
        subprocess.Popen(["notify-send", "-a", "handctl", "-t", "2000", "handctl", msg])


def cmd_run(args, cfg):
    import signal

    import cv2
    from .actions import active_mode, runner_from_config
    from .context import ActiveWindow
    from .engine import Engine

    # SIGTERM (es. dallo script Super+Spazio) -> chiusura pulita come Ctrl+C
    def _stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)

    eng = Engine(cfg, ROOT)
    runner = runner_from_config(cfg, args.dry_run)
    from .gaze import GazeController
    gaze = GazeController(cfg, ROOT)
    if args.sguardo or (cfg.get("gaze", {}) or {}).get("start_enabled"):
        print(gaze.toggle())
    runner.before_fire = gaze.focus_now   # i comandi vanno alla finestra che stai guardando
    aw = ActiveWindow() if cfg.get("profiles") else None
    if aw is not None and not aw.available:
        print("profili: impossibile leggere la finestra attiva (serve hyprctl, swaymsg o xdotool)")
    recog = "modello personale" if eng.model else "regole"
    keys = "dry-run" if args.dry_run else runner.keys.backend
    print(f"riconoscitore: {recog} | tastiera: {keys}")
    vlm_cfg = cfg.get("vlm", {})
    vlm = None
    if vlm_cfg.get("enabled"):
        from .vlm import VLMVerifier
        vlm = VLMVerifier(vlm_cfg.get("url"), vlm_cfg.get("model", "local"))
    cam, trk = open_pipeline(cfg)
    show = not args.headless
    view = None
    if show:
        from .view import MonitorView
        view = MonitorView(cv2, height=cfg.get("view", {}).get("height", 720))
        view.add("avviato", "info")
    fps, last = 0.0, time.monotonic()
    try:
        for frame, t, hands, proc_ms, lat_ms in iterate(cam, trk, cfg.get("camera", {}).get("mirror", True)):
            if aw is not None:
                before = runner.profile
                runner.set_window(aw.cls)
                if runner.profile != before:
                    print(f"{time.strftime('%H:%M:%S')}  profilo: {runner.profile or 'base'} ({aw.cls})", flush=True)
                    if view:
                        view.add(f"profilo: {runner.profile or 'base'} ({aw.cls})", "info")
            states, events = eng.step(hands, t)
            if gaze.enabled:
                hit = gaze.step(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t)
                if hit:
                    if args.verbose:
                        print(f"{time.strftime('%H:%M:%S')}  sguardo -> {hit}", flush=True)
                    if view:
                        view.add(f"sguardo -> {hit}", "info")
            progress: dict[str, float] = {}
            for ev in events:
                key, b = runner.match(ev)
                b = b or {}
                if vlm and b.get("verify_vlm") and ev.kind == "start":
                    from .vlm import crop_hand
                    o = next((h for h in hands if h.handedness == ev.hand), None)
                    if o is not None:
                        vlm.verify_async(crop_hand(frame, o.image), ev.label,
                                         list(eng.rules.LABELS), lambda ev=ev: runner.handle(ev))
                        if view:
                            view.add(f"{key}: verifica VLM...", "info")
                        continue
                p = runner.progress(ev)
                if p is not None:
                    progress[ev.hand] = p
                msg = runner.handle(ev)
                if msg:
                    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)
                    if view:   # nella finestra solo il nome dell'azione, es. "copia (terminale)"
                        view.add(msg.split(": ", 1)[-1], "dry" if args.dry_run else "cmd")
                elif ev.kind in ("start", "swipe") and args.verbose:
                    print(f"{time.strftime('%H:%M:%S')}  {ev.kind} {ev.label} ({ev.hand}) -> {key}", flush=True)
                if not msg and key is None and ev.kind in ("start", "swipe"):
                    if view:
                        from .labels import HAND_IT
                        view.add(f"{HAND_IT.get(ev.hand, ev.hand)}:{ev.label} (nessun comando)", "gesture")
            if runner.gaze_toggle_requested:
                runner.gaze_toggle_requested = False
                m = gaze.toggle()
                print(f"{time.strftime('%H:%M:%S')}  {m}", flush=True)
                _notify(m)
                if view:
                    view.add(m, "info")
            if runner.quit_requested:
                print(f"{time.strftime('%H:%M:%S')}  spento con il gesto", flush=True)
                break
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
            last = now
            if view:
                mode = active_mode(cfg, eng.active_aliases())
                hints = None
                if mode:
                    from .labels import pretty_key
                    mb = (cfg.get("modes") or {}).get(mode, {}).get("bindings") or {}
                    hints = [(pretty_key(k, "destra"), b.get("label", k)) for k, b in mb.items()]
                canvas = view.render(frame, hands, states, fps=fps, lat_ms=lat_ms,
                                     armed=eng.arming.armed(t), dry_run=args.dry_run,
                                     recognizer=recog, keys=keys, progress=progress,
                                     armed_left=eng.arming.remaining(t),
                                     profile=runner.profile, mode=mode, hints=hints,
                                     gaze=gaze if gaze.enabled else None)
                if not view.show(canvas):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cam.close(); trk.close()
        gaze.close()
        if aw is not None:
            aw.close()
        if show:
            cv2.destroyAllWindows()


def cmd_collect(args, cfg):
    import cv2
    from .data import save_samples
    data_dir = ROOT / cfg.get("data_dir", "data")
    cam, trk = open_pipeline(cfg)
    buf = []
    print(f"Registro '{args.label}'. Preparati... (varia distanza, angolo, mano destra/sinistra)")
    t_start = time.monotonic() + args.countdown
    try:
        for frame, t, hands, _, _ in iterate(cam, trk):
            remaining = t_start + args.seconds - t
            if t >= t_start and hands:
                for o in hands:
                    if args.hand in ("any", o.handedness):
                        buf.append(o)
            msg = (f"inizio tra {t_start - t:.1f}s" if t < t_start
                   else f"REC {args.label}: {len(buf)} campioni, {remaining:.0f}s")
            draw(cv2, frame, hands, {}, 0, 0, [msg])
            cv2.imshow("handctl collect", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27) or remaining <= 0:
                break
    finally:
        cam.close(); trk.close(); cv2.destroyAllWindows()
    if buf:
        n = save_samples(data_dir / f"{args.label}.npz", buf)
        print(f"salvati {len(buf)} campioni (totale '{args.label}': {n}) in {data_dir}")
    else:
        print("nessuna mano rilevata: niente salvato")


def cmd_train(args, cfg):
    from .classifier import MLPClassifier, evaluate
    from .data import build_xy, load_dataset
    ds = load_dataset(ROOT / cfg.get("data_dir", "data"))
    if len(ds) < 2:
        sys.exit("servono almeno 2 gesti registrati (consigliato anche 'none')")
    for k, v in ds.items():
        print(f"  {k:<14} {len(v):5d} campioni")
    # split temporale: l'ultimo 20% di ogni gesto per la validazione (evita frame quasi identici nei due set)
    tr, va = {}, {}
    for k, v in ds.items():
        cut = int(len(v) * 0.8)
        tr[k], va[k] = v[:cut], v[cut:]
    Xtr, ytr = build_xy(tr, n_aug=args.aug)
    Xva, yva = build_xy(va, n_aug=0)
    m = MLPClassifier(hidden=args.hidden).fit(Xtr, ytr, epochs=args.epochs, verbose=True)
    m.min_prob = args.min_prob
    print("\n== validazione (dati mai visti in training) ==")
    print(evaluate(m, Xva, yva).pretty())
    # modello finale su tutti i dati
    Xall, yall = build_xy(ds, n_aug=args.aug)
    m = MLPClassifier(hidden=args.hidden).fit(Xall, yall, epochs=args.epochs)
    m.min_prob = args.min_prob
    out = ROOT / cfg.get("recognition", {}).get("model_path", "models/gestures.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    m.save(out)
    print(f"\nmodello salvato in {out}")


def cmd_bench(args, cfg):
    cam, trk = open_pipeline(cfg)
    proc, lat, n, t0 = [], [], 0, time.monotonic()
    try:
        for _, _, hands, p, l in iterate(cam, trk):
            proc.append(p); lat.append(l); n += 1
            if time.monotonic() - t0 > args.seconds:
                break
    finally:
        cam.close(); trk.close()
    dt = time.monotonic() - t0
    print(f"frame: {n}  fps: {n / dt:.1f}")
    print(f"inferenza ms  p50={np.percentile(proc, 50):.1f}  p95={np.percentile(proc, 95):.1f}")
    print(f"latenza camera->risultato ms  p50={np.percentile(lat, 50):.1f}  p95={np.percentile(lat, 95):.1f}")


def cmd_gesti(args, cfg):
    from .labels import vocabulary
    print("Gesti riconosciuti (regole). Nei binding puoi usare la combinazione, il nome,")
    print("il numero di dita (dita_N) e anteporre la mano: destra:... / sinistra:...\n")
    print(f"{'dita':>4}  {'combinazione':<40} nome")
    for combo, name, n in vocabulary():
        print(f"{n!s:>4}  {combo:<40} {name}")
    print("\nswipe: swipe_left swipe_right swipe_up swipe_down (a mano aperta)")
    print("\nesempi in config.yaml -> bindings:")
    print('  "destra:indice+medio": {shell: "playerctl next"}')
    print('  "sinistra:dita_3":     {keys: "super+3"}')
    print('  "pollice+mignolo":     {print: "telefono!"}')


def _monitor_size() -> tuple[int, int]:
    import json
    import subprocess
    try:
        mons = json.loads(subprocess.run(["hyprctl", "monitors", "-j"], capture_output=True,
                                         text=True, timeout=1).stdout)
        m = next((m for m in mons if m.get("focused")), mons[0])
        sc = float(m.get("scale", 1) or 1)
        return int(m["width"] / sc), int(m["height"] / sc)
    except Exception:
        return 1920, 1080


def _fullscreen_by_title(title: str) -> None:
    """Se OpenCV non riesce a mettersi a schermo intero, lo chiede a Hyprland."""
    import json
    import subprocess
    try:
        cl = json.loads(subprocess.run(["hyprctl", "clients", "-j"], capture_output=True,
                                       text=True, timeout=1).stdout)
        addr = next(c["address"] for c in cl if c.get("title") == title)
        subprocess.run(["hyprctl", "dispatch",
                        f"hl.dsp.window.fullscreen({{ action = 'set', window = 'address:{addr}' }})"],
                       capture_output=True, timeout=1)
    except Exception:
        pass


class _GazeScreen:
    """Finestra a schermo intero + camera + volto, condivisa da calibrazione e verifica."""

    def __init__(self, cfg):
        import cv2
        from .gaze import FaceTracker
        from .tracker import Camera
        self.cv2 = cv2
        g, c = cfg.get("gaze", {}) or {}, cfg.get("camera", {})
        self.face = FaceTracker(ROOT / g.get("face_model", "models/face_landmarker.task"))
        self.cam = Camera(c.get("index", 0), c.get("width", 1280), c.get("height", 720), c.get("fps", 30))
        self.mirror = c.get("mirror", True)
        self.title = "handctl-calibra"
        self.W, self.H = _monitor_size()
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_GUI_NORMAL", 0))
        cv2.imshow(self.title, np.zeros((self.H, self.W, 3), np.uint8))
        cv2.waitKey(50)
        cv2.setWindowProperty(self.title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.waitKey(300)
        try:
            _, _, ww, wh = cv2.getWindowImageRect(self.title)
            if ww < 0.9 * self.W or wh < 0.9 * self.H:
                _fullscreen_by_title(self.title)
        except cv2.error:
            pass
        self.seq = -1

    def sample(self):
        frame, ft, self.seq = self.cam.read(self.seq)
        if frame is None:
            return None
        if self.mirror:
            frame = self.cv2.flip(frame, 1)
        return self.face.process(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB), ft)

    def blank(self):
        return np.full((self.H, self.W, 3), 25, np.uint8)

    def text(self, img, s, y, scale=1.0, col=(230, 230, 230)):
        cv2 = self.cv2
        (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, s, ((self.W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)

    def show(self, img) -> int:
        self.cv2.imshow(self.title, img)
        return self.cv2.waitKey(1) & 0xFF

    def close(self):
        self.cam.close()
        self.face.close()
        self.cv2.destroyAllWindows()


def _live_verify(scr: "_GazeScreen", model, header: str, seconds: float = 20) -> None:
    """Il punto giallo mostra dove il modello pensa che guardi; le zone si illuminano."""
    from .filters import OneEuroFilter
    cv2 = scr.cv2
    W, H = scr.W, scr.H
    flt = OneEuroFilter(0.35, 0.6)
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        s = scr.sample()
        img = scr.blank()
        uv = None
        if s is not None and s.valid:
            uv = np.clip(flt(model.predict(s.feats), time.monotonic()), 0, 1)
            zx, zy = min(int(uv[0] * 2), 1), min(int(uv[1] * 2), 1)        # quadrante guardato
            cv2.rectangle(img, (zx * W // 2, zy * H // 2), ((zx + 1) * W // 2, (zy + 1) * H // 2),
                          (40, 70, 40), -1)
        cv2.line(img, (W // 2, 0), (W // 2, H), (70, 70, 70), 1)
        cv2.line(img, (0, H // 2), (W, H // 2), (70, 70, 70), 1)
        scr.text(img, header, 60, 0.9)
        scr.text(img, "VERIFICA: guarda i 4 riquadri, si illumina quello che guardi.  Esc = fine", 110,
                 0.75, (170, 170, 170))
        if uv is not None:
            cv2.circle(img, (int(uv[0] * W), int(uv[1] * H)), 22, (60, 210, 240), -1, cv2.LINE_AA)
        else:
            scr.text(img, "volto non visto", H - 60, 0.8, (90, 90, 235))
        if scr.show(img) in (27, 32, ord("q")):
            break


def cmd_calibra(args, cfg):
    """Calibrazione dello sguardo: 2 giri da 9 punti, guardando in modo naturale."""
    from .gaze import GazeModel
    g = cfg.get("gaze", {}) or {}
    scr = _GazeScreen(cfg)
    W, H = scr.W, scr.H
    m = 0.07
    grid = [(m, m), (0.5, m), (1 - m, m), (1 - m, 0.5), (0.5, 0.5), (m, 0.5),
            (m, 1 - m), (0.5, 1 - m), (1 - m, 1 - m)]
    order = list(range(9)) + [4, 8, 0, 6, 2, 7, 1, 5, 3]      # secondo giro in ordine diverso
    X, Y, G = [], [], []
    aborted = False
    try:
        while True:   # introduzione
            s = scr.sample()
            img = scr.blank()
            scr.text(img, "Calibrazione dello sguardo", H // 2 - 110, 1.4)
            scr.text(img, "Siediti come lavori di solito. Guarda ogni punto in modo NATURALE:", H // 2 - 40, 0.8)
            scr.text(img, "muovi gli occhi e, se ti viene spontaneo, anche la testa. 18 punti, ~45 secondi.",
                     H // 2, 0.8)
            ok = s is not None and s.valid
            scr.text(img, "volto visto: SI" if ok else "volto NON visto: avvicinati / piu' luce",
                     H // 2 + 70, 0.9, (90, 220, 120) if ok else (90, 90, 235))
            scr.text(img, "SPAZIO = inizia     Esc = annulla", H // 2 + 140, 0.8, (160, 160, 160))
            k = scr.show(img)
            if k == 27:
                aborted = True
                break
            if k == 32 and ok:
                break
        for n, gi in enumerate(order if not aborted else []):
            u, v = grid[gi]
            t0 = time.monotonic()
            while (dt := time.monotonic() - t0) < 2.4:
                s = scr.sample()
                img = scr.blank()
                cx, cy = int(u * W), int(v * H)
                r = int(30 - 20 * min(dt / 0.8, 1))     # il punto si restringe: guardalo al centro
                scr.cv2.circle(img, (cx, cy), r, (60, 200, 255), -1, scr.cv2.LINE_AA)
                scr.cv2.circle(img, (cx, cy), 3, (0, 0, 0), -1, scr.cv2.LINE_AA)
                scr.text(img, f"{n + 1}/{len(order)}", H - 40, 0.7, (120, 120, 120))
                if scr.show(img) == 27:
                    aborted = True
                    break
                if dt > 0.9 and s is not None and s.valid:   # dopo lo spostamento degli occhi
                    X.append(s.feats); Y.append((u, v)); G.append(n)
            if aborted:
                break
        if aborted:
            raise SystemExit("calibrazione annullata")
        X, Y, G = np.array(X), np.array(Y), np.array(G)
        # scarta i campioni anomali di ogni punto (sguardo partito prima, testa mossa di scatto...)
        keep = np.ones(len(X), bool)
        for gi in np.unique(G):
            idx = np.where(G == gi)[0]
            med = np.median(X[idx], 0)
            mad = np.median(np.abs(X[idx] - med), 0) + 1e-6
            z = np.abs(X[idx] - med) / (1.4826 * mad)
            keep[idx[(z[:, [0, 1, 2, 3, 7, 8]] > 3.5).any(1)]] = False
        X, Y, G = X[keep], Y[keep], G[keep]
        good = [gi for gi in np.unique(G) if (G == gi).sum() >= 5]
        if len(good) < 14:
            raise SystemExit("troppi punti senza volto visibile: riprova con piu' luce o piu' vicino")
        np.savez(ROOT / "models" / "gaze_data.npz", X=X, Y=Y, G=G)     # dati grezzi, per analisi
        model = GazeModel(alpha=g.get("ridge_alpha", 2.0)).fit(X, Y, G)
        out = ROOT / g.get("model_path", "models/gaze.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        model.save(out)
        err = model.cv_error or 0.0
        verdict = ("ottima" if err < 0.10 else "buona" if err < 0.16 else "scarsa: piu' luce / piu' vicino")
        print(f"campioni: {len(X)}  errore medio (punto escluso): {err * 100:.1f}% dello schermo -> {verdict}")
        _live_verify(scr, model, f"Errore medio {err * 100:.0f}% dello schermo ({verdict})")
    finally:
        scr.close()
    print(f"salvato in {out}. Attiva con pollice+mignolo di entrambe le mani (1 s) o: run --sguardo")


def cmd_prova_sguardo(args, cfg):
    """Verifica la calibrazione attuale senza rifarla."""
    from .gaze import GazeModel
    g = cfg.get("gaze", {}) or {}
    model = GazeModel.load(ROOT / g.get("model_path", "models/gaze.npz"))
    scr = _GazeScreen(cfg)
    try:
        err = model.cv_error or 0.0
        _live_verify(scr, model, f"Calibrazione attuale: errore {err * 100:.0f}% dello schermo", 60)
    finally:
        scr.close()


def _live_verify_side(scr: "_GazeScreen", model, header: str, seconds: float = 20, hyst: float = 0.15):
    """Si illumina la meta' dello schermo che stai guardando; la barra mostra il punteggio."""
    cv2 = scr.cv2
    W, H = scr.W, scr.H
    side, t0 = 0, time.monotonic()
    while time.monotonic() - t0 < seconds:
        s = scr.sample()
        img = scr.blank()
        sc = None
        if s is not None and s.valid:
            sc = float(model.predict(s.feats))
            side = 1 if sc > hyst else -1 if sc < -hyst else side
        if side:
            x0 = 0 if side < 0 else W // 2
            cv2.rectangle(img, (x0, 0), (x0 + W // 2, H), (40, 80, 40), -1)
        cv2.line(img, (W // 2, 0), (W // 2, H), (80, 80, 80), 1)
        scr.text(img, header, 60, 0.9)
        scr.text(img, "VERIFICA: guarda a destra e a sinistra, si illumina quel lato.  Esc = fine", 110,
                 0.75, (170, 170, 170))
        bx, by, bw = W // 2, H - 90, W // 3
        cv2.rectangle(img, (bx - bw, by - 8), (bx + bw, by + 8), (60, 60, 60), -1)
        if sc is not None:
            x = int(bx + max(-1.5, min(1.5, sc)) / 1.5 * bw)
            cv2.circle(img, (x, by), 16, (60, 210, 240), -1, cv2.LINE_AA)
        else:
            scr.text(img, "volto non visto", H - 140, 0.8, (90, 90, 235))
        if scr.show(img) in (27, 32, ord("q")):
            break


def _side_out(cfg) -> Path:
    g = cfg.get("gaze", {}) or {}
    return ROOT / g.get("side_model_path", "models/gaze_lato.npz")


def _side_bias(cfg) -> float:
    return float((cfg.get("gaze", {}) or {}).get("side_bias", 0.0))


def _side_hyst(cfg) -> float:
    return float((cfg.get("gaze", {}) or {}).get("hysteresis", 0.15))


def _side_verdict(acc) -> str:
    return "ottima" if acc >= 0.97 else "buona" if acc >= 0.9 else "scarsa: piu' luce / guarda piu' ai lati"


def cmd_calibra_lato(args, cfg):
    """Calibrazione solo destra/sinistra: punti sui due lati, ~25 secondi."""
    from .gaze import SideModel
    out = _side_out(cfg)
    if getattr(args, "da_dati", False):      # dalla calibrazione completa gia' fatta, senza webcam
        d = np.load(ROOT / "models" / "gaze_data.npz")
        u = d["Y"][:, 0]
        m = (u < 0.4) | (u > 0.6)
        mc = (u >= 0.4) & (u <= 0.6)
        model = SideModel().fit(d["X"][m], np.where(u[m] < 0.5, -1, 1), d["G"][m], center=d["X"][mc])
        model.bias = _side_bias(cfg)
        model.save(out)
        print(f"dai dati di calibra-sguardo: {m.sum()} campioni, lato giusto {model.cv_acc * 100:.0f}% "
              f"-> {_side_verdict(model.cv_acc)}\nsalvato in {out}")
        return
    scr = _GazeScreen(cfg)
    W, H = scr.W, scr.H
    rng = np.random.default_rng()
    pts = []
    for _ in range(2):                       # 2 giri: 4 punti per lato, lati alternati
        L = [(float(rng.uniform(0.06, 0.32)), float(v)) for v in rng.permutation([0.12, 0.38, 0.62, 0.88])]
        R = [(float(rng.uniform(0.68, 0.94)), float(v)) for v in rng.permutation([0.12, 0.38, 0.62, 0.88])]
        pts += [(0.5, 0.5)] + [p for pair in zip(L, R) for p in pair]   # centro: fissa lo zero
    X, S, G, C = [], [], [], []
    aborted = False
    try:
        while True:
            s = scr.sample()
            img = scr.blank()
            scr.text(img, "Calibrazione DESTRA / SINISTRA", H // 2 - 110, 1.4)
            scr.text(img, "Guarda ogni punto in modo naturale (occhi e, se ti viene, testa). 18 punti, ~30 s.",
                     H // 2 - 30, 0.8)
            ok = s is not None and s.valid
            scr.text(img, "volto visto: SI" if ok else "volto NON visto: avvicinati / piu' luce",
                     H // 2 + 50, 0.9, (90, 220, 120) if ok else (90, 90, 235))
            scr.text(img, "SPAZIO = inizia     Esc = annulla", H // 2 + 120, 0.8, (160, 160, 160))
            k = scr.show(img)
            if k == 27:
                aborted = True
                break
            if k == 32 and ok:
                break
        for n, (u, v) in enumerate(pts if not aborted else []):
            t0 = time.monotonic()
            while (dt := time.monotonic() - t0) < 1.6:
                s = scr.sample()
                img = scr.blank()
                cx, cy = int(u * W), int(v * H)
                r = int(30 - 20 * min(dt / 0.6, 1))
                scr.cv2.circle(img, (cx, cy), r, (60, 200, 255), -1, scr.cv2.LINE_AA)
                scr.text(img, f"{n + 1}/{len(pts)}", H - 40, 0.7, (120, 120, 120))
                if scr.show(img) == 27:
                    aborted = True
                    break
                if dt > 0.7 and s is not None and s.valid:
                    if u == 0.5:
                        C.append(s.feats)
                    else:
                        X.append(s.feats); S.append(-1 if u < 0.5 else 1); G.append(n)
            if aborted:
                break
        if aborted:
            raise SystemExit("calibrazione annullata")
        X, S, G = np.array(X), np.array(S), np.array(G)
        if len(X) < 40 or (S < 0).sum() < 15 or (S > 0).sum() < 15:
            raise SystemExit("troppi punti senza volto visibile: riprova con piu' luce o piu' vicino")
        C = np.array(C) if C else None
        np.savez(ROOT / "models" / "gaze_lato_data.npz", X=X, S=S, G=G,
                 C=C if C is not None else np.zeros((0, X.shape[1])))
        model = SideModel().fit(X, S, G, center=C)
        model.bias = _side_bias(cfg)
        out.parent.mkdir(parents=True, exist_ok=True)
        model.save(out)
        acc = model.cv_acc or 0.0
        print(f"campioni: {len(X)}  lato giusto (punto escluso): {acc * 100:.0f}% -> {_side_verdict(acc)}")
        _live_verify_side(scr, model, f"Lato giusto {acc * 100:.0f}% ({_side_verdict(acc)})",
                          hyst=_side_hyst(cfg))
    finally:
        scr.close()
    print(f"salvato in {out}. Attiva con pollice+mignolo di entrambe le mani (1 s) o: run --sguardo")


def cmd_prova_lato(args, cfg):
    from .gaze import SideModel
    model = SideModel.load(_side_out(cfg))
    model.bias = _side_bias(cfg)
    scr = _GazeScreen(cfg)
    try:
        acc = model.cv_acc or 0.0
        _live_verify_side(scr, model, f"Calibrazione attuale: lato giusto {acc * 100:.0f}%", 60,
                          hyst=_side_hyst(cfg))
    finally:
        scr.close()


def cmd_comandi(args, cfg):
    """Stampa la mappa completa gesto -> comando (base, modalita', profili)."""
    from .labels import pretty_key

    def show(items, drop=None):
        for k, b in items:
            print(f"   {pretty_key(k, drop):<44} {b.get('label') or b.get('shell') or b.get('keys')}")

    print("\n== COMANDI BASE ==")
    show((cfg.get("bindings") or {}).items())
    for name, m in (cfg.get("modes") or {}).items():
        print(f"\n== MODALITA' {name.upper()}  (tieni: {pretty_key(m.get('when', ''))}) -> mano destra ==")
        show((m.get("bindings") or {}).items(), "destra")
    for name, p in (cfg.get("profiles") or {}).items():
        print(f"\n== PROFILO {name.upper()}  (finestre: {p.get('class')}) - sostituisce ==")
        show((p.get("bindings") or {}).items())
    a = cfg.get("arming") or {}
    if a.get("wake_gesture"):
        print(f"\nAttivazione: tieni {pretty_key(a['wake_gesture'])} per {a.get('wake_hold_ms', 500)} ms; "
              f"si spegne dopo {a.get('armed_s', 5)} s senza gesti.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="handctl")
    ap.add_argument("-c", "--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download-model")
    d.add_argument("--force", action="store_true", help="riscarica anche i modelli gia' presenti")
    sub.add_parser("calibra-sguardo", help="calibra il focus con lo sguardo (circa 45 secondi)")
    sub.add_parser("prova-sguardo", help="verifica la calibrazione dello sguardo senza rifarla")
    pl = sub.add_parser("calibra-lato", help="calibra solo destra/sinistra (circa 25 secondi)")
    pl.add_argument("--da-dati", action="store_true", help="usa i dati dell'ultima calibra-sguardo")
    sub.add_parser("prova-lato", help="verifica la calibrazione destra/sinistra")
    sub.add_parser("gesti", help="elenca tutti i gesti e i nomi utilizzabili nei binding")
    sub.add_parser("comandi", help="mostra la mappa completa gesto -> comando")
    r = sub.add_parser("run")
    r.add_argument("--dry-run", action="store_true", help="mostra i comandi senza eseguirli")
    r.add_argument("--headless", action="store_true", help="senza finestra")
    r.add_argument("-v", "--verbose", action="store_true")
    r.add_argument("--sguardo", action="store_true", help="avvia con il focus dello sguardo acceso")
    c = sub.add_parser("collect")
    c.add_argument("label")
    c.add_argument("-s", "--seconds", type=float, default=20)
    c.add_argument("--countdown", type=float, default=3)
    c.add_argument("--hand", default="any", choices=["any", "Left", "Right"])
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=150)
    t.add_argument("--hidden", type=int, default=96)
    t.add_argument("--aug", type=int, default=3, help="copie aumentate per campione")
    t.add_argument("--min-prob", type=float, default=0.85)
    b = sub.add_parser("bench")
    b.add_argument("-s", "--seconds", type=float, default=10)
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    {"download-model": cmd_download, "calibra-sguardo": cmd_calibra, "prova-sguardo": cmd_prova_sguardo, "calibra-lato": cmd_calibra_lato, "prova-lato": cmd_prova_lato, "gesti": cmd_gesti, "comandi": cmd_comandi, "run": cmd_run, "collect": cmd_collect,
     "train": cmd_train, "bench": cmd_bench}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
