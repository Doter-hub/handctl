"""Test senza camera. Esegui:  python -m pytest -q   oppure   python tests/test_all.py"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from handctl.actions import ActionRunner, runner_from_config  # noqa: E402
from handctl.classifier import MLPClassifier, evaluate  # noqa: E402
from handctl.data import _rot, augment  # noqa: E402
from handctl.engine import Engine  # noqa: E402
from handctl.features import HandObs, canonical, featurize  # noqa: E402
from handctl.filters import OneEuroFilter  # noqa: E402
from handctl.rules import RuleRecognizer  # noqa: E402
from handctl.temporal import GestureStabilizer, SwipeDetector  # noqa: E402
from tests.synth import POSES, make_local, make_obs  # noqa: E402

RULE_NAME = {"thumbs": None}  # 'thumbs' dipende dall'orientamento: testato a parte


def _add_combo(cfg):
    """Per i test del meccanismo a due mani: destra 3 dita + sinistra indice = 'screenshot'."""
    cfg["bindings"].pop("destra:dita_3", None)
    cfg["bindings"]["destra:dita_3 & sinistra:indice | sinistra:elle"] = {
        "label": "screenshot", "print": "x", "hold_ms": 300, "cooldown_ms": 1500}
    return cfg


def test_canonical_invariance():
    rng = np.random.default_rng(0)
    loc = make_local(POSES["peace"])
    ref, _ = canonical(loc, "Right")
    for _ in range(50):
        R = _rot(rng.normal(size=3), rng.uniform(-np.pi, np.pi))
        w = loc @ R.T * rng.uniform(0.05, 0.2) + rng.normal(size=3)
        got, _ = canonical(w, "Right")
        assert np.allclose(got, ref, atol=1e-6)


def test_left_right_same_features():
    rng = np.random.default_rng(1)
    for pose in POSES:
        r = make_obs(pose, np.random.default_rng(5), "Right")
        l = make_obs(pose, np.random.default_rng(5), "Left")
        assert np.allclose(featurize(r), featurize(l), atol=1e-6), pose
    _ = rng


def test_rules_precision():
    """Su pose rumorose le regole non devono MAI dare un gesto sbagliato
    (al massimo 'none'), e devono riconoscere la grande maggioranza."""
    rng = np.random.default_rng(2)
    rr = RuleRecognizer()
    wrong = total = hit = 0
    for pose in POSES:
        if pose == "thumbs":
            continue
        for _ in range(300):
            lbl, _, _ = rr(make_obs(pose, rng, jitter_deg=8, noise=0.01))
            total += 1
            hit += lbl == pose
            wrong += lbl not in (pose, "none")
    print(f"  regole: richiamo {hit / total:.3f}, errori {wrong}/{total}")
    assert wrong / total < 0.002
    assert hit / total > 0.9


def _thumb_R(up: bool, rng) -> np.ndarray:
    base = np.arctan2(0.66, 0.75)
    ang = (np.pi / 2 - base) if up else (-np.pi / 2 - base)
    return _rot(np.array([0, 0, 1.0]), ang + np.radians(rng.normal(0, 8))) @ \
        _rot(np.array([0, 1.0, 0]), np.radians(rng.normal(0, 20)))


def test_thumbs_orientation():
    rng = np.random.default_rng(3)
    rr = RuleRecognizer()
    for up, want in ((True, "thumbs_up"), (False, "thumbs_down")):
        res = [rr(make_obs("thumbs", rng, R=_thumb_R(up, rng)))[0] for _ in range(200)]
        ok = np.mean([r == want for r in res])
        bad = np.mean([r not in (want, "none", "pollice") for r in res])  # pollice = non abbastanza verticale
        print(f"  {want}: {ok:.3f} corretti, {bad:.3f} errati")
        assert ok > 0.9 and bad == 0


def _pinch_obs(rng, ok_sign: bool) -> HandObs:
    pose = [(30, 30, 20), (35, 40, 30)] + ([(5, 5, 5)] * 3 if ok_sign else [(60, 95, 70)] * 3)
    pose = [tuple(np.array(b) + rng.normal(0, 5, 3)) for b in pose]
    loc = make_local(pose)
    loc[4] = loc[8] + rng.normal(0, 0.04, 3)           # punte a contatto
    loc[3] = (loc[2] + loc[4]) / 2 + np.array([0.05, 0, 0])
    R = _rot(rng.normal(size=3), np.radians(rng.uniform(-25, 25)))
    w = (loc - loc[[0, 5, 9, 13, 17]].mean(0)) @ R.T * 0.085
    img = np.c_[w[:, 0] / 0.085 * 150 + 640, -w[:, 1] / 0.085 * 150 + 360, w[:, 2] / 0.085 * 150]
    w[:, 1] *= -1
    return HandObs(image=img, world=w, handedness="Right")


def test_pinch_and_ok():
    rng = np.random.default_rng(4)
    rr = RuleRecognizer()
    pin = [rr(_pinch_obs(rng, False), "a")[0] for _ in range(100)]
    oks = [rr(_pinch_obs(rng, True), "b")[0] for _ in range(100)]
    print(f"  pinch {np.mean([p == 'pinch' for p in pin]):.2f}  ok {np.mean([p == 'ok' for p in oks]):.2f}")
    assert np.mean([p == "pinch" for p in pin]) > 0.9
    assert np.mean([p == "ok" for p in oks]) > 0.9


def _random_none(rng) -> HandObs:
    """Pose "a caso" (dita a meta', mani rilassate) = classe negativa."""
    pose = [tuple(rng.uniform(15, 75, 3)) for _ in range(5)]
    loc = make_local(pose)
    R = _rot(rng.normal(size=3), np.radians(rng.uniform(-25, 25)))
    w = (loc - loc[[0, 5, 9, 13, 17]].mean(0)) @ R.T * 0.085
    img = np.c_[w[:, 0] / 0.085 * 150 + 640, -w[:, 1] / 0.085 * 150 + 360, w[:, 2] / 0.085 * 150]
    w[:, 1] *= -1
    return HandObs(image=img, world=w, handedness="Right")


def _dataset(seed, n):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for pose in POSES:
        for _ in range(n):
            o = make_obs(pose, rng, rng.choice(["Left", "Right"]), jitter_deg=8)
            X.append(featurize(augment(o, rng))); y.append(pose)
    for _ in range(n * 2):
        X.append(featurize(_random_none(rng))); y.append("none")
    return np.array(X), y


def test_classifier_and_openset():
    Xtr, ytr = _dataset(10, 250)
    Xte, yte = _dataset(11, 100)
    m = MLPClassifier().fit(Xtr, ytr, epochs=60)
    rep = evaluate(m, Xte, yte)
    print(rep.pretty())
    assert rep.accuracy > 0.97
    # out-of-distribution: rumore puro nello spazio feature non deve produrre gesti
    rng = np.random.default_rng(12)
    junk = rng.normal(0, 3, (500, Xtr.shape[1])) * Xtr.std(0) + Xtr.mean(0)
    lab, _, _ = m.predict(junk)
    fp = np.mean([l not in ("none",) for l in lab])
    print(f"  falsi positivi su input spazzatura: {fp:.3f}")
    assert fp < 0.05
    with tempfile.TemporaryDirectory() as d:
        m.save(Path(d) / "m.npz")
        m2 = MLPClassifier.load(Path(d) / "m.npz")
        assert m2.predict(Xte[:50])[0] == m.predict(Xte[:50])[0]


def test_stabilizer_ignores_transitions():
    st = GestureStabilizer(hold_ms=180, release_ms=150)
    ev = []
    t = 0.0
    seq = ["none"] * 5 + ["point"] * 2 + ["fist"] * 20 + ["none"] * 10   # 'point' = frame di transizione
    for l in seq:
        ev += st.update(l, 0.9, t)
        t += 1 / 30
    kinds = [(e.kind, e.label) for e in ev if e.kind != "hold"]
    assert kinds == [("start", "fist"), ("end", "fist")], kinds
    # flicker di un frame non interrompe il gesto
    st = GestureStabilizer()
    ev, t = [], 0.0
    for l in ["fist"] * 10 + ["none"] + ["fist"] * 10:
        ev += st.update(l, 0.9, t); t += 1 / 30
    assert [e.kind for e in ev if e.kind != "hold"] == ["start"]


def test_swipe():
    sw = SwipeDetector()
    ev, t = [], 0.0
    for i in range(12):
        ev += sw.update(np.array([300 + i * 40.0, 300 + i * 2.0]), 100.0, "open_palm", t); t += 1 / 30
    assert [e.label for e in ev] == ["swipe_right"]
    sw = SwipeDetector()
    ev = []
    for i in range(30):  # movimento lento: niente swipe
        ev += sw.update(np.array([300 + i * 4.0, 300.0]), 100.0, "open_palm", i / 30)
    assert ev == []


def test_one_euro_reduces_jitter():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(1.0, 0.01)
    raw = 100 + rng.normal(0, 2, 300)
    out = np.array([f(np.array([v]), i / 30)[0] for i, v in enumerate(raw)])
    assert out[50:].std() < raw[50:].std() * 0.5


def test_engine_end_to_end():
    cfg = {"recognition": {"mode": "rules"}, "bindings": {"fist": {"on": "start", "shell": "true"}}}
    eng = Engine(cfg)
    run = runner_from_config(cfg, dry_run=True)
    rng = np.random.default_rng(7)
    msgs, t = [], 0.0
    for _ in range(15):
        _, evs = eng.step([make_obs("fist", rng)], t); t += 1 / 30
        msgs += [m for m in map(run.handle, evs) if m]
    for _ in range(10):
        _, evs = eng.step([], t); t += 1 / 30
        msgs += [m for m in map(run.handle, evs) if m]
    assert msgs == ["[dry-run] fist: true"], msgs


def _parse_pbtxt(p: Path) -> HandObs:
    import re
    s = p.read_text()
    lab = re.search(r'label: "(\w+)"', s).group(1)
    i = s.index("world_landmarks")
    rx = r"x: ([-\d.e]+)\s+y: ([-\d.e]+)\s+z: ([-\d.e]+)"
    pts = lambda t: np.array([[float(v) for v in m] for m in re.findall(rx, t)])  # noqa: E731
    return HandObs(image=pts(s[:i]) * 640, world=pts(s[i:]), handedness=lab)


def test_real_mediapipe_landmarks():
    """Landmark reali dai test ufficiali di MediaPipe (Apache 2.0)."""
    fx = Path(__file__).parent / "fixtures"
    want = {"fist": "fist", "pointing_up": "point", "pointing_up_rotated": "point",
            "thumb_up": "thumbs_up", "victory": "peace",
            "thumb_up_rotated": "pollice"}  # pollice orizzontale: non e' thumbs_up, solo "pollice"
    rr = RuleRecognizer()
    for name, exp in want.items():
        got = rr(_parse_pbtxt(fx / f"{name}.pbtxt"), name)[0]
        print(f"  {name:22s} -> {got}")
        assert got == exp, (name, got)


def test_all_32_finger_combinations():
    """Ogni combinazione di dita alzate deve essere riconosciuta, mai confusa con un'altra."""
    from handctl.labels import aliases, combo_from_states
    from tests.synth import C, E, TC, TE
    rng = np.random.default_rng(21)
    rr = RuleRecognizer()
    hit = wrong = total = 0
    for mask in range(32):
        st = [(mask >> i) & 1 for i in range(5)]
        want = combo_from_states(st)
        bends = [TE if st[0] else TC] + [E if v else C for v in st[1:]]
        for k in range(40):
            POSES["_tmp"] = bends
            o = make_obs("_tmp", rng, "Right" if k % 2 else "Left", jitter_deg=6)
            lbl = rr(o, f"h{mask}-{k}")[0]
            total += 1
            if lbl == "none":
                continue
            got = aliases(lbl, o.handedness)
            if want in got:
                hit += 1
            else:
                wrong += 1
                print(f"    {want} -> {lbl}")
    POSES.pop("_tmp", None)
    print(f"  32 combinazioni: riconosciute {hit / total:.3f}, errate {wrong}/{total}")
    assert wrong == 0
    assert hit / total > 0.9


def test_aliases_and_binding_priority():
    from handctl.labels import aliases
    from handctl.temporal import GestureEvent
    assert aliases("peace", "Right") == ["destra:peace", "destra:indice+medio", "peace",
                                         "indice+medio", "destra:dita_2", "dita_2"]
    assert aliases("pollice+medio", "Left")[:2] == ["sinistra:pollice+medio", "pollice+medio"]
    assert "dita_1" in aliases("thumbs_up", "Right") and "pollice" in aliases("thumbs_up", "Right")
    assert aliases("swipe_left", "Left") == ["sinistra:swipe_left", "swipe_left"]
    run = ActionRunner({"dita_2": {"print": "generico"}, "destra:indice+medio": {"print": "specifico"}},
                       dry_run=True)
    ev = GestureEvent("start", "peace", "Right", 1.0, aliases=aliases("peace", "Right"))
    assert run.handle(ev) == "[dry-run] destra:indice+medio: specifico"
    ev = GestureEvent("start", "peace", "Left", 5.0, aliases=aliases("peace", "Left"))
    assert run.handle(ev) == "[dry-run] dita_2: generico"


def test_user_hook_fingers():
    """Mano reale dell'utente (punti stimati dallo screenshot, solo 2D): indice dritto,
    pollice aperto, medio/anulare/mignolo piegati 'a uncino' -> pollice+indice."""
    from handctl.rules import EXT, finger_states
    pts = np.array([[316, 890], [411, 880], [503, 825], [557, 765], [585, 718], [469, 700], [521, 626],
                    [556, 578], [582, 543], [421, 675], [459, 597], [476, 584], [480, 609], [368, 666],
                    [395, 586], [412, 561], [424, 576], [307, 669], [308, 611], [320, 597], [334, 612]], float)
    o = HandObs(image=np.c_[pts, np.zeros(21)], world=np.c_[pts, np.zeros(21)] / 2800, handedness="Right")
    rr = RuleRecognizer()
    st, _ = finger_states(o, rr.th)
    lbl = rr(o)[0]
    print(f"  stati {st} -> {lbl}")
    assert st[0] == EXT and st[1] == EXT and st[2:] == [0, 0, 0]
    assert lbl == "elle"


def test_hand_specific_bindings_with_hold():
    """Sinistra: indice=Invio, indice+medio=Ctrl+C; destra: indice=Ctrl+C, indice+medio=Ctrl+V.
    Con hold_ms=300 il comando scatta una sola volta e solo se il gesto e' tenuto abbastanza."""
    import yaml
    cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml"))
    cfg["recognition"] = {"mode": "rules"}
    cfg["arming"] = {}   # gesto di attivazione testato a parte
    rng = np.random.default_rng(9)

    def run(seq):
        eng = Engine(cfg)
        r = runner_from_config(cfg, dry_run=True)
        out, t = [], 0.0
        for pose, hand, n in seq:
            for _ in range(n):
                hands = [make_obs(pose, rng, hand)] if pose else []
                for ev in eng.step(hands, t)[1]:
                    m = r.handle(ev)
                    if m:
                        out.append((round(t, 2), m))
                t += 1 / 30
        return out

    # gesto tenuto 1 s -> un solo scatto, dopo ~180 ms (stabilizzatore) + 300 ms (hold)
    out = run([("point", "Left", 45), (None, "", 10)])
    assert [m for _, m in out] == ["[dry-run] sinistra:indice | sinistra:elle: conferma (Invio)"], out
    # ~180 ms stabilizzatore + 300 ms di tenuta
    assert 0.45 <= out[0][0] <= 0.6, out
    # gesto troppo breve (0.33 s) -> nessun comando
    assert run([("point", "Left", 10), (None, "", 10)]) == []
    msgs = [m for _, m in run([("peace", "Left", 25), (None, "", 10), ("point", "Right", 25),
                               (None, "", 10), ("peace", "Right", 25), (None, "", 10)])]
    assert msgs == ["[dry-run] sinistra:indice+medio: annulla (Esc)",
                    "[dry-run] destra:indice | destra:elle: copia",
                    "[dry-run] destra:indice+medio: incolla"], msgs


def test_repeat_binding():
    from handctl.temporal import GestureEvent
    r = ActionRunner({"thumbs_up": {"print": "vol+", "repeat": True}}, dry_run=True, repeat_ms=350)
    fired = 0
    for i in range(31):  # 1 s di gesto tenuto, eventi a 30 fps
        kind = "start" if i == 0 else "hold"
        fired += bool(r.handle(GestureEvent(kind, "thumbs_up", "Right", i / 30, since=0.0,
                                            aliases=["thumbs_up"])))
    assert fired == 3, fired   # a 0, ~0.35, ~0.7 s


def test_two_hand_combo_screenshot():
    """Destra a 3 dita + sinistra indice = screenshot; ha la precedenza su Invio e scatta una volta."""
    import yaml
    cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml"))
    cfg["recognition"] = {"mode": "rules"}
    cfg["arming"] = {}   # gesto di attivazione testato a parte
    _add_combo(cfg)
    rng = np.random.default_rng(13)
    eng = Engine(cfg)
    r = runner_from_config(cfg, dry_run=True)
    out, t = [], 0.0

    def frames(n, *poses):
        nonlocal t
        for _ in range(n):
            hands = [make_obs(p, rng, h) for p, h in poses]
            for ev in eng.step(hands, t)[1]:
                m = r.handle(ev)
                if m:
                    out.append(m)
            t += 1 / 30

    frames(10, ("three", "Right"))                       # prima la destra a 3 dita
    frames(60, ("three", "Right"), ("point", "Left"))    # poi il "si'" con la sinistra, tenuto 2 s
    frames(10)
    assert out == ["[dry-run] destra:dita_3 & sinistra:indice | sinistra:elle: screenshot"], out
    out.clear()
    frames(45, ("point", "Left"))                        # sinistra da sola: torna a essere Invio
    frames(10)
    assert out == ["[dry-run] sinistra:indice | sinistra:elle: conferma (Invio)"], out
    out.clear()
    frames(40, ("three", "Right"), ("point", "Left"))    # entrambe insieme, stesso istante
    frames(10)
    assert out == ["[dry-run] destra:dita_3 & sinistra:indice | sinistra:elle: screenshot"], out


def test_low_fps_still_works():
    """In penombra la webcam scende a ~8 fps: gesti e combinazioni devono funzionare lo stesso."""
    import yaml
    cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml"))
    cfg["recognition"] = {"mode": "rules"}
    cfg["arming"] = {}   # gesto di attivazione testato a parte
    _add_combo(cfg)
    rng = np.random.default_rng(17)
    for fps in (8, 12, 30):
        eng = Engine(cfg)
        r = runner_from_config(cfg, dry_run=True)
        out, t = [], 0.0
        for poses, secs in ((["three:Right"], 0.5), (["three:Right", "point:Left"], 1.5), ([], 0.5),
                            (["point:Left"], 1.5), ([], 0.5)):
            for _ in range(int(secs * fps)):
                hands = [make_obs(p.split(":")[0], rng, p.split(":")[1]) for p in poses]
                for ev in eng.step(hands, t)[1]:
                    m = r.handle(ev)
                    if m:
                        out.append(m.split(": ", 1)[1])
                t += 1 / fps
        assert out == ["screenshot", "conferma (Invio)"], (fps, out)
    # swipe a 8 fps
    sw = SwipeDetector()
    ev = []
    for i in range(4):
        ev += sw.update(np.array([300 + i * 70.0, 300.0]), 100.0, "open_palm", i / 8)
    assert [e.label for e in ev] == ["swipe_right"], ev


def test_combo_order_does_not_matter():
    """Sinistra 'si'' PRIMA della destra a 3 dita: niente Invio, solo screenshot; e se poi la destra
    si abbassa mentre l'indice resta su, l'Invio non parte (il gesto e' gia' stato usato)."""
    import yaml
    cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml"))
    cfg["recognition"] = {"mode": "rules"}
    cfg["arming"] = {}   # gesto di attivazione testato a parte
    _add_combo(cfg)
    rng = np.random.default_rng(23)
    for fps, delay in ((8, 0.45), (30, 0.45), (8, 1.6), (30, 2.5)):   # anche la destra MOLTO in ritardo
        eng = Engine(cfg)
        r = runner_from_config(cfg, dry_run=True)
        out, t = [], 0.0
        for poses, secs in ((["point:Left"], delay),                      # prima la sinistra
                            (["point:Left", "three:Right"], 1.0),         # poi arriva la destra
                            (["point:Left"], 1.5),                        # destra giu', indice ancora su
                            ([], 0.5)):
            for _ in range(int(round(secs * fps))):
                hands = [make_obs(p.split(":")[0], rng, p.split(":")[1]) for p in poses]
                for ev in eng.step(hands, t)[1]:
                    m = r.handle(ev)
                    if m:
                        out.append(m.split(": ", 1)[1])
                t += 1 / fps
        assert out == ["screenshot"], (fps, delay, out)


def test_alternatives_and_release_mode():
    from handctl.temporal import GestureEvent
    r = ActionRunner({"sinistra:indice | sinistra:elle": {"print": "ok", "hold_ms": 300},
                      "destra:dita_3 & sinistra:indice | sinistra:elle": {"print": "shot"}}, dry_run=True)
    from handctl.labels import aliases
    al = aliases("elle", "Left")
    # elle (pollice aperto) vale come indice; scatta solo all'abbassamento
    assert r.handle(GestureEvent("start", "elle", "Left", 0.0, aliases=al)) is None
    assert r.handle(GestureEvent("hold", "elle", "Left", 0.5, aliases=al, since=0.0)) is None
    assert r.progress(GestureEvent("hold", "elle", "Left", 0.5, aliases=al, since=0.0)) == 1.0
    assert r.handle(GestureEvent("end", "elle", "Left", 0.7, aliases=al, since=0.0)) == \
        "[dry-run] sinistra:indice | sinistra:elle: ok"
    # tenuto troppo poco: niente
    assert r.handle(GestureEvent("end", "elle", "Left", 5.2, aliases=al, since=5.0)) is None


def _sim(cfg, script, fps=30, seed=31, window=""):
    """Esegue una sequenza [(lista "posa:Mano[:dx px/frame]", secondi), ...] e ritorna le label scattate."""
    rng = np.random.default_rng(seed)
    eng = Engine(cfg)
    r = runner_from_config(cfg, dry_run=True)
    r.set_window(window)
    out, t = [], 0.0
    for poses, secs in script:
        for i in range(int(round(secs * fps))):
            hands = []
            for p in poses:
                pose, hand, *dx = p.split(":")
                if pose in ("thumbs_up", "thumbs_down"):   # serve l'orientamento giusto del pollice
                    o = make_obs("thumbs", rng, hand, R=_thumb_R(pose == "thumbs_up", rng), noise=0.005)
                else:
                    o = make_obs(pose, rng, hand, noise=0.005)
                if dx:
                    o.image[:, 0] += float(dx[0]) * i
                hands.append(o)
            for ev in eng.step(hands, t)[1]:
                m = r.handle(ev)
                if m:
                    out.append(m.split(": ", 1)[1])
            t += 1 / fps
    return out, r


def _cfg():
    import yaml
    cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml"))
    cfg["recognition"] = {"mode": "rules"}
    cfg["arming"] = {}
    return cfg


def test_modes_left_hand_layers():
    cfg = _cfg()
    # pugno sinistro (media) + indice destro tenuto 1.2 s -> volume + ripetuto, niente "copia"
    out, _ = _sim(cfg, [(["fist:Left"], 0.4), (["fist:Left", "point:Right"], 1.2), ([], 0.5)])
    assert out and set(out) == {"[media] volume +"} and len(out) >= 3, out
    # mano sinistra aperta (finestre) + indice destro -> chiudi finestra, una volta sola
    out, _ = _sim(cfg, [(["open_palm:Left"], 0.4), (["open_palm:Left", "point:Right"], 1.5), ([], 0.5)])
    assert out == ["[finestre] chiudi scheda"], out
    # pugno sinistro da solo: e' solo una modalita', non fa niente
    out, _ = _sim(cfg, [(["fist:Left"], 1.5), ([], 0.5)])
    assert out == [], out
    # indice destro da solo: copia (all'abbassamento, perche' fa parte di una modalita')
    out, _ = _sim(cfg, [(["point:Right"], 1.0), ([], 0.5)])
    assert out == ["copia"], out


def test_claude_mode_screenshot_and_paste():
    """Tre dita sinistra tenute = modalita' claude: destra 3 dita = screenshot a Claude,
    destra indice+medio = incolla la risposta. Senza la sinistra restano screenshot e incolla."""
    cfg = _cfg()
    for window in ("", "kitty"):
        out, _ = _sim(cfg, [(["three:Left"], 0.4), (["three:Left", "three:Right"], 1.0),
                            (["three:Left"], 0.5), ([], 0.5)], window=window)
        assert out == ["[claude] screenshot a Claude"], (window, out)
        out, _ = _sim(cfg, [(["three:Left"], 0.4), (["three:Left", "peace:Right"], 1.0),
                            (["three:Left"], 0.5), ([], 0.5)], window=window)
        assert out == ["[claude] incolla risposta Claude"], (window, out)
    out, _ = _sim(cfg, [(["three:Right"], 1.0), ([], 0.5)])
    assert out == ["screenshot"], out
    out, _ = _sim(cfg, [(["peace:Right"], 1.0), ([], 0.5)], window="kitty")
    assert out == ["incolla (terminale)"], out


def test_swipes_base_and_in_mode():
    cfg = _cfg()
    out, _ = _sim(cfg, [(["open_palm:Right:45"], 0.5), ([], 0.5)])
    assert out == ["scheda succ."], out
    out, _ = _sim(cfg, [(["fist:Left"], 0.4), (["fist:Left", "open_palm:Right:-45"], 0.5), ([], 0.5)])
    assert out == ["[media] traccia prec."], out


def test_app_profiles():
    from handctl.labels import aliases
    from handctl.temporal import GestureEvent
    r = runner_from_config(_cfg(), dry_run=True)

    def fire(label, hand, t0):
        al = aliases(label, hand)
        msgs = [r.handle(GestureEvent(k, label, hand, t0 + dt, aliases=al, since=t0))
                for k, dt in (("start", 0.0), ("hold", 0.5), ("end", 0.7))]
        return [m.split(": ", 1)[1] for m in msgs if m]

    r.set_window("kitty")
    assert r.profile == "terminale"
    assert fire("point", "Right", 10) == ["copia (terminale)"]
    assert fire("peace", "Left", 20) == ["annulla (Ctrl+C)"]
    r.set_window("firefox")
    assert r.profile is None
    assert fire("point", "Right", 30) == ["copia"]
    assert fire("peace", "Left", 40) == ["annulla (Esc)"]


def test_arming_wake_gesture():
    cfg = _cfg()
    cfg["arming"] = {"wake_gesture": "open_palm", "wake_hold_ms": 500, "armed_s": 10}
    # senza attivazione: niente
    out, _ = _sim(cfg, [(["point:Right"], 1.0), ([], 0.5)])
    assert out == [], out
    # mano aperta ferma 0.8 s, poi indice: copia
    out, _ = _sim(cfg, [(["open_palm:Right"], 0.8), ([], 0.3), (["point:Right"], 1.0), ([], 0.5)])
    assert out == ["copia"], out
    # dopo 12 s di pausa si spegne di nuovo
    out, _ = _sim(cfg, [(["open_palm:Right"], 0.8), ([], 12.0), (["point:Right"], 1.0), ([], 0.5)])
    assert out == [], out


def test_requested_commands_browser_and_terminal():
    """Ogni comando richiesto, con la finestra attiva sul browser e su kitty."""
    from tests.synth import C, E, TE
    POSES["call_me"] = [TE, C, C, C, E]
    cfg = _cfg()
    up = lambda *p, s=1.0: [(list(p), s), ([], 0.6)]  # noqa: E731  gesto tenuto e poi abbassato
    fin = lambda p: [(["open_palm:Left"], 0.4), (["open_palm:Left", p], 1.0), ([], 0.6)]  # noqa: E731
    cases = [
        # (sequenza, attesa nel browser, attesa in kitty) -- tutti con la sola mano DESTRA
        (up("point:Right"), "copia", "copia (terminale)"),
        (up("peace:Right"), "incolla", "incolla (terminale)"),
        (up("three:Right"), "screenshot", "screenshot"),
        (up("call_me:Right"), "apri terminale", "apri terminale"),
        (up("rock:Right"), "chiudi finestra", "chiudi finestra"),
        (up("thumbs_down:Right"), "interrompi (Esc)", "interrompi (Ctrl+C)"),
        (up("thumbs_up:Right"), "conferma (Invio)", "conferma (Invio)"),
        ([(["open_palm:Right:45"], 0.5), ([], 0.5)], "scheda succ.", "scheda succ. (terminale)"),
        # sinistra e modalita'
        (up("call_me:Left"), "muto on/off", "muto on/off"),
        (fin("point:Right"), "[finestre] chiudi scheda", "[finestre] chiudi scheda (terminale)"),
        (fin("three:Right"), "[finestre] nuova scheda", "[finestre] nuova scheda (terminale)"),
        (fin("rock:Right"), "[finestre] apri browser", "[finestre] apri browser"),
    ]
    try:
        for i, (script, browser, term) in enumerate(cases):
            for window, want in (("brave-browser", browser), ("kitty", term)):
                out, r = _sim(cfg, script, seed=100 + i, window=window)
                assert out == [want], (i, window, out)
    finally:
        POSES.pop("call_me", None)


def test_two_fists_quit():
    """Due pugni tenuti 1 s spengono handctl; niente play/pausa. Un pugno solo resta play/pausa."""
    cfg = _cfg()
    out, r = _sim(cfg, [(["fist:Right", "fist:Left"], 1.6), ([], 0.6)])
    assert out == ["spegni handctl"] and r.quit_requested, out
    out, r = _sim(cfg, [(["fist:Right", "fist:Left"], 0.5), ([], 0.6)])   # troppo breve
    assert "spegni handctl" not in out and not r.quit_requested, out
    out, r = _sim(cfg, [(["fist:Right"], 1.0), ([], 0.6)])
    assert out == ["play/pausa"] and not r.quit_requested, out
    # in modalita' media il muto e' ora pollice+mignolo
    from tests.synth import C, E, TE
    POSES["call_me"] = [TE, C, C, C, E]
    try:
        out, _ = _sim(cfg, [(["fist:Left"], 0.4), (["fist:Left", "call_me:Right"], 1.0), ([], 0.6)])
        assert out == ["[media] muto on/off"], out
    finally:
        POSES.pop("call_me", None)


def test_gaze_model_regression():
    """Feature sintetiche generate da (u,v) con una mappa non lineare + rumore: dopo la
    calibrazione a 9 punti l'errore deve stare sotto ~6% dello schermo."""
    from handctl.gaze import GazeModel
    rng = np.random.default_rng(0)

    def feats(u, v, n):
        hx = 0.18 * (u - 0.5) + 0.04 * (u - 0.5) ** 2
        vy = 0.10 * (v - 0.5) + 0.02 * (u - 0.5) * (v - 0.5)
        base = np.array([hx, vy, 0.25 * (u - 0.5), 0.15 * (v - 0.5), 0.0, 0.0, 0.18])
        return base + rng.normal(0, [0.006, 0.004, 0.02, 0.02, 0.005, 0.005, 0.002], (n, 7))
    m = 0.07
    grid = [(a, b) for b in (m, 0.5, 1 - m) for a in (m, 0.5, 1 - m)]
    X = np.vstack([feats(u, v, 20) for u, v in grid])
    Y = np.repeat(np.array(grid), 20, 0)
    G = np.repeat(np.arange(9), 20)
    model = GazeModel(1.0).fit(X, Y, G)
    test = rng.uniform(0.1, 0.9, (200, 2))
    P = np.array([model.predict(feats(u, v, 1)[0]) for u, v in test])
    err = np.linalg.norm(P - test, axis=1).mean()
    print(f"  errore sguardo: {err * 100:.1f}% (validazione interna {model.cv_error * 100:.1f}%)")
    assert err < 0.06, err
    with tempfile.TemporaryDirectory() as d:
        model.save(Path(d) / "g.npz")
        m2 = GazeModel.load(Path(d) / "g.npz")
        assert np.allclose(m2.predict(X[0]), model.predict(X[0]))


def test_hyprland_windows_parsing():
    import json
    from handctl.gaze import parse_windows
    mons = json.dumps([{"focused": True, "x": 0, "y": 0, "width": 2400, "height": 1350, "scale": 1.25,
                        "transform": 0, "activeWorkspace": {"id": 1}}])
    clients = json.dumps([
        {"address": "0xa", "class": "kitty", "at": [0, 30], "size": [960, 1050], "workspace": {"id": 1}, "mapped": True},
        {"address": "0xb", "class": "brave-browser", "at": [960, 30], "size": [960, 1050], "workspace": {"id": 1}, "mapped": True},
        {"address": "0xc", "class": "handctl", "title": "handctl", "at": [0, 0], "size": [800, 600], "workspace": {"id": 19}},
        {"address": "0xd", "class": "kitty", "at": [0, 0], "size": [10, 10], "workspace": {"id": 1}, "hidden": True},
    ])
    wins, active = parse_windows(mons, clients, json.dumps({"address": "0xa"}))
    assert [w.address for w in wins] == ["0xa", "0xb"] and active == "0xa"
    a, b = wins
    assert a.contains(0.25, 0.5) and b.contains(0.75, 0.5) and not a.contains(0.75, 0.5)
    assert abs(b.u0 - 0.5) < 1e-6 and abs(b.u1 - 1.0) < 1e-6   # 1920 px logici = 2400/1.25
    assert parse_windows("non json", "[]", "{}") == ([], "")


def test_gaze_focus_dwell_and_stick():
    from handctl.gaze import GazeFocus, Win
    wins = [Win("0xa", "kitty", 0, 0, 0.5, 1), Win("0xb", "brave", 0.5, 0, 1, 1)]
    f = GazeFocus(dwell_ms=500, stick=0.04)
    t, out = 0.0, []
    for _ in range(9):                        # occhiata di 0.3 s al browser: niente
        out.append(f.update(0.75, 0.5, t, wins, "0xa")); t += 1 / 30
    for _ in range(10):
        out.append(f.update(0.25, 0.5, t, wins, "0xa")); t += 1 / 30
    assert not any(out), out
    out, active = [], "0xa"
    for _ in range(30):                        # 1 s sul browser: focus una volta
        h = f.update(0.75, 0.5, t, wins, active)
        out.append((round(t, 2), h))
        active = h or active                   # come Hyprland: la finestra attiva cambia
        t += 1 / 30
    hits = [x for x in out if x[1]]
    assert [h[1] for h in hits] == ["0xb"], out
    # sguardo appena oltre il bordo della finestra attiva (0.52 < 0.5 + stick): resta li'
    f2 = GazeFocus(dwell_ms=100, stick=0.04)
    assert not any(f2.update(0.52, 0.5, i / 30, wins, "0xa") for i in range(30))


def test_gaze_toggle_gesture_and_without_calibration():
    from tests.synth import C, E, TE
    from handctl.gaze import GazeController
    POSES["call_me"] = [TE, C, C, C, E]
    try:
        out, r = _sim(_cfg(), [(["call_me:Right", "call_me:Left"], 1.6), ([], 0.6)])
        assert out == ["sguardo on/off"] and r.gaze_toggle_requested, out   # niente terminale ne' muto
    finally:
        POSES.pop("call_me", None)
    with tempfile.TemporaryDirectory() as d:
        g = GazeController({"gaze": {"model_path": "nessuno.npz"}}, Path(d))
        assert "calibra" in g.toggle() and not g.enabled


def test_gaze_on_real_face_if_model_present():
    """Con il modello del volto in models/ (scaricato con download-model): pipeline reale."""
    root = Path(__file__).resolve().parent.parent
    mp_ = root / "models" / "face_landmarker.task"
    img = Path(__file__).parent / "fixtures" / "face.jpg"
    if not (mp_.exists() and img.exists()):
        print("  (saltato: modello del volto o immagine non presenti)")
        return
    import cv2
    from handctl.gaze import FaceTracker
    ft = FaceTracker(mp_)
    rgb = cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB)
    s = ft.process(rgb, 0.1)
    s2 = ft.process(cv2.flip(rgb, 1), 0.2)
    ft.close()
    assert s is not None and s.openness > 0.2
    assert np.sign(s.feats[2]) == -np.sign(s2.feats[2])    # immagine specchiata: rotazione opposta


def test_gaze_robust_to_small_head_shift():
    """Il caso reale: in calibrazione la testa e' ferma (posizione quasi costante); poi ti sposti
    di poco. La stima non deve 'esplodere' contro i bordi dello schermo."""
    from handctl.gaze import GazeModel
    rng = np.random.default_rng(5)

    def feats(u, v, n, shift=0.0):
        base = np.array([0.18 * (u - 0.5), 0.10 * (v - 0.5), 0.2 * (u - 0.5), 0.12 * (v - 0.5),
                         0.02 + shift, -0.01 + shift / 2, 0.18 + shift / 4])
        noise = rng.normal(0, [0.006, 0.004, 0.02, 0.02, 0.0005, 0.0005, 0.0003], (n, 7))
        return base + noise
    m = 0.07
    grid = [(a, b) for b in (m, 0.5, 1 - m) for a in (m, 0.5, 1 - m)]
    X = np.vstack([feats(u, v, 20) for u, v in grid])
    Y = np.repeat(np.array(grid), 20, 0)
    model = GazeModel().fit(X, Y, np.repeat(np.arange(9), 20))
    test = rng.uniform(0.15, 0.85, (100, 2))
    for shift in (0.0, 0.02, 0.04):            # 0, ~2.5 cm, ~5 cm di spostamento della testa
        P = np.array([model.predict(feats(u, v, 1, shift)[0]) for u, v in test])
        err = np.linalg.norm(P - test, axis=1).mean()
        print(f"  spostamento {shift:.2f}: errore {err * 100:.1f}%  (max |u,v| = {np.abs(P).max():.2f})")
        assert err < 0.15 and np.abs(P).max() < 1.4, (shift, err)


def test_gaze_old_calibration_rejected_and_focus_now():
    from handctl.gaze import GazeController, GazeModel, Win
    with tempfile.TemporaryDirectory() as d:
        np.savez(Path(d) / "g.npz", mu=np.zeros(7), sd=np.ones(7), W=np.zeros((36, 2)), alpha=1.0, cv_error=0.1)
        try:
            GazeModel.load(Path(d) / "g.npz")
            raise AssertionError("doveva rifiutare la calibrazione vecchia")
        except ValueError as e:
            assert "calibra" in str(e)
    g = GazeController({}, Path("."))
    calls = []

    class FakeWins:
        windows = [Win("0xa", "kitty", 0, 0.5, 0.5, 1), Win("0xb", "brave", 0, 0, 0.5, 0.5)]
        active = "0xa"
    import handctl.gaze as gz
    orig = gz.HyprWindows.focus
    gz.HyprWindows.focus = staticmethod(lambda a: calls.append(a))
    try:
        g.enabled, g.windows, g.point = True, FakeWins(), (0.25, 0.25)   # guardi Brave, attivo kitty
        assert g.focus_now() == "brave" and calls == ["0xb"]
        assert g.focus_now() is None and calls == ["0xb"]              # gia' attiva: niente
    finally:
        gz.HyprWindows.focus = orig


def test_gaze_voting_tolerates_noise():
    """Sguardo rumoroso: 75% dei frame sul browser, 25% sbagliati -> il focus passa al browser
    (prima un solo frame sbagliato azzerava tutto). 50/50 -> nessun cambio."""
    from handctl.gaze import GazeFocus, Win
    wins = [Win("0xa", "kitty", 0, 0, 0.5, 1), Win("0xb", "brave", 0.5, 0, 1, 1)]
    f, hits, active = GazeFocus(dwell_ms=500), [], "0xa"
    for i in range(45):
        u = 0.25 if i % 4 == 3 else 0.75
        h = f.update(u, 0.5, i / 30, wins, active)
        if h:
            hits.append((i, h))
            active = h
    assert [h for _, h in hits] == ["0xb"], hits
    f = GazeFocus(dwell_ms=500)
    assert not any(f.update(0.75 if i % 2 else 0.25, 0.5, i / 30, wins, "0xa") for i in range(60))
    # fuori da ogni finestra (bordi/barra): non conta come voto per nessuna finestra
    f = GazeFocus(dwell_ms=500)
    assert not any(f.update(1.1, 0.5, i / 30, wins, "0xa") for i in range(60))


def test_gaze_features_with_blendshapes():
    from handctl.gaze import gaze_features
    lm = np.zeros((478, 2))
    lm[[33, 133, 159, 145, 468]] = [[100, 100], [140, 100], [120, 92], [120, 108], [120, 100]]
    lm[[362, 263, 386, 374, 473]] = [[180, 100], [220, 100], [200, 92], [200, 108], [200, 100]]
    lm[1] = [160, 130]
    left = gaze_features(lm, None, 640, 480, {"eyeLookOutLeft": 0.8, "eyeLookInRight": 0.7})
    right = gaze_features(lm, None, 640, 480, {"eyeLookInLeft": 0.8, "eyeLookOutRight": 0.7})
    assert left.feats.shape == (9,) and left.feats[7] > 0.5 and right.feats[7] < -0.5
    assert gaze_features(lm, None, 640, 480, {"eyeBlinkLeft": 0.9}).valid is False
    assert left.valid


def test_gaze_side_model_and_focus():
    """Modalita' lato: LDA destra/sinistra, isteresi, voto e scelta della finestra."""
    from handctl.gaze import GazeController, SideFocus, SideModel, Win, window_on_side
    rng = np.random.default_rng(5)
    n = 120
    side = np.where(np.arange(n) % 2, 1, -1)
    X = rng.normal(0, 0.02, (n, 9))
    X[:, 0] += side * 0.04                      # iride
    X[:, 7] += side * 0.22 + rng.normal(0, 0.08, n)   # blendshapes
    m = SideModel().fit(X, side, np.arange(n) // 6)
    assert m.cv_acc > 0.95, m.cv_acc
    sc = m.predict(X)
    assert abs(sc[side < 0].mean() + 1) < 0.05 and abs(sc[side > 0].mean() - 1) < 0.05
    with tempfile.TemporaryDirectory() as d:
        m.save(Path(d) / "l.npz")
        assert abs(SideModel.load(Path(d) / "l.npz").predict(X[0]) - sc[0]) < 1e-9
    # finestre: due a sinistra impilate, una a destra
    wins = [Win("0xa", "kitty", 0, 0, 0.5, 0.5, 2), Win("0xc", "foot", 0, 0.5, 0.5, 1, 1),
            Win("0xb", "brave", 0.5, 0, 1, 1, 0)]
    assert window_on_side(-1, wins, "0xb").address == "0xc"     # la piu' recente a sinistra
    assert window_on_side(-1, wins, "0xa") is None              # gia' a sinistra: niente
    assert window_on_side(1, [Win("0xf", "x", 0, 0, 1, 1)], "0xf") is None
    f = SideFocus(dwell_ms=500, hyst=0.35)
    t, out, active = 0.0, [], "0xb"
    for k in range(60):                         # rumore intorno a 0: nessun cambio
        out.append(f.update(0.3 * np.sin(k), t, wins, active)); t += 1 / 30
    assert not any(out), out
    for k in range(9):                          # occhiata di 0.3 s a sinistra: niente
        out.append(f.update(-1.0, t, wins, active)); t += 1 / 30
    for k in range(10):
        out.append(f.update(1.0, t, wins, active)); t += 1 / 30
    assert not any(out), out
    hits = []
    for k in range(40):                         # 1.3 s a sinistra (con un frame storto): un cambio
        h = f.update(-1.0 if k != 7 else 0.8, t, wins, active); t += 1 / 30
        if h:
            hits.append(h); active = h
    assert hits == ["0xc"], hits
    # controller in modalita' lato senza calibrazione + focus_now
    with tempfile.TemporaryDirectory() as d:
        g = GazeController({"gaze": {"mode": "lato"}}, Path(d))
        assert "calibra-lato" in g.toggle() and not g.enabled
    import handctl.gaze as gz
    calls = []

    class FakeWins:
        windows, active = wins, "0xb"
    orig = gz.HyprWindows.focus
    gz.HyprWindows.focus = staticmethod(lambda a: calls.append(a))
    try:
        g.enabled, g.windows, g.point, g.side_focus.side = True, FakeWins(), (0.2, 0.5), -1
        assert g.focus_now() == "foot" and calls == ["0xc"]
    finally:
        gz.HyprWindows.focus = orig


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"OK   {name}")
            except AssertionError as e:
                fails += 1; print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
