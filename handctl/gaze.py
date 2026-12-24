"""Focus che segue lo sguardo.

Pipeline:  webcam -> MediaPipe FaceLandmarker (478 punti con iridi + rotazione testa)
           -> feature dello sguardo (posizione delle iridi negli occhi, rotazione e
              posizione della testa) -> regressione calibrata -> punto (u, v) sullo schermo
           -> finestra di Hyprland sotto quel punto -> focus dopo una breve permanenza.

Precisione realistica con una webcam: qualche centimetro sullo schermo. Basta per scegliere
tra 2-4 finestre affiancate, non per puntare un pulsante.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .filters import OneEuroFilter

FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/latest/face_landmarker.task")

# indici MediaPipe (immagine): occhio a sinistra nell'immagine e occhio a destra nell'immagine
# (angolo sinistro, angolo destro, palpebra sup., palpebra inf., centro iride)
EYE_A = (33, 133, 159, 145, 468)
EYE_B = (362, 263, 386, 374, 473)


# ------------------------------------------------------------------ feature
@dataclass
class GazeSample:
    feats: np.ndarray       # vettore di feature (vedi gaze_features)
    openness: float         # apertura media degli occhi dalla geometria (bassa = occhi chiusi)
    blink: float = 0.0      # battito di ciglia dai blendshapes (0..1)

    @property
    def valid(self) -> bool:
        return self.openness > 0.12 and self.blink < 0.5


def _eye(lm: np.ndarray, idx) -> tuple[float, float, float]:
    a, b, top, bot, iris = (lm[i, :2] for i in idx)
    c = b - a
    w = float(np.linalg.norm(c)) + 1e-9
    u = c / w
    n = np.array([-u[1], u[0]])
    d = iris - (a + b) / 2
    return float(d @ u / w), float(d @ n / w), float(np.linalg.norm(top - bot) / w)


def head_angles(M: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in radianti dalla matrice di trasformazione 4x4 del volto."""
    R = np.asarray(M, float)[:3, :3]
    yaw = math.atan2(R[0, 2], R[2, 2])
    pitch = math.asin(max(-1.0, min(1.0, -R[1, 2])))
    roll = math.atan2(R[1, 0], R[1, 1])
    return yaw, pitch, roll


def gaze_features(lm_px: np.ndarray, M: np.ndarray | None, img_w: int, img_h: int,
                  blend: dict | None = None) -> GazeSample:
    """lm_px: (478, 2|3) punti del volto in pixel. M: matrice 4x4 (o None).
    blend: blendshapes del volto (eyeLookIn/Out/Up/Down, eyeBlink): stima della direzione degli
    occhi fatta da una rete neurale, piu' stabile della sola posizione dell'iride."""
    lm = np.asarray(lm_px, float)
    ha, va, oa = _eye(lm, EYE_A)
    hb, vb, ob = _eye(lm, EYE_B)
    if M is not None:
        yaw, pitch, _ = head_angles(M)
    else:   # approssimazione senza matrice: naso rispetto al centro degli occhi
        eyes = (lm[33, :2] + lm[263, :2]) / 2
        iod = np.linalg.norm(lm[263, :2] - lm[33, :2]) + 1e-9
        yaw, pitch = (lm[1, 0] - eyes[0]) / iod, (lm[1, 1] - eyes[1]) / iod
    center = lm[[33, 263, 1], :2].mean(0)
    iod = float(np.linalg.norm(lm[263, :2] - lm[33, :2]))
    b = blend or {}
    g = lambda k: float(b.get(k, 0.0))  # noqa: E731
    bh = (g("eyeLookOutLeft") - g("eyeLookInLeft") + g("eyeLookInRight") - g("eyeLookOutRight")) / 2
    bv = (g("eyeLookUpLeft") + g("eyeLookUpRight") - g("eyeLookDownLeft") - g("eyeLookDownRight")) / 2
    feats = np.array([(ha + hb) / 2, (va + vb) / 2, yaw, pitch,
                      center[0] / img_w - 0.5, center[1] / img_h - 0.5, iod / img_w, bh, bv])
    blink = max(g("eyeBlinkLeft"), g("eyeBlinkRight"))
    return GazeSample(feats=feats, openness=(oa + ob) / 2, blink=blink)


# ------------------------------------------------------------------ modello
# feature: 0 iride orizz., 1 iride vert., 2 yaw, 3 pitch, 4 centro x, 5 centro y, 6 distanza occhi,
#          7 sguardo orizz. (blendshapes), 8 sguardo vert. (blendshapes)
QUAD = (0, 1, 2, 3, 7, 8)    # termini quadratici solo per occhi e rotazione della testa
# variazione minima per la standardizzazione: durante la calibrazione la testa e' quasi ferma e
# senza questo limite piccoli spostamenti verrebbero amplificati a dismisura (stima "sparata" ai bordi)
SD_MIN = np.array([0.012, 0.010, 0.04, 0.04, 0.04, 0.04, 0.015, 0.04, 0.04])
MODEL_VERSION = 3


def _design(Z: np.ndarray) -> np.ndarray:
    """Costante + tutti i termini lineari + quadratici (con interazioni) solo su QUAD."""
    n = Z.shape[0]
    cols = [np.ones(n)] + [Z[:, i] for i in range(Z.shape[1])]
    q = [i for i in QUAD if i < Z.shape[1]]
    cols += [Z[:, i] * Z[:, j] for a, i in enumerate(q) for j in q[a:]]
    return np.stack(cols, 1)


class GazeModel:
    """Regressione ridge: feature -> (u, v) in [0,1] sullo schermo."""

    def __init__(self, alpha: float = 2.0):
        self.alpha = alpha
        self.mu = self.sd = self.W = None
        self.cv_error: float | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray, groups: np.ndarray | None = None) -> "GazeModel":
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), SD_MIN[: X.shape[1]])
        self.W = self._solve(X, Y)
        if groups is not None:   # errore lasciando fuori un punto di calibrazione alla volta
            errs = []
            for g in np.unique(groups):
                m = groups == g
                W = self._solve(X[~m], Y[~m])
                P = _design((X[m] - self.mu) / self.sd) @ W
                errs.append(np.linalg.norm(P - Y[m], axis=1).mean())
            self.cv_error = float(np.mean(errs))
        return self

    def _solve(self, X, Y):
        P = _design((X - self.mu) / self.sd)
        A = P.T @ P / len(P) + self.alpha * 1e-2 * np.eye(P.shape[1])
        A[0, 0] -= self.alpha * 1e-2     # la costante non va regolarizzata
        return np.linalg.solve(A, P.T @ Y / len(P))

    def predict(self, x: np.ndarray) -> np.ndarray:
        P = _design((np.atleast_2d(x) - self.mu) / self.sd)
        return (P @ self.W)[0] if np.ndim(x) == 1 else P @ self.W

    def save(self, path: str | Path) -> None:
        np.savez(path, mu=self.mu, sd=self.sd, W=self.W, alpha=self.alpha, version=MODEL_VERSION,
                 cv_error=-1.0 if self.cv_error is None else self.cv_error)

    @classmethod
    def load(cls, path: str | Path) -> "GazeModel":
        z = np.load(path)
        if "version" not in z or int(z["version"]) != MODEL_VERSION:
            raise ValueError("calibrazione di una versione precedente: rifai calibra-sguardo")
        m = cls(float(z["alpha"]))
        m.mu, m.sd, m.W = z["mu"], z["sd"], z["W"]
        m.cv_error = float(z["cv_error"]) if float(z["cv_error"]) >= 0 else None
        return m


# ------------------------------------------------------------------ solo destra / sinistra
SIDE_F = (0, 2, 7)     # iride orizz., yaw della testa, sguardo orizz. (blendshapes)
SIDE_VERSION = 2


class SideModel:
    """Discriminante lineare (LDA): feature -> punteggio, circa -1 = sinistra, +1 = destra.
    Molto piu' robusto della stima del punto: serve solo il segno."""

    def __init__(self, reg: float = 0.05):
        self.reg = reg
        self.mu = self.sd = self.w = None
        self.c, self.l, self.r = 0.0, -1.0, 1.0   # proiezione di: centro, media sinistra, media destra
        self.bias = 0.0                              # spostamento manuale (config gaze.side_bias)
        self.cv_acc: float | None = None

    def _z(self, X):
        return (np.atleast_2d(np.asarray(X, float))[:, SIDE_F] - self.mu) / self.sd

    def _solve(self, Z, side):
        L, R = Z[side < 0], Z[side > 0]
        Sw = np.cov(L.T) + np.cov(R.T) + self.reg * np.eye(Z.shape[1])
        w = np.linalg.solve(Sw, R.mean(0) - L.mean(0))
        sl, sr = (L @ w).mean(), (R @ w).mean()
        return w, (sl + sr) / 2, (sl, sr)

    def fit(self, X, side, groups=None, center=None) -> "SideModel":
        """center: campioni presi guardando il centro dello schermo (fissano lo zero)."""
        X, side = np.asarray(X, float), np.sign(np.asarray(side, float))
        if (side < 0).sum() < 3 or (side > 0).sum() < 3:
            raise ValueError("servono campioni sia a sinistra sia a destra")
        Xs = X[:, SIDE_F]
        self.mu = Xs.mean(0)
        self.sd = np.maximum(Xs.std(0), SD_MIN[list(SIDE_F)])
        Z = self._z(X)
        self.w, mid, (self.l, self.r) = self._solve(Z, side)
        self.c = float((self._z(center) @ self.w).mean()) if center is not None and len(center) else mid
        self.c = min(max(self.c, self.l + 0.2 * (self.r - self.l)), self.r - 0.2 * (self.r - self.l))
        if groups is not None:   # accuratezza lasciando fuori un punto alla volta
            groups = np.asarray(groups)
            ok = n = 0
            for g in np.unique(groups):
                m = groups == g
                if len(np.unique(side[~m])) < 2:
                    continue
                w, mid, _ = self._solve(Z[~m], side[~m])
                if center is not None and len(center):
                    mid = float((self._z(center) @ w).mean())
                ok += int((np.sign(Z[m] @ w - mid) == side[m]).sum()); n += int(m.sum())
            self.cv_acc = ok / n if n else None
        return self

    def predict(self, x) -> float | np.ndarray:
        p = self._z(x) @ self.w - self.c
        s = np.where(p >= 0, p / max(self.r - self.c, 1e-9), p / max(self.c - self.l, 1e-9)) + self.bias
        return float(s[0]) if np.ndim(x) == 1 else s

    def save(self, path) -> None:
        np.savez(path, mu=self.mu, sd=self.sd, w=self.w, c=self.c, l=self.l, r=self.r,
                 version=SIDE_VERSION, cv_acc=-1.0 if self.cv_acc is None else self.cv_acc)

    @classmethod
    def load(cls, path) -> "SideModel":
        z = np.load(path)
        if "version" not in z or int(z["version"]) != SIDE_VERSION:
            raise ValueError("calibrazione non valida: rifai calibra-lato")
        m = cls()
        m.mu, m.sd, m.w = z["mu"], z["sd"], z["w"]
        m.c, m.l, m.r = float(z["c"]), float(z["l"]), float(z["r"])
        m.cv_acc = float(z["cv_acc"]) if float(z["cv_acc"]) >= 0 else None
        return m


def side_of(w: "Win") -> int:
    """-1 finestra a sinistra, +1 a destra, 0 se occupa il centro (es. a tutto schermo)."""
    return -1 if w.cu < 0.45 else 1 if w.cu > 0.55 else 0


def window_on_side(side: int, windows: list, active: str) -> "Win | None":
    """La finestra da attivare guardando da quel lato (None se quella attiva e' gia' li')."""
    act = next((w for w in windows if w.address == active), None)
    if act is not None and side_of(act) == side:
        return None
    cand = [w for w in windows if side_of(w) == side and w.address != active]
    return min(cand, key=lambda w: w.hist) if cand else None


class SideFocus:
    """Isteresi sul punteggio (+-`hyst`) e voto negli ultimi `dwell_ms`: il lato deve essere
    stabile per almeno `ratio` del tempo prima di spostare il focus."""

    def __init__(self, dwell_ms: float = 500, hyst: float = 0.35, cooldown_ms: float = 600,
                 ratio: float = 0.65):
        self.dwell, self.hyst = dwell_ms / 1000, hyst
        self.cooldown, self.ratio = cooldown_ms / 1000, ratio
        self.side = 0
        self.hist: list[tuple[float, int]] = []
        self.last_switch = -1e9

    def reset(self):
        self.side, self.hist = 0, []

    def update(self, score: float, t: float, windows: list, active: str) -> str | None:
        if score > self.hyst:
            self.side = 1
        elif score < -self.hyst:
            self.side = -1
        self.hist.append((t, self.side))
        while len(self.hist) >= 2 and t - self.hist[1][0] >= self.dwell:
            self.hist.pop(0)
        if t - self.hist[0][0] < self.dwell * 0.9 or len(self.hist) < 3:
            return None
        if t - self.last_switch < self.cooldown:
            return None
        n = sum(1 for _, s in self.hist if s == self.side)
        if self.side == 0 or n / len(self.hist) < self.ratio:
            return None
        w = window_on_side(self.side, windows, active)
        if w is None:
            return None
        self.last_switch = t
        self.hist.clear()
        return w.address


# ------------------------------------------------------------------ volto
class FaceTracker:
    def __init__(self, model_path: str | Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not Path(model_path).exists():
            raise FileNotFoundError(f"modello del volto non trovato: {model_path}\n"
                                    "  esegui: python -m handctl download-model")
        self.mp = mp
        self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_facial_transformation_matrixes=True, output_face_blendshapes=True))
        self._ts = -1

    def process(self, rgb: np.ndarray, t: float) -> GazeSample | None:
        h, w = rgb.shape[:2]
        ts = max(int(t * 1000), self._ts + 1)
        self._ts = ts
        r = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                   data=np.ascontiguousarray(rgb)), ts)
        if not r.face_landmarks:
            return None
        lm = np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]])
        M = np.array(r.facial_transformation_matrixes[0]) if r.facial_transformation_matrixes else None
        blend = ({c.category_name: c.score for c in r.face_blendshapes[0]}
                 if r.face_blendshapes else None)
        return gaze_features(lm, M, w, h, blend)

    def close(self):
        self.lm.close()


# ------------------------------------------------------------------ finestre di Hyprland
@dataclass
class Win:
    address: str
    cls: str
    u0: float
    v0: float
    u1: float
    v1: float     # rettangolo normalizzato [0,1] sul monitor attivo
    hist: int = 0  # focusHistoryID di Hyprland (0 = la piu' recente)

    @property
    def cu(self) -> float:
        return (self.u0 + self.u1) / 2

    def contains(self, u: float, v: float, margin: float = 0.0) -> bool:
        return self.u0 + margin <= u <= self.u1 - margin and self.v0 + margin <= v <= self.v1 - margin


def _hypr(*args: str) -> str:
    try:
        return subprocess.run(["hyprctl", *args], capture_output=True, text=True, timeout=1).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_windows(monitors_json: str, clients_json: str, active_json: str) -> tuple[list[Win], str]:
    """Finestre visibili sul workspace attivo del monitor attivo, in coordinate normalizzate."""
    try:
        mons = json.loads(monitors_json or "[]")
        clients = json.loads(clients_json or "[]")
        active = json.loads(active_json or "{}") or {}
    except ValueError:
        return [], ""
    mon = next((m for m in mons if m.get("focused")), mons[0] if mons else None)
    if not mon:
        return [], ""
    scale = float(mon.get("scale", 1.0) or 1.0)
    mw, mh = mon["width"] / scale, mon["height"] / scale
    if mon.get("transform", 0) in (1, 3, 5, 7):      # monitor ruotato di 90 gradi
        mw, mh = mh, mw
    ws = (mon.get("activeWorkspace") or {}).get("id")
    wins = []
    for c in clients:
        if (c.get("workspace") or {}).get("id") != ws or not c.get("mapped", True) or c.get("hidden"):
            continue
        if c.get("class") == "handctl" or c.get("title") == "handctl":
            continue
        (x, y), (w, h) = c["at"], c["size"]
        wins.append(Win(c["address"], c.get("class", ""), (x - mon["x"]) / mw, (y - mon["y"]) / mh,
                        (x - mon["x"] + w) / mw, (y - mon["y"] + h) / mh,
                        int(c.get("focusHistoryID", 0) or 0)))
    return wins, str(active.get("address", ""))


class HyprWindows:
    """Legge le finestre in un thread (ogni 0.4 s) e da' il focus per indirizzo."""

    def __init__(self, interval: float = 0.4):
        self.available = bool(shutil.which("hyprctl"))
        self.windows: list[Win] = []
        self.active = ""
        self._run = self.available
        self._interval = interval
        if self.available:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self._run:
            self.windows, self.active = parse_windows(_hypr("monitors", "-j"), _hypr("clients", "-j"),
                                                      _hypr("activewindow", "-j"))
            time.sleep(self._interval)

    @staticmethod
    def focus(address: str) -> None:
        out = _hypr("dispatch", f"hl.dsp.focus({{ window = 'address:{address}' }})")
        if "ok" not in out:   # Hyprland con configurazione classica
            _hypr("dispatch", "focuswindow", f"address:{address}")

    def close(self):
        self._run = False


# ------------------------------------------------------------------ scelta della finestra
class GazeFocus:
    """Decide QUANDO spostare il focus, a "voto": negli ultimi `dwell_ms` lo sguardo deve essere
    stato per almeno `ratio` del tempo sulla stessa finestra (diversa da quella attiva).
    Cosi' qualche frame rumoroso non azzera il conteggio (prima bastava un solo frame fuori
    per ricominciare da capo). La finestra attiva ha un bordo di tolleranza (`stick`)."""

    def __init__(self, dwell_ms: float = 500, stick: float = 0.04, cooldown_ms: float = 600,
                 ratio: float = 0.65):
        self.dwell = dwell_ms / 1000
        self.stick = stick
        self.cooldown = cooldown_ms / 1000
        self.ratio = ratio
        self.hist: list[tuple[float, str]] = []
        self.last_switch = -1e9

    def update(self, u: float, v: float, t: float, windows: list[Win], active: str) -> str | None:
        """Ritorna l'indirizzo della finestra a cui dare il focus, o None."""
        act = next((w for w in windows if w.address == active), None)
        if act is not None and act.contains(u, v, -self.stick):
            vote = active
        else:
            hit = next((w for w in windows if w.contains(u, v)), None)
            vote = hit.address if hit else ""
        self.hist.append((t, vote))
        while len(self.hist) >= 2 and t - self.hist[1][0] >= self.dwell:
            self.hist.pop(0)
        if t - self.hist[0][0] < self.dwell * 0.9 or len(self.hist) < 3:
            return None
        if t - self.last_switch < self.cooldown:
            return None
        counts: dict[str, int] = {}
        for _, a in self.hist:
            counts[a] = counts.get(a, 0) + 1
        best, n = max(counts.items(), key=lambda kv: kv[1])
        if best and best != active and n / len(self.hist) >= self.ratio:
            self.last_switch = t
            self.hist.clear()
            return best
        return None


class GazeController:
    """Mette insieme volto, modello, filtro e finestre. Si accende/spegne a runtime."""

    def __init__(self, cfg: dict, root: Path):
        g = cfg.get("gaze", {}) or {}
        self.face_model = root / g.get("face_model", "models/face_landmarker.task")
        self.mode = g.get("mode", "punto")         # "lato" = solo destra/sinistra
        self.side_mode = self.mode == "lato"
        self.model_path = root / (g.get("side_model_path", "models/gaze_lato.npz") if self.side_mode
                                  else g.get("model_path", "models/gaze.npz"))
        self.side_focus = SideFocus(g.get("side_dwell_ms", 300), g.get("hysteresis", 0.15),
                                    cooldown_ms=g.get("side_cooldown_ms", 400),
                                    ratio=g.get("side_ratio", 0.6))
        self.side_bias = float(g.get("side_bias", 0.0))
        self.score: float | None = None
        self.enabled = False
        self.face: FaceTracker | None = None
        self.model: GazeModel | None = None
        self.windows: HyprWindows | None = None
        self.focus = GazeFocus(g.get("dwell_ms", 500), g.get("stick", 0.04), ratio=g.get("ratio", 0.65))
        self.filter = OneEuroFilter(g.get("smooth_min_cutoff", 0.35), g.get("smooth_beta", 0.6))
        self.point: tuple[float, float] | None = None
        self.target = ""
        self.every = max(1, int(g.get("every_n_frames", 1)))
        self._n = 0

    def toggle(self) -> str:
        """Accende/spegne. Ritorna un messaggio per l'utente."""
        if self.enabled:
            self.enabled = False
            self.point = None
            return "sguardo: spento"
        if not self.model_path.exists():
            return ("sguardo: prima calibra (python -m handctl calibra-"
                    + ("lato)" if self.side_mode else "sguardo)"))
        try:
            if self.face is None:
                self.face = FaceTracker(self.face_model)
            self.model = (SideModel if self.side_mode else GazeModel).load(self.model_path)
            if self.side_mode:
                self.model.bias = self.side_bias
        except Exception as e:      # modello mancante o non valido: non deve chiudere handctl
            return f"sguardo: errore ({e})".splitlines()[0]
        if self.windows is None:
            self.windows = HyprWindows()
        self.enabled = True
        self.filter.reset()
        self.side_focus.reset()
        return "sguardo: acceso" + (" (destra/sinistra)" if self.side_mode else "")

    def step(self, rgb: np.ndarray, t: float) -> str | None:
        """Da chiamare a ogni frame. Ritorna la classe della finestra a cui ha dato il focus."""
        if not self.enabled or self.face is None:
            return None
        self._n += 1
        if self._n % self.every:
            return None
        s = self.face.process(rgb, t)
        if s is None or not s.valid:     # nessun volto o battito di ciglia
            return None
        if self.side_mode:
            self.score = float(self.model.predict(s.feats))
            if self.windows is None or not self.windows.available:
                return None
            addr = self.side_focus.update(self.score, t, self.windows.windows, self.windows.active)
            self.point = (0.5 + 0.3 * self.side_focus.side, 0.5)     # per la mini-mappa
        else:
            uv = np.clip(self.model.predict(s.feats), -0.2, 1.2)
            u, v = self.filter(uv, t)
            self.point = (float(u), float(v))
            if self.windows is None or not self.windows.available:
                return None
            addr = self.focus.update(u, v, t, self.windows.windows, self.windows.active)
        if addr:
            HyprWindows.focus(addr)
            self.windows.active = addr      # subito, senza aspettare il prossimo aggiornamento
            w = next((w for w in self.windows.windows if w.address == addr), None)
            self.target = w.cls if w else addr
            return self.target
        return None

    def focus_now(self) -> str | None:
        """Da' SUBITO il focus alla finestra sotto lo sguardo (prima di eseguire un comando)."""
        if not self.enabled or self.point is None or self.windows is None:
            return None
        u, v = self.point
        if self.side_mode:
            hit = (window_on_side(self.side_focus.side, self.windows.windows, self.windows.active)
                   if self.side_focus.side else None)
        else:
            hit = next((w for w in self.windows.windows if w.contains(u, v)), None)
        if hit is None or hit.address == self.windows.active:
            return None
        HyprWindows.focus(hit.address)
        self.windows.active = hit.address
        self.target = hit.cls
        time.sleep(0.12)     # lascia a Hyprland il tempo di spostare il focus
        return hit.cls

    def close(self):
        if self.face:
            self.face.close()
        if self.windows:
            self.windows.close()
