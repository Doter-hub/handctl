"""Estrazione di feature robuste dai 21 landmark della mano.

Idea chiave per la precisione: separare la *forma* della mano (configurazione
delle dita, invariante a posizione/scala/rotazione/lateralita') dalla sua
*orientazione* nello spazio (serve a distinguere pollice su / pollice giu').

Indici MediaPipe:
  0 polso | pollice 1-4 | indice 5-8 | medio 9-12 | anulare 13-16 | mignolo 17-20
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)
INDEX = (5, 6, 7, 8)
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = (THUMB, INDEX, MIDDLE, RING, PINKY)
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
TIPS = (4, 8, 12, 16, 20)
PALM = (0, 5, 9, 13, 17)

FEATURE_VERSION = 1


@dataclass
class HandObs:
    """Una mano osservata in un frame."""
    image: np.ndarray            # (21,3) coordinate immagine: x,y in pixel, z relativo (scalato come x)
    world: np.ndarray            # (21,3) coordinate metriche (m), origine al centro mano
    handedness: str              # "Right" / "Left" (gia' corretto per immagine specchiata)
    score: float = 1.0
    extra: dict = field(default_factory=dict)

    @property
    def hand_size_px(self) -> float:
        """Dimensione di riferimento in pixel: polso -> MCP del medio."""
        return float(np.linalg.norm(self.image[9, :2] - self.image[0, :2])) + 1e-6

    @property
    def palm_center_px(self) -> np.ndarray:
        return self.image[list(PALM), :2].mean(axis=0)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * 0.0


def canonical(world: np.ndarray, handedness: str) -> tuple[np.ndarray, np.ndarray]:
    """Porta i landmark in un sistema di riferimento della mano.

    Ritorna (punti_locali normalizzati in scala, matrice di rotazione R).
    Le mani sinistre vengono specchiate, cosi' un solo modello serve entrambe.
    """
    p = np.asarray(world, dtype=np.float64).copy()
    if handedness == "Left":
        p[:, 0] *= -1.0
    y_axis = _unit(p[9] - p[0])                 # polso -> base del medio
    across = p[5] - p[17]                       # mignolo -> indice
    z_axis = _unit(np.cross(across, y_axis))    # normale al palmo
    x_axis = _unit(np.cross(y_axis, z_axis))
    R = np.stack([x_axis, y_axis, z_axis])
    scale = np.linalg.norm(p[9] - p[0]) + 1e-9
    local = (p - p[0]) @ R.T / scale
    return local, R


def joint_bends(world: np.ndarray) -> np.ndarray:
    """15 angoli di flessione (radianti, 0 = dritto): 3 giunture per dito."""
    p = np.asarray(world, dtype=np.float64)
    out = []
    for f in FINGERS:
        chain = (0,) + f
        for j in range(1, 4):
            a = p[chain[j]] - p[chain[j - 1]]
            b = p[chain[j + 1]] - p[chain[j]]
            c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
            out.append(np.arccos(np.clip(c, -1.0, 1.0)))
    return np.asarray(out)


def tip_distances(local: np.ndarray) -> np.ndarray:
    """Distanze (in unita' 'mano') pollice-punte e tra punte adiacenti."""
    d = [np.linalg.norm(local[4] - local[t]) for t in TIPS[1:]]
    d += [np.linalg.norm(local[TIPS[i]] - local[TIPS[i + 1]]) for i in range(1, 4)]
    return np.asarray(d)


def screen_dir(obs: HandObs, a: int, b: int) -> np.ndarray:
    """Direzione 2D unitaria a->b nell'immagine (y verso il basso)."""
    return _unit(obs.image[b, :2] - obs.image[a, :2])


def featurize(obs: HandObs) -> np.ndarray:
    """Vettore di FEATURE_DIM (92) feature per il classificatore."""
    local, R = canonical(obs.world, obs.handedness)
    bends = joint_bends(obs.world)
    dists = tip_distances(local)
    # orientazione nello schermo: direzione dita e direzione pollice
    up = screen_dir(obs, 0, 9)
    th = screen_dir(obs, 2, 4)
    if obs.handedness == "Left":  # stesso specchio applicato in canonical()
        up = up * np.array([-1.0, 1.0])
        th = th * np.array([-1.0, 1.0])
    orient = np.concatenate([R[1], R[2], up, th])  # 3+3+2+2 = 10
    return np.concatenate([
        local[1:].ravel(),        # 60
        bends / np.pi,            # 15
        dists,                    # 7  (vedi tip_distances: 4 + 3)
        orient * 0.5,             # 10 (peso ridotto: la forma conta di piu')
    ]).astype(np.float32)


FEATURE_DIM = 60 + 15 + 7 + 10
