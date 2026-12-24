"""Generatore di mani sintetiche (21 landmark) per i test senza camera."""
from __future__ import annotations

import numpy as np

from handctl.data import _rot
from handctl.features import HandObs

# basi delle dita nel riferimento locale (unita': polso->MCP medio = 1), palmo nel piano z=0
MCP = {1: (0.30, 0.25), 5: (0.32, 0.95), 9: (0.0, 1.0), 13: (-0.25, 0.93), 17: (-0.45, 0.80)}
SEG = {1: (0.40, 0.33, 0.28), 5: (0.45, 0.27, 0.22), 9: (0.50, 0.30, 0.24),
       13: (0.46, 0.28, 0.22), 17: (0.36, 0.22, 0.20)}
DIRS = {1: (0.75, 0.66), 5: (0.10, 1.0), 9: (0.0, 1.0), 13: (-0.08, 1.0), 17: (-0.18, 1.0)}

# pose: flessione (gradi) [mcp, pip, dip] per pollice, indice, medio, anulare, mignolo
E, C = (5, 5, 5), (60, 95, 70)       # esteso, chiuso
TE, TC = (5, 5, 5), (50, 60, 50)     # pollice esteso / chiuso verso il palmo
POSES = {
    "open_palm": [TE, E, E, E, E],
    "fist": [TC, C, C, C, C],
    "point": [TC, E, C, C, C],
    "peace": [TC, E, E, C, C],
    "three": [TC, E, E, E, C],
    "rock": [TC, E, C, C, E],
    "thumbs": [TE, C, C, C, C],
}


def make_local(bends: list[tuple[float, float, float]]) -> np.ndarray:
    p = np.zeros((21, 3))
    for fi, base in enumerate((1, 5, 9, 13, 17)):
        p[base] = (*MCP[base], 0.0)
        d = np.array([*DIRS[base], 0.0]); d /= np.linalg.norm(d)
        # asse di flessione: perpendicolare alla direzione del dito, nel piano del palmo
        axis = np.cross(d, [0, 0, 1.0])
        if base == 1:  # il pollice si piega attraverso il palmo, verso il mignolo
            axis = np.array([0, -1.0, 0])  # con la rotazione -cum: verso il palmo (-z), sopra indice/medio
        cum = 0.0
        pos = p[base].copy()
        for j in range(3):
            cum += np.radians(bends[fi][j])
            seg_dir = _rot(axis, -cum) @ d
            pos = pos + SEG[base][j] * seg_dir
            p[base + j + 1] = pos
    return p


def make_obs(pose: str, rng: np.random.Generator, handedness: str = "Right",
             R: np.ndarray | None = None, noise: float = 0.01, jitter_deg: float = 6.0) -> HandObs:
    bends = [tuple(np.array(b) + rng.normal(0, jitter_deg, 3)) for b in POSES[pose]]
    loc = make_local(bends)
    if R is None:
        R = _rot(rng.normal(size=3), np.radians(rng.uniform(-25, 25)))
    scale = 0.085  # metri
    world = (loc - loc[list((0, 5, 9, 13, 17))].mean(0)) @ R.T * scale
    world += rng.normal(0, noise * scale, world.shape)
    # immagine: proiezione ortografica, y in giu' (y locale verso l'alto -> -y immagine)
    px = rng.uniform(120, 220)
    img = np.empty_like(world)
    img[:, 0] = world[:, 0] / scale * px + 640
    img[:, 1] = -world[:, 1] / scale * px + 360
    img[:, 2] = world[:, 2] / scale * px
    w = world.copy()
    w[:, 1] *= -1  # MediaPipe world: y verso il basso come l'immagine
    if handedness == "Left":
        w[:, 0] *= -1
        img[:, 0] = 1280 - img[:, 0]
    return HandObs(image=img, world=w, handedness=handedness)
