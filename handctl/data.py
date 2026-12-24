"""Dataset dei gesti registrati + data augmentation a livello di landmark."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import HandObs, featurize


def save_samples(path: Path, obs_list: list[HandObs]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    W = np.stack([o.world for o in obs_list]).astype(np.float32)
    I = np.stack([o.image for o in obs_list]).astype(np.float32)
    H = np.array([o.handedness for o in obs_list])
    if path.exists():
        old = np.load(path)
        W = np.concatenate([old["world"], W])
        I = np.concatenate([old["image"], I])
        H = np.concatenate([old["handedness"], H])
    np.savez_compressed(path, world=W, image=I, handedness=H)
    return len(W)


def load_dataset(data_dir: Path) -> dict[str, list[HandObs]]:
    out: dict[str, list[HandObs]] = {}
    for f in sorted(Path(data_dir).glob("*.npz")):
        z = np.load(f)
        out[f.stem] = [HandObs(image=i.astype(float), world=w.astype(float), handedness=str(h))
                       for w, i, h in zip(z["world"], z["image"], z["handedness"])]
    return out


def _rot(ax: np.ndarray, ang: float) -> np.ndarray:
    ax = ax / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def augment(o: HandObs, rng: np.random.Generator, max_deg: float = 15, noise_m: float = 0.002) -> HandObs:
    """Rotazione 3D casuale piccola + rumore + scala/rotazione nel piano immagine.
    Rende il modello robusto a piccoli cambi di postura e a jitter del tracker."""
    R = _rot(rng.normal(size=3), np.radians(rng.uniform(-max_deg, max_deg)))
    w = o.world @ R.T + rng.normal(0, noise_m, o.world.shape)
    a = np.radians(rng.uniform(-max_deg, max_deg))
    c, s = np.cos(a), np.sin(a)
    R2 = np.array([[c, -s], [s, c]])
    img = o.image.copy()
    piv = img[0, :2]
    k = rng.uniform(0.8, 1.25)
    img[:, :2] = (img[:, :2] - piv) @ R2.T * k + piv + rng.normal(0, 1.5, (21, 2))
    return HandObs(image=img, world=w, handedness=o.handedness)


def build_xy(ds: dict[str, list[HandObs]], n_aug: int = 0, seed: int = 0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for lbl, obs in ds.items():
        for o in obs:
            X.append(featurize(o)); y.append(lbl)
            for _ in range(n_aug):
                X.append(featurize(augment(o, rng))); y.append(lbl)
    return np.array(X), y
