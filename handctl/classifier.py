"""Classificatore addestrabile (MLP in puro NumPy) con rifiuto "open-set".

Perche' un MLP sui landmark e non una rete su immagini: i 21 punti 3D sono
gia' un'astrazione robusta a luce/sfondo/pelle; un MLP piccolo si addestra in
secondi con pochi minuti di dati per utente e gira in microsecondi.

Precisione: una predizione viene accettata solo se
  1) la probabilita' softmax supera `min_prob`, e
  2) il campione e' "vicino" alla distribuzione di addestramento di quella
     classe (distanza standardizzata sotto una soglia calibrata).
Altrimenti -> "none". Registrare anche una classe "none" (pose casuali,
mani che fanno altro) migliora molto la reiezione dei falsi positivi.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import FEATURE_DIM, FEATURE_VERSION


@dataclass
class TrainReport:
    labels: list[str]
    confusion: np.ndarray     # righe = vero, colonne = predetto (+ ultima colonna "rifiutato")
    accuracy: float
    reject_rate: float

    def pretty(self) -> str:
        L = self.labels
        w = max(8, max(len(x) for x in L) + 1)
        lines = ["vero\\pred".ljust(w) + "".join(x[:w - 1].rjust(w) for x in L + ["RIFIUT."])]
        for i, l in enumerate(L):
            lines.append(l.ljust(w) + "".join(str(int(v)).rjust(w) for v in self.confusion[i]))
        lines.append("")
        lines.append(f"{'classe':<{w}}{'precisione':>12}{'richiamo':>10}")
        for i, l in enumerate(L):
            tp = self.confusion[i, i]
            pred = self.confusion[:, i].sum()
            true = self.confusion[i].sum()
            lines.append(f"{l:<{w}}{(tp / pred if pred else 0):>12.3f}{(tp / true if true else 0):>10.3f}")
        lines.append(f"\naccuratezza (sui non rifiutati): {self.accuracy:.3f}   tasso di rifiuto: {self.reject_rate:.3f}")
        return "\n".join(lines)


class MLPClassifier:
    def __init__(self, hidden: int = 96, l2: float = 1e-4, seed: int = 0):
        self.hidden = hidden
        self.l2 = l2
        self.rng = np.random.default_rng(seed)
        self.labels: list[str] = []
        self.mu = self.sd = None
        self.W1 = self.b1 = self.W2 = self.b2 = None
        self.class_mean = self.class_sd = None
        self.dist_thr = None
        self.min_prob = 0.85

    # ---------- training ----------
    def fit(self, X: np.ndarray, y: list[str], epochs: int = 300, lr: float = 3e-3,
            batch: int = 128, verbose: bool = False) -> "MLPClassifier":
        X = np.asarray(X, dtype=np.float64)
        self.labels = sorted(set(y))
        Y = np.array([self.labels.index(v) for v in y])
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        n, d = Z.shape
        k = len(self.labels)
        h = self.hidden
        self.W1 = self.rng.normal(0, np.sqrt(2 / d), (d, h))
        self.b1 = np.zeros(h)
        self.W2 = self.rng.normal(0, np.sqrt(1 / h), (h, k))
        self.b2 = np.zeros(k)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        # pesi di classe per dataset sbilanciati
        cw = np.bincount(Y, minlength=k).astype(float)
        cw = (cw.sum() / (k * np.maximum(cw, 1)))
        t = 0
        for ep in range(epochs):
            idx = self.rng.permutation(n)
            for s in range(0, n, batch):
                b = idx[s:s + batch]
                xb, yb = Z[b], Y[b]
                # dropout leggero in input come regolarizzazione
                xb = xb * (self.rng.random(xb.shape) > 0.05)
                a1 = xb @ self.W1 + self.b1
                h1 = np.maximum(a1, 0)
                logits = h1 @ self.W2 + self.b2
                p = _softmax(logits)
                g = p.copy()
                g[np.arange(len(b)), yb] -= 1
                g *= cw[yb][:, None] / len(b)
                gW2 = h1.T @ g + self.l2 * self.W2
                gb2 = g.sum(0)
                gh = g @ self.W2.T * (a1 > 0)
                gW1 = xb.T @ gh + self.l2 * self.W1
                gb1 = gh.sum(0)
                t += 1
                for i, (pp, gg) in enumerate(zip(params, [gW1, gb1, gW2, gb2])):
                    m[i] = 0.9 * m[i] + 0.1 * gg
                    v[i] = 0.999 * v[i] + 0.001 * gg * gg
                    mh = m[i] / (1 - 0.9 ** t)
                    vh = v[i] / (1 - 0.999 ** t)
                    pp -= lr * mh / (np.sqrt(vh) + 1e-8)
            if verbose and (ep % 50 == 0 or ep == epochs - 1):
                acc = (self._probs(Z).argmax(1) == Y).mean()
                print(f"  epoca {ep:4d}  accuratezza train {acc:.3f}")
        # statistiche per il rifiuto open-set, nello spazio nascosto
        H = np.maximum(Z @ self.W1 + self.b1, 0)
        self.class_mean = np.stack([H[Y == c].mean(0) for c in range(k)])
        self.class_sd = np.stack([H[Y == c].std(0) + 0.05 for c in range(k)])
        dists = self._dist(H, Y)
        self.dist_thr = np.array([np.quantile(dists[Y == c], 0.995) * 1.25 for c in range(k)])
        return self

    # ---------- inferenza ----------
    def _probs(self, Z: np.ndarray) -> np.ndarray:
        h1 = np.maximum(Z @ self.W1 + self.b1, 0)
        return _softmax(h1 @ self.W2 + self.b2)

    def _dist(self, H: np.ndarray, cls: np.ndarray) -> np.ndarray:
        diff = (H - self.class_mean[cls]) / self.class_sd[cls]
        return np.sqrt((diff ** 2).mean(1))

    def predict(self, X: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Ritorna (label, probabilita', accettato) per ogni riga."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Z = (X - self.mu) / self.sd
        H = np.maximum(Z @ self.W1 + self.b1, 0)
        P = _softmax(H @ self.W2 + self.b2)
        c = P.argmax(1)
        prob = P[np.arange(len(c)), c]
        dist = self._dist(H, c)
        ok = (prob >= self.min_prob) & (dist <= self.dist_thr[c])
        labels = [self.labels[i] if a else "none" for i, a in zip(c, ok)]
        return labels, prob, ok

    def predict_one(self, x: np.ndarray) -> tuple[str, float]:
        l, p, _ = self.predict(x[None])
        return l[0], float(p[0])

    # ---------- persistenza ----------
    def save(self, path: str | Path) -> None:
        np.savez(path, labels=np.array(self.labels), mu=self.mu, sd=self.sd,
                 W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 class_mean=self.class_mean, class_sd=self.class_sd,
                 dist_thr=self.dist_thr, min_prob=self.min_prob,
                 feature_version=FEATURE_VERSION, feature_dim=FEATURE_DIM)

    @classmethod
    def load(cls, path: str | Path) -> "MLPClassifier":
        z = np.load(path, allow_pickle=False)
        if int(z["feature_version"]) != FEATURE_VERSION:
            raise ValueError("modello addestrato con una versione diversa delle feature: riaddestra")
        m = cls()
        m.labels = [str(x) for x in z["labels"]]
        for k in ("mu", "sd", "W1", "b1", "W2", "b2", "class_mean", "class_sd", "dist_thr"):
            setattr(m, k, z[k])
        m.min_prob = float(z["min_prob"])
        return m


def _softmax(a: np.ndarray) -> np.ndarray:
    a = a - a.max(1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(1, keepdims=True)


def evaluate(model: MLPClassifier, X: np.ndarray, y: list[str]) -> TrainReport:
    L = model.labels
    pred, _, ok = model.predict(X)
    conf = np.zeros((len(L), len(L) + 1), dtype=int)
    for t, p, a in zip(y, pred, ok):
        if t not in L:
            continue
        conf[L.index(t), L.index(p) if a else len(L)] += 1
    acc_mask = ok & np.array([t in L for t in y])
    acc = float(np.mean([p == t for p, t, a in zip(pred, y, acc_mask) if a])) if acc_mask.any() else 0.0
    return TrainReport(L, conf, acc, float(1 - ok.mean()))
