"""Logica temporale: trasforma etichette per-frame in eventi affidabili.

La maggior parte dei falsi comandi nei prodotti a gesti non viene dal
classificatore ma dai frame di transizione (la mano passa per "point" mentre
si chiude a pugno). Qui:
  * GestureStabilizer: un gesto "parte" solo se dominante per `hold_ms`
    (voto a maggioranza nella finestra) e "finisce" dopo `release_ms` di assenza.
  * SwipeDetector: swipe rilevati sul centro del palmo, normalizzati sulla
    dimensione della mano (indipendenti dalla distanza dalla camera).
  * Arming: opzionale "gesto di attivazione" che abilita i comandi per N secondi.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class GestureEvent:
    kind: str        # "start" | "hold" | "end" | "swipe"
    label: str
    hand: str
    t: float
    conf: float = 1.0
    aliases: list[str] = field(default_factory=list)   # nomi per i binding, dal piu' specifico
    since: float = -1.0   # inizio del gesto attivo (identifica l'attivazione); -1 = uguale a t
    # gesti attivi sulle ALTRE mani in questo istante: [(mano, alias, since), ...] (comandi a due mani)
    others: list[tuple[str, list[str], float]] = field(default_factory=list)

    def __post_init__(self):
        if self.since < 0:
            self.since = self.t


class GestureStabilizer:
    def __init__(self, hold_ms: float = 180, release_ms: float = 150,
                 repeat_ms: float = 400, min_ratio: float = 0.8, min_conf: float = 0.6):
        self.hold = hold_ms / 1000
        self.release = release_ms / 1000
        self.repeat = repeat_ms / 1000   # non piu' usato qui: la ripetizione e' gestita da ActionRunner
        self.min_ratio = min_ratio
        self.min_conf = min_conf
        self.hist: deque[tuple[float, str, float]] = deque()
        self.active: str | None = None
        self.active_since = 0.0
        self.last_seen = 0.0
        self.last_repeat = 0.0

    def update(self, label: str, conf: float, t: float, hand: str = "0") -> list[GestureEvent]:
        ev: list[GestureEvent] = []
        self.hist.append((t, label, conf))
        # finestra basata sul TEMPO: si tiene anche il frame appena piu' vecchio di hold,
        # cosi' funziona anche a pochi fps (es. 8 fps in penombra = un frame ogni 120 ms)
        while len(self.hist) >= 2 and t - self.hist[1][0] >= self.hold:
            self.hist.popleft()
        if self.active is not None:
            if label == self.active:
                self.last_seen = t
                # "hold" a ogni frame: le azioni decidono quando scattare (hold_ms) e ripetere
                ev.append(GestureEvent("hold", self.active, hand, t, conf, since=self.active_since))
            elif t - self.last_seen >= self.release:
                ev.append(GestureEvent("end", self.active, hand, t, since=self.active_since))
                self.active = None
        if self.active is None:
            span = t - self.hist[0][0] if self.hist else 0
            if span >= self.hold * 0.9 and len(self.hist) >= 2:
                cnt = Counter(l for _, l, _ in self.hist)
                top, n = cnt.most_common(1)[0]
                confs = [c for _, l, c in self.hist if l == top]
                if top != "none" and n / len(self.hist) >= self.min_ratio and np.mean(confs) >= self.min_conf:
                    self.active = top
                    self.active_since = self.last_seen = self.last_repeat = t
                    ev.append(GestureEvent("start", top, hand, t, float(np.mean(confs))))
        return ev

    def reset(self, t: float, hand: str = "0") -> list[GestureEvent]:
        """Mano persa: chiude il gesto attivo."""
        self.hist.clear()
        if self.active is not None:
            lbl, self.active = self.active, None
            return [GestureEvent("end", lbl, hand, t, since=self.active_since)]
        return []


class SwipeDetector:
    """Swipe = spostamento rapido del centro del palmo di almeno `min_dist`
    "mani" entro `window_ms`, prevalentemente lungo un asse."""

    def __init__(self, window_ms: float = 350, min_dist: float = 1.6,
                 axis_ratio: float = 2.0, cooldown_ms: float = 700,
                 require_label: str | None = "open_palm"):
        self.window = window_ms / 1000
        self.min_dist = min_dist
        self.axis_ratio = axis_ratio
        self.cooldown = cooldown_ms / 1000
        self.require = require_label
        self.track: deque[tuple[float, np.ndarray, float]] = deque()
        self.last_fire = -1e9

    def update(self, center_px: np.ndarray, hand_size_px: float, label: str,
               t: float, hand: str = "0") -> list[GestureEvent]:
        if self.require and label != self.require:
            self.track.clear()
            return []
        self.track.append((t, np.asarray(center_px, float), hand_size_px))
        while len(self.track) >= 2 and t - self.track[1][0] >= self.window:
            self.track.popleft()
        if len(self.track) < 3 or t - self.last_fire < self.cooldown:
            return []
        size = float(np.median([s for _, _, s in self.track]))
        d = (self.track[-1][1] - self.track[0][1]) / max(size, 1e-6)
        ax, ay = abs(d[0]), abs(d[1])
        name = None
        if ax >= self.min_dist and ax >= self.axis_ratio * ay:
            name = "swipe_right" if d[0] > 0 else "swipe_left"
        elif ay >= self.min_dist and ay >= self.axis_ratio * ax:
            name = "swipe_down" if d[1] > 0 else "swipe_up"
        if name:
            self.last_fire = t
            self.track.clear()
            return [GestureEvent("swipe", name, hand, t)]
        return []

    def reset(self) -> None:
        self.track.clear()


class Arming:
    """Gesto di attivazione: se `wake` e' impostato, i comandi funzionano solo dopo aver tenuto
    il gesto di attivazione per `wake_hold_ms`, e restano attivi finche' usi i gesti
    (si spengono dopo `armed_s` secondi senza gesti).
    `wake` accetta alternative con "|", es. "open_palm" o "destra:open_palm | sinistra:open_palm"."""

    def __init__(self, wake_label: str | None = None, armed_s: float = 5.0, wake_hold_ms: float = 500):
        self.wake = frozenset(x.strip() for x in wake_label.split("|")) if wake_label else None
        self.armed_s = armed_s
        self.wake_hold = wake_hold_ms / 1000
        self.until = -1e9

    def feed(self, ev: GestureEvent) -> bool:
        """True se l'evento deve essere passato alle azioni."""
        if self.wake is None:
            return True
        names = set(ev.aliases or [ev.label])
        if self.wake & names and ev.kind in ("start", "hold") and ev.t - ev.since >= self.wake_hold:
            self.until = max(self.until, ev.t + self.armed_s)
        if ev.t <= self.until:
            if ev.kind in ("start", "hold", "swipe"):   # finche' usi i gesti resta attivo
                self.until = max(self.until, ev.t + self.armed_s)
            return True
        return False

    def armed(self, t: float) -> bool:
        return self.wake is None or t <= self.until

    def remaining(self, t: float) -> float | None:
        """Secondi di attivazione rimasti (None se il gesto di attivazione non e' usato)."""
        if self.wake is None:
            return None
        return max(0.0, self.until - t)
