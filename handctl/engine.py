"""Motore di riconoscimento: mani osservate -> etichette -> eventi -> azioni.

Separato da camera e UI, quindi testabile con mani sintetiche.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .classifier import MLPClassifier
from .features import HandObs, featurize
from .labels import aliases
from .rules import RuleRecognizer, RuleThresholds, finger_states
from .temporal import Arming, GestureEvent, GestureStabilizer, SwipeDetector


@dataclass
class HandState:
    label: str = "none"
    conf: float = 0.0
    source: str = ""
    stab: GestureStabilizer | None = None
    swipe: SwipeDetector | None = None
    info: dict = field(default_factory=dict)


class Engine:
    def __init__(self, cfg: dict, root: Path | str = "."):
        r = cfg.get("recognition", {})
        self.mode = r.get("mode", "auto")            # rules | model | auto (modello se presente)
        self.hands_allowed = set(r.get("hands", ["Left", "Right"]))
        self.min_hand_px = r.get("min_hand_px", 40)   # mani troppo piccole/lontane ignorate
        self.rules = RuleRecognizer(RuleThresholds(**cfg.get("rules", {})))
        self.model: MLPClassifier | None = None
        mp = Path(r.get("model_path", "models/gestures.npz"))
        if not mp.is_absolute():
            mp = Path(root) / mp
        if self.mode in ("model", "auto") and mp.exists():
            self.model = MLPClassifier.load(mp)
            if "min_prob" in r:
                self.model.min_prob = r["min_prob"]
        elif self.mode == "model":
            raise FileNotFoundError(f"modello {mp} non trovato: esegui prima 'train'")
        self.t_cfg = cfg.get("temporal", {})
        self.s_cfg = cfg.get("swipe", {})
        a = cfg.get("arming", {})
        self.arming = Arming(a.get("wake_gesture"), a.get("armed_s", 5.0), a.get("wake_hold_ms", 500))
        self.state: dict[str, HandState] = {}

    def _hs(self, side: str) -> HandState:
        if side not in self.state:
            sw = {k: v for k, v in self.s_cfg.items() if k != "enabled"}
            self.state[side] = HandState(
                stab=GestureStabilizer(**self.t_cfg),
                swipe=SwipeDetector(**sw) if self.s_cfg.get("enabled", True) else None)
        return self.state[side]

    def classify(self, obs: HandObs) -> tuple[str, float, str, dict]:
        if self.model is not None:
            lbl, p = self.model.predict_one(featurize(obs))
            return lbl, p, "mlp", {"states": finger_states(obs, self.rules.th)[0]}
        lbl, c, info = self.rules(obs, obs.handedness)
        return lbl, c, "regole", info

    def active_aliases(self) -> list[list[str]]:
        """Alias dei gesti attivi in questo momento, per ogni mano."""
        return [aliases(hs.stab.active, side) for side, hs in self.state.items()
                if hs.stab and hs.stab.active]

    def step(self, hands: list[HandObs], t: float) -> tuple[dict[str, HandState], list[GestureEvent]]:
        events: list[GestureEvent] = []
        seen = set()
        for obs in hands:
            side = obs.handedness
            if side not in self.hands_allowed or obs.hand_size_px < self.min_hand_px:
                continue
            seen.add(side)
            hs = self._hs(side)
            hs.label, hs.conf, hs.source, hs.info = self.classify(obs)
            events += hs.stab.update(hs.label, hs.conf, t, side)
            if hs.swipe is not None:
                events += hs.swipe.update(obs.palm_center_px, obs.hand_size_px, hs.label, t, side)
        for side, hs in self.state.items():
            if side not in seen:
                hs.label, hs.conf = "none", 0.0
                events += hs.stab.reset(t, side)
                if hs.swipe:
                    hs.swipe.reset()
        active = {side: (aliases(hs.stab.active, side), hs.stab.active_since)
                  for side, hs in self.state.items() if hs.stab and hs.stab.active}
        for e in events:
            e.aliases = aliases(e.label, e.hand)
            e.others = [(side, *v) for side, v in active.items() if side != e.hand]
        passed = [e for e in events if self.arming.feed(e)]
        return self.state, passed
