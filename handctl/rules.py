"""Riconoscitore a regole: funziona subito, senza addestramento.

Orientato alla precisione: ogni dito ha tre stati (esteso / chiuso / incerto)
e un gesto viene riconosciuto solo se TUTTE le dita rilevanti sono in uno
stato netto. Nel dubbio la risposta e' "none" (nessun comando).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import HandObs, canonical, joint_bends, screen_dir
from .labels import COMBO_TO_NAME, combo_from_states

EXT, CURL, UNK = 1, 0, -1


@dataclass
class RuleThresholds:
    # Dita lunghe: due rapporti di distanza dal polso, robusti a mani rilassate e dita "a uncino".
    #   tip_ratio = |punta - polso| / |nocca (MCP) - polso|   alzato ~1.7-1.9, chiuso ~0.7-1.4
    #   pip_ratio = |punta - polso| / |PIP - polso|           alzato ~1.3,     chiuso <= ~1.06
    ext_tip_ratio: float = 1.55
    curl_tip_ratio: float = 1.45
    ext_pip_ratio: float = 1.18
    curl_pip_ratio: float = 1.10
    # Pollice: distanza punta -> nocca del mignolo, in larghezze del palmo
    #   alzato ~1.7-1.8, chiuso sul palmo ~0.8-0.9
    thumb_ext_spread: float = 1.50
    thumb_curl_spread: float = 1.25
    # pollice appoggiato sull'indice/medio (pugno col pollice sopra): punta vicina a PIP/DIP
    thumb_rest_max: float = 0.35
    # pinch: l'indice deve essere solo semi-piegato (nel pugno la punta e' nel palmo)
    pinch_index_min_ratio: float = 1.15
    # pinch: distanza punta pollice - punta indice (unita' mano), con isteresi
    pinch_on: float = 0.22
    pinch_off: float = 0.32
    # pollice su/giu': quanto deve essere verticale (|cos| rispetto all'asse y)
    thumb_vertical: float = 0.75


def finger_states(obs: HandObs, th: RuleThresholds) -> tuple[list[int], dict]:
    bends = np.degrees(joint_bends(obs.world)).reshape(5, 3)
    local, _ = canonical(obs.world, obs.handedness)   # polso nell'origine
    states = []
    # pollice: asse x locale positivo = lato pollice/indice
    palm_w = float(np.linalg.norm(local[5] - local[17])) + 1e-9
    spread = float(np.linalg.norm(local[4] - local[17])) / palm_w
    t_cross = float(local[4, 0] - local[5, 0])        # <0: la punta ha attraversato il palmo
    t_rest = float(min(np.linalg.norm(local[4] - local[j]) for j in (6, 7, 10, 11)))
    t_rest /= float(np.linalg.norm(local[9])) + 1e-9    # in unita' mano
    if spread >= th.thumb_ext_spread and t_cross > -0.05 and t_rest > th.thumb_rest_max:
        states.append(EXT)
    elif spread <= th.thumb_curl_spread or t_cross < -0.05 or t_rest <= th.thumb_rest_max:
        states.append(CURL)
    else:
        states.append(UNK)
    # dita lunghe
    tip_r, pip_r = [], []
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        dt = np.linalg.norm(local[tip])
        q = dt / (np.linalg.norm(local[mcp]) + 1e-9)
        r = dt / (np.linalg.norm(local[pip]) + 1e-9)
        tip_r.append(q); pip_r.append(r)
        if q >= th.ext_tip_ratio and r >= th.ext_pip_ratio:
            states.append(EXT)
        elif q <= th.curl_tip_ratio or r <= th.curl_pip_ratio:
            states.append(CURL)
        else:
            states.append(UNK)
    pinch_d = float(np.linalg.norm(local[4] - local[8]))
    return states, {"bends": bends, "pinch_d": pinch_d, "thumb_spread": spread,
                    "tip_ratio": np.array(tip_r), "pip_ratio": np.array(pip_r)}


class RuleRecognizer:
    """Riconosce QUALSIASI combinazione di dita alzate (32 per mano) piu' i gesti
    speciali pinch / ok / thumbs_up / thumbs_down.

    Etichetta restituita: il nome classico se esiste (fist, point, peace, ...),
    altrimenti la combinazione, es. "pollice+medio". Vedi labels.py per gli alias
    (mano, numero di dita) usabili nei binding."""

    LABELS = ("open_palm", "fist", "point", "peace", "three", "four", "rock", "love_you",
              "call_me", "elle", "ok", "pinch", "thumbs_up", "thumbs_down")

    def __init__(self, th: RuleThresholds | None = None):
        self.th = th or RuleThresholds()
        self._pinching: dict[str, bool] = {}

    def __call__(self, obs: HandObs, hand_id: str = "0") -> tuple[str, float, dict]:
        th = self.th
        s, info = finger_states(obs, th)
        I, M, R, P = s[1:]

        # pinch con isteresi (stato per mano)
        was = self._pinching.get(hand_id, False)
        pinching = info["pinch_d"] < (th.pinch_off if was else th.pinch_on)
        self._pinching[hand_id] = pinching

        # confidenza: quanto i valori sono lontani dalle soglie (0.5..1)
        margin = self._margin(info)
        # pollice "a meta'": per il conteggio vale come NON alzato (alzato richiede criteri netti),
        # ma con confidenza ridotta. Le altre dita incerte invece bloccano il gesto.
        s_eff = list(s)
        if s_eff[0] == UNK:
            s_eff[0] = CURL
            margin *= 0.8
        combo = combo_from_states(s_eff)

        def out(lbl, c=margin):
            return lbl, float(c), {"states": s, "combo": combo, **info}

        if pinching and info["tip_ratio"][0] >= th.pinch_index_min_ratio:  # nel pugno l'indice e' nel palmo
            if M == EXT and R == EXT and P == EXT:
                return out("ok")
            return out("pinch", 0.9)
        if combo is None:           # almeno un dito "a meta'": nessun comando
            return out("none", 0.0)
        if combo == "pollice":      # il pollice da solo: conta anche l'orientamento
            d = screen_dir(obs, 2, 4)
            if d[1] < -th.thumb_vertical:
                return out("thumbs_up")
            if d[1] > th.thumb_vertical:
                return out("thumbs_down")
        return out(COMBO_TO_NAME.get(combo, combo))

    def _margin(self, info: dict) -> float:
        """0.5..1: quanto le dita sono lontane dalla zona incerta."""
        th = self.th
        q = info["tip_ratio"]
        d = np.minimum(np.abs(q - th.ext_tip_ratio), np.abs(q - th.curl_tip_ratio))
        return float(0.5 + 0.5 * np.clip(d.min() / 0.25, 0, 1))
