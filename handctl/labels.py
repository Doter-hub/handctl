"""Vocabolario dei gesti: combinazioni di dita, conteggio, nomi e alias per i binding.

Ogni gesto riconosciuto ha piu' nomi, dal piu' specifico al piu' generico.
Esempio: mano destra con indice e medio alzati ->
    destra:indice+medio, destra:peace, indice+medio, peace, destra:dita_2, dita_2
In config.yaml basta collegare UNO di questi nomi: vince il piu' specifico presente.
"""
from __future__ import annotations

FINGERS_IT = ("pollice", "indice", "medio", "anulare", "mignolo")
HAND_IT = {"Right": "destra", "Left": "sinistra"}
NO_FINGERS = "nessun_dito"

# combinazione -> nome "classico" del gesto
COMBO_TO_NAME = {
    "pollice+indice+medio+anulare+mignolo": "open_palm",
    NO_FINGERS: "fist",
    "indice": "point",
    "indice+medio": "peace",
    "indice+medio+anulare": "three",
    "indice+mignolo": "rock",
    "pollice+indice+mignolo": "love_you",
    "pollice+mignolo": "call_me",
    "pollice+indice": "elle",
    "indice+medio+anulare+mignolo": "four",
}
NAME_TO_COMBO = {v: k for k, v in COMBO_TO_NAME.items()}
# gesti che dipendono anche dall'orientamento: stessa combinazione, nome diverso
NAME_TO_COMBO.update({"thumbs_up": "pollice", "thumbs_down": "pollice"})
SPECIAL = ("ok", "pinch")   # definiti dal contatto pollice-indice, non dalle dita alzate


def combo_from_states(states) -> str | None:
    """states: 5 valori (1 esteso, 0 chiuso, -1 incerto). None se qualche dito e' incerto."""
    if any(s not in (0, 1) for s in states):
        return None
    up = [FINGERS_IT[i] for i, s in enumerate(states) if s == 1]
    return "+".join(up) if up else NO_FINGERS


def count_of(combo: str) -> int:
    return 0 if combo == NO_FINGERS else combo.count("+") + 1


def aliases(label: str, hand: str) -> list[str]:
    """Tutti i nomi con cui un'etichetta puo' essere collegata a un comando, dal piu' specifico."""
    h = HAND_IT.get(hand, hand.lower())
    if label.startswith("swipe_"):
        return [f"{h}:{label}", label]
    combo = label if (label == NO_FINGERS or label.split("+")[0] in FINGERS_IT) else NAME_TO_COMBO.get(label)
    name = COMBO_TO_NAME.get(label) if combo == label else label
    out = [f"{h}:{label}"]
    if combo and combo != label:
        out.append(f"{h}:{combo}")
    if name and name != label:
        out.append(f"{h}:{name}")
    out.append(label)
    for x in (combo, name):
        if x and x not in out:
            out.append(x)
    if combo:
        n = count_of(combo)
        out += [f"{h}:dita_{n}", f"dita_{n}"]
    return out


def display(label: str) -> str:
    """Testo breve per la finestra: 'peace (indice+medio)'."""
    if label in COMBO_TO_NAME:
        return f"{label} ({COMBO_TO_NAME[label]})"
    if label in NAME_TO_COMBO:
        return f"{label} ({NAME_TO_COMBO[label]})"
    return label


def vocabulary() -> list[tuple[str, str, int | str]]:
    """Elenco (combinazione, nome, numero dita) delle 32 combinazioni + speciali."""
    rows = []
    for mask in range(32):
        st = [(mask >> i) & 1 for i in range(5)]
        c = combo_from_states(st)
        rows.append((c, COMBO_TO_NAME.get(c, ""), count_of(c)))
    rows.sort(key=lambda r: (r[2], r[0]))
    rows.append(("pollice (verso l'alto)", "thumbs_up", 1))
    rows.append(("pollice (verso il basso)", "thumbs_down", 1))
    rows.append(("pollice e indice a contatto", "pinch", "-"))
    rows.append(("pollice-indice a cerchio, altre su", "ok", "-"))
    return rows


PRETTY = {"fist": "pugno", "open_palm": "mano aperta", "rock": "indice+mignolo",
          "love_you": "pollice+indice+mignolo", "call_me": "pollice+mignolo", "elle": "pollice+indice",
          "point": "indice", "peace": "indice+medio", "three": "indice+medio+anulare",
          "four": "4 dita", "thumbs_up": "pollice su", "thumbs_down": "pollice giu'",
          "swipe_left": "swipe <-", "swipe_right": "swipe ->", "swipe_up": "swipe su",
          "swipe_down": "swipe giu'", "ok": "ok", "pinch": "pinch"}


def pretty_gesture(name: str) -> str:
    """'destra:rock' -> 'destra indice+mignolo'; 'dita_3' -> '3 dita' (solo ASCII, per la finestra)."""
    hand, _, g = name.rpartition(":")
    if g.startswith("dita_"):
        g = f"{g[5:]} dita"
    else:
        g = PRETTY.get(g, g)
    return f"{hand} {g}".strip()


def pretty_key(key: str, drop_hand: str | None = None) -> str:
    """Chiave di binding leggibile: prima alternativa di ogni parte, parti unite da ' + '."""
    parts = []
    for part in key.split("&"):
        first = part.split("|")[0].strip()
        if drop_hand and first.startswith(drop_hand + ":"):
            first = first.split(":", 1)[1]
        parts.append(pretty_gesture(first))
    return "  +  ".join(parts)
