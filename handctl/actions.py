"""Esecuzione dei comandi associati ai gesti (Linux: X11 e Wayland)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time


class KeySender:
    """Invia combinazioni tipo "ctrl+alt+Right".

    Ordine dei backend (auto): evdev/uinput (tastiera virtuale, richiede accesso a /dev/uinput)
    -> hyprland (hyprctl dispatch send_shortcut, alla finestra attiva) -> wtype (Wayland)
    -> ydotool -> xdotool (X11). Se un backend non si apre si passa al successivo:
    il programma non si chiude mai per questo.
    """

    MODS = {"ctrl": "ctrl", "control": "ctrl", "alt": "alt", "shift": "shift",
            "super": "super", "meta": "super", "win": "super"}

    def __init__(self, backend: str = "auto"):
        self._ui = None
        self.error = ""
        order = [backend] if backend != "auto" else self._candidates()
        self.backend = "none"
        for b in order:
            if self._open(b):
                self.backend = b
                break
        if self.error:
            print(f"[tastiera] {self.error} -> uso: {self.backend}")

    @staticmethod
    def _candidates() -> list[str]:
        wayland = os.environ.get("XDG_SESSION_TYPE") == "wayland" or "WAYLAND_DISPLAY" in os.environ
        c = ["evdev"]
        if os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") and shutil.which("hyprctl"):
            c.append("hyprland")
        if wayland:
            c += ["wtype", "ydotool"]
        c.append("xdotool")
        return c

    def _open(self, b: str) -> bool:
        if b == "evdev":
            try:
                from evdev import UInput, ecodes
                self._ec = ecodes
                self._ui = UInput({ecodes.EV_KEY: [v for k, v in ecodes.ecodes.items()
                                                   if k.startswith("KEY_") and isinstance(v, int) and v < 0x2ff]},
                                  name="handctl-virtual-keyboard")
                time.sleep(0.2)
                return True
            except ImportError:
                self.error = "python-evdev non installato"
            except Exception as e:   # OSError (permessi) o UInputError (/dev/uinput assente)
                self.error = f"/dev/uinput non accessibile ({e.__class__.__name__})"
            return False
        if b == "hyprland":
            return bool(shutil.which("hyprctl"))
        return bool(shutil.which(b))

    def send(self, combo: str) -> None:
        parts = [p.strip() for p in combo.split("+") if p.strip()]
        mods = [self.MODS[p.lower()] for p in parts[:-1] if p.lower() in self.MODS]
        key = parts[-1]
        if self.backend == "evdev":
            ec = self._ec
            names = {"ctrl": "KEY_LEFTCTRL", "alt": "KEY_LEFTALT", "shift": "KEY_LEFTSHIFT", "super": "KEY_LEFTMETA"}
            codes = [getattr(ec, names[m]) for m in mods]
            kname = "KEY_" + {"PAGE_UP": "PAGEUP", "PAGE_DOWN": "PAGEDOWN", "RETURN": "ENTER", "PRINT": "SYSRQ",
                              "ESCAPE": "ESC", "PRIOR": "PAGEUP", "NEXT": "PAGEDOWN"}.get(key.upper(), key.upper())
            codes.append(getattr(ec, kname))
            for c in codes:
                self._ui.write(ec.EV_KEY, c, 1)
            for c in reversed(codes):
                self._ui.write(ec.EV_KEY, c, 0)
            self._ui.syn()
        elif self.backend == "hyprland":
            hm = {"ctrl": "CTRL", "alt": "ALT", "shift": "SHIFT", "super": "SUPER"}
            k = key.upper() if len(key) == 1 else key
            expr = f'hl.dsp.send_shortcut({{ mods = "{" + ".join(hm[m] for m in mods)}", key = "{k}" }})'
            subprocess.Popen(["hyprctl", "dispatch", expr], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif self.backend == "xdotool":
            subprocess.Popen(["xdotool", "key", "--clearmodifiers", "+".join(mods + [key])])
        elif self.backend == "wtype":
            cmd = ["wtype"]
            wm = {"ctrl": "ctrl", "alt": "alt", "shift": "shift", "super": "logo"}
            for m in mods:
                cmd += ["-M", wm[m]]
            cmd += ["-k", key]
            for m in reversed(mods):
                cmd += ["-m", wm[m]]
            subprocess.Popen(cmd)
        elif self.backend == "ydotool":
            subprocess.Popen(["ydotool", "key", "+".join(mods + [key])])
        else:
            print(f"[azioni] nessun backend tastiera disponibile per '{combo}' "
                  "(installa python-evdev o xdotool/wtype)")


class ActionRunner:
    """Mappa evento -> azione secondo la config.

    Campi di un binding (config.yaml):
      shell / keys / print   cosa fare
      label       testo mostrato nella finestra
      on          start (default) | end | swipe
      hold_ms     il gesto deve restare stabile per questo tempo prima di scattare
                  (utile per comandi "pericolosi" come Invio o Ctrl+C)
      repeat      true: ripete finche' il gesto e' tenuto (ogni repeat_ms)
      cooldown_ms tempo minimo tra due esecuzioni dello stesso binding
      action      "quit" = spegne handctl; "gaze_toggle" = accende/spegne il focus con lo sguardo

    Alternative: "sinistra:indice | sinistra:elle" scatta con l'uno o l'altro gesto.
    Comandi a due mani: "GESTO_A & GESTO_B" (anche con alternative: "destra:dita_3 & sinistra:indice |
    sinistra:elle"). Hanno la precedenza sui comandi a una mano.

    Un comando a una mano che fa parte anche di una combinazione (es. indice sinistro) con
    combo_mode="release" scatta quando ABBASSI il gesto (se nel frattempo non e' servito a una
    combinazione): cosi' l'ordine e i tempi con cui alzi le due mani non contano.
    Con combo_mode="wait" invece scatta dopo hold_ms + combo_wait_ms.
    """

    def __init__(self, bindings: dict, key_backend: str = "auto", dry_run: bool = False,
                 repeat_ms: float = 350, combo_wait_ms: float = 500, combo_mode: str = "release",
                 profiles: dict | None = None):
        self.dry = dry_run
        self.keys = None if dry_run else KeySender(key_backend)
        self.repeat_ms = repeat_ms
        self.combo_wait = combo_wait_ms / 1000
        self.combo_mode = combo_mode
        self.last: dict[str, float] = {}                       # ultimo scatto per binding
        self.acts: dict[tuple, float] = {}                     # id attivazione -> ultimo scatto
        self.consumed: set[tuple[str, float]] = set()          # (mano, inizio gesto) usati da una combinazione
        self.base = dict(bindings or {})
        self.profiles: list[tuple[str, re.Pattern, dict]] = []
        for name, p in (profiles or {}).items():
            self.profiles.append((name, re.compile(p.get("class", "^$"), re.I), p.get("bindings") or {}))
        self.profile: str | None = None
        self.window_class = ""
        self.quit_requested = False      # impostato da un binding con action: quit
        self.gaze_toggle_requested = False   # action: gaze_toggle (focus con lo sguardo on/off)
        self.before_fire = None   # funzione chiamata prima di eseguire un comando (es. focus sguardo)
        self._build(self.base)

    def _build(self, bindings: dict) -> None:
        self.bind = bindings

        def alts(txt: str) -> frozenset[str]:
            return frozenset(x.strip() for x in txt.split("|") if x.strip())

        self.combos = []        # (chiave, (alternative A, alternative B), binding)
        self.singles = {}       # nome gesto -> chiave del binding (la prima che lo cita)
        for k, b in self.bind.items():
            parts = k.split("&")
            if len(parts) == 2:
                self.combos.append((k, (alts(parts[0]), alts(parts[1])), b))
            elif len(parts) == 1:
                for name in alts(k):
                    self.singles.setdefault(name, k)
        self.combo_parts = set().union(*[a | c for _, (a, c), _ in self.combos]) if self.combos else set()

    def set_window(self, window_class: str) -> None:
        """Cambia profilo in base alla classe della finestra attiva (es. 'kitty')."""
        if window_class == self.window_class:
            return
        self.window_class = window_class
        prof = next(((n, b) for n, rx, b in self.profiles if window_class and rx.search(window_class)), None)
        name = prof[0] if prof else None
        if name == self.profile:
            return
        self.profile = name
        # i binding del profilo vengono PRIMA: a parita' di gesto vincono su quelli base;
        # null nel profilo = disattiva il binding base con la stessa chiave
        over = prof[1] if prof else {}
        merged = {k: v for k, v in over.items() if v is not None}
        merged.update({k: v for k, v in self.base.items() if k not in over})
        self._build(merged)

    def _match(self, ev):
        """(chiave, binding, inizio, id attivazione, modalita', mani coinvolte).
        modalita': "now" | "wait" | "release". Le combinazioni hanno la precedenza."""
        names = ev.aliases or [ev.label]
        nset = set(names)
        for key, (a, c), b in self.combos:
            for other_hand, other_names, other_since in ev.others:
                oset = set(other_names)
                if (a & nset and c & oset) or (c & nset and a & oset):
                    start = max(ev.since, other_since)
                    involved = {(ev.hand, ev.since), (other_hand, other_since)}
                    return key, b, start, (key, min(ev.since, other_since), start), "now", involved
        if (ev.hand, ev.since) in self.consumed:   # questo gesto e' gia' servito a una combinazione
            return None, None, 0.0, None, "now", set()
        for name in names:
            key = self.singles.get(name)
            if key is not None:
                b = self.bind[key]
                mode = "now"
                if (self.combo_parts & nset and b.get("on", "start") in ("start", "hold")
                        and ev.kind != "swipe"):   # uno swipe e' istantaneo: non ha "abbassamento"
                    mode = "release" if self.combo_mode == "release" else "wait"
                return key, b, ev.since, (key, ev.since), mode, set()
        return None, None, 0.0, None, "now", set()

    def match(self, ev) -> tuple[str, dict] | tuple[None, None]:
        key, b, *_ = self._match(ev)
        return key, b

    def progress(self, ev) -> float | None:
        """0..1 avanzamento verso lo scatto di un binding con hold_ms (per la UI), None se n/a.
        In modalita' "release" la barra piena significa: abbassa il dito per confermare."""
        key, b, start, act, mode, _ = self._match(ev)
        if not b or ev.kind not in ("start", "hold"):
            return None
        need = b.get("hold_ms", 0) / 1000 + (self.combo_wait if mode == "wait" else 0.0)
        if need <= 0:
            return None
        if act in self.acts:
            return 1.0
        return max(0.0, min(1.0, (ev.t - start) / need))

    def handle(self, ev) -> str | None:
        key, b, start, act, mode, involved = self._match(ev)
        if not b:
            return None
        if mode == "release":
            # scatta all'abbassamento, se il gesto e' stato tenuto abbastanza
            if ev.kind != "end" or act in self.acts or not self._cool(key, b, ev.t):
                return None
            if ev.t - start < b.get("hold_ms", 0) / 1000:
                return None
            self.acts[act] = ev.t
            return self._fire(key, b, ev.t)
        on = b.get("on", "swipe" if ev.kind == "swipe" else "start")
        if on == "hold":
            on = "start"
        if on in ("end", "swipe") or ev.kind in ("end", "swipe"):
            if ev.kind != on or not self._cool(key, b, ev.t):
                return None
            return self._fire(key, b, ev.t)
        if ev.kind not in ("start", "hold"):
            return None
        wait = self.combo_wait if mode == "wait" else 0.0
        fired = self.acts.get(act)
        if fired is None:
            if ev.t - start < b.get("hold_ms", 0) / 1000 + wait or not self._cool(key, b, ev.t):
                return None
            if len(self.acts) > 200:
                self.acts.clear()
            if len(self.consumed) > 200:
                self.consumed.clear()
            self.acts[act] = ev.t
            self.consumed |= involved
            return self._fire(key, b, ev.t)
        if b.get("repeat") and ev.t - fired >= b.get("repeat_ms", self.repeat_ms) / 1000:
            self.acts[act] = ev.t
            return self._fire(key, b, ev.t)
        return None

    def _cool(self, key: str, b: dict, t: float) -> bool:
        return t - self.last.get(key, -1e9) >= b.get("cooldown_ms", 0) / 1000

    def _fire(self, key: str, b: dict, t: float) -> str:
        self.last[key] = t
        if b.get("action") == "quit":    # es. due pugni: spegne handctl
            self.quit_requested = True
        if b.get("action") == "gaze_toggle":
            self.gaze_toggle_requested = True
        desc = b.get("label") or b.get("shell") or b.get("keys") or b.get("print") or "?"
        if self.dry:
            return f"[dry-run] {key}: {desc}"
        if self.before_fire and not b.get("action") and ("keys" in b or "shell" in b):
            self.before_fire()
        if "shell" in b:
            # sessione separata: i programmi aperti (terminale, browser) restano vivi anche se chiudi handctl
            subprocess.Popen(b["shell"], shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        if "keys" in b:
            self.keys.send(b["keys"])
        if "print" in b:
            print(b["print"])
        return f"{key}: {desc}"


def expand_bindings(cfg: dict) -> dict:
    """bindings + modes -> dizionario piatto. Ogni modalita' diventa una serie di combinazioni:
    modes.media.when = "sinistra:fist", binding "destra:indice" -> "sinistra:fist & destra:indice"."""
    out = dict(cfg.get("bindings") or {})
    for name, m in (cfg.get("modes") or {}).items():
        when = m.get("when")
        if not when:
            continue
        for k, b in (m.get("bindings") or {}).items():
            b = dict(b)
            b.setdefault("label", k)
            b["label"] = f"[{name}] {b['label']}"
            out[f"{when} & {k}"] = b
    return out


def runner_from_config(cfg: dict, dry_run: bool = False) -> "ActionRunner":
    return ActionRunner(expand_bindings(cfg), cfg.get("key_backend", "auto"), dry_run,
                        repeat_ms=cfg.get("temporal", {}).get("repeat_ms", 350),
                        combo_wait_ms=cfg.get("combo_wait_ms", 500),
                        combo_mode=cfg.get("combo_mode", "release"),
                        profiles=cfg.get("profiles"))


def active_mode(cfg: dict, active_aliases: list[list[str]]) -> str | None:
    """Nome della modalita' il cui gesto 'when' e' tenuto ora (per la UI)."""
    names = {a for al in active_aliases for a in al}
    for name, m in (cfg.get("modes") or {}).items():
        when = {x.strip() for x in str(m.get("when", "")).split("|")}
        if when & names:
            return name
    return None


def describe_backend() -> str:
    try:
        return KeySender().backend
    except Exception as e:  # pragma: no cover
        return f"errore: {e}"


__all__ = ["ActionRunner", "KeySender", "describe_backend"]
