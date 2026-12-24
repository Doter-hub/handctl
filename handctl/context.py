"""Classe della finestra attiva (es. 'kitty', 'firefox'), letta in un thread separato.

Serve ai profili per applicazione: lo stesso gesto puo' fare cose diverse a seconda
della finestra in primo piano (es. nel terminale copia = Ctrl+Shift+C).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=1).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _hyprland() -> str:
    out = _run(["hyprctl", "activewindow", "-j"])
    try:
        return str(json.loads(out).get("class", "") or "")
    except (ValueError, AttributeError):
        for line in _run(["hyprctl", "activewindow"]).splitlines():
            line = line.strip()
            if line.startswith("class:"):
                return line.split(":", 1)[1].strip()
        return ""


def _sway() -> str:
    try:
        tree = json.loads(_run(["swaymsg", "-t", "get_tree"]))
    except ValueError:
        return ""
    stack = [tree]
    while stack:
        n = stack.pop()
        if n.get("focused"):
            return n.get("app_id") or (n.get("window_properties") or {}).get("class", "") or ""
        stack += n.get("nodes", []) + n.get("floating_nodes", [])
    return ""


def _x11() -> str:
    return _run(["xdotool", "getactivewindow", "getwindowclassname"]).strip()


def detect_backend():
    if os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") and shutil.which("hyprctl"):
        return _hyprland
    if os.environ.get("SWAYSOCK") and shutil.which("swaymsg"):
        return _sway
    if os.environ.get("DISPLAY") and shutil.which("xdotool"):
        return _x11
    return None


class ActiveWindow:
    def __init__(self, interval: float = 0.3):
        self.cls = ""
        self._get = detect_backend()
        self._interval = interval
        self._run = self._get is not None
        if self._run:
            threading.Thread(target=self._loop, daemon=True).start()

    @property
    def available(self) -> bool:
        return self._get is not None

    def _loop(self):
        while self._run:
            self.cls = self._get()
            time.sleep(self._interval)

    def close(self):
        self._run = False
