"""Finestra di monitoraggio: video della camera + pannello laterale con stato e comandi."""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from .labels import HAND_IT, display

WINDOW = "handctl"   # titolo della finestra: lo script di avvio lo usa per spostarla sul workspace

CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
        (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
FINGER_SHORT = ("Pol", "Ind", "Med", "Anu", "Mig")

BG = (30, 26, 24)
FG = (235, 235, 235)
DIM = (140, 140, 140)
GREEN = (90, 220, 120)
YELLOW = (60, 210, 240)
RED = (90, 90, 235)
CYAN = (230, 200, 80)


def _ascii(s: str) -> str:
    return s.encode("ascii", "replace").decode().replace("?", "") if not s.isascii() else s


def draw_hands(cv2, frame, hands, states):
    for o in hands:
        pts = o.image[:, :2].astype(int)
        st = states.get(o.handedness)
        active = st is not None and st.stab is not None and st.stab.active
        col = GREEN if active else (255, 255, 255)
        for a, b in CONN:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), col, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, tuple(p), 4, (0, 140, 255), -1, cv2.LINE_AA)
        if st:
            txt = f"{st.label} {st.conf:.2f}"
            x, y = int(pts[:, 0].min()), int(max(pts[:, 1].min() - 12, 20))
            cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)


class MonitorView:
    def __init__(self, cv2, height: int = 720, side_w: int = 420, max_log: int = 200):
        self.cv2 = cv2
        self.h = height
        self.side_w = side_w
        self.log: deque[tuple[str, str, tuple]] = deque(maxlen=max_log)
        flags = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
        flags |= getattr(cv2, "WINDOW_GUI_NORMAL", 0)   # niente barra degli strumenti Qt
        cv2.namedWindow(WINDOW, flags)
        self._opened = False

    def add(self, text: str, kind: str = "cmd") -> None:
        col = {"cmd": GREEN, "dry": YELLOW, "gesture": DIM, "info": CYAN, "err": RED}.get(kind, FG)
        self.log.appendleft((time.strftime("%H:%M:%S"), _ascii(text), col))

    def _put(self, img, txt, x, y, col=FG, scale=0.55, th=1):
        self.cv2.putText(img, txt, (x, y), self.cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, self.cv2.LINE_AA)

    def render(self, frame, hands, states, *, fps, lat_ms, armed, dry_run, recognizer, keys,
               progress: dict | None = None, armed_left: float | None = None,
               profile: str | None = None, mode: str | None = None,
               hints: list[tuple[str, str]] | None = None, gaze=None) -> np.ndarray:
        cv2 = self.cv2
        draw_hands(cv2, frame, hands, states)
        fh, fw = frame.shape[:2]
        if fh != self.h:
            frame = cv2.resize(frame, (int(fw * self.h / fh), self.h))
        side = np.full((self.h, self.side_w, 3), BG, np.uint8)
        x, y = 18, 38
        self._put(side, "HANDCTL", x, y, FG, 0.9, 2)
        status, scol = (("DRY-RUN", YELLOW) if dry_run else ("ATTIVO", GREEN))
        if armed_left is not None and armed_left > 0 and not dry_run:
            status = f"ATTIVO {armed_left:.0f}s"
        if not armed:
            status, scol = "IN PAUSA", RED
        self._put(side, status, self.side_w - 18 - 12 * len(status), y, scol, 0.6, 2)
        y += 30
        self._put(side, f"{fps:4.1f} fps   latenza {lat_ms:4.0f} ms", x, y, DIM)
        y += 22
        self._put(side, f"riconoscitore: {recognizer}   tasti: {keys}", x, y, DIM, 0.48)
        y += 22
        self._put(side, f"profilo: {profile or 'base'}", x, y, CYAN if profile else DIM, 0.5)
        if mode:
            self._put(side, f"MODALITA': {mode.upper()}", x + 190, y, YELLOW, 0.55, 2)
        if gaze is not None:
            y += 22
            tgt = f" -> {gaze.target}" if gaze.target else ""
            self._put(side, f"SGUARDO: ON{tgt}"[:40], x, y, CYAN, 0.5, 1)
        if not armed:
            y += 22
            self._put(side, "mano aperta ferma = attiva i comandi", x, y, RED, 0.5)
        y += 32
        self._put(side, "MANI", x, y, CYAN, 0.55, 2)
        y += 26
        shown = False
        for side_name in ("Right", "Left"):
            st = states.get(side_name)
            if st is None or not any(h.handedness == side_name for h in hands):
                continue
            shown = True
            act = st.stab.active if st.stab else None
            col = GREEN if act else FG
            self._put(side, f"{HAND_IT[side_name].capitalize()}", x, y, col, 0.55, 2)
            self._put(side, f"{st.conf:.2f}", self.side_w - 60, y, DIM, 0.5)
            y += 24
            self._put(side, display(st.label)[:34], x, y, col, 0.55)
            y += 12
            # cinque caselle: verde = dito alzato, grigio = chiuso, rosso = incerto
            fs = (st.info or {}).get("states")
            bw = (self.side_w - 2 * x - 4 * 6) // 5
            for i in range(5):
                bx = x + i * (bw + 6)
                v = fs[i] if fs is not None else None
                fill = (60, 160, 80) if v == 1 else (60, 60, 160) if v == -1 else (60, 60, 60)
                cv2.rectangle(side, (bx, y), (bx + bw, y + 26), fill, -1)
                self._put(side, FINGER_SHORT[i], bx + bw // 2 - 15, y + 18, FG, 0.45)
            y += 32
            # barra di tenuta per i comandi con hold_ms: si riempie, a fine corsa il comando scatta
            pr = (progress or {}).get(side_name)
            if pr is not None:
                cv2.rectangle(side, (x, y), (self.side_w - x, y + 6), (60, 60, 60), -1)
                cv2.rectangle(side, (x, y), (x + int((self.side_w - 2 * x) * pr), y + 6),
                              GREEN if pr >= 1 else YELLOW, -1)
            y += 36
        if not shown:
            self._put(side, "nessuna mano", x, y, DIM)
            y += 24
        if hints:
            # legenda della modalita' tenuta: gesto della destra -> azione
            self._put(side, f"MODALITA' {mode.upper() if mode else ''}: mano destra", x, y, YELLOW, 0.5, 2)
            y += 22
            for g, lbl in hints:
                self._put(side, g[:22], x, y, FG, 0.47)
                self._put(side, lbl[:26], x + 190, y, YELLOW, 0.47)
                y += 20
        y += 14
        cv2.line(side, (x, y), (self.side_w - x, y), (70, 70, 70), 1)
        y += 28
        self._put(side, "COMANDI", x, y, CYAN, 0.55, 2)
        y += 26
        max_chars = (self.side_w - x - 95) // 9
        bottom = self.h - 40 - (130 if gaze is not None else 0)
        for ts, txt, col in self.log:
            if y > bottom:
                break
            self._put(side, ts, x, y, DIM, 0.48)
            self._put(side, txt[:max_chars], x + 78, y, col, 0.5)
            y += 22
        if gaze is not None:
            self._minimap(side, gaze, x, self.h - 158, 208, 117)
        self._put(side, "q / Esc = chiudi", x, self.h - 14, DIM, 0.45)
        return np.hstack([frame, side])

    def _minimap(self, img, gaze, x0: int, y0: int, w: int, h: int) -> None:
        """Schermo in miniatura: finestre del workspace, finestra attiva in verde, punto guardato."""
        cv2 = self.cv2
        self._put(img, "dove guardi", x0, y0 - 6, DIM, 0.45)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (90, 90, 90), 1)
        wins = gaze.windows.windows if gaze.windows else []
        active = gaze.windows.active if gaze.windows else ""
        for win in wins:
            p0 = (x0 + int(win.u0 * w) + 2, y0 + int(win.v0 * h) + 2)
            p1 = (x0 + int(win.u1 * w) - 2, y0 + int(win.v1 * h) - 2)
            act = win.address == active
            cv2.rectangle(img, p0, p1, GREEN if act else (110, 110, 110), 2 if act else 1)
            self._put(img, win.cls[:12], p0[0] + 3, p0[1] + 14, GREEN if act else DIM, 0.38)
        if gaze.point is not None:
            u, v = (min(max(c, 0.0), 1.0) for c in gaze.point)
            cv2.circle(img, (x0 + int(u * w), y0 + int(v * h)), 6, YELLOW, -1, cv2.LINE_AA)

    def show(self, canvas) -> bool:
        """Mostra il frame. False se l'utente ha chiuso la finestra o premuto q/Esc."""
        cv2 = self.cv2
        cv2.imshow(WINDOW, canvas)
        if not self._opened:
            cv2.resizeWindow(WINDOW, canvas.shape[1], canvas.shape[0])
            self._opened = True
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            return False
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False
