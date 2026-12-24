"""Acquisizione camera a bassa latenza + MediaPipe HandLandmarker + smoothing."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from .features import HandObs
from .filters import OneEuroFilter

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


class Camera:
    """Legge i frame in un thread separato e tiene solo l'ultimo:
    l'elaborazione non accumula mai ritardo rispetto alla realta'."""

    def __init__(self, index: int | str = 0, width: int = 1280, height: int = 720, fps: int = 60):
        import cv2
        self.cv2 = cv2
        src = int(index) if str(index).isdigit() else index
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if isinstance(src, int) else cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"impossibile aprire la camera {index}")
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        # alcuni driver V4L2 accettano MJPG solo se impostato sia prima che dopo la risoluzione
        self.cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        fcc_s = "".join(chr((fcc >> 8 * i) & 0xFF) for i in range(4))
        print(f"camera: {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} {fcc_s} "
              f"{self.cap.get(cv2.CAP_PROP_FPS):.0f} fps")
        self.is_file = not isinstance(src, int)
        self.ended = False
        self._frame = None
        self._t = 0.0
        self._seq = 0
        self._lock = threading.Lock()
        self._run = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        while self._run:
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:      # fine del video di test
                    self.ended = True
                    return
                time.sleep(0.005)
                continue
            if self.is_file:          # simula il ritmo reale di un file video
                time.sleep(1 / 30)
            with self._lock:
                self._frame, self._t, self._seq = f, time.monotonic(), self._seq + 1

    def read(self, last_seq: int = -1, timeout: float = 1.0):
        """Attende un frame piu' nuovo di last_seq. Ritorna (frame, t, seq)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self._lock:
                if self._frame is not None and self._seq != last_seq:
                    return self._frame, self._t, self._seq
            time.sleep(0.001)
        return None, 0.0, last_seq

    @property
    def size(self) -> tuple[int, int]:
        return (int(self.cap.get(self.cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cap.get(self.cv2.CAP_PROP_FRAME_HEIGHT)))

    def close(self):
        self._run = False
        self._th.join(timeout=1)
        self.cap.release()


class HandTracker:
    def __init__(self, model_path: str | Path, num_hands: int = 2,
                 det_conf: float = 0.6, presence_conf: float = 0.6, track_conf: float = 0.6,
                 gpu: bool = False, smooth_min_cutoff: float = 1.5,
                 smooth_beta_px: float = 0.01, smooth_beta_world: float = 20.0,
                 swap_hands: bool = True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"modello non trovato: {model_path}\n  esegui: python -m handctl download-model")
        self.mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path),
                delegate=BaseOptions.Delegate.GPU if gpu else BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=presence_conf,
            min_tracking_confidence=track_conf,
        )
        self.lm = vision.HandLandmarker.create_from_options(opts)
        # con l'immagine specchiata (vista selfie) MediaPipe restituisce le mani invertite:
        # verificato sulla webcam dell'utente (mano sinistra etichettata "Right")
        self.swap = swap_hands
        self._last_ts = -1
        # beta diverso perche' le unita' sono diverse (pixel/s vs metri/s)
        self._fargs_px = (smooth_min_cutoff, smooth_beta_px)
        self._fargs_w = (smooth_min_cutoff, smooth_beta_world)
        self._filters: dict[str, tuple[OneEuroFilter, OneEuroFilter]] = {}

    def process(self, rgb: np.ndarray, t: float) -> list[HandObs]:
        """rgb: frame RGB gia' specchiato (vista selfie). t: secondi monotoni."""
        h, w = rgb.shape[:2]
        ts = int(t * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.lm.detect_for_video(img, ts)
        hands: list[HandObs] = []
        seen = set()
        for lms, wlms, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
            cat = hd[0]
            side = cat.category_name  # "Left"/"Right"
            if self.swap:
                side = "Left" if side == "Right" else "Right"
            if side in seen:          # due mani con la stessa lateralita': disambigua
                side = "Left" if side == "Right" else "Right"
            seen.add(side)
            image = np.array([[p.x * w, p.y * h, p.z * w] for p in lms])
            world = np.array([[p.x, p.y, p.z] for p in wlms])
            fi, fw = self._filters.setdefault(
                side, (OneEuroFilter(*self._fargs_px), OneEuroFilter(*self._fargs_w)))
            image = fi(image, t)
            world = fw(world, t)
            hands.append(HandObs(image=image, world=world, handedness=side, score=float(cat.score)))
        for side in list(self._filters):
            if side not in seen:
                for f in self._filters[side]:
                    f.reset()
        return hands

    def close(self):
        self.lm.close()
