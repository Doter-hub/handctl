"""Verifica opzionale con un modello visione-linguaggio LOCALE.

NON e' nel percorso real-time: un VLM impiega centinaia di ms o secondi per
frame. Si usa come "secondo parere" per comandi rischiosi (es. spegnimento)
o per etichettare automaticamente dati durante la raccolta.

Compatibile con qualunque server OpenAI-compatibile locale:
  llama.cpp  -> llama-server -hf <repo GGUF del modello VL> --port 8080
  Ollama     -> http://127.0.0.1:11434/v1
"""
from __future__ import annotations

import base64
import json
import threading
import urllib.request

import numpy as np


def crop_hand(bgr: np.ndarray, image_pts: np.ndarray, pad: float = 0.35) -> np.ndarray:
    h, w = bgr.shape[:2]
    x0, y0 = image_pts[:, :2].min(0)
    x1, y1 = image_pts[:, :2].max(0)
    s = max(x1 - x0, y1 - y0) * (1 + pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
    c, d = int(min(cx + s / 2, w)), int(min(cy + s / 2, h))
    return bgr[b:d, a:c]


class VLMVerifier:
    def __init__(self, url: str = "http://127.0.0.1:8080/v1/chat/completions",
                 model: str = "local", timeout: float = 8.0):
        self.url = url
        self.model = model
        self.timeout = timeout

    def classify(self, bgr_crop: np.ndarray, labels: list[str]) -> str:
        import cv2
        ok, jpg = cv2.imencode(".jpg", bgr_crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return "error"
        b64 = base64.b64encode(jpg.tobytes()).decode()
        prompt = ("Look at the hand in the image. Which hand gesture is it? "
                  f"Answer with exactly one word from this list: {', '.join(labels + ['none'])}.")
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt}]}],
        }
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                txt = json.load(r)["choices"][0]["message"]["content"].strip().lower()
        except Exception as e:
            return f"error:{e.__class__.__name__}"
        for l in labels:
            if l.lower() in txt:
                return l
        return "none"

    def verify_async(self, bgr_crop: np.ndarray, expected: str, labels: list[str], on_ok) -> None:
        """Esegue on_ok() solo se il VLM conferma l'etichetta attesa."""
        def job():
            got = self.classify(bgr_crop, labels)
            print(f"[vlm] atteso={expected} risposta={got}")
            if got == expected:
                on_ok()
        threading.Thread(target=job, daemon=True).start()
