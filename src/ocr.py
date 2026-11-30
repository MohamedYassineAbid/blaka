"""Stage 5 - OCR of plate characters.

Two engines, same output (fragments sorted left to right):
- EasyOCREngine: off-the-shelf EasyOCR; languages, allowlist and box merging configurable.
- CRNN engine (src/crnn.py): small recognizer trained on the labelled plate crops.

Fragment = {'text': str, 'conf': float, 'x': left edge in crop pixels}.
"""
from __future__ import annotations

import numpy as np

import config


class EasyOCREngine:
    def __init__(self, langs=("en",), allowlist: str | None = "0123456789",
                 width_ths: float = 0.5, device: str = config.DEVICE):
        import easyocr
        self.reader = easyocr.Reader(list(langs), gpu=device != "cpu", verbose=False)
        self.allowlist, self.width_ths = allowlist, width_ths

    def __call__(self, crop: np.ndarray) -> list[dict]:
        kw = {"width_ths": self.width_ths}
        if self.allowlist:
            kw["allowlist"] = self.allowlist
        frags = [{"text": t, "conf": float(c), "x": float(min(p[0] for p in box))}
                 for box, t, c in self.reader.readtext(crop, detail=1, **kw) if t.strip()]
        return sorted(frags, key=lambda f: f["x"])


def make_engine(name: str = config.OCR_ENGINE, device: str = config.DEVICE, **kw):
    if name == "easyocr":
        return EasyOCREngine(device=device, **kw)
    if name == "crnn":
        from src.crnn import CRNNEngine
        return CRNNEngine(device=device, **kw)
    raise ValueError(f"unknown OCR engine {name!r}")
