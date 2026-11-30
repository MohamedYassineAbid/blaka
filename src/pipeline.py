"""End-to-end pipeline: enhance -> vehicles -> plates -> crop preprocessing -> OCR -> validation.

`Settings` holds every switch the notebooks experiment with; defaults come from config.py,
which always describes the best pipeline found so far (see docs/results.csv).

vehicle_mode:
  'always'  vehicles first, plate model on each vehicle crop; full image if no vehicle (v1)
  'never'   plate model directly on the full image (no vehicle stage)
  'auto'    plate model on the full image first; if the best plate is large and confident
            (config.AUTO_PLATE_*), keep it, else fall back to 'always'
The highest-confidence plate is the image's answer (Zindi images have one plate).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

import config
from src import enhance, postprocess, rectify


@dataclass
class Settings:
    enhance: str = config.ENHANCE
    vehicle_model: str = config.VEHICLE_MODEL
    vehicle_classes: list = field(default_factory=lambda: list(config.VEHICLE_CLASSES))
    vehicle_mode: str = config.VEHICLE_MODE
    plate_model: str = str(config.PLATE_MODEL)
    plate_conf: float = config.PLATE_CONF
    crop_pad: float = config.CROP_PAD
    preprocess: str = config.PREPROCESS
    ocr_engine: str = config.OCR_ENGINE
    ocr_kwargs: dict = field(default_factory=lambda: dict(config.OCR_KWARGS))
    group_rule: str = config.POST_GROUP_RULE
    confusion: bool = config.POST_CONFUSION
    min_conf: float | None = config.POST_MIN_CONF

    def as_dict(self) -> dict:
        return asdict(self)


# The first version, written out explicitly so notebooks stay reproducible when config.py
# moves on to better settings.
V1 = Settings(enhance="", vehicle_model=str(config.MODELS_DIR / "yolo11n.pt"), vehicle_classes=[2, 3, 5, 7],
              vehicle_mode="always", plate_model=str(config.MODELS_DIR / "Matricule_Yolov11m.pt"), plate_conf=0.25,
              crop_pad=0.0, preprocess="", ocr_engine="easyocr",
              ocr_kwargs={"langs": ["en"], "allowlist": "0123456789", "width_ths": 0.5},
              group_rule="exact2", confusion=False, min_conf=None)


class ALPRPipeline:
    def __init__(self, settings: Settings | None = None, device: str = config.DEVICE, load_ocr: bool = True,
                 load_detectors: bool = True, shared: "ALPRPipeline | None" = None):
        """`shared`: reuse already-loaded models from another pipeline when the settings match."""
        from src.ocr import make_engine
        from src.plates import PlateDetector
        from src.vehicles import VehicleDetector
        self.s = s = settings or Settings()
        self.device = device
        self.vehicles = self.plates = self.ocr = None
        if load_detectors:
            if shared and shared.vehicles and shared.s.vehicle_model == s.vehicle_model:
                self.vehicles = shared.vehicles
            else:  # loaded even in 'never' mode: video tracking needs it
                self.vehicles = VehicleDetector(s.vehicle_model, device=device)
            if shared and shared.plates and shared.s.plate_model == s.plate_model:
                self.plates = shared.plates
            else:
                self.plates = PlateDetector(s.plate_model, device=device)
            if self.vehicles is not None:
                self.vehicles.classes = list(s.vehicle_classes)
            self.plates.conf = s.plate_conf
        if load_ocr:
            if shared and shared.ocr and (shared.s.ocr_engine, shared.s.ocr_kwargs) == (s.ocr_engine, s.ocr_kwargs):
                self.ocr = shared.ocr
            else:
                self.ocr = make_engine(s.ocr_engine, device=device, **s.ocr_kwargs)

    # ---- stages 4-6 on a plate crop -------------------------------------------------
    def read_text(self, crop: np.ndarray) -> tuple[str, dict]:
        """Preprocess + OCR + validation on a plate crop -> (label string, details)."""
        frags = self.ocr(rectify.preprocess(crop, self.s.preprocess))
        r = postprocess.to_plate(frags, self.s.group_rule, self.s.confusion, self.s.min_conf)
        return r["text"], {"raw": r["raw"], "format": r["format"], "ocr_conf": r["conf"],
                           "low_conf": r["low_conf"], "frags": [f["text"] for f in frags]}

    # ---- stages 1-3 ---------------------------------------------------------------
    def _plates_in_vehicles(self, img, vboxes):
        found = []
        for v in vboxes:
            x1, y1, x2, y2 = v["box"]
            if x2 > x1 and y2 > y1:
                for p in self.plates(img[y1:y2, x1:x2], offset=(x1, y1)):
                    p["vehicle"] = v["box"]
                    found.append(p)
        return found

    def detect_plates(self, img: np.ndarray) -> list[dict]:
        mode = self.s.vehicle_mode
        found = []
        if mode in ("never", "auto"):
            found = self.plates(img)
            if mode == "auto" and found:
                best = max(found, key=lambda p: p["conf"])
                wfrac = (best["box"][2] - best["box"][0]) / img.shape[1]
                if not (best["conf"] >= config.AUTO_PLATE_MIN_CONF and wfrac >= config.AUTO_PLATE_MIN_WIDTH):
                    found = []
        if mode == "always" or (mode == "auto" and not found):
            found = self._plates_in_vehicles(img, self.vehicles(img))
            if not found:
                found = self.plates(img)
        return sorted(found, key=lambda p: -p["conf"])

    def __call__(self, img: np.ndarray) -> dict:
        t0 = time.perf_counter()
        img = enhance.enhance(img, self.s.enhance)
        plates = self.detect_plates(img)
        t1 = time.perf_counter()
        text, info = "", {}
        if plates and self.ocr is not None:
            x1, y1, x2, y2 = rectify.pad_box(plates[0]["box"], img.shape, self.s.crop_pad)
            text, info = self.read_text(img[y1:y2, x1:x2])
            plates[0].update(text=text, **info)
        t2 = time.perf_counter()
        return {"plates": plates, "text": text, "display": postprocess.display(text) if text else "",
                "t_detect": t1 - t0, "t_ocr": t2 - t1, "t_total": t2 - t0}
