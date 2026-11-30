"""Stage 2 - vehicle detection (COCO car / motorcycle / bus / truck) with bounding boxes."""
from __future__ import annotations

import numpy as np

import config


class VehicleDetector:
    def __init__(self, weights: str = config.VEHICLE_MODEL, classes=tuple(config.VEHICLE_CLASSES),
                 conf: float = config.VEHICLE_CONF, imgsz: int = config.VEHICLE_IMGSZ, device: str = config.DEVICE):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.classes, self.conf, self.imgsz, self.device = list(classes), conf, imgsz, device

    def __call__(self, img: np.ndarray) -> list[dict]:
        """[{'box': [x1,y1,x2,y2], 'conf': float, 'cls': int}] in image pixels."""
        res = self.model(img, classes=self.classes, conf=self.conf, imgsz=self.imgsz,
                         device=self.device, verbose=False)[0]
        return [{"box": list(map(int, b.xyxy[0])), "conf": float(b.conf[0]), "cls": int(b.cls)} for b in res.boxes]
