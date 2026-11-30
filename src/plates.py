"""Stage 3 - plate detection inside each vehicle region (trained plate YOLO model)."""
from __future__ import annotations

import numpy as np

import config


class PlateDetector:
    def __init__(self, weights=config.PLATE_MODEL, conf: float = config.PLATE_CONF,
                 imgsz: int = config.PLATE_IMGSZ, device: str = config.DEVICE):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def __call__(self, img: np.ndarray, offset: tuple[int, int] = (0, 0)) -> list[dict]:
        """Plate boxes [{'box', 'conf'}]; `offset` maps boxes from a vehicle crop to the full image."""
        ox, oy = offset
        res = self.model(img, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            if x2 > x1 and y2 > y1:
                out.append({"box": [x1 + ox, y1 + oy, x2 + ox, y2 + oy], "conf": float(b.conf[0])})
        return out


# ---------------------------------------------------------------------------
# Training data (step 4). Everything is written under yolo_data/ (gitignored).
# ---------------------------------------------------------------------------
YOLO_DIR = config.ROOT / "yolo_data"


def export_zindi_yolo(parts=("train", "val")) -> "Path":
    """Write Zindi detection images of the given splits in YOLO format; returns the data yaml."""
    import cv2
    from src import data, splits
    det = data.load_detection_labels().set_index("img_id")
    sp = splits.load_splits()
    root = YOLO_DIR / "zindi"
    for part in parts:
        (root / "images" / part).mkdir(parents=True, exist_ok=True)
        (root / "labels" / part).mkdir(parents=True, exist_ok=True)
        for img_id in sp[(sp.source == "det") & (sp.split == part)].img_id:
            stem = img_id.rsplit(".", 1)[0]
            ip = root / "images" / part / img_id
            if not ip.exists():  # copy the original JPEG bytes (no re-encoding)
                z, names = data._open(config.ZINDI_DET_ZIP)
                ip.write_bytes(z.read(names[img_id]))
            h, w = cv2.imread(str(ip)).shape[:2]
            b = det.loc[img_id]
            cx, cy = (b.xmin + b.xmax) / 2 / w, (b.ymin + b.ymax) / 2 / h
            (root / "labels" / part / f"{stem}.txt").write_text(
                f"0 {cx:.6f} {cy:.6f} {(b.xmax - b.xmin) / w:.6f} {(b.ymax - b.ymin) / h:.6f}\n")
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames: ['plate']\n")
    return yaml


def export_roboflow_yolo() -> "Path":
    """Unpack the Roboflow plate set (already YOLO format); returns its data yaml (test = its test split)."""
    import zipfile
    root = YOLO_DIR / "roboflow"
    if not (root / "test").exists():
        with zipfile.ZipFile(config.ROBOFLOW_ZIP) as z:
            z.extractall(root)
    yaml = root / "eval.yaml"
    yaml.write_text(f"path: {root}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames: ['plate']\n")
    return yaml


def finetune(data_yaml, out_name: str, start=config.PLATE_MODEL_START, epochs: int = config.PLATE_FT_EPOCHS,
             imgsz: int = config.PLATE_FT_IMGSZ, batch: int = 8, freeze: int | None = config.PLATE_FT_FREEZE,
             device: str = config.DEVICE):
    """Fine-tune the plate model; weights land in outputs/plate_train/<out_name>/weights/best.pt."""
    from ultralytics import YOLO
    model = YOLO(str(start))
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, workers=config.WORKERS,
                device=device, seed=config.SEED, deterministic=True, freeze=freeze, patience=max(5, epochs // 3),
                project=str(config.OUTPUTS_DIR / "plate_train"), name=out_name, exist_ok=True, plots=False,
                verbose=False)
    return config.OUTPUTS_DIR / "plate_train" / out_name / "weights" / "best.pt"


def yolo_val(weights, data_yaml, split: str = "val", imgsz: int = config.PLATE_IMGSZ,
             device: str = config.DEVICE) -> dict:
    """Ultralytics validation -> precision, recall, mAP50, mAP50-95."""
    from ultralytics import YOLO
    m = YOLO(str(weights)).val(data=str(data_yaml), split=split, imgsz=imgsz, batch=8, workers=config.WORKERS,
                               device=device, plots=False, verbose=False,
                               project=str(config.OUTPUTS_DIR / "plate_val"), name="tmp", exist_ok=True)
    p, r, m50, m5095 = m.box.mean_results()
    return {"precision": float(p), "recall": float(r), "mAP50": float(m50), "mAP50-95": float(m5095)}
