"""Central configuration for the Tunisian ALPR pipeline.

Every path, model choice, seed and plate-format rule lives here so that
experiments change one value at a time (see docs/results.md).
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (pathlib only; no hardcoded /content paths)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"          # raw zips as supplied (committed)
DATA_DIR = ROOT / "data"                # extracted / prepared data (gitignored)
SPLITS_DIR = DATA_DIR / "splits"        # train/val/test id lists
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"          # predictions, videos, csv (gitignored)
DOCS_DIR = ROOT / "docs"


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines from the gitignored .env into os.environ (never printed)."""
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()
# Secrets are read only via os.environ, e.g. os.environ.get("ROBOFLOW_API_KEY").

# Zindi files (layout verified by inspection on 2026-11-30)
ZINDI_DET_ZIP = DATASET_DIR / "license_plates_detection_train.zip"
ZINDI_DET_CSV = DATASET_DIR / "license_plates_detection_train.csv"   # img_id,ymin,xmin,ymax,xmax
ZINDI_REC_ZIP = DATASET_DIR / "license_plates_recognition_train.zip"
ZINDI_REC_CSV = DATASET_DIR / "license_plates_recognition_train.csv"  # img_id,text
ROBOFLOW_ZIP = DATASET_DIR / "data science.v1i.yolov11.zip"          # MIT, 240 imgs, 640x640

# --------------------------------------------------------------------------
# Device and runtime
# --------------------------------------------------------------------------
# Auto: first CUDA GPU if available, else CPU. Override with ALPR_DEVICE=cpu or ALPR_DEVICE=0.
def _auto_device() -> str:
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


DEVICE = os.environ.get("ALPR_DEVICE") or _auto_device()
ON_CPU = DEVICE == "cpu"
TORCH_DEVICE = "cpu" if ON_CPU else f"cuda:{DEVICE}"
WORKERS = 0                 # DataLoader / Ultralytics workers (Windows-safe)
SEED = 42

# --------------------------------------------------------------------------
# Pipeline settings = the best pipeline found so far. Each value starts at v1 and is
# changed only when a measured experiment keeps the change (docs/results.csv).
# --------------------------------------------------------------------------
# Stage 1 - full-frame enhancement recipe (src/enhance.py), '' = none
ENHANCE = ""

# Stage 2 - vehicles. COCO ids: 2 car, 3 motorcycle, 5 bus, 7 truck
VEHICLE_MODEL = str(MODELS_DIR / "yolo11m.pt")  # nb05: AP50 +0.007 vs yolo11n (auto-downloaded here)
VEHICLE_IMGSZ = 480          # fixed (same on CPU and GPU) so results stay comparable
VEHICLE_CLASSES = [2]        # nb05: car only, AP50 0.899 -> 0.921 (bus/truck crops gave false plates)
VEHICLE_CONF = 0.25
VEHICLE_MODE = "never"       # nb05: same AP50, 2.6x faster on images; vehicles still used for video tracking
AUTO_PLATE_MIN_CONF = 0.5    # 'auto': skip vehicles if the full-image plate is this confident...
AUTO_PLATE_MIN_WIDTH = 0.10  # ...and at least this fraction of the image width

# Stage 3 - plates
PLATE_MODEL = MODELS_DIR / "plate_zindi_ft.pt"   # nb06: fine-tuned on Zindi train (committed)
PLATE_MODEL_START = MODELS_DIR / "Matricule_Yolov11m.pt"   # starting point for fine-tuning
PLATE_IMGSZ = 640
PLATE_CONF = 0.25
PLATE_FT_EPOCHS = 30           # fine-tuning budget (early stop: patience = epochs // 3)
PLATE_FT_IMGSZ = 640
PLATE_FT_FREEZE = 10           # freeze backbone layers (fits 4 GB GPU / CPU time)

# Stage 4 - crop preprocessing (src/rectify.py)
CROP_PAD = 0.0               # nb08: no padding with the CRNN (val e2e 0.701 at 10% -> 0.804 at 0%)
PREPROCESS = ""              # CRNN normalises itself (nb04 best for EasyOCR was "up2+gray")

# Stage 5 - OCR
OCR_ENGINE = "crnn"          # nb07: val exact 0.826 vs 0.311 for the best EasyOCR setup
OCR_KWARGS = {}              # engine options (EasyOCR best, nb03: {"langs": ["ar","en"], "allowlist": None, "width_ths": 0.05})
CRNN_WEIGHTS = MODELS_DIR / "crnn_plate.pt"   # trained on Zindi crops (committed)
CRNN_EPOCHS = 60

# Stage 6 - post-processing (src/postprocess.py)
POST_GROUP_RULE = "outer"    # nb03: leftmost + rightmost digit groups
POST_CONFUSION = False       # nb03: confusion map lowered exact match (reverted)
POST_MIN_CONF = 0.8          # nb08: below this CRNN confidence -> no answer (maximises correct - wrong on val)

# --------------------------------------------------------------------------
# Plate formats. Hypothesis checked against Zindi recognition labels (900):
#   NNN T NNNN 545 | NN T NNNN 246 | NNN T NNN 75 | NN T NNN 24
#   NNN T NN 4 | NN T NN 1 | NNNNNN N 5     (T = تونس, N = ن ت)
# Canonical label string uses 'T' / 'N' exactly like the Zindi CSV.
# Edit this list to accept/reject formats; unknown formats never crash.
# --------------------------------------------------------------------------
PLATE_FORMATS = [
    {"name": "tunis", "regex": r"^(?P<left>\d{1,3})T(?P<right>\d{1,4})$",
     "display": "{left} تونس {right}"},
    {"name": "rs_nt", "regex": r"^(?P<num>\d{1,6})N$",
     "display": "{num} ن ت"},
]

# --------------------------------------------------------------------------
# Evaluation / splits
# --------------------------------------------------------------------------
TEST_FRACTION = 0.15         # held out; grouped by plate text to avoid same-car leakage
VAL_FRACTION = 0.15
CV_FOLDS = 5
MATCH_MAX_DIST = 60          # dHash bits (of 256) to link a detection image to its recognition crop

# --------------------------------------------------------------------------
# Video (src/track.py)
# --------------------------------------------------------------------------
VIDEO_FRAME_STEP = 2         # process every 2nd frame (60 fps phone videos -> 30 fps)
VIDEO_OCR_EVERY = 5          # OCR the sharpest buffered crop per track every 5 processed frames
VIDEO_DIR = ROOT / "testvideos"
