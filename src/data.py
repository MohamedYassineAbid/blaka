"""Data access shared by notebooks and scripts (Zindi + Roboflow sets).

Reads images straight from the supplied zips, so nothing has to be extracted
for inspection. Column names were verified by inspection:
  detection CSV:   img_id,ymin,xmin,ymax,xmax   (pixels, one box per image)
  recognition CSV: img_id,text                  (e.g. 117T3989, 103679N)
"""
from __future__ import annotations

import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import config


def load_detection_labels(csv: Path = config.ZINDI_DET_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv, dtype={"img_id": str})
    df["w"] = df.xmax - df.xmin
    df["h"] = df.ymax - df.ymin
    return df


def load_recognition_labels(csv: Path = config.ZINDI_REC_CSV) -> pd.DataFrame:
    return pd.read_csv(csv, dtype={"img_id": str, "text": str})


def text_pattern(text: str) -> str:
    """'117T3989' -> '999T9999' (digits masked, letters kept)."""
    return re.sub(r"\d", "9", text)


def format_report(rec: pd.DataFrame) -> pd.DataFrame:
    from src.postprocess import match_format
    pats = Counter(text_pattern(t) for t in rec.text)
    rows = [{"pattern": p, "count": n,
             "accepted_as": match_format(p.replace("9", "1"))} for p, n in pats.most_common()]
    return pd.DataFrame(rows)


def read_image_from_zip(zip_path: Path, member: str) -> np.ndarray:
    """Decode one image (BGR) from a zip without extracting it."""
    import cv2
    with zipfile.ZipFile(zip_path) as z:
        buf = np.frombuffer(z.read(member), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def zip_member(zip_path: Path, img_id: str) -> str:
    """Find the member path for a file name like '12.jpg' inside a zip."""
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if n.endswith("/" + img_id) or n == img_id:
                return n
    raise KeyError(f"{img_id} not in {zip_path.name}")


def dhash(img: np.ndarray, n: int = 16) -> np.ndarray:
    """Difference hash (n*n bits) of a BGR or grayscale image."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA)
    return (s[:, 1:] > s[:, :-1]).flatten()


# ---------------------------------------------------------------------------
# Cached image access by id (no extraction needed)
# ---------------------------------------------------------------------------
_ZIPS: dict[Path, tuple[zipfile.ZipFile, dict[str, str]]] = {}


def _open(zip_path: Path) -> tuple[zipfile.ZipFile, dict[str, str]]:
    if zip_path not in _ZIPS:
        z = zipfile.ZipFile(zip_path)
        _ZIPS[zip_path] = (z, {Path(n).name: n for n in z.namelist() if not n.endswith("/")})
    return _ZIPS[zip_path]


def load_image(zip_path: Path, img_id: str) -> np.ndarray:
    """BGR image `img_id` (e.g. '12.jpg') from a zip, decoded in memory."""
    import cv2
    z, names = _open(zip_path)
    return cv2.imdecode(np.frombuffer(z.read(names[img_id]), np.uint8), cv2.IMREAD_COLOR)


def det_image(img_id: str) -> np.ndarray:
    return load_image(config.ZINDI_DET_ZIP, img_id)


def rec_image(img_id: str) -> np.ndarray:
    return load_image(config.ZINDI_REC_ZIP, img_id)


# ---------------------------------------------------------------------------
# Leakage check and detection<->recognition linking (see docs/data_inspection.md)
# ---------------------------------------------------------------------------
def roboflow_zindi_overlap() -> pd.DataFrame:
    """Nearest Zindi detection image (dHash distance) for every Roboflow image."""
    det = load_detection_labels()
    zh = np.array([dhash(det_image(i)) for i in det.img_id])
    z, names = _open(config.ROBOFLOW_ZIP)
    rn = sorted(n for n in names.values() if "/images/" in n)
    import cv2
    rh = np.array([dhash(cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)) for n in rn])
    dist = (rh[:, None, :] != zh[None, :, :]).sum(-1)
    best = dist.argmin(1)
    return pd.DataFrame({"roboflow": rn, "split": [n.split("/")[0] for n in rn],
                         "zindi": det.img_id.values[best], "dist": dist[np.arange(len(rn)), best]}
                        ).sort_values("dist", ignore_index=True)


def match_det_rec(max_dist: int = config.MATCH_MAX_DIST) -> pd.DataFrame:
    """Link each detection image to its recognition crop (same photos, shuffled ids)."""
    det = load_detection_labels()
    rec = load_recognition_labels()
    D = np.array([dhash(det_image(r.img_id)[r.ymin:r.ymax, r.xmin:r.xmax]) for r in det.itertuples()])
    R = np.array([dhash(rec_image(i)) for i in rec.img_id])
    dist = (D[:, None, :] != R[None, :, :]).sum(-1)
    best = dist.argmin(1)
    srt = np.sort(dist, 1)
    df = pd.DataFrame({"det_id": det.img_id, "rec_id": rec.img_id.values[best], "text": rec.text.values[best],
                       "dist": srt[:, 0], "second_dist": srt[:, 1]})
    df["matched"] = df.dist <= max_dist
    df.loc[~df.matched, ["rec_id", "text"]] = None
    return df
