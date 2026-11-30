"""Evaluation metrics: plate-detection recall / AP50, OCR exact match and CER.

Detection: one ground-truth plate per image (Zindi). A prediction is a true positive
when IoU >= 0.5 with an unmatched GT box; extra boxes on the same image are false
positives. AP50 uses all-point interpolation of the precision/recall curve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def iou(a, b) -> float:
    """IoU of two xyxy boxes."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detection_metrics(preds: dict[str, list[dict]], gts: dict[str, list[float]], thr: float = 0.5) -> dict:
    """preds: img_id -> [{'box': xyxy, 'conf': float}], gts: img_id -> xyxy (one per image)."""
    records, hit = [], 0
    for img_id, gt in gts.items():
        p = sorted(preds.get(img_id, []), key=lambda d: -d["conf"])
        used = False
        found = False
        for d in p:
            ok = (not used) and iou(d["box"], gt) >= thr
            used |= ok
            found |= iou(d["box"], gt) >= thr
            records.append((d["conf"], ok))
        hit += found
    n_gt = len(gts)
    if records:
        records.sort(key=lambda r: -r[0])
        tp = np.cumsum([r[1] for r in records])
        fp = np.cumsum([not r[1] for r in records])
        rec = tp / n_gt
        prec = tp / np.maximum(tp + fp, 1e-9)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[1], prec, [0]])
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        precision = float(tp[-1] / len(records))
    else:
        ap, precision = 0.0, 0.0
    return {"n_images": n_gt, "recall@0.5": hit / n_gt, "precision@0.5": precision, "AP50": ap,
            "boxes_per_image": len(records) / n_gt}


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, gt: str) -> float:
    """Character error rate = edit distance / len(gt)."""
    return levenshtein(pred or "", gt) / max(len(gt), 1)


def text_metrics(df: pd.DataFrame, pred_col: str = "pred", gt_col: str = "text") -> dict:
    """Exact match, mean CER and empty-output rate over a DataFrame of predictions."""
    p = df[pred_col].fillna("")
    exact = (p == df[gt_col]).mean()
    c = np.mean([cer(a, b) for a, b in zip(p, df[gt_col])])
    return {"n": len(df), "exact_match": float(exact), "CER": float(c), "empty_rate": float((p == "").mean())}
