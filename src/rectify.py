"""Stage 4 - plate CROP preprocessing (rectify/deskew, rescale, contrast, denoise, binarization).

A preprocessing recipe is a '+'-joined list of steps applied left to right, e.g.
'deskew+up2+clahe'. Empty string = raw crop. Steps:
  quad      perspective rectification when a 4-corner plate contour is found
  deskew    rotate so the dominant near-horizontal lines become horizontal
  up2/up3   bicubic upscale x2 / x3
  gray      grayscale (kept as 3 channels for the OCR engines)
  clahe     grayscale + CLAHE (clip 2.0, 8x8)
  denoise   non-local means denoising
  otsu      grayscale + Otsu binarization
  adaptive  grayscale + adaptive Gaussian binarization
Padding is applied when the crop is cut from the full image (pipeline `crop_pad`).
"""
from __future__ import annotations

import cv2
import numpy as np


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _bgr(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if g.ndim == 2 else g


def deskew(img, max_angle: float = 20.0):
    g = _gray(img)
    edges = cv2.Canny(g, 50, 150)
    h, w = g.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(20, w // 4), minLineLength=w // 3, maxLineGap=5)
    if lines is None:
        return img
    angles = [np.degrees(np.arctan2(y2 - y1, x2 - x1)) for x1, y1, x2, y2 in lines.reshape(-1, 4)]
    angles = [a for a in angles if abs(a) <= max_angle]
    if not angles:
        return img
    a = float(np.median(angles))
    if abs(a) < 0.5:
        return img
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def quad(img, min_area: float = 0.4):
    g = _gray(img)
    h, w = g.shape
    _, th = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best = None
    for t in (th, 255 - th):
        cnts, _ = cv2.findContours(t, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < min_area * h * w:
                continue
            ap = cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)
            if len(ap) == 4 and (best is None or cv2.contourArea(ap) > cv2.contourArea(best)):
                best = ap
    if best is None:
        return img
    p = best[:, 0].astype(np.float32)
    s, d = p.sum(1), np.diff(p, axis=1)[:, 0]
    src = np.array([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]], np.float32)  # tl, tr, br, bl
    W = int(max(np.linalg.norm(src[0] - src[1]), np.linalg.norm(src[3] - src[2])))
    H = int(max(np.linalg.norm(src[0] - src[3]), np.linalg.norm(src[1] - src[2])))
    if W < 10 or H < 5:
        return img
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_CUBIC)


STEPS = {
    "quad": quad,
    "deskew": deskew,
    "up2": lambda im: cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
    "up3": lambda im: cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC),
    "gray": lambda im: _bgr(_gray(im)),
    "clahe": lambda im: _bgr(cv2.createCLAHE(2.0, (8, 8)).apply(_gray(im))),
    "denoise": lambda im: _bgr(cv2.fastNlMeansDenoising(_gray(im), None, 7, 7, 21)),
    "otsu": lambda im: _bgr(cv2.threshold(_gray(im), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
    "adaptive": lambda im: _bgr(cv2.adaptiveThreshold(_gray(im), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                       cv2.THRESH_BINARY, 31, 10)),
}


def preprocess(crop: np.ndarray, recipe: str = "") -> np.ndarray:
    for step in filter(None, recipe.split("+")):
        crop = STEPS[step](crop)
    return crop


def pad_box(box, shape, frac: float):
    """Grow an xyxy box by `frac` of its width/height on each side, clipped to the image."""
    if not frac:
        return box
    x1, y1, x2, y2 = box
    dx, dy = int((x2 - x1) * frac), int((y2 - y1) * frac)
    h, w = shape[:2]
    return [max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy)]
