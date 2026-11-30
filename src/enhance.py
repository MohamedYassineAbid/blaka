"""Stage 1 - full-frame enhancement (denoise, contrast, luminance).

Recipes ('+'-joined, '' = none), applied before vehicle/plate detection:
  clahe    CLAHE on the L channel of LAB (local contrast)
  gamma    automatic gamma so the mean luminance moves toward mid-grey (dark/bright frames)
  denoise  fast non-local means on colour image
Kept in the pipeline only if notebook 05 shows a detection or end-to-end gain.
"""
from __future__ import annotations

import cv2
import numpy as np


def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma(img):
    mean = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() / 255.0
    g = np.log(0.5) / np.log(min(max(mean, 0.05), 0.95))
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)


STEPS = {"clahe": clahe, "gamma": gamma, "denoise": denoise}


def enhance(img: np.ndarray, recipe: str = "") -> np.ndarray:
    for step in filter(None, recipe.split("+")):
        img = STEPS[step](img)
    return img
