"""OpenCV image-quality checks and foreground cropping."""

from __future__ import annotations

import cv2
import numpy as np


def foreground_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Otsu threshold; assumes a light studio background (typical for catalogue shots)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def crop_foreground(img_bgr: np.ndarray, pad: int = 6) -> np.ndarray:
    mask = foreground_mask(img_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr
    x, y, w, h = cv2.boundingRect(np.vstack(contours))
    h_img, w_img = img_bgr.shape[:2]
    return img_bgr[max(0, y - pad) : min(h_img, y + h + pad), max(0, x - pad) : min(w_img, x + w + pad)]


def quality_metrics(path) -> dict:
    img = cv2.imread(str(path))
    if img is None:
        return {"blur_score": 0.0, "brightness": 0.0, "passed_qc": 0}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())  # low variance = blurry
    bright = float(gray.mean())
    return {"blur_score": blur, "brightness": bright, "passed_qc": int(passes_qc(blur, bright))}


def passes_qc(blur: float, brightness: float, min_blur: float = 5.0, lo: float = 40, hi: float = 250) -> bool:
    return blur >= min_blur and lo <= brightness <= hi
