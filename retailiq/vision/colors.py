"""Dominant colour extraction (k-means on foreground pixels) and colour clustering."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .quality import foreground_mask


def dominant_color_hex(img_bgr: np.ndarray, k: int = 3) -> str:
    mask = foreground_mask(img_bgr) > 0
    pixels = img_bgr[mask] if mask.sum() > 50 else img_bgr.reshape(-1, 3)
    pixels = np.float32(pixels)
    k = min(k, len(pixels))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    biggest = centers[np.bincount(labels.ravel()).argmax()]
    b, g, r = (int(v) for v in biggest)
    return f"#{r:02x}{g:02x}{b:02x}"


def cluster_colors(hex_list: list[str], k: int = 8, seed: int = 0) -> np.ndarray:
    rgb = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in hex_list], dtype=float)
    k = max(1, min(k, len(rgb)))
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(rgb)
