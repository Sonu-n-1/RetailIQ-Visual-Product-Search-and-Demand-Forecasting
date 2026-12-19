"""Image/text embedders.

CLIPEmbedder (Hugging Face + PyTorch) is the real model: image and text share one space, so a
photo or a sentence can query the same index. HistogramEmbedder is a tiny OpenCV-only fallback
(image-only) used for CI/tests and when torch is not installed.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

from ..config import CLIP_MODEL

log = logging.getLogger(__name__)


def _l2(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)).astype("float32")


class HistogramEmbedder:
    name = "histogram"
    dim = 8 * 4 * 4 + 16 * 16

    @staticmethod
    def _solid(mask: np.ndarray) -> np.ndarray:
        """Close pattern gaps (stripes/dots) and fill the outer contour so shape is pattern-independent."""
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solid = np.zeros_like(mask)
        cv2.drawContours(solid, cnts, -1, 255, thickness=cv2.FILLED)
        return solid

    def embed_images(self, images: list[Image.Image], batch_size: int = 64) -> np.ndarray:
        out = []
        for im in images:
            bgr = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
            gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            mask = self._solid(mask)
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], mask, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
            hist = hist / (hist.sum() + 1e-9)
            shape = (
                cv2.resize(cv2.GaussianBlur(mask, (9, 9), 0), (16, 16), interpolation=cv2.INTER_AREA).ravel()
                / 255.0
            )
            shape = shape / (np.linalg.norm(shape) + 1e-9)
            out.append(np.concatenate([hist / (np.linalg.norm(hist) + 1e-9), 2.0 * shape]))
        return _l2(np.array(out))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError(
            "HistogramEmbedder is image-only; install torch+transformers for CLIP text search."
        )


class CLIPEmbedder:
    name = "clip"

    def __init__(self, model_id: str = CLIP_MODEL, device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.dim = self.model.config.projection_dim

    def _to_tensor(self, out):
        return out if self.torch.is_tensor(out) else out.pooler_output

    def embed_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        chunks = []
        with self.torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = [im.convert("RGB") for im in images[i : i + batch_size]]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                chunks.append(self._to_tensor(self.model.get_image_features(**inputs)).cpu().numpy())
        return _l2(np.vstack(chunks))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
            feats = self._to_tensor(self.model.get_text_features(**inputs)).cpu().numpy()
        return _l2(feats)


def get_embedder(kind: str = "auto"):
    if kind in ("auto", "clip"):
        try:
            return CLIPEmbedder()
        except Exception as e:  # torch/transformers missing or model download failed
            if kind == "clip":
                raise
            log.warning("CLIP unavailable (%s); falling back to HistogramEmbedder", e)
    return HistogramEmbedder()
