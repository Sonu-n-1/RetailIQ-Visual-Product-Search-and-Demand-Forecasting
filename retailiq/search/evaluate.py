"""Search evaluation: perturbed product photos are used as queries.

Exact-ID recall is reported, but synthetic catalogues contain near-duplicates, so the primary
metrics treat any product with the same (category, color, pattern) as relevant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter


def augment(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
    w, h = img.size
    m = int(rng.integers(2, 10))
    img = img.crop((m, m, w - m, h - m)).resize((w, h))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(0.6))
    return img


def evaluate_search(
    embedder, index, products: pd.DataFrame, ks=(1, 5, 10), n_queries: int = 200, seed: int = 0
) -> dict:
    rng = np.random.default_rng(seed)
    prods = products.set_index("product_id", drop=False)
    sample = prods.sample(min(n_queries, len(prods)), random_state=seed)
    queries = embedder.embed_images([augment(Image.open(p), rng) for p in sample.image_path])
    kmax = max(ks)
    hit_exact = {k: 0 for k in ks}
    hit_attr = {k: 0 for k in ks}
    cat_prec = {k: 0.0 for k in ks}
    rr = []
    for q, row in zip(queries, sample.itertuples(), strict=False):
        res = [pid for pid, _ in index.search(q, kmax)]
        key = (row.category, row.color, row.pattern)
        attrs = [(prods.loc[p, "category"], prods.loc[p, "color"], prods.loc[p, "pattern"]) for p in res]
        first = next((i for i, a in enumerate(attrs) if a == key), None)
        rr.append(1 / (first + 1) if first is not None else 0.0)
        for k in ks:
            hit_exact[k] += int(row.product_id in res[:k])
            hit_attr[k] += int(any(a == key for a in attrs[:k]))
            cat_prec[k] += np.mean([prods.loc[p, "category"] == row.category for p in res[:k]])
    n = len(sample)
    out = {"n_queries": n, "mrr_attr": float(np.mean(rr))}
    for k in ks:
        out[f"recall_exact@{k}"] = hit_exact[k] / n
        out[f"hit_attr@{k}"] = hit_attr[k] / n
        out[f"category_precision@{k}"] = cat_prec[k] / n
    return out
