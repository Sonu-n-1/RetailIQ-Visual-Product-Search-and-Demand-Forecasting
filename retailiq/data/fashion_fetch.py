"""Fast alternative to the full Kaggle download.

Streams just `n` rows (photo + metadata) from the Hugging Face mirror of
"Fashion Product Images (Small)" and writes them in the same layout the Kaggle loader reads:

    <out_dir>/styles.csv
    <out_dir>/images/<id>.jpg

Only the rows you ask for are downloaded, so 1,500 products take about a minute instead of
fetching the whole dataset. Requires `pip install datasets`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd

HF_REPO = "ashraq/fashion-product-images-small"
REQUIRED = ["id", "articleType", "baseColour", "productDisplayName"]


def iter_hf_rows(n: int, seed: int = 42, repo: str = HF_REPO, buffer_size: int = 3000) -> Iterator[dict]:
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover - depends on the user's environment
        raise ImportError("Install the 'datasets' package first:  pip install datasets") from e
    stream = load_dataset(repo, split="train", streaming=True).shuffle(seed=seed, buffer_size=buffer_size)
    for i, row in enumerate(stream):
        if i >= n:
            break
        yield dict(row)


def fetch_fashion_subset(n: int, out_dir: str | Path, rows: Iterable[dict] | None = None) -> int:
    """Write `n` products to `out_dir`. `rows` can be injected (used by the tests)."""
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = rows if rows is not None else iter_hf_rows(n)
    meta: list[dict] = []
    for row in rows:
        row = dict(row)
        img = row.pop("image", None)
        missing = [c for c in REQUIRED if c not in row]
        if img is None or missing:
            raise ValueError(
                f"Unexpected dataset format (missing: {missing or ['image']}). "
                "Use the Kaggle download instead."
            )
        img.convert("RGB").save(out / "images" / f"{int(row['id'])}.jpg", quality=92)
        meta.append(row)
        if len(meta) % 250 == 0:
            print(f"  downloaded {len(meta)} / {n}", flush=True)
        if len(meta) >= n:
            break
    pd.DataFrame(meta).to_csv(out / "styles.csv", index=False)
    return len(meta)
