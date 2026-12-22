"""Load the Kaggle "Fashion Product Images (Small)" dataset (real product photos) into RetailIQ.

Download:  https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small
Unzip so you have  <folder>/styles.csv  and  <folder>/images/<id>.jpg

The dataset has photos and metadata but NO prices or sales, so those are simulated here
(seasonality comes from the real `season` column). Say so in your README/interviews.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .synthetic import simulate_sales

SEASON_PEAK = {"Summer": 26, "Winter": 2, "Fall": 40, "Spring": 14}
PRICE_BY_MASTER = {
    "Apparel": (400, 3000),
    "Footwear": (800, 4500),
    "Accessories": (300, 2500),
    "Personal Care": (150, 1200),
    "Free Items": (100, 500),
    "Sporting Goods": (500, 3000),
    "Home": (300, 2000),
}


def _locate(path: Path) -> tuple[Path, Path]:
    """Find styles.csv and the images folder from a folder OR the styles.csv path itself."""
    path = Path(path)
    if path.is_file():
        csv = path
    else:
        csv = next((c for c in [path / "styles.csv", *path.rglob("styles.csv")] if c.is_file()), None)
    if csv is None:
        raise FileNotFoundError(f"Could not find styles.csv in or under: {path}")
    # look for an images folder next to the csv, one level up, or anywhere under the given folder
    base = csv.parent
    cands = [base / "images", base.parent / "images", base / "fashion-dataset" / "images"]
    if path.is_dir():
        cands += [d for d in path.rglob("images") if d.is_dir()]
    images = next((d for d in cands if d.is_dir() and any(d.glob("*.jpg"))), None)
    if images is None:
        raise FileNotFoundError(
            f"Found {csv} but no folder of .jpg product photos.\n"
            "styles.csv alone is not enough: download the full Kaggle dataset "
            "('Fashion Product Images (Small)'), unzip it, and point --dataset-dir at the unzipped folder "
            "(it contains styles.csv and an images/ folder with ~44,000 .jpg files)."
        )
    return csv, images


def load_fashion(
    conn, root: str | Path, n_items: int = 1500, n_weeks: int = 104, seed: int = 42, max_categories: int = 12
) -> dict:
    csv, images = _locate(Path(root))
    styles = pd.read_csv(csv, on_bad_lines="skip")
    styles = styles.dropna(subset=["articleType", "baseColour", "productDisplayName"])
    styles["image_path"] = styles["id"].map(lambda i: str(images / f"{int(i)}.jpg"))
    styles = styles[styles["image_path"].map(lambda p: Path(p).exists())]
    if styles.empty:
        raise FileNotFoundError(f"None of the ids in {csv} match photos in {images}")
    top = styles["articleType"].value_counts().head(max_categories).index
    styles = styles[styles["articleType"].isin(top)]
    rng = np.random.default_rng(seed)
    styles = styles.sample(min(n_items, len(styles)), random_state=seed).reset_index(drop=True)

    prods = pd.DataFrame(
        {
            "product_id": styles["id"].astype(int),
            "title": styles["productDisplayName"].str.strip(),
            "category": styles["articleType"].str.lower(),
            "color": styles["baseColour"].str.lower(),
            "pattern": styles["usage"]
            .fillna("casual")
            .str.lower(),  # no pattern field; usage is the closest style tag
            "image_path": styles["image_path"],
        }
    )
    prods["price"] = [
        float(round(rng.uniform(*PRICE_BY_MASTER.get(m, (300, 2000))) / 10) * 10)
        for m in styles["masterCategory"]
    ]
    prods[["product_id", "title", "category", "color", "pattern", "price", "image_path"]].to_sql(
        "products", conn, if_exists="append", index=False
    )
    prods["base"] = rng.lognormal(np.log(5), 0.5, len(prods))
    prods["peak"] = styles["season"].map(SEASON_PEAK).fillna(26).astype(int).values
    prods["amp"] = np.where(styles["season"].isin(SEASON_PEAK.keys()), 0.45, 0.1)
    n_rows = simulate_sales(conn, prods, n_weeks, rng)
    return {
        "products": len(prods),
        "categories": int(prods.category.nunique()),
        "weeks": n_weeks,
        "sales_rows": n_rows,
    }
