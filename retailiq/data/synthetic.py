"""Synthetic fashion catalogue: drawn product images + seasonal weekly sales.

Lets the whole project run offline. To use real data (e.g. H&M on Kaggle) load it into
the same SQLite tables (see README) and skip this step.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ..config import IMG_DIR, ensure_dirs

COLORS = {
    "red": (200, 40, 40),
    "blue": (40, 80, 200),
    "green": (40, 150, 70),
    "yellow": (230, 200, 50),
    "black": (30, 30, 30),
    "white": (205, 205, 212),
    "pink": (240, 130, 170),
    "purple": (130, 60, 170),
}
COLOR_POP = {
    "black": 1.3,
    "white": 1.2,
    "blue": 1.1,
    "red": 1.0,
    "pink": 0.9,
    "green": 0.8,
    "yellow": 0.7,
    "purple": 0.7,
}
# base weekly demand, seasonal peak week-of-year, seasonal amplitude, price range (INR)
CATEGORIES = {
    "dress": dict(base=7, peak=26, amp=0.55, price=(900, 3500)),
    "shirt": dict(base=9, peak=20, amp=0.25, price=(600, 2000)),
    "shoes": dict(base=6, peak=36, amp=0.20, price=(1200, 4500)),
    "bag": dict(base=4, peak=48, amp=0.30, price=(800, 3000)),
    "hat": dict(base=3, peak=24, amp=0.60, price=(300, 1200)),
    "jacket": dict(base=5, peak=2, amp=0.70, price=(2000, 6000)),
}
PATTERNS = ["solid", "striped", "dotted"]
SIZE = 128


def _shape(md: ImageDraw.ImageDraw, category: str) -> None:
    if category == "dress":
        md.polygon([(44, 20), (84, 20), (100, 110), (28, 110)], fill=255)
    elif category == "shirt":
        md.polygon(
            [
                (40, 25),
                (88, 25),
                (112, 50),
                (98, 62),
                (88, 52),
                (88, 108),
                (40, 108),
                (40, 52),
                (30, 62),
                (16, 50),
            ],
            fill=255,
        )
    elif category == "shoes":
        md.polygon([(15, 80), (35, 50), (60, 55), (70, 75), (112, 80), (112, 100), (15, 100)], fill=255)
    elif category == "bag":
        md.rectangle((30, 50, 98, 108), fill=255)
        md.arc((44, 22, 84, 70), 180, 360, fill=255, width=6)
    elif category == "hat":
        md.ellipse((15, 85, 113, 105), fill=255)
        md.pieslice((34, 40, 94, 100), 180, 360, fill=255)
    else:  # jacket
        md.polygon(
            [
                (36, 20),
                (92, 20),
                (118, 100),
                (104, 104),
                (92, 60),
                (92, 108),
                (36, 108),
                (36, 60),
                (24, 104),
                (10, 100),
            ],
            fill=255,
        )


def draw_product(category: str, color: str, pattern: str, rng: np.random.Generator) -> Image.Image:
    bg = int(rng.integers(225, 250))
    img = Image.new("RGB", (SIZE, SIZE), (bg, bg, bg))
    mask = Image.new("L", (SIZE, SIZE), 0)
    _shape(ImageDraw.Draw(mask), category)
    base = COLORS[color]
    layer = Image.new("RGB", (SIZE, SIZE), base)
    ld = ImageDraw.Draw(layer)
    contrast = tuple(int(c * 0.55) if sum(base) > 300 else min(255, int(c * 1.8) + 40) for c in base)
    if pattern == "striped":
        for x in range(0, SIZE, 14):
            ld.rectangle((x, 0, x + 5, SIZE), fill=contrast)
    elif pattern == "dotted":
        for x in range(6, SIZE, 16):
            for y in range(6, SIZE, 16):
                ld.ellipse((x, y, x + 5, y + 5), fill=contrast)
    img.paste(layer, mask=mask)
    arr = np.asarray(img).astype(np.int16)
    arr += rng.integers(-4, 5, arr.shape)  # sensor-like noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    dx, dy = (int(v) for v in rng.integers(-6, 7, 2))
    return img.transform(img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), fillcolor=(bg, bg, bg))


def generate(conn, n_products: int = 300, n_weeks: int = 104, seed: int = 42) -> dict:
    ensure_dirs()
    rng = np.random.default_rng(seed)
    cats = list(CATEGORIES)
    rows = []
    for pid in range(1, n_products + 1):
        cat = cats[int(rng.integers(len(cats)))]
        color = list(COLORS)[int(rng.integers(len(COLORS)))]
        pattern = PATTERNS[int(rng.integers(len(PATTERNS)))]
        lo, hi = CATEGORIES[cat]["price"]
        price = float(round(rng.uniform(lo, hi) / 10) * 10)
        path = IMG_DIR / f"{pid:05d}.png"
        draw_product(cat, color, pattern, rng).save(path)
        title = f"{color} {pattern} {cat}" if pattern != "solid" else f"{color} {cat}"
        rows.append((pid, title, cat, color, pattern, price, str(path)))
    prods = pd.DataFrame(
        rows, columns=["product_id", "title", "category", "color", "pattern", "price", "image_path"]
    )
    prods.to_sql("products", conn, if_exists="append", index=False)

    prods["base"] = [
        CATEGORIES[c]["base"] * COLOR_POP[col] * rng.lognormal(0, 0.4)
        for c, col in zip(prods.category, prods.color, strict=False)
    ]
    prods["peak"] = [CATEGORIES[c]["peak"] for c in prods.category]
    prods["amp"] = [CATEGORIES[c]["amp"] for c in prods.category]
    n_rows = simulate_sales(conn, prods, n_weeks, rng)
    return {"products": n_products, "weeks": n_weeks, "sales_rows": n_rows}


def simulate_sales(conn, prods: pd.DataFrame, n_weeks: int, rng: np.random.Generator) -> int:
    """Weekly sales with seasonality, trend, promotions and Poisson noise, plus an inventory level.

    `prods` needs: product_id, price, base (weekly demand), peak (peak week-of-year), amp (seasonal strength).
    """
    last_monday = date.today() - timedelta(days=date.today().weekday())
    start = last_monday - timedelta(weeks=n_weeks)  # history ends last week, so the demo looks current
    weeks = [start + timedelta(weeks=i) for i in range(n_weeks)]
    woy = np.array([w.isocalendar()[1] for w in weeks])
    t = np.arange(n_weeks)
    sales_rows, stock_rows = [], []
    for r in prods.itertuples():
        season = 1 + r.amp * np.cos(2 * np.pi * (woy - r.peak) / 52)
        trend = 1 + rng.normal(0, 0.004) * t
        promo = (rng.random(n_weeks) < 0.10).astype(int)
        price = np.where(promo == 1, r.price * 0.8, r.price)
        lam = np.clip(r.base * season * trend * np.where(promo == 1, 1.35, 1.0), 0.05, None)
        units = rng.poisson(lam)
        for i in range(n_weeks):
            sales_rows.append(
                (int(r.product_id), weeks[i].isoformat(), int(units[i]), float(price[i]), int(promo[i]))
            )
        stock_rows.append((int(r.product_id), max(5, int(units[-4:].mean() * rng.uniform(0.5, 8) * 4))))
    conn.executemany("INSERT INTO sales VALUES (?,?,?,?,?)", sales_rows)
    conn.executemany("INSERT INTO inventory VALUES (?,?)", stock_rows)
    conn.commit()
    return len(sales_rows)
