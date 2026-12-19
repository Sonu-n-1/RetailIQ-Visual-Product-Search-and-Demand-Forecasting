"""Feature table: SQL window functions (lags, rolling means) + pandas calendar/volatility features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import SQL_DIR
from ..db import read_sql

FEATURES = [
    "lag_0",
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "roll_mean_4",
    "roll_mean_8",
    "roll_std_4",
    "price",
    "price_ratio",
    "promo",
    "woy_sin",
    "woy_cos",
    "category_code",
    "color_cluster",
]


def load_features(conn, horizon: int = 1) -> pd.DataFrame:
    sql = (SQL_DIR / "features.sql").read_text().replace("{h}", str(int(horizon)))
    df = read_sql(sql, conn)
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.sort_values(["product_id", "week_start"])
    df["roll_std_4"] = (
        df.groupby("product_id")["lag_0"].transform(lambda s: s.rolling(4, min_periods=2).std()).fillna(0)
    )
    woy = df["week_start"].dt.isocalendar().week.astype(int)
    df["woy_sin"] = np.sin(2 * np.pi * woy / 52)
    df["woy_cos"] = np.cos(2 * np.pi * woy / 52)
    cats = sorted(df["category"].unique())
    df["category_code"] = df["category"].map({c: i for i, c in enumerate(cats)})
    df["color_cluster"] = df["color_cluster"].fillna(-1)
    return df.sort_values(["week_start", "product_id"]).reset_index(drop=True)


def split_train_test(df: pd.DataFrame, horizon: int, test_weeks: int = 12):
    """Time-based split with a `horizon`-week gap so training targets never overlap the test period."""
    labeled = df.dropna(subset=["target", "lag_8"])
    weeks = np.sort(labeled["week_start"].unique())
    cutoff = weeks[-test_weeks]
    gap_end = cutoff - np.timedelta64(horizon, "W")
    train = labeled[labeled["week_start"] <= gap_end]
    test = labeled[labeled["week_start"] >= cutoff]
    return train, test


def latest_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Most recent week per product (features only; its target is in the future)."""
    return df[df["lag_8"].notna()].sort_values("week_start").groupby("product_id").tail(1)
