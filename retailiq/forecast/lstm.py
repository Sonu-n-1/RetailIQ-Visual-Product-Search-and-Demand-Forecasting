"""TensorFlow LSTM demand forecaster (compared against the tree models on the same test weeks).

Install with `pip install tensorflow`. One shared model across products; each product's series is
scaled by its own mean so the network learns shape, not volume.
"""

from __future__ import annotations

import numpy as np

from ..db import read_sql
from .metrics import all_metrics


def build_windows(sales, lookback: int = 12, horizon: int = 1):
    X, y, t_idx, scale = [], [], [], []
    weeks = {w: i for i, w in enumerate(sorted(sales["week_start"].unique()))}
    for _, g in sales.sort_values("week_start").groupby("product_id"):
        units = g["units"].to_numpy(float)
        s = max(units.mean(), 0.5)
        feats = np.stack(
            [units / s, g["promo"].to_numpy(float), g["price"].to_numpy(float) / g["price"].max()], axis=1
        )
        wk = g["week_start"].map(weeks).to_numpy()
        for t in range(lookback - 1, len(g) - horizon):
            X.append(feats[t - lookback + 1 : t + 1])
            y.append(units[t + horizon] / s)
            t_idx.append(wk[t])
            scale.append(s)
    return np.array(X, "float32"), np.array(y, "float32"), np.array(t_idx), np.array(scale, "float32")


def train_lstm(conn, horizon: int = 1, test_weeks: int = 12, lookback: int = 12, epochs: int = 20) -> dict:
    import tensorflow as tf

    sales = read_sql("SELECT product_id, week_start, units, price, promo FROM sales", conn)
    X, y, t_idx, scale = build_windows(sales, lookback, horizon)
    n_weeks = t_idx.max() + horizon + 1
    cutoff = n_weeks - test_weeks
    train = t_idx <= cutoff - horizon
    test = t_idx >= cutoff
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input((lookback, X.shape[2])),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="softplus"),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae")
    model.fit(
        X[train],
        y[train],
        epochs=epochs,
        batch_size=256,
        validation_split=0.1,
        verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)],
    )
    pred = model.predict(X[test], verbose=0).ravel() * scale[test]
    return all_metrics(y[test] * scale[test], pred)
