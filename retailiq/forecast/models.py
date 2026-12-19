"""Baseline vs. tree models: time-series CV, randomized hyper-parameter search, MLflow tracking."""

from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from ..config import ARTIFACTS, HORIZONS
from .features import FEATURES, latest_rows, load_features, split_train_test
from .metrics import all_metrics

log = logging.getLogger(__name__)

SEARCH_SPACES = {
    "rf": (
        lambda: RandomForestRegressor(random_state=0, n_jobs=-1),
        {"n_estimators": [60, 100, 150], "max_depth": [6, 10, 14], "min_samples_leaf": [3, 5, 10]},
    ),
    "hgb": (
        lambda: HistGradientBoostingRegressor(loss="poisson", random_state=0),
        {
            "max_iter": [100, 200, 400],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [3, 5, 8, None],
            "min_samples_leaf": [10, 20, 40],
            "l2_regularization": [0.0, 0.1, 1.0],
        },
    ),
}
try:  # optional extra
    from lightgbm import LGBMRegressor

    SEARCH_SPACES["lgbm"] = (
        lambda: LGBMRegressor(objective="poisson", random_state=0, verbose=-1),
        {
            "n_estimators": [150, 300, 500],
            "learning_rate": [0.03, 0.05, 0.1],
            "num_leaves": [15, 31, 63],
            "min_child_samples": [10, 20, 40],
        },
    )
except Exception:
    pass


def tune(kind: str, X: pd.DataFrame, y: pd.Series, n_iter: int = 6, cv_splits: int = 3):
    """X must already be sorted by time so TimeSeriesSplit never trains on the future."""
    make, space = SEARCH_SPACES[kind]
    search = RandomizedSearchCV(
        make(),
        space,
        n_iter=n_iter,
        cv=TimeSeriesSplit(cv_splits),
        scoring="neg_mean_absolute_error",
        random_state=0,
        n_jobs=1,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, -search.best_score_


def _mlflow():
    try:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{(ARTIFACTS / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("retailiq-forecast")
        return mlflow
    except Exception:
        return None


def train_all(
    conn, horizons=HORIZONS, test_weeks: int = 12, kinds=None, n_iter: int = 6, use_mlflow: bool = True
) -> dict:
    kinds = kinds or [k for k in ("rf", "hgb", "lgbm") if k in SEARCH_SPACES]
    mlf = _mlflow() if use_mlflow else None
    report: dict = {}
    for h in horizons:
        df = load_features(conn, h)
        train, test = split_train_test(df, h, test_weeks)
        train = train.sort_values("week_start")
        results = {"naive_last_week": all_metrics(test["target"], test["lag_0"])}
        fitted = {}
        for kind in kinds:
            model, params, cv_mae = tune(kind, train[FEATURES], train["target"], n_iter=n_iter)
            m = all_metrics(test["target"], np.clip(model.predict(test[FEATURES]), 0, None))
            m["cv_mae"] = cv_mae
            results[kind] = m
            fitted[kind] = (model, params)
            if mlf:
                with mlf.start_run(run_name=f"{kind}_h{h}"):
                    mlf.log_params({"horizon": h, "model": kind, **{k: str(v) for k, v in params.items()}})
                    mlf.log_metrics({k: v for k, v in m.items()})
        best = min(fitted, key=lambda k: results[k]["wape"])
        # refit the winner on all labelled history before serving
        labeled = df.dropna(subset=["target", "lag_8"]).sort_values("week_start")
        final = SEARCH_SPACES[best][0]().set_params(**fitted[best][1])
        final.fit(labeled[FEATURES], labeled["target"])
        joblib.dump({"model": final, "kind": best}, ARTIFACTS / f"model_h{h}.joblib")
        base_wape = results["naive_last_week"]["wape"]
        report[h] = {
            "best": best,
            "metrics": results,
            "wape_improvement_vs_naive": 1 - results[best]["wape"] / base_wape,
        }
    (ARTIFACTS / "forecast_metrics.json").write_text(json.dumps(report, indent=2))
    return report


def predict_next(conn, horizons=HORIZONS) -> pd.DataFrame:
    """Forecast each product's demand for the next `horizons` weeks and store it in SQL."""
    rows = []
    for h in horizons:
        bundle = joblib.load(ARTIFACTS / f"model_h{h}.joblib")
        last = latest_rows(load_features(conn, h))
        pred = np.clip(bundle["model"].predict(last[FEATURES]), 0, None)
        wk = (last["week_start"] + pd.to_timedelta(h, unit="W")).dt.strftime("%Y-%m-%d")
        rows.append(
            pd.DataFrame(
                {
                    "product_id": last["product_id"].values,
                    "horizon": h,
                    "week_start": wk.values,
                    "predicted_units": pred,
                    "model": bundle["kind"],
                }
            )
        )
    out = pd.concat(rows, ignore_index=True)
    conn.execute("DELETE FROM forecasts")
    out.to_sql("forecasts", conn, if_exists="append", index=False)
    conn.commit()
    return out
