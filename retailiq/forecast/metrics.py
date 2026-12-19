import numpy as np


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def wape(y, p):
    """Weighted absolute % error. Preferred over MAPE because weekly unit sales contain zeros."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / max(y.sum(), 1e-9))


def smape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = np.abs(y) + np.abs(p)
    return float(np.mean(np.where(d == 0, 0, 2 * np.abs(y - p) / np.where(d == 0, 1, d))))


def all_metrics(y, p) -> dict:
    return {"mae": mae(y, p), "rmse": rmse(y, p), "wape": wape(y, p), "smape": smape(y, p)}
