"""Leakage-safe time-series feature engineering: lags, rolling stats, calendar features."""
from __future__ import annotations
import numpy as np


def build_features(y: np.ndarray, lags=(1, 2, 7), windows=(3, 7)) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Rows align to target y[t]; every feature uses only values strictly before t."""
    y = np.asarray(y, dtype=float)
    if min(lags) < 1 or min(windows) < 2:
        raise ValueError("lags >= 1, windows >= 2")
    m = max(max(lags), max(windows))
    cols, names = [], []
    for l in lags:
        cols.append(y[m - l:len(y) - l]); names.append(f"lag_{l}")
    for w in windows:
        # rolling mean/std over the w points ending at t-1
        rm = np.array([y[t - w:t].mean() for t in range(m, len(y))])
        rs = np.array([y[t - w:t].std() for t in range(m, len(y))])
        cols += [rm, rs]; names += [f"roll_mean_{w}", f"roll_std_{w}"]
    return np.column_stack(cols), y[m:], names


def calendar_features(n: int, start_dow: int = 0, period: int = 7) -> tuple[np.ndarray, list[str]]:
    """Day-of-week one-hot for a daily series of length n. start_dow: weekday of index 0."""
    dow = (np.arange(n) + start_dow) % period
    X = np.zeros((n, period - 1))
    for d in range(period - 1):
        X[dow == d + 1, d] = 1.0
    return X, [f"dow_{d+1}" for d in range(period - 1)]


def leakage_report(y: np.ndarray, X: np.ndarray, names: list[str]) -> list[dict]:
    """Flag any feature whose correlation with same-step y is 1.0 (a copy of the target)."""
    out = []
    for j, name in enumerate(names):
        c = np.corrcoef(X[:, j], y)[0, 1]
        out.append({"feature": name, "corr": round(float(c), 4), "suspicious": bool(abs(c) > 0.999)})
    return out
