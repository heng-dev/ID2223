"""Metrics shared by all models."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from sl_delay import config


def point_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))), "bias": float(np.mean(e))}


def interval_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    return {"coverage_80": float(np.mean((y >= lo) & (y <= hi))), "interval_width": float(np.mean(hi - lo))}


def threshold_metrics(y: np.ndarray, score: np.ndarray, threshold: float = config.DELAY_THRESHOLD_S) -> dict:
    """Late = delay > DELAY_THRESHOLD_S. score is a predicted delay (threshold = DELAY_THRESHOLD_S)
    or a probability (threshold = 0.5); ROC-AUC only needs it to rank cases."""
    truth = (y > config.DELAY_THRESHOLD_S).astype(int)
    if truth.min() == truth.max():
        return {}
    return {"roc_auc": float(roc_auc_score(truth, score)),
            "f1": float(f1_score(truth, (score > threshold).astype(int)))}


def by_group(df: pd.DataFrame, y: str, p: str, group: str) -> pd.DataFrame:
    return (df.assign(_ae=(df[p] - df[y]).abs())
              .groupby(group, observed=True)._ae.agg(mae="mean", n="size").round(1))


def prob_exceed(q10: np.ndarray, q50: np.ndarray, q90: np.ndarray,
                threshold: float = config.DELAY_THRESHOLD_S) -> np.ndarray:
    """P(delay > threshold) from three predicted quantiles, using a piecewise-linear CDF through
    (q10, 0.1), (q50, 0.5), (q90, 0.9), extended linearly beyond the outer quantiles."""
    q10, q50, q90 = (np.asarray(x, dtype=float) for x in (q10, q50, q90))
    lo_slope = 0.4 / np.maximum(q50 - q10, 1.0)
    hi_slope = 0.4 / np.maximum(q90 - q50, 1.0)
    t = threshold
    cdf = np.where(t <= q50, 0.5 - (q50 - t) * lo_slope, 0.5 + (t - q50) * hi_slope)
    return 1.0 - np.clip(cdf, 0.0, 1.0)
