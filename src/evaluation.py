"""
Evaluation metrics for multi-horizon forecasting.

All metrics operate in the original (unscaled) demand space, so callers
should inverse-transform the standardized predictions and targets first.
"""
from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray, axis=None) -> np.ndarray:
    return np.abs(y_true - y_pred).mean(axis=axis)


def rmse(y_true: np.ndarray, y_pred: np.ndarray, axis=None) -> np.ndarray:
    return np.sqrt(((y_true - y_pred) ** 2).mean(axis=axis))


def smape(y_true: np.ndarray, y_pred: np.ndarray, axis=None, eps: float = 1e-6):
    """Symmetric MAPE in percent. Robust to zeros via eps in the denominator."""
    num = 2.0 * np.abs(y_pred - y_true)
    den = np.abs(y_true) + np.abs(y_pred) + eps
    return 100.0 * (num / den).mean(axis=axis)


def per_horizon_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return per-horizon MAE, RMSE, sMAPE arrays of shape (H,)."""
    assert y_true.shape == y_pred.shape, (y_true.shape, y_pred.shape)
    return {
        "mae_per_h": mae(y_true, y_pred, axis=0),
        "rmse_per_h": rmse(y_true, y_pred, axis=0),
        "smape_per_h": smape(y_true, y_pred, axis=0),
    }


def aggregate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return overall MAE, RMSE, sMAPE (averaged across all horizons)."""
    return {
        "mae": float(mae(y_true, y_pred)),
        "rmse": float(rmse(y_true, y_pred)),
        "smape": float(smape(y_true, y_pred)),
    }


def degradation_slope(metric_per_h: np.ndarray) -> float:
    """Linear-regression slope of a per-horizon metric vs. horizon index.

    A larger slope means the model degrades more quickly with horizon.
    """
    h = np.arange(len(metric_per_h), dtype=float)
    h_c = h - h.mean()
    m_c = metric_per_h - metric_per_h.mean()
    denom = (h_c * h_c).sum()
    if denom == 0:
        return 0.0
    return float((h_c * m_c).sum() / denom)
