"""
Preprocessing: turn the raw daily demand DataFrame into supervised
sliding-window samples for multi-step forecasting.

Each sample is:
    X: (lookback, n_features)  -- past lookback days of features
    y: (horizon,)              -- next horizon days of demand

Splits are chronological: train | val | test, with no shuffling. Scalers
are fit on train only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURE_COLS = ["demand", "promo", "day_of_week", "day_of_year"]


@dataclass
class WindowConfig:
    lookback: int = 28
    horizon: int = 7
    train_frac: float = 0.7
    val_frac: float = 0.15  # test_frac = 1 - train_frac - val_frac


def _standardize_fit(values: np.ndarray):
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _standardize_apply(values: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return (values - mean) / std


def make_windows(
    df: pd.DataFrame, cfg: WindowConfig | None = None
) -> dict:
    """Create train/val/test sliding-window arrays.

    Returns a dict with keys:
        X_train, y_train, X_val, y_val, X_test, y_test,
        feat_mean, feat_std, target_mean, target_std
    """
    cfg = cfg or WindowConfig()
    n = len(df)

    n_train = int(n * cfg.train_frac)
    n_val = int(n * cfg.val_frac)
    # boundaries are on the raw timeline
    train_end = n_train
    val_end = n_train + n_val

    feats = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    target = df["demand"].to_numpy(dtype=np.float32)

    # Fit scalers on training portion only
    feat_mean, feat_std = _standardize_fit(feats[:train_end])
    target_mean = target[:train_end].mean()
    target_std = target[:train_end].std() or 1.0

    feats_s = _standardize_apply(feats, feat_mean, feat_std)
    target_s = (target - target_mean) / target_std

    L, H = cfg.lookback, cfg.horizon

    def windows_in_range(start: int, end: int):
        # produce windows whose input ends before `end` and whose
        # forecast ends at or before `end`
        Xs, ys = [], []
        # last valid t (start of forecast) is end - H, so input ends at t-1,
        # i.e. input range is [t - L, t)
        for t in range(max(start, L), end - H + 1):
            Xs.append(feats_s[t - L : t])
            ys.append(target_s[t : t + H])
        if not Xs:
            return (
                np.zeros((0, L, feats_s.shape[1]), dtype=np.float32),
                np.zeros((0, H), dtype=np.float32),
            )
        return np.stack(Xs).astype(np.float32), np.stack(ys).astype(np.float32)

    X_train, y_train = windows_in_range(0, train_end)
    X_val, y_val = windows_in_range(train_end, val_end)
    X_test, y_test = windows_in_range(val_end, n)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "target_mean": float(target_mean),
        "target_std": float(target_std),
        "feature_cols": FEATURE_COLS,
        "lookback": L,
        "horizon": H,
    }


def inverse_target(y_scaled: np.ndarray, target_mean: float, target_std: float):
    """Invert the standardization applied to the demand target."""
    return y_scaled * target_std + target_mean
