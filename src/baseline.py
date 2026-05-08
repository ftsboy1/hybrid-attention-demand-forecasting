"""
Baseline: seasonal-naive + ridge-regression direct multi-horizon forecaster.

We use two baselines:
  1. SeasonalNaiveBaseline: y_hat[t+h] = y[t+h-7]  (weekly seasonal naive)
     -- a hard-to-beat reference for daily demand with weekly seasonality.
  2. RidgeDirectBaseline: a separate ridge regression per horizon step,
     using flattened lookback features. Direct multi-horizon strategy.

Both expose the same .predict(X) -> (n_samples, horizon) interface as the
neural model in `model.py`, so the experiment script can swap them in.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class SeasonalNaiveBaseline:
    """Predict y[t+h] = y[t+h-7] using the input window's demand channel."""

    def __init__(self, season: int = 7, demand_idx: int = 0):
        self.season = season
        self.demand_idx = demand_idx

    def fit(self, X, y):  # no-op
        self.horizon_ = y.shape[1]
        return self

    def predict(self, X):
        # X: (n, L, F). The most recent `season` demand values are the tail.
        n, L, _ = X.shape
        H = self.horizon_
        s = self.season
        last = X[:, -s:, self.demand_idx]  # (n, s)
        # for each horizon step h (0-indexed), pick last[:, h % s]
        idx = np.arange(H) % s
        return last[:, idx]


class RidgeDirectBaseline:
    """One ridge regressor per horizon step, fit on flattened windows."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.models_: list[Ridge] = []

    def fit(self, X, y):
        n, L, F = X.shape
        H = y.shape[1]
        X_flat = X.reshape(n, L * F)
        self.models_ = []
        for h in range(H):
            m = Ridge(alpha=self.alpha)
            m.fit(X_flat, y[:, h])
            self.models_.append(m)
        self.horizon_ = H
        return self

    def predict(self, X):
        n, L, F = X.shape
        X_flat = X.reshape(n, L * F)
        preds = np.stack([m.predict(X_flat) for m in self.models_], axis=1)
        return preds
