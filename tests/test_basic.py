"""
Lightweight smoke tests. Verify shapes, that the model trains for a few
epochs without error, and that all three pooling modes produce finite
predictions.

Run with:
    pytest tests/
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_generator import DataConfig, generate_demand_series
from src.preprocessing import WindowConfig, make_windows
from src.baseline import SeasonalNaiveBaseline, RidgeDirectBaseline
from src.model import AttentionPooledForecaster, ModelConfig
from src.evaluation import aggregate_metrics, per_horizon_metrics, degradation_slope


def _tiny_data():
    df = generate_demand_series(DataConfig(n_days=300, seed=0))
    win = make_windows(df, WindowConfig(lookback=14, horizon=4))
    return win


def test_data_generator_shape_and_range():
    df = generate_demand_series(DataConfig(n_days=200, seed=0))
    assert len(df) == 200
    assert {"demand", "promo", "day_of_week", "day_of_year"}.issubset(df.columns)
    assert df["demand"].min() >= 0
    assert df["promo"].isin([0.0, 1.0]).all()


def test_window_shapes():
    win = _tiny_data()
    assert win["X_train"].ndim == 3
    assert win["X_train"].shape[1] == win["lookback"]
    assert win["y_train"].shape[1] == win["horizon"]
    assert win["X_train"].shape[0] > 0
    assert win["X_val"].shape[0] > 0
    assert win["X_test"].shape[0] > 0


def test_baselines_run_and_produce_finite_predictions():
    win = _tiny_data()
    for cls in (SeasonalNaiveBaseline, RidgeDirectBaseline):
        m = cls()
        if cls is SeasonalNaiveBaseline:
            m = SeasonalNaiveBaseline(season=7)
        m.fit(win["X_train"], win["y_train"])
        p = m.predict(win["X_test"])
        assert p.shape == win["y_test"].shape
        assert np.isfinite(p).all()


def test_all_pooling_modes_train_and_predict():
    win = _tiny_data()
    for mode in ["last", "mean", "learned"]:
        cfg = ModelConfig(
            n_features=win["X_train"].shape[2],
            hidden_dim=8,
            horizon=win["horizon"],
            pooling=mode,
            seed=0,
        )
        model = AttentionPooledForecaster(cfg)
        model.fit(
            win["X_train"], win["y_train"],
            epochs=3, batch_size=32, lr=5e-3,
        )
        p = model.predict(win["X_test"])
        assert p.shape == win["y_test"].shape
        assert np.isfinite(p).all()
        # train loss should not increase by orders of magnitude across the run
        h = model.history_["train_mse"]
        assert h[-1] < h[0] * 5.0, f"loss exploded for mode={mode}: {h}"


def test_learned_attention_weights_form_distribution():
    win = _tiny_data()
    cfg = ModelConfig(
        n_features=win["X_train"].shape[2],
        hidden_dim=8,
        horizon=win["horizon"],
        pooling="learned",
        seed=0,
    )
    model = AttentionPooledForecaster(cfg).fit(
        win["X_train"], win["y_train"], epochs=2, batch_size=32, lr=5e-3,
    )
    a = model.attention_weights(win["X_test"])
    assert a.shape == (win["X_test"].shape[0], win["lookback"])
    sums = a.sum(axis=-1)
    assert np.allclose(sums, 1.0, atol=1e-6)
    assert (a >= 0).all()


def test_metrics_basic_properties():
    y_true = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
    y_pred = y_true.copy()
    agg = aggregate_metrics(y_true, y_pred)
    assert agg["mae"] == 0.0 and agg["rmse"] == 0.0
    pph = per_horizon_metrics(y_true, y_pred + 1.0)
    assert np.allclose(pph["mae_per_h"], 1.0)
    slope = degradation_slope(np.array([1.0, 2.0, 3.0, 4.0]))
    assert abs(slope - 1.0) < 1e-9
