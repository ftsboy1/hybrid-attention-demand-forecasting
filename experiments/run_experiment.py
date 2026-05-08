"""
Reproducible end-to-end experiment.

Pipeline
--------
1. Generate a synthetic daily demand series (data_generator).
2. Build sliding-window train/val/test splits (preprocessing).
3. Fit two baselines (seasonal-naive, ridge) and three attention-pooled
   forecaster variants ("last", "mean", "learned").
4. Evaluate all five models on the test set using MAE / RMSE / sMAPE,
   both aggregate and per-horizon, and compute a horizon-degradation slope.
5. Write a metrics table to outputs/results.csv and four figures to outputs/.

Run from the repository root:

    python experiments/run_experiment.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

# Make `src` importable when this script is run directly.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_generator import DataConfig, generate_demand_series
from src.preprocessing import WindowConfig, make_windows, inverse_target
from src.baseline import SeasonalNaiveBaseline, RidgeDirectBaseline
from src.model import AttentionPooledForecaster, ModelConfig
from src.evaluation import (
    aggregate_metrics,
    per_horizon_metrics,
    degradation_slope,
)
from src.visualization import (
    plot_per_horizon_metric,
    plot_forecast_example,
    plot_attention_heatmap,
    plot_attention_mean_profile,
)


SEED = 42
OUT_DIR = os.path.join(ROOT, "outputs")


def _to_demand(y_scaled, target_mean, target_std):
    return inverse_target(y_scaled, target_mean, target_std)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    np.random.seed(SEED)

    print("Generating synthetic demand series...")
    df = generate_demand_series(DataConfig(seed=SEED))
    print(f"  n_days={len(df)}, mean demand={df['demand'].mean():.2f}")

    print("Building sliding-window splits...")
    win = make_windows(df, WindowConfig(lookback=28, horizon=7))
    X_tr, y_tr = win["X_train"], win["y_train"]
    X_va, y_va = win["X_val"], win["y_val"]
    X_te, y_te = win["X_test"], win["y_test"]
    print(
        f"  train={X_tr.shape}, val={X_va.shape}, test={X_te.shape}, "
        f"horizon={win['horizon']}"
    )

    target_mean, target_std = win["target_mean"], win["target_std"]
    y_te_demand = _to_demand(y_te, target_mean, target_std)

    results = []           # rows: dicts of aggregate metrics
    per_h_rmse = {}        # for the per-horizon plot

    # ---------------------------------------------------------- baselines
    print("\nFitting seasonal-naive baseline...")
    sn = SeasonalNaiveBaseline(season=7).fit(X_tr, y_tr)
    pred_sn = _to_demand(sn.predict(X_te), target_mean, target_std)
    agg = aggregate_metrics(y_te_demand, pred_sn)
    pph = per_horizon_metrics(y_te_demand, pred_sn)
    slope = degradation_slope(pph["rmse_per_h"])
    results.append({"model": "SeasonalNaive", **agg, "rmse_slope": slope})
    per_h_rmse["SeasonalNaive"] = pph["rmse_per_h"]
    sample_preds = {"SeasonalNaive": pred_sn}

    print("Fitting ridge direct multi-horizon baseline...")
    rg = RidgeDirectBaseline(alpha=1.0).fit(X_tr, y_tr)
    pred_rg = _to_demand(rg.predict(X_te), target_mean, target_std)
    agg = aggregate_metrics(y_te_demand, pred_rg)
    pph = per_horizon_metrics(y_te_demand, pred_rg)
    slope = degradation_slope(pph["rmse_per_h"])
    results.append({"model": "RidgeDirect", **agg, "rmse_slope": slope})
    per_h_rmse["RidgeDirect"] = pph["rmse_per_h"]
    sample_preds["RidgeDirect"] = pred_rg

    # ------------------------------------------------- attention-pooled MLP
    pooling_modes = ["last", "mean", "learned"]
    learned_attn = None

    for mode in pooling_modes:
        print(f"\nTraining AttentionPooled[{mode}]...")
        t0 = time.time()
        cfg = ModelConfig(
            n_features=X_tr.shape[2],
            hidden_dim=32,
            horizon=win["horizon"],
            pooling=mode,
            seed=SEED,
        )
        model = AttentionPooledForecaster(cfg)
        model.fit(
            X_tr, y_tr,
            X_val=X_va, y_val=y_va,
            epochs=40, batch_size=64, lr=5e-3,
            verbose=False,
        )
        elapsed = time.time() - t0
        pred = _to_demand(model.predict(X_te), target_mean, target_std)
        agg = aggregate_metrics(y_te_demand, pred)
        pph = per_horizon_metrics(y_te_demand, pred)
        slope = degradation_slope(pph["rmse_per_h"])
        name = f"AttnPooled[{mode}]"
        results.append({"model": name, **agg, "rmse_slope": slope})
        per_h_rmse[name] = pph["rmse_per_h"]
        sample_preds[name] = pred
        print(f"  trained in {elapsed:.1f}s, test RMSE={agg['rmse']:.3f}")

        if mode == "learned":
            learned_attn = model.attention_weights(X_te)

    # ------------------------------------------------------------- output
    res_df = pd.DataFrame(results)
    res_df = res_df[["model", "mae", "rmse", "smape", "rmse_slope"]]
    res_df = res_df.round(4)
    csv_path = os.path.join(OUT_DIR, "results.csv")
    res_df.to_csv(csv_path, index=False)

    print("\n=========================  RESULTS  =========================")
    print(res_df.to_string(index=False))
    print(f"\nResults written to {csv_path}")

    # Figures
    plot_per_horizon_metric(
        per_h_rmse, "rmse_per_h",
        out_path=os.path.join(OUT_DIR, "per_horizon_rmse.png"),
        title="Per-horizon test RMSE",
        ylabel="RMSE (demand units)",
    )

    sample_idx = min(20, len(y_te_demand) - 1)
    plot_forecast_example(
        y_te_demand, sample_preds, sample_idx=sample_idx,
        out_path=os.path.join(OUT_DIR, "forecast_example.png"),
    )

    if learned_attn is not None:
        plot_attention_heatmap(
            learned_attn,
            out_path=os.path.join(OUT_DIR, "learned_attention_heatmap.png"),
        )
        plot_attention_mean_profile(
            learned_attn.mean(axis=0),
            out_path=os.path.join(OUT_DIR, "learned_attention_profile.png"),
        )

    print(f"Figures written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
