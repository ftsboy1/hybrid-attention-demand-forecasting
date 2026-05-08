"""
Plotting helpers. Uses a non-interactive matplotlib backend so the
experiment can run on a headless machine.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_per_horizon_metric(
    metric_dict: dict,
    metric_key: str,
    out_path: str,
    title: str,
    ylabel: str,
):
    """metric_dict: {model_name: per_horizon_array}"""
    _ensure_dir(os.path.dirname(out_path) or ".")
    plt.figure(figsize=(7, 4.2))
    for name, arr in metric_dict.items():
        h = np.arange(1, len(arr) + 1)
        plt.plot(h, arr, marker="o", label=name)
    plt.xlabel("Forecast horizon (days ahead)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_forecast_example(
    y_true: np.ndarray,
    preds: dict,
    sample_idx: int,
    out_path: str,
):
    """Plot a single test sample's true vs. predicted trajectories."""
    _ensure_dir(os.path.dirname(out_path) or ".")
    plt.figure(figsize=(7, 4.2))
    H = y_true.shape[1]
    h = np.arange(1, H + 1)
    plt.plot(h, y_true[sample_idx], marker="o", label="actual", color="black", linewidth=2)
    for name, p in preds.items():
        plt.plot(h, p[sample_idx], marker="x", linestyle="--", label=name)
    plt.xlabel("Forecast horizon (days ahead)")
    plt.ylabel("Demand")
    plt.title(f"Forecast vs. actual (test sample #{sample_idx})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_attention_heatmap(
    attn: np.ndarray,
    out_path: str,
    title: str = "Learned attention weights over lookback (test set)",
    max_rows: int = 60,
):
    """attn: (n_samples, lookback). Plot as a heatmap."""
    _ensure_dir(os.path.dirname(out_path) or ".")
    a = attn[:max_rows]
    plt.figure(figsize=(7, 4.5))
    plt.imshow(a, aspect="auto", origin="lower", cmap="viridis")
    plt.colorbar(label="attention weight")
    plt.xlabel("Lookback step (oldest -> newest)")
    plt.ylabel("Test sample index")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_attention_mean_profile(
    attn_mean: np.ndarray,
    out_path: str,
    title: str = "Mean attention weight by lookback step (test set)",
):
    _ensure_dir(os.path.dirname(out_path) or ".")
    plt.figure(figsize=(7, 4.0))
    x = np.arange(1, len(attn_mean) + 1)
    plt.plot(x, attn_mean, marker="o")
    plt.xlabel("Lookback step (1 = oldest, L = most recent)")
    plt.ylabel("Mean attention weight")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
