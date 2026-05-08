"""
Synthetic demand time series generator.

Produces multivariate demand series with:
  - a long-term trend
  - weekly + yearly seasonality
  - one or two exogenous "promotion" indicators
  - autoregressive noise

This is intentionally simple but non-trivial: the true generating process
contains both linear (trend) and nonlinear (seasonality * promo interaction)
components, so a linear baseline is meaningfully outperformed by a model
that can capture interactions, but only if it uses the temporal context
well.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DataConfig:
    n_days: int = 1000
    seed: int = 42
    base_level: float = 100.0
    trend_per_day: float = 0.02
    weekly_amp: float = 12.0
    yearly_amp: float = 20.0
    promo_lift: float = 25.0
    promo_rate: float = 0.08          # ~8% of days have a promo
    ar_phi: float = 0.4               # AR(1) noise coefficient
    noise_std: float = 4.0


def generate_demand_series(cfg: DataConfig | None = None) -> pd.DataFrame:
    """Generate a synthetic daily demand series.

    Returns a DataFrame indexed by day with columns:
        demand, promo, day_of_week, day_of_year
    """
    cfg = cfg or DataConfig()
    rng = np.random.default_rng(cfg.seed)

    t = np.arange(cfg.n_days)
    dow = t % 7
    doy = t % 365

    trend = cfg.base_level + cfg.trend_per_day * t
    weekly = cfg.weekly_amp * np.sin(2 * np.pi * dow / 7)
    yearly = cfg.yearly_amp * np.sin(2 * np.pi * doy / 365)

    promo = (rng.random(cfg.n_days) < cfg.promo_rate).astype(float)
    # nonlinear interaction: promos are more effective on weekends
    weekend = (dow >= 5).astype(float)
    promo_effect = cfg.promo_lift * promo * (1.0 + 0.6 * weekend)

    # AR(1) noise
    eps = rng.normal(0.0, cfg.noise_std, size=cfg.n_days)
    noise = np.zeros(cfg.n_days)
    for i in range(1, cfg.n_days):
        noise[i] = cfg.ar_phi * noise[i - 1] + eps[i]

    demand = trend + weekly + yearly + promo_effect + noise
    demand = np.clip(demand, a_min=0.0, a_max=None)

    return pd.DataFrame(
        {
            "demand": demand,
            "promo": promo,
            "day_of_week": dow,
            "day_of_year": doy,
        }
    )


if __name__ == "__main__":
    df = generate_demand_series()
    print(df.head())
    print(f"n={len(df)}, mean demand={df['demand'].mean():.2f}, "
          f"promo days={int(df['promo'].sum())}")
