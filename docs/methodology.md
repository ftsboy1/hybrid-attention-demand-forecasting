# Methodology

This document describes the experimental setup in enough detail to
reproduce the prototype and to defend each design choice.

## 1. Data-generating process

We generate a single daily demand series of length `n_days = 1000` with
the following components (see `src/data_generator.py`):

- **Trend.** `base_level + trend_per_day * t`. Linear, deterministic.
- **Weekly seasonality.** `weekly_amp * sin(2π · day_of_week / 7)`.
- **Yearly seasonality.** `yearly_amp * sin(2π · day_of_year / 365)`.
- **Promotions.** Bernoulli(0.08) per day. On promo days, demand gets a
  lift of `promo_lift`; the lift is amplified by 60% on weekends. This
  is the only nonlinear component (a feature × calendar interaction).
- **Noise.** AR(1) with `phi = 0.4` and Gaussian innovations of standard
  deviation `noise_std = 4.0`.

Demand is clipped to be nonnegative.

The exogenous features available to the model are the promo flag,
day-of-week, and day-of-year (the model is asked to learn the cyclical
encodings itself rather than being handed sin/cos transforms — that keeps
the comparison between pooling strategies cleaner, since none of them
benefit from a precomputed seasonal feature).

## 2. Supervised reformulation

We use a sliding-window setup with **lookback `L = 28`** and
**horizon `H = 7`**, producing input/target pairs

- `X` of shape `(L, F)` where `F = 4` (demand, promo, day-of-week, day-of-year);
- `y` of shape `(H,)` containing the next 7 days of demand.

The split is chronological (no shuffling): the first 70% of days form the
training region, the next 15% are validation, and the final 15% are test.
Sliding windows are constructed independently within each region, so no
window crosses a region boundary.

Standardization (mean and std of each feature, plus mean/std of demand) is
fit on the **training** region only, then applied to all three regions.
All neural training and evaluation happen in standardized space; metrics
are reported in original demand units after inverse-transforming.

## 3. Baselines

- **SeasonalNaive.** `y_hat[t+h] = demand[t+h-7]`. Reads the last seven
  days of demand off the lookback window. A strong reference for any
  series with weekly seasonality.
- **RidgeDirect.** Direct multi-horizon strategy: one `Ridge(alpha=1.0)`
  regressor per horizon step, trained on the flattened lookback window
  `(L · F)`-dimensional vector. This baseline has full access to all
  lookback features, no pooling required, so it serves as a strong
  classical reference that bounds how much the temporal-pooling models
  could in principle achieve.

## 4. The attention-pooled forecaster

Implemented in `src/model.py` with NumPy and a hand-derived backward pass
(no deep-learning framework dependency). Architecture:

- **Per-timestep embedding**:  `H_t = tanh(X_t · W_e + b_e)`,
  where `H_t ∈ R^D` with `D = 32`.
- **Pooling** (the experimental variable):
  - `"last"`: `c = H_{L-1}`. No attention. Acts as a control condition.
  - `"mean"`: `c = (1/L) Σ_t H_t`. Uniform attention.
  - `"learned"`: `a_t = softmax((q · H_t) / √D)`, `c = Σ_t a_t · H_t`.
    Standard scaled-dot-product attention with a single learned query.
- **Multi-horizon head**: `y_hat = c · W_o + b_o`, where `y_hat ∈ R^H`.

### Why this architecture

The architecture is deliberately small. The point of the prototype is to
isolate one design choice — the pooling strategy — not to chase a
state-of-the-art number. Keeping the encoder simple (a single linear+tanh
layer) means the only meaningful difference between the three model
variants is the pooling layer. If we used a strong recurrent encoder, the
pooling layer's contribution would be partly absorbed by the encoder, and
the comparison would be muddier.

### Optimization

- Loss: mean squared error in standardized target space.
- Optimizer: Adam (`lr = 5e-3`, `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-8`).
- Batch size: 64.
- Epochs: 40.
- Random seed: fixed at 42 (and shared across all three pooling variants
  so initial parameters of the shared modules are identical).

## 5. Evaluation

For each model we compute, on the test set, in original demand units:

- **MAE**, **RMSE**, **sMAPE** — overall (averaged across all horizons
  and samples).
- **MAE_per_h, RMSE_per_h, sMAPE_per_h** — per horizon.
- **rmse_slope** — the slope of a linear regression of per-horizon RMSE
  against horizon index `h ∈ {1, ..., H}`. This single number summarises
  how quickly the model degrades as horizon grows. A larger positive slope
  means faster degradation; a slope near zero means flat error growth.

We also save per-sample attention weights for the `learned` model so the
attention layer can be inspected qualitatively (heatmap and mean profile
over the lookback).

## 6. Reproducibility

A single seed (`SEED = 42`) is used everywhere — data generation, model
initialization, and the Adam shuffling RNG. The full pipeline is wrapped
in `experiments/run_experiment.py`, which writes:

- `outputs/results.csv` — the metrics table.
- `outputs/per_horizon_rmse.png` — per-horizon RMSE for all five models.
- `outputs/forecast_example.png` — predictions vs. actuals for one test
  sample.
- `outputs/learned_attention_heatmap.png` — per-sample attention weights.
- `outputs/learned_attention_profile.png` — mean attention weight by
  lookback step.

The whole experiment runs in roughly ten seconds on a normal laptop.
