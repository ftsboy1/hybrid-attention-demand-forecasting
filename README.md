# hybrid-attention-demand-forecasting

A small research prototype investigating **how attention pooling strategies
affect forecast-horizon degradation** in hybrid attention-based deep learning
models for time-series demand forecasting.

The repository implements a compact attention-pooled multi-horizon forecaster
**from scratch in NumPy** (with hand-derived backpropagation) so the
experimental contrast — which pooling strategy is used — is not confounded
by framework defaults. Three pooling strategies are compared against two
classical baselines on a synthetic daily demand series with weekly and
yearly seasonality and promotion effects.

## Project overview

Hybrid attention-based deep learning has become a common recipe for product
demand forecasting: a temporal encoder (RNN, conv, or simple feedforward)
produces per-timestep representations, and an attention layer pools them
into a single context vector that drives a multi-horizon head. The
literature spends most of its energy on the encoder. The pooling layer is
typically picked by default — usually a learned-query softmax attention.

This prototype isolates the pooling layer as the experimental variable and
asks what it actually contributes.

## Research problem

> Under controlled synthetic demand data with strong weekly seasonality, do
> learned-query attention or mean-attention pooling strategies improve
> multi-horizon forecast accuracy and reduce horizon-degradation, compared
> with a "last hidden state" baseline that uses no attention at all?

The question is narrow on purpose. It is not "can attention forecast demand
well" — it is whether the *specific* design choice of pooling strategy
matters once the rest of the pipeline is held fixed.

## Why the topic matters

Most published hybrid-attention forecasting papers report aggregate metrics
on a single pooling strategy and leave the design choice unjustified.
Practitioners then inherit those defaults. If the choice of pooling
strategy meaningfully changes how forecast error grows with horizon — which
is what most downstream supply-chain decisions actually care about — that
is worth knowing as a clean empirical result, even on synthetic data.

## Repository structure

```
hybrid-attention-demand-forecasting/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── data_generator.py     # Synthetic demand series with seasonality + promos
│   ├── preprocessing.py      # Sliding-window train/val/test, scaling
│   ├── baseline.py           # Seasonal-naive + ridge direct baselines
│   ├── model.py              # Attention-pooled forecaster (NumPy + Adam)
│   ├── evaluation.py         # MAE/RMSE/sMAPE, per-horizon, degradation slope
│   └── visualization.py      # Per-horizon plots, attention diagnostics
├── experiments/
│   └── run_experiment.py     # Reproducible end-to-end pipeline
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

Tested on Python 3.10+.

```bash
git clone <this-repo>
cd hybrid-attention-demand-forecasting
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment (generates data, trains all five models, evaluates,
saves figures and a results CSV):

```bash
python experiments/run_experiment.py
```

Run the tests:

```bash
pytest tests/
```

The whole pipeline runs in well under 30 seconds on a normal laptop with
the default settings. All artifacts are written to `outputs/`.

## Methodology summary

1. **Synthetic data.** A 1000-day daily demand series with linear trend,
   weekly + yearly seasonality, an exogenous promo indicator with a
   nonlinear weekday/weekend interaction, and AR(1) noise. See
   `src/data_generator.py`.
2. **Preprocessing.** Chronological train/val/test split (70/15/15) over
   28-day-lookback, 7-day-horizon sliding windows. Scalers fit on train.
3. **Baselines.** (a) Seasonal-naive (`y[t+h] = y[t+h-7]`) and (b) ridge
   direct multi-horizon regression on flattened windows.
4. **Model.** A compact attention-pooled forecaster:
   - Per-timestep linear+tanh embedding to a 32-dim hidden space.
   - Pooling layer (the experimental variable) — one of `last`, `mean`,
     or `learned`-query scaled-dot-product attention.
   - Linear multi-horizon head producing 7 outputs.
   - Trained with Adam on MSE; backprop hand-derived in NumPy.
5. **Evaluation.** MAE, RMSE, sMAPE — both aggregate and per horizon — plus
   a horizon-degradation slope (linear regression of per-horizon RMSE
   against horizon index).

Full details in `docs/methodology.md`.

## Example output

A representative run with the default seed produces:

```
              model      MAE     RMSE    sMAPE   rmse_slope
      SeasonalNaive    7.26    11.61     6.23      +0.05
        RidgeDirect    5.70     8.43     4.97      +0.14
   AttnPooled[last]    6.17     9.43     5.38      -0.05
   AttnPooled[mean]    9.00    11.14     7.91      +0.03
AttnPooled[learned]    9.02    11.17     7.93      +0.03
```

The `outputs/` directory also contains:

- `per_horizon_rmse.png` — RMSE versus horizon for all five models.
- `forecast_example.png` — a single test sample's predictions.
- `learned_attention_heatmap.png` — per-sample attention weights.
- `learned_attention_profile.png` — mean attention weight by lookback step.

The high-level finding from this synthetic setup is that, when the temporal
encoder is small and the target signal is dominated by the most recent
timestep (as in heavily weekly-seasonal demand), **soft-attention pooling
strategies do not improve over a "last hidden state" baseline and can
substantially hurt accuracy** — they spread weight across the lookback and
dilute the most informative timestep. The classical ridge baseline, with
direct access to all flattened lookback features, wins outright.

This is a **negative-leaning result**, and that is part of the point of the
prototype: clean isolation of one design choice produces a clean empirical
observation, even if the observation is "the fancier method is not better
here." See `docs/research_positioning.md` for how to read this finding.

## Limitations

This is a controlled synthetic study with a single data-generating process,
a small encoder, and one random seed by default. The findings should be
read as illustrative of the experimental design, not as evidence about any
specific real product or category. See `docs/limitations.md` for the full
list.

## Future work

- Re-run on a public benchmark (e.g. M5 subsets, Rossmann store sales) to
  see whether the pooling-strategy ordering changes with real data.
- Replace the linear+tanh encoder with a small GRU encoder, which gives
  attention more to attend over.
- Add multi-seed runs and report mean ± std of per-horizon RMSE.
- Test a "last + attention residual" hybrid that might combine the
  recency bias of `last` pooling with the global context of `learned`.

## Disclaimer

This repository is a **research prototype**. It is intended to demonstrate
a focused experimental design and a clean from-scratch implementation of
one narrow research question. It is not production code and should not be
used to drive real demand or inventory decisions.
