# Limitations

This prototype is intentionally small. The following limitations are
inherent to its design and should be kept in mind when reading any of the
results.

## Data

- **Single synthetic series.** All findings come from one data-generating
  process. The relative ordering of pooling strategies could change on
  series with weaker seasonality, longer memory, or stronger exogenous
  signals.
- **Stationary in expectation.** The synthetic series has no regime
  changes, no covariate shift between train and test, and no structural
  breaks. Real demand series often have all three.
- **No multi-series structure.** Real product demand is often modeled
  jointly across many SKUs/stores, with hierarchical or grouped
  structure. This prototype is single-series only.
- **No missing data, no zeros, no censoring.** Real demand often has
  stockouts and zero-inflation that materially affect both training and
  evaluation.

## Model

- **Tiny encoder.** The per-timestep embedding is a single linear layer
  followed by `tanh`. A more expressive encoder (a GRU, a temporal
  convolution, or a small transformer block) would give the attention
  layer more useful per-timestep representations to attend over and could
  change the conclusion.
- **One attention head.** The "learned" variant uses a single learned
  query vector. Multi-head attention is not explored here.
- **NumPy implementation, not optimized.** The backward pass is correct
  but not fast. Scaling this code up by an order of magnitude in either
  data size or hidden dimension would require switching to a real deep
  learning framework.

## Experimental design

- **Single random seed.** All numbers in the README are from `SEED = 42`.
  Running across multiple seeds with reported mean ± std would give a
  much more honest read on the differences between pooling strategies,
  some of which are within the noise floor of typical seed-to-seed
  variation.
- **No hyperparameter search.** Learning rate, batch size, hidden
  dimension, and number of epochs are fixed at reasonable defaults.
  In particular, "mean" and "learned" pooling might benefit
  disproportionately from longer training or a smaller learning rate;
  we did not check.
- **Direct multi-horizon only.** Iterative (recursive) and seq2seq
  multi-horizon strategies are not compared.

## Metrics

- **Threshold-free metrics only.** All metrics are point-forecast
  metrics. Probabilistic forecasting (quantile loss, CRPS) is not
  evaluated, even though calibrated uncertainty matters for downstream
  inventory decisions.
- **Symmetric loss assumed.** sMAPE penalizes over- and under-forecasting
  symmetrically, which is rarely the right loss for actual inventory
  problems.

## Scope

- **Negative-leaning result.** On this synthetic data, attention pooling
  does not beat a "last hidden state" control, and neither beats a ridge
  baseline. This is a real observation worth knowing about, but it is
  *not* evidence that attention pooling is generally a bad idea — only
  that, in this controlled setting with a small encoder, it does not
  provide a free lunch.
