# Research positioning

## How this prototype relates to the broader research field

Hybrid attention-based deep learning is a recurring theme in recent
time-series forecasting research, particularly in product demand and
supply-chain contexts. Published work in this area typically presents an
end-to-end architecture and reports aggregate forecast metrics, with the
attention mechanism justified by its general usefulness rather than by a
controlled comparison of pooling strategies on the specific problem at
hand.

This prototype takes the opposite framing: rather than proposing a new
architecture, it isolates one design choice that is usually treated as a
default and asks whether it actually contributes. The pooling layer — how
per-timestep representations are aggregated into a single context vector
that drives the multi-horizon head — is the experimental variable.
Everything else is held fixed.

The narrow research question is therefore complementary to architecture-
focused work: where most papers ask "is our hybrid attention model
better than the previous one," this asks "given a hybrid attention model,
does the pooling choice within it matter, and in what direction." The
methodological move is small but specific, and the experiment is
designed so that a single negative-leaning result (the soft-attention
variants do not beat a "last hidden state" control on heavily
weekly-seasonal data) is a clean observation rather than a confound.

## Practical relevance of the problem

Multi-horizon forecast error grows with horizon, and most decisions that
consume forecasts — inventory targets, replenishment timing, capacity
planning — care more about the *shape* of that error growth than about
the average. A model that is excellent at one-step-ahead but degrades
quickly is operationally different from a model that is mediocre at
one-step-ahead but stays flat across the horizon. The pooling layer is
exactly where multi-horizon information flow gets compressed, so it is a
natural place to look when characterizing horizon-degradation behavior.

That makes the question methodologically modest but practically aligned:
controlled comparison on a synthetic series cannot answer the question
for any specific real product, but it does establish whether the design
choice is potent enough to merit attention on real data.

## How the prototype demonstrates technical implementation ability

A few specific choices are worth flagging:

- **From-scratch model with hand-derived gradients.** The
  attention-pooled forecaster, including its softmax-attention backward
  pass, is implemented in NumPy with explicit Jacobian terms for the
  softmax and the scaled-dot-product score. Tests verify that learned
  attention weights form a valid probability distribution and that
  training reduces loss across all three pooling modes. This avoids
  framework lock-in and makes the experimental contrast verifiable at
  the level of the math.

- **Clean experimental design.** The three pooling variants share an
  initialization seed and parameter shape, so the only difference in
  what they learn is the pooling layer itself. The data split is
  chronological with scalers fit on training only. The held-out test
  set is never touched until final evaluation.

- **Honest metrics.** Both aggregate and per-horizon metrics are
  reported, plus a single-number summary of horizon degradation. The
  README reports the actual numbers from the experiment, including the
  finding that attention pooling does not help on this data — rather
  than tuning until a positive result appears.

- **Reproducibility and tests.** A single command runs the full
  pipeline in seconds. A pytest suite covers shape and finiteness for
  all five models, the validity of the learned-attention probability
  simplex, and basic properties of the metrics module.

The scope is deliberately small. The prototype is meant to demonstrate
that a research question can be specified narrowly, implemented cleanly,
and evaluated honestly in a self-contained codebase — not to claim a new
result on a benchmark.
