"""
Hybrid attention-pooled multi-horizon forecaster (NumPy implementation).

Architecture
------------
Given input X of shape (B, L, F):

    1.  Timestep embedding:  h_t = tanh(X_t W_e + b_e)        (B, L, D)
    2.  Attention pooling:   c   = sum_t a_t * h_t            (B, D)
                             where a_t depends on the strategy below.
    3.  Multi-horizon head:  y_hat = c W_o + b_o              (B, H)

Pooling strategies (the experimental variable of this prototype):
    - "last"   : c = h_{L-1}  (no attention; included for reference)
    - "mean"   : a_t = 1/L for all t  (uniform attention)
    - "learned": a_t = softmax( (q . h_t) / sqrt(D) )
                 with q a learned query vector of shape (D,)

The model is trained with Adam on MSE in standardized target space.
Backprop is hand-derived; there are no deep learning framework
dependencies.

This file is intentionally compact and instrumented so the comparison
between pooling strategies is the clean experimental contrast.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
#   utilities
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


@dataclass
class _AdamState:
    m: np.ndarray
    v: np.ndarray
    t: int = 0


# ---------------------------------------------------------------------------
#   model
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    n_features: int = 4
    hidden_dim: int = 32
    horizon: int = 7
    pooling: str = "learned"          # "last" | "mean" | "learned"
    seed: int = 0


class AttentionPooledForecaster:
    """A small attention-pooled forecaster with three switchable pooling modes."""

    def __init__(self, cfg: ModelConfig):
        assert cfg.pooling in {"last", "mean", "learned"}
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        D = cfg.hidden_dim
        F = cfg.n_features
        H = cfg.horizon

        # He-ish init scaled for tanh
        self.W_e = rng.normal(0.0, np.sqrt(1.0 / F), size=(F, D)).astype(np.float64)
        self.b_e = np.zeros(D, dtype=np.float64)

        # learned query for the "learned" pooling mode (still allocated for
        # the others so save/load is uniform; unused params stay at zero
        # gradient and don't interfere)
        self.q = rng.normal(0.0, np.sqrt(1.0 / D), size=(D,)).astype(np.float64)

        self.W_o = rng.normal(0.0, np.sqrt(1.0 / D), size=(D, H)).astype(np.float64)
        self.b_o = np.zeros(H, dtype=np.float64)

        # Adam state, one entry per parameter
        self._adam: dict[str, _AdamState] = {}
        for name in ("W_e", "b_e", "q", "W_o", "b_o"):
            p = getattr(self, name)
            self._adam[name] = _AdamState(np.zeros_like(p), np.zeros_like(p))

        self.history_: dict[str, list] = {"train_mse": [], "val_mse": []}

    # ------------------------------------------------------------------ forward
    def _forward(self, X: np.ndarray):
        """Return predictions and a cache for backward."""
        # X: (B, L, F)
        B, L, F = X.shape
        D = self.cfg.hidden_dim

        Z = X @ self.W_e + self.b_e            # (B, L, D)
        H = np.tanh(Z)                         # (B, L, D)

        if self.cfg.pooling == "last":
            a = None
            c = H[:, -1, :]                    # (B, D)
        elif self.cfg.pooling == "mean":
            a = np.full((B, L), 1.0 / L)       # (B, L)
            c = (a[..., None] * H).sum(axis=1) # (B, D)
        else:  # learned
            scores = (H @ self.q) / np.sqrt(D) # (B, L)
            a = _softmax(scores, axis=-1)      # (B, L)
            c = (a[..., None] * H).sum(axis=1) # (B, D)

        y_hat = c @ self.W_o + self.b_o        # (B, H)
        cache = {"X": X, "Z": Z, "H": H, "a": a, "c": c, "y_hat": y_hat}
        return y_hat, cache

    # ----------------------------------------------------------------- backward
    def _backward(self, cache, dy_hat: np.ndarray):
        """Return gradients for all parameters."""
        X = cache["X"]
        Z = cache["Z"]
        H = cache["H"]
        a = cache["a"]
        c = cache["c"]
        B, L, F = X.shape
        D = self.cfg.hidden_dim

        # head
        dW_o = c.T @ dy_hat                          # (D, H)
        db_o = dy_hat.sum(axis=0)                    # (H,)
        dc = dy_hat @ self.W_o.T                     # (B, D)

        # pooling
        dq = np.zeros_like(self.q)
        if self.cfg.pooling == "last":
            dH = np.zeros_like(H)
            dH[:, -1, :] = dc
        elif self.cfg.pooling == "mean":
            # c = (1/L) sum H_t  ->  dH_t = (1/L) dc
            dH = np.broadcast_to(dc[:, None, :] / L, H.shape).copy()
        else:  # learned
            # c = sum_t a_t * H_t
            # dH_t (from c)        : a_t * dc
            # da_t (from c)        : sum_d H_{t,d} * dc_d
            da = np.einsum("btd,bd->bt", H, dc)      # (B, L)

            # da -> d(scores) via softmax jacobian:
            # d(scores_i) = a_i * (da_i - sum_j a_j da_j)
            sum_ada = (a * da).sum(axis=-1, keepdims=True)
            dscores = a * (da - sum_ada)             # (B, L)

            # scores = (H @ q) / sqrt(D)
            scale = 1.0 / np.sqrt(D)
            dH_from_attn = scale * dscores[..., None] * self.q[None, None, :]
            dq = scale * np.einsum("bt,btd->d", dscores, H)

            dH = a[..., None] * dc[:, None, :] + dH_from_attn

        # H = tanh(Z) -> dZ = dH * (1 - H^2)
        dZ = dH * (1.0 - H * H)                      # (B, L, D)

        # Z = X @ W_e + b_e
        # dW_e = sum_b sum_t X_{b,t,:}^T dZ_{b,t,:}
        dW_e = np.einsum("btf,btd->fd", X, dZ)
        db_e = dZ.sum(axis=(0, 1))

        return {"W_e": dW_e, "b_e": db_e, "q": dq, "W_o": dW_o, "b_o": db_o}

    # ----------------------------------------------------------------- training
    def _adam_step(self, grads: dict, lr: float, beta1=0.9, beta2=0.999, eps=1e-8):
        for name, g in grads.items():
            st = self._adam[name]
            st.t += 1
            st.m = beta1 * st.m + (1 - beta1) * g
            st.v = beta2 * st.v + (1 - beta2) * (g * g)
            m_hat = st.m / (1 - beta1 ** st.t)
            v_hat = st.v / (1 - beta2 ** st.t)
            p = getattr(self, name)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 5e-3,
        verbose: bool = False,
    ):
        rng = np.random.default_rng(self.cfg.seed + 1)
        n = len(X_train)
        for epoch in range(epochs):
            order = rng.permutation(n)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                Xb = X_train[idx].astype(np.float64)
                yb = y_train[idx].astype(np.float64)
                y_hat, cache = self._forward(Xb)
                diff = (y_hat - yb)
                loss = float((diff * diff).mean())
                # d/dy_hat of mean((y_hat - y)^2) = 2*(y_hat - y) / (B*H)
                dy_hat = 2.0 * diff / (yb.shape[0] * yb.shape[1])
                grads = self._backward(cache, dy_hat)
                self._adam_step(grads, lr=lr)
                ep_loss += loss
                n_batches += 1

            train_mse = ep_loss / max(n_batches, 1)
            self.history_["train_mse"].append(train_mse)
            if X_val is not None and y_val is not None and len(X_val) > 0:
                val_mse = float(((self.predict(X_val) - y_val) ** 2).mean())
                self.history_["val_mse"].append(val_mse)
                if verbose:
                    print(
                        f"epoch {epoch+1:3d}  train_mse={train_mse:.4f}  val_mse={val_mse:.4f}"
                    )
            elif verbose:
                print(f"epoch {epoch+1:3d}  train_mse={train_mse:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        y_hat, _ = self._forward(X.astype(np.float64))
        return y_hat.astype(np.float32)

    def attention_weights(self, X: np.ndarray):
        """Return attention weights (or None for 'last' pooling)."""
        _, cache = self._forward(X.astype(np.float64))
        return cache["a"]
