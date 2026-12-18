"""Synthetic signed temporal network with a known energy model (for parameter recovery).

Each node has a latent rank r_i ~ N(0, 1). Events are generated one at a time:

* u is drawn uniformly; v is drawn with probability proportional to (deg_v + 1), v != u;
* the energy is Delta = J_s * (r_v - r_u) + J_b * tanh(B_uv), where
  B_uv = sum_w S[u, w] * S[v, w] is the undirected balance over common neighbours of the
  current graph (S holds the last sign of each unordered pair);
* beta(t) grows linearly from ``beta_start`` to ``beta_end`` over the events;
* sigma = +1 with probability sigmoid(2 * beta(t) * Delta).

``time`` is the event index. ``generate`` returns the edge table (same columns as
``lsp.data.load_dataset``) and the ground truth needed for recovery checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models.base import sigmoid


def generate(n_nodes: int = 500, n_events: int = 30000, J_b: float = 1.0, J_s: float = 1.0,
             beta_start: float = 0.5, beta_end: float = 3.0, seed: int = 0
             ) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    n = int(n_nodes)
    m = int(n_events)
    rank = rng.normal(0.0, 1.0, size=n)
    beta = np.linspace(beta_start, beta_end, m) if m > 1 else np.array([beta_start] * m)
    deg = np.zeros(n)
    S = np.zeros((n, n))  # undirected last sign per pair (0 = never observed)
    src = np.empty(m, dtype=np.int64)
    dst = np.empty(m, dtype=np.int64)
    sign = np.empty(m, dtype=np.int64)
    for i in range(m):
        u = int(rng.integers(n))
        p = deg + 1.0
        p[u] = 0.0
        v = int(rng.choice(n, p=p / p.sum()))
        balance = float(S[u] @ S[v])
        delta = J_s * (rank[v] - rank[u]) + J_b * np.tanh(balance)
        s = 1 if rng.random() < sigmoid(np.array([2.0 * beta[i] * delta]))[0] else -1
        src[i], dst[i], sign[i] = u, v, s
        S[u, v] = S[v, u] = s
        deg[u] += 1.0
        deg[v] += 1.0
    df = pd.DataFrame({"src": src, "dst": dst, "sign": sign,
                       "time": np.arange(m, dtype=np.int64)})
    truth = {"rank": rank, "beta": beta, "J_b": float(J_b), "J_s": float(J_s),
             "beta_start": float(beta_start), "beta_end": float(beta_end),
             "n_nodes": n, "seed": int(seed)}
    return df, truth


def true_beta_at(truth: dict, times: np.ndarray) -> np.ndarray:
    """Ground-truth beta(t) at event indices ``times`` (linear, clipped to the event range)."""
    m = len(truth["beta"])
    idx = np.clip(np.asarray(times, dtype=np.float64), 0, m - 1)
    return truth["beta_start"] + (truth["beta_end"] - truth["beta_start"]) * idx / max(m - 1, 1)
