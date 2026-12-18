"""Common interface for sign predictors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

_P_CLIP = 1e-6


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def logit(p: float) -> float:
    p = min(max(float(p), _P_CLIP), 1 - _P_CLIP)
    return float(np.log(p / (1 - p)))


def signed_log(x: np.ndarray) -> np.ndarray:
    """sign(x) * log(1 + |x|): compresses large count-based scores."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


class SignPredictor(ABC):
    """Fit on a training edge table, then score (u, v) pairs.

    ``predict_proba`` returns P(sign = +1) in [0, 1]. Node ids are the
    contiguous ids produced by ``lsp.data.load_dataset``; nodes that do not
    appear in training (cold start) are handled by each model.
    """

    name: str = "base"

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.n_nodes: int = 0
        self.p0: float = 0.5  # training positive rate, the fallback probability

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, n_nodes: int) -> "SignPredictor":
        ...

    @abstractmethod
    def predict_proba(self, pairs: np.ndarray) -> np.ndarray:
        ...

    # -- helpers -----------------------------------------------------------
    def _set_base(self, train_df: pd.DataFrame, n_nodes: int) -> None:
        self.n_nodes = int(n_nodes)
        if len(train_df):
            self.p0 = float((train_df["sign"].to_numpy() > 0).mean())
        else:
            self.p0 = 0.5

    @staticmethod
    def _check_pairs(pairs) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(pairs, dtype=np.int64)
        if arr.size == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("pairs must have shape (k, 2)")
        return arr[:, 0].copy(), arr[:, 1].copy()

    def _score_to_prob(self, score: np.ndarray, scale: float = 1.0) -> np.ndarray:
        return sigmoid(scale * np.asarray(score, dtype=np.float64) + logit(self.p0))
