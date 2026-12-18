"""Temporal signed heuristics on the causal feature matrix.

Each heuristic is a StandardScaler + LogisticRegression on a small subset of the
causal features (so its scores become calibrated probabilities), or the training
positive rate (Majority). All of them are fit on training rows only.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HEURISTIC_COLUMNS: dict[str, list[str] | None] = {
    "Majority": None,
    "SignedEdgeBank": ["pair_last_sign", "pair_has"],
    "SignedEdgeBank+Rev": ["pair_last_sign", "pair_has", "rev_last_sign", "rev_has"],
    "Optimism": ["h_out_u"],
    "Reputation": ["h_in_v"],
    "OptRep": ["h_out_u", "h_in_v"],
    "DecayedBalance": ["bal_total"],
    "DecayedStatus": ["status_gap"],
}


class MajorityRate:
    """Constant training positive rate."""

    def __init__(self):
        self.p = 0.5

    def fit(self, X: np.ndarray, y01: np.ndarray) -> "MajorityRate":
        self.p = float(np.mean(y01)) if len(y01) else 0.5
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.p, dtype=np.float64)


class ColumnLogistic:
    """StandardScaler + logistic regression on a fixed set of feature columns."""

    def __init__(self, cols: list[int], C: float = 1.0, seed: int = 0):
        self.cols = list(cols)
        self.C = float(C)
        self.seed = int(seed)

    def fit(self, X: np.ndarray, y01: np.ndarray) -> "ColumnLogistic":
        Z = X[:, self.cols]
        self.scaler = StandardScaler().fit(Z)
        self.lr = LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed)
        self.lr.fit(self.scaler.transform(Z), y01)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(X[:, self.cols])
        return self.lr.predict_proba(Z)[:, 1]


def build_heuristic(name: str, names: list[str], seed: int = 0):
    """Heuristic model for the feature names ``names`` (columns are looked up by name)."""
    cols = HEURISTIC_COLUMNS[name]
    if cols is None:
        return MajorityRate()
    pos = {n: i for i, n in enumerate(names)}
    return ColumnLogistic([pos[c] for c in cols], seed=seed)
