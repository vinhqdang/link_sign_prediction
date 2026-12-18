"""Leskovec, Huttenlocher & Kleinberg (WWW 2010): 23 signed-triad / degree features + logistic regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..graph import (build_from_df, pair_values, row_products_sum, split_pos_neg,
                     undirected_binary)
from .base import SignPredictor

DEGREE_FEATURES = ["d_in_pos(v)", "d_in_neg(v)", "d_out_pos(u)", "d_out_neg(u)",
                   "C(u,v)", "d_out(u)", "d_in(v)"]
TRIAD_FEATURES = [f"triad_{i}{j}" for i in ("u->w+", "u->w-", "w->u+", "w->u-")
                  for j in ("w->v+", "w->v-", "v->w+", "v->w-")]
FEATURE_NAMES = DEGREE_FEATURES + TRIAD_FEATURES

_TRIAD_CHUNK = 50000
_MAX_TRAIN_PAIRS = 200000


class LeskovecFeatures:
    """Pair features computed on a training signed adjacency A (csr, n x n, +1/-1).

    The pair's own edge (if it is in the training graph) is removed from the
    degree counts, so training and test pairs are featurised identically.
    Triad counts never include the pair's own edge (w must differ from u and v).
    """

    def __init__(self, A: sp.spmatrix):
        A = sp.csr_matrix(A)
        self.A = A
        P, N = split_pos_neg(A)
        self.U = undirected_binary(A)
        self.out_pos = np.asarray(P.sum(axis=1)).ravel()
        self.in_pos = np.asarray(P.sum(axis=0)).ravel()
        self.out_neg = np.asarray(N.sum(axis=1)).ravel()
        self.in_neg = np.asarray(N.sum(axis=0)).ravel()
        # X_i: relation u--w as a matrix indexed by (u, w); Y_j^T: relation w--v indexed by (v, w)
        self.X = [P, N, P.T.tocsr(), N.T.tocsr()]
        self.Yt = [M.T.tocsr() for M in self.X]

    def degree_features(self, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
        own = pair_values(self.A, us, vs)
        own_pos = (own > 0).astype(np.float64)
        own_neg = (own < 0).astype(np.float64)
        own_any = (own != 0).astype(np.float64)
        out = np.empty((len(us), 7), dtype=np.float64)
        out[:, 0] = self.in_pos[vs] - own_pos
        out[:, 1] = self.in_neg[vs] - own_neg
        out[:, 2] = self.out_pos[us] - own_pos
        out[:, 3] = self.out_neg[us] - own_neg
        out[:, 4] = row_products_sum(self.U, self.U, us, vs)
        out[:, 5] = self.out_pos[us] + self.out_neg[us] - own_any
        out[:, 6] = self.in_pos[vs] + self.in_neg[vs] - own_any
        return out

    def triad_features(self, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
        out = np.zeros((len(us), 16), dtype=np.float64)
        for start in range(0, len(us), _TRIAD_CHUNK):
            u = us[start:start + _TRIAD_CHUNK]
            v = vs[start:start + _TRIAD_CHUNK]
            Xs = [M[u] for M in self.X]
            Ys = [M[v] for M in self.Yt]
            for i in range(4):
                for j in range(4):
                    prod = Xs[i].multiply(Ys[j]).sum(axis=1)
                    out[start:start + len(u), 4 * i + j] = np.asarray(prod).ravel()
        return out

    def features(self, us, vs) -> np.ndarray:
        """(k, 23) raw (non-negative) counts; apply log1p before modelling."""
        us = np.asarray(us, dtype=np.int64)
        vs = np.asarray(vs, dtype=np.int64)
        if len(us) == 0:
            return np.zeros((0, 23))
        return np.hstack([self.degree_features(us, vs), self.triad_features(us, vs)])


class LeskovecLR(SignPredictor):
    """23 Leskovec features (log1p) -> StandardScaler -> LogisticRegression."""

    name = "leskovec"

    def __init__(self, seed: int = 0, balanced: bool = False, max_train: int = _MAX_TRAIN_PAIRS):
        super().__init__(seed)
        self.balanced = bool(balanced)
        self.max_train = int(max_train)

    def fit(self, train_df: pd.DataFrame, n_nodes: int) -> "LeskovecLR":
        self._set_base(train_df, n_nodes)
        A = build_from_df(train_df, self.n_nodes)
        self.feats = LeskovecFeatures(A)
        rng = np.random.default_rng(self.seed)
        # one labelled row per pair (last sign wins, consistent with the adjacency)
        train_df = train_df.drop_duplicates(subset=["src", "dst"], keep="last")
        n = len(train_df)
        idx = np.arange(n)
        if n > self.max_train:
            idx = np.sort(rng.choice(n, size=self.max_train, replace=False))
        sub = train_df.iloc[idx]
        us = sub["src"].to_numpy(np.int64)
        vs = sub["dst"].to_numpy(np.int64)
        y = (sub["sign"].to_numpy() > 0).astype(int)
        X = np.log1p(self.feats.features(us, vs))
        self.scaler = StandardScaler().fit(X)
        self.const = None
        if len(np.unique(y)) < 2:
            self.const = float(y[0]) if len(y) else self.p0
            self.clf = None
            return self
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced" if self.balanced else None,
                                      random_state=self.seed)
        self.clf.fit(self.scaler.transform(X), y)
        return self

    def predict_proba(self, pairs) -> np.ndarray:
        us, vs = self._check_pairs(pairs)
        if len(us) == 0:
            return np.zeros(0)
        if self.clf is None:
            return np.full(len(us), self.const, dtype=np.float64)
        X = np.log1p(self.feats.features(us, vs))
        return self.clf.predict_proba(self.scaler.transform(X))[:, 1]
