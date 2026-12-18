"""Non-learned baselines: majority class, status theory, balance theory, trust propagation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..graph import build_from_df, pair_values, row_products_sum, undirected_sign
from .base import SignPredictor, signed_log

_CHUNK = 20000


class MajorityClass(SignPredictor):
    """Predicts the training positive rate for every pair."""

    name = "majority"

    def fit(self, train_df: pd.DataFrame, n_nodes: int) -> "MajorityClass":
        self._set_base(train_df, n_nodes)
        return self

    def predict_proba(self, pairs) -> np.ndarray:
        us, _ = self._check_pairs(pairs)
        return np.full(len(us), self.p0, dtype=np.float64)


class StatusTheory(SignPredictor):
    """Leskovec et al. (WWW 2010) status: status(x) = in_pos - in_neg + out_neg - out_pos.

    score(u->v) = status(v) - status(u); prob = sigmoid(0.1 * score + logit(p0)).
    """

    name = "status"
    scale = 0.1

    def fit(self, train_df: pd.DataFrame, n_nodes: int) -> "StatusTheory":
        self._set_base(train_df, n_nodes)
        n = self.n_nodes
        src = train_df["src"].to_numpy(np.int64)
        dst = train_df["dst"].to_numpy(np.int64)
        pos = train_df["sign"].to_numpy() > 0
        in_pos = np.bincount(dst[pos], minlength=n).astype(np.float64)
        in_neg = np.bincount(dst[~pos], minlength=n).astype(np.float64)
        out_pos = np.bincount(src[pos], minlength=n).astype(np.float64)
        out_neg = np.bincount(src[~pos], minlength=n).astype(np.float64)
        self.status = in_pos - in_neg + out_neg - out_pos
        return self

    def predict_proba(self, pairs) -> np.ndarray:
        us, vs = self._check_pairs(pairs)
        score = self.status[vs] - self.status[us]
        return self._score_to_prob(score, self.scale)


class BalanceTheory(SignPredictor):
    """Structural balance on the undirected sign graph S = sign(A + A^T).

    score(u, v) = sum_w S[u,w] * S[v,w] (sum over common neighbours of sign products),
    compressed with signed_log, prob = sigmoid(score + logit(p0)).
    """

    name = "balance"

    def fit(self, train_df: pd.DataFrame, n_nodes: int) -> "BalanceTheory":
        self._set_base(train_df, n_nodes)
        A = build_from_df(train_df, self.n_nodes)
        self.S = undirected_sign(A)
        return self

    def predict_proba(self, pairs) -> np.ndarray:
        us, vs = self._check_pairs(pairs)
        out = np.empty(len(us), dtype=np.float64)
        for start in range(0, len(us), _CHUNK):
            sl = slice(start, start + _CHUNK)
            score = row_products_sum(self.S, self.S, us[sl], vs[sl])
            out[sl] = self._score_to_prob(signed_log(score))
        return out


def _topk_rows(M: sp.csr_matrix, k: int | None) -> sp.csr_matrix:
    """Keep the k largest-magnitude entries of every row (k=None: unchanged)."""
    M = M.tocsr()
    if k is None:
        return M
    M.sum_duplicates()
    indptr, indices, data = M.indptr, M.indices, M.data
    rows, cols, vals = [], [], []
    for r in range(M.shape[0]):
        a, b = indptr[r], indptr[r + 1]
        if b - a == 0:
            continue
        seg_v = data[a:b]
        if b - a > k:
            keep = np.argpartition(-np.abs(seg_v), k - 1)[:k]
        else:
            keep = np.arange(b - a)
        rows.append(np.full(len(keep), r, dtype=np.int64))
        cols.append(indices[a:b][keep])
        vals.append(seg_v[keep])
    if not rows:
        return sp.csr_matrix(M.shape)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=M.shape).tocsr()


class TrustPropagation(SignPredictor):
    """Guha et al. (WWW 2004) propagation of trust and distrust, one-step distrust variant.

    T is the signed adjacency (rows = trustor). Atomic propagation
        C = a1*T + a2*T^T T + a3*T^T + a4*T T^T,   alpha = (0.4, 0.4, 0.1, 0.1)
    is L1-row-normalised: C_norm = diag(1/||C_u||_1) C. Propagated rows
        F_u = sum_{k=1..K} gamma^(k-1) (C_norm^k)_u,     K = 3, gamma = 0.9,
    and score = F[u, v]; prob = sigmoid(10 * score + logit(p0)).

    Scalability: C has ~1e8 nonzeros on Epinions, so it is never materialised.
    Products are chained (X T^T T = (X T^T) T, X T T^T = (X T) T^T) to compute
    the normalised rows once, and each row of C_norm and of every propagated
    power is truncated to its ``topk`` largest-magnitude entries. ``topk=None``
    is exact (feasible only for small graphs such as Bitcoin).
    """

    name = "trust"

    def __init__(self, seed: int = 0, K: int = 3, gamma: float = 0.9,
                 alpha=(0.4, 0.4, 0.1, 0.1), scale: float = 10.0, chunk: int = 500,
                 topk: int | None = 100, norm_chunk: int = 4096):
        super().__init__(seed)
        self.K = int(K)
        self.gamma = float(gamma)
        self.alpha = tuple(float(a) for a in alpha)
        self.scale = float(scale)
        self.chunk = int(chunk)
        self.topk = None if topk is None else int(topk)
        self.norm_chunk = int(norm_chunk)

    def _apply_C(self, X: sp.csr_matrix, T: sp.csr_matrix, Tt: sp.csr_matrix) -> sp.csr_matrix:
        """X @ C (unnormalised) via chained products with T and T^T."""
        a1, a2, a3, a4 = self.alpha
        XT = (X @ T).tocsr()
        XTt = (X @ Tt).tocsr()
        out = a1 * XT + a3 * XTt + a2 * (XTt @ T) + a4 * (XT @ Tt)
        return out.tocsr()

    def fit(self, train_df: pd.DataFrame, n_nodes: int) -> "TrustPropagation":
        self._set_base(train_df, n_nodes)
        n = self.n_nodes
        T = build_from_df(train_df, n)
        Tt = T.T.tocsr()
        blocks = []
        for start in range(0, n, self.norm_chunk):
            rows = np.arange(start, min(start + self.norm_chunk, n))
            E = sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), rows)), shape=(len(rows), n))
            Crows = self._apply_C(E, T, Tt)
            l1 = np.asarray(abs(Crows).sum(axis=1)).ravel()
            inv = np.zeros(len(rows))
            nz = l1 > 0
            inv[nz] = 1.0 / l1[nz]
            blocks.append(_topk_rows(sp.diags(inv) @ Crows, self.topk))
        self.C = sp.vstack(blocks).tocsr() if blocks else sp.csr_matrix((n, n))
        return self

    def _propagate_rows(self, srcs: np.ndarray) -> sp.csr_matrix:
        k = len(srcs)
        E = sp.csr_matrix((np.ones(k), (np.arange(k), srcs)), shape=(k, self.n_nodes))
        R = (E @ self.C).tocsr()
        F = R.copy()
        for hop in range(2, self.K + 1):
            R = _topk_rows((R @ self.C).tocsr(), self.topk)
            F = F + (self.gamma ** (hop - 1)) * R
        return F.tocsr()

    def predict_proba(self, pairs) -> np.ndarray:
        us, vs = self._check_pairs(pairs)
        out = np.full(len(us), self._score_to_prob(np.zeros(1))[0], dtype=np.float64)
        if len(us) == 0:
            return out
        uniq = np.unique(us)
        for start in range(0, len(uniq), self.chunk):
            srcs = uniq[start:start + self.chunk]
            sel = np.nonzero(np.isin(us, srcs))[0]
            F = self._propagate_rows(srcs)
            local = np.searchsorted(srcs, us[sel])
            score = pair_values(F, local, vs[sel])
            out[sel] = self._score_to_prob(score, self.scale)
        return out
