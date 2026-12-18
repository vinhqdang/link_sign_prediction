"""Signed Graph Convolutional Network (Derr, Ma & Tang, ICDM 2018), pure PyTorch.

Two layers with balanced (B) and unbalanced (U) embedding parts:
    layer 1:  h_B = tanh(W_B [mean_pos X ; X]),   h_U = tanh(W_U [mean_neg X ; X])
    layer 2:  h_B = tanh(W_B [mean_pos h_B ; mean_neg h_U ; h_B])
              h_U = tanh(W_U [mean_pos h_U ; mean_neg h_B ; h_U])
    z = [h_B ; h_U];  P(sign(u->v) = +1) = sigmoid(w^T [z_u ; z_v] + b)
Node features X: 64-dim truncated SVD of the undirected signed adjacency, standardised.
Mean aggregation is over the undirected positive / negative training neighbourhoods.

Predictor head: "concat" is the literal Linear(2*128 -> 1) on [z_u ; z_v]. That head is
additive in (z_u, z_v), so it cannot represent "same faction => positive" (an XOR-like
pattern, see tests/test_models.py): on the balanced synthetic graph it stays at AUC ~0.52.
The default head "product" uses Linear(3*2h -> 1) on [z_u ; z_v ; z_u * z_v].

Deviations from the paper: the auxiliary structural-balance loss is not used, and the
default head adds the element-wise product term (head="concat" reproduces the spec).
Training: Adam (lr 0.01, weight decay 1e-5), BCE with logits. Each epoch uses at
most 200k training edges in mini-batches of 50k; every mini-batch step recomputes
the full-graph forward pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from torch import nn

from ..graph import build_from_df, undirected_sign
from .base import SignPredictor


def _row_normalise(M: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(M.sum(axis=1)).ravel()
    inv = np.zeros_like(deg)
    nz = deg > 0
    inv[nz] = 1.0 / deg[nz]
    return (sp.diags(inv) @ M).tocsr()


def _to_torch_sparse(M: sp.spmatrix) -> torch.Tensor:
    M = M.tocoo()
    idx = torch.from_numpy(np.vstack([M.row, M.col]).astype(np.int64))
    vals = torch.from_numpy(M.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, vals, M.shape).coalesce()


class _SGCNNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, head: str = "product"):
        super().__init__()
        if head not in ("product", "concat"):
            raise ValueError("head must be 'product' or 'concat'")
        self.head_kind = head
        self.W1B = nn.Linear(2 * in_dim, hidden)
        self.W1U = nn.Linear(2 * in_dim, hidden)
        self.W2B = nn.Linear(3 * hidden, hidden)
        self.W2U = nn.Linear(3 * hidden, hidden)
        mult = 2 if head == "concat" else 3
        self.head = nn.Linear(mult * 2 * hidden, 1)

    def embed(self, X, Mp, Mn):
        hB1 = torch.tanh(self.W1B(torch.cat([torch.sparse.mm(Mp, X), X], dim=1)))
        hU1 = torch.tanh(self.W1U(torch.cat([torch.sparse.mm(Mn, X), X], dim=1)))
        hB2 = torch.tanh(self.W2B(torch.cat([torch.sparse.mm(Mp, hB1), torch.sparse.mm(Mn, hU1), hB1], dim=1)))
        hU2 = torch.tanh(self.W2U(torch.cat([torch.sparse.mm(Mp, hU1), torch.sparse.mm(Mn, hB1), hU1], dim=1)))
        return torch.cat([hB2, hU2], dim=1)

    def score(self, Z, us, vs):
        zu, zv = Z[us], Z[vs]
        if self.head_kind == "concat":
            feats = torch.cat([zu, zv], dim=1)
        else:
            feats = torch.cat([zu, zv, zu * zv], dim=1)
        return self.head(feats).squeeze(-1)


class SGCN(SignPredictor):
    name = "sgcn"

    def __init__(self, seed: int = 0, epochs: int = 200, feat_dim: int = 64, hidden: int = 64,
                 lr: float = 0.01, weight_decay: float = 1e-5, batch_size: int = 50000,
                 max_train_per_epoch: int = 200000, head: str = "product"):
        super().__init__(seed)
        self.head = str(head)
        self.epochs = int(epochs)
        self.feat_dim = int(feat_dim)
        self.hidden = int(hidden)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_train_per_epoch = int(max_train_per_epoch)

    def _features(self, S: sp.csr_matrix) -> np.ndarray:
        n = S.shape[0]
        k = min(self.feat_dim, max(1, n - 1))
        if S.nnz == 0 or k < 1:
            X = np.zeros((n, max(1, k)))
        else:
            X = TruncatedSVD(n_components=k, random_state=self.seed).fit_transform(S)
        std = X.std(axis=0)
        std[std < 1e-8] = 1.0
        return (X - X.mean(axis=0)) / std

    def fit(self, train_df: pd.DataFrame, n_nodes: int) -> "SGCN":
        self._set_base(train_df, n_nodes)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        A = build_from_df(train_df, self.n_nodes)
        S = undirected_sign(A)
        X = torch.from_numpy(self._features(S).astype(np.float32))
        S_pos = (S > 0).astype(np.float64).tocsr()
        S_neg = (S < 0).astype(np.float64).tocsr()
        self.X = X
        self.Mp = _to_torch_sparse(_row_normalise(S_pos))
        self.Mn = _to_torch_sparse(_row_normalise(S_neg))

        self.net = _SGCNNet(X.shape[1], self.hidden, head=self.head)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        us = torch.from_numpy(train_df["src"].to_numpy(np.int64).copy())
        vs = torch.from_numpy(train_df["dst"].to_numpy(np.int64).copy())
        ys = torch.from_numpy((train_df["sign"].to_numpy() > 0).astype(np.float32).copy())
        n_tr = len(train_df)
        self.loss_history: list[float] = []
        self.net.train()
        if n_tr == 0:
            self.net.eval()
            return self
        for _ in range(self.epochs):
            sel = rng.permutation(n_tr)[: self.max_train_per_epoch].copy()
            epoch_loss, n_batches = 0.0, 0
            for start in range(0, len(sel), self.batch_size):
                b = torch.from_numpy(sel[start:start + self.batch_size].copy())
                Z = self.net.embed(self.X, self.Mp, self.Mn)
                logits = self.net.score(Z, us[b], vs[b])
                loss = loss_fn(logits, ys[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            self.loss_history.append(epoch_loss / max(n_batches, 1))
        self.net.eval()
        return self

    def predict_proba(self, pairs) -> np.ndarray:
        us, vs = self._check_pairs(pairs)
        if len(us) == 0:
            return np.zeros(0)
        with torch.no_grad():
            Z = self.net.embed(self.X, self.Mp, self.Mn)
            logits = self.net.score(Z, torch.from_numpy(us), torch.from_numpy(vs))
            return torch.sigmoid(logits).double().numpy().copy()
