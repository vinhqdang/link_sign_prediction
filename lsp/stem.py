"""STEM family: Boltzmann sign models on causal energy features.

Core energy features (names as produced by ``lsp.stream``):

    B (bal_total)  decayed signed triad balance
    status_gap     signed SpringRank status gap s_v - s_u
    phi            spring term (l_pos + l_neg)/2 - |x_u - x_v|
    R              reciprocity: decayed signed count of the reverse pair v->u
    h_out(u), h_in(v)  optimism / reputation fields

Models
------
STEMConst  logistic regression on the standardised core features (convex).
           Its coefficients are the couplings J = (J_b, J_s, J_x, J_r, h_out, h_in)
           and the intercept is h0.
STEMTime   logit = beta(t) * (Jhat . z + h0), Jhat = J / |J| (unit norm, so beta is
           identified), beta(t) = softplus(sum_k b_k(t) w_k) with K hat functions over
           the normalised training time span (constant outside it). The effective
           temperature at knot k is T_k = 2 / beta_k.
STEMNeural residual MLP on [all causal features, x_u, x_v, x_u * x_v] with the
           STEMConst logit as a fixed offset.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from .models.base import sigmoid

CORE_FEATURES = ["bal_total", "status_gap", "spring_phi", "rev_decayed_diff", "h_out_u", "h_in_v"]
CORE_J_NAMES = ["J_b", "J_s", "J_x", "J_r", "h_out", "h_in"]


def _safe_auc(y01: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y01)) < 2:
        return -1.0
    return float(roc_auc_score(y01, p))


class STEMConst:
    """Logistic regression on standardised core features; J and h0 in both scalings."""

    def __init__(self, C: float = 1.0, seed: int = 0):
        self.C = float(C)
        self.seed = int(seed)

    def fit(self, Phi: np.ndarray, y01: np.ndarray) -> "STEMConst":
        self.scaler = StandardScaler().fit(Phi)
        Z = self.scaler.transform(Phi)
        self.lr = LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed)
        self.lr.fit(Z, y01)
        self.J_std = self.lr.coef_[0].astype(np.float64)
        self.h0_std = float(self.lr.intercept_[0])
        scale, mean = self.scaler.scale_, self.scaler.mean_
        self.J_raw = self.J_std / scale
        self.h0_raw = self.h0_std - float(np.sum(self.J_std * mean / scale))
        return self

    def logit_std(self, Phi: np.ndarray) -> np.ndarray:
        """Logit computed on standardised features: z . J_std + h0_std."""
        Z = self.scaler.transform(Phi)
        return Z @ self.J_std + self.h0_std

    def predict_proba(self, Phi: np.ndarray) -> np.ndarray:
        return sigmoid(self.logit_std(Phi))

    def params(self) -> dict:
        return {
            "J_std": dict(zip(CORE_J_NAMES, map(float, self.J_std))),
            "h0_std": self.h0_std,
            "J_raw": dict(zip(CORE_J_NAMES, map(float, self.J_raw))),
            "h0_raw": self.h0_raw,
            "feature_mean": dict(zip(CORE_FEATURES, map(float, self.scaler.mean_))),
            "feature_scale": dict(zip(CORE_FEATURES, map(float, self.scaler.scale_))),
        }


def hat_basis(x: np.ndarray, K: int) -> np.ndarray:
    """Piecewise-linear hat functions on [0, 1] with K equally spaced centres.

    The basis is a partition of unity on [0, 1]; inputs are clipped to that range,
    which gives constant extrapolation outside the training span.
    """
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    centres = np.linspace(0.0, 1.0, K)
    width = 1.0 / (K - 1)
    return np.clip(1.0 - np.abs(x[:, None] - centres[None, :]) / width, 0.0, 1.0)


class STEMTime:
    """Time-varying inverse temperature STEM model, fitted with full-batch L-BFGS (torch)."""

    def __init__(self, K: int = 8, l2: float = 1e-4, max_iter: int = 500, seed: int = 0):
        self.K = int(K)
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.seed = int(seed)

    def fit(self, Z: np.ndarray, tau_norm: np.ndarray, y01: np.ndarray,
            init_coef: np.ndarray, init_intercept: float) -> "STEMTime":
        """Z: standardised core features (train rows), tau_norm: time in [0,1] over the train span.

        Initialised from the STEMConst solution: J = coef, beta(t) = |coef| (so the logit
        equals the STEMConst logit at start), h0 = intercept / |coef|.
        """
        torch.manual_seed(self.seed)
        dtype = torch.float64
        c = float(np.linalg.norm(init_coef))
        c = max(c, 1e-3)
        x0 = c + math.log(-math.expm1(-c))  # softplus^{-1}(c)
        self.J = nn.Parameter(torch.tensor(init_coef, dtype=dtype))
        self.h0 = nn.Parameter(torch.tensor(float(init_intercept) / c, dtype=dtype))
        self.w = nn.Parameter(torch.full((self.K,), x0, dtype=dtype))
        Zt = torch.tensor(Z, dtype=dtype)
        Bt = torch.tensor(hat_basis(tau_norm, self.K), dtype=dtype)
        yt = torch.tensor(y01, dtype=dtype)
        loss_fn = nn.BCEWithLogitsLoss()
        opt = torch.optim.LBFGS([self.J, self.h0, self.w], lr=1.0, max_iter=self.max_iter,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-10,
                                tolerance_change=1e-14)

        def closure():
            opt.zero_grad()
            loss = loss_fn(self._logit_t(Zt, Bt), yt) + self.l2 * torch.sum(self.w ** 2)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            final = loss_fn(self._logit_t(Zt, Bt), yt) + self.l2 * torch.sum(self.w ** 2)
            self.final_loss = float(final)
        return self

    def _logit_t(self, Zt: torch.Tensor, Bt: torch.Tensor) -> torch.Tensor:
        Jhat = self.J / torch.linalg.norm(self.J)
        beta = torch.nn.functional.softplus(Bt @ self.w)
        return beta * (Zt @ Jhat + self.h0)

    def _beta_and_logit(self, Z: np.ndarray, tau_norm: np.ndarray):
        with torch.no_grad():
            Zt = torch.tensor(Z, dtype=torch.float64)
            Bt = torch.tensor(hat_basis(tau_norm, self.K), dtype=torch.float64)
            beta = torch.nn.functional.softplus(Bt @ self.w).numpy()
            return beta, self._logit_t(Zt, Bt).numpy()

    def predict_proba(self, Z: np.ndarray, tau_norm: np.ndarray) -> np.ndarray:
        return sigmoid(self._beta_and_logit(Z, tau_norm)[1])

    def params(self, knot_times: np.ndarray) -> dict:
        with torch.no_grad():
            J = self.J.numpy().copy()
            beta_knots = torch.nn.functional.softplus(self.w).numpy().copy()
            h0 = float(self.h0.item())
        Jhat = J / np.linalg.norm(J)
        return {
            "J_hat": dict(zip(CORE_J_NAMES, map(float, Jhat))),
            "J_hat_norm": float(np.linalg.norm(J)),
            "h0": h0,
            "beta_knots": beta_knots.tolist(),
            "T_knots": (2.0 / beta_knots).tolist(),
            "knot_times": [float(t) for t in knot_times],
            "final_loss": self.final_loss,
        }


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1) + offset


class STEMNeural:
    """Residual MLP on causal features and spring embeddings, fused with a fixed STEM logit."""

    def __init__(self, hidden: int = 64, dropout: float = 0.1, lr: float = 1e-3,
                 batch: int = 1024, max_epochs: int = 50, patience: int = 5, seed: int = 0):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.batch = batch
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

    def fit(self, X_tr, off_tr, y_tr, X_va, off_va, y_va) -> "STEMNeural":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.scaler = StandardScaler().fit(X_tr)
        Xtr = torch.tensor(self.scaler.transform(X_tr), dtype=torch.float32)
        Xva = torch.tensor(self.scaler.transform(X_va), dtype=torch.float32)
        otr = torch.tensor(off_tr, dtype=torch.float32)
        ova = torch.tensor(off_va, dtype=torch.float32)
        ytr = torch.tensor(y_tr, dtype=torch.float32)
        self.net = _MLP(Xtr.shape[1], self.hidden, self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss()
        best_auc, best_state, bad = -2.0, None, 0
        self.history: list[dict] = []
        n = len(Xtr)
        for epoch in range(self.max_epochs):
            self.net.train()
            order = rng.permutation(n)
            tot = 0.0
            for s in range(0, n, self.batch):
                idx = torch.tensor(order[s:s + self.batch])
                opt.zero_grad()
                loss = loss_fn(self.net(Xtr[idx], otr[idx]), ytr[idx])
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            self.net.eval()
            with torch.no_grad():
                pva = torch.sigmoid(self.net(Xva, ova)).numpy()
            auc = _safe_auc(y_va, pva)
            self.history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_auc": auc})
            if auc > best_auc + 1e-6:
                best_auc, bad = auc, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.best_val_auc = best_auc
        return self

    def predict_proba(self, X, offset) -> np.ndarray:
        Xt = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        ot = torch.tensor(offset, dtype=torch.float32)
        with torch.no_grad():
            return torch.sigmoid(self.net(Xt, ot)).numpy().astype(np.float64)


def embedding_interactions(E: np.ndarray, dim: int) -> np.ndarray:
    """[x_u, x_v, x_u * x_v] from the spring embedding matrix [x_u, x_v] (rows aligned)."""
    xu, xv = E[:, :dim], E[:, dim:2 * dim]
    return np.hstack([xu, xv, xu * xv])
