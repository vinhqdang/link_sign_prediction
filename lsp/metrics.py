"""Evaluation metrics for sign prediction (labels +1/-1, scores = P(sign=+1))."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def evaluate(y_true, prob_pos, threshold: float = 0.5) -> dict:
    """AUC, macro-F1, F1 of the positive and negative class, and accuracy.

    ``y_true`` is in {+1, -1} (0/1 is also accepted); predictions are
    ``prob_pos >= threshold``. AUC is NaN when only one class is present.
    """
    y = np.asarray(y_true).ravel()
    p = np.asarray(prob_pos, dtype=np.float64).ravel()
    if y.shape != p.shape:
        raise ValueError("y_true and prob_pos must have the same length")
    y01 = (y > 0).astype(int)
    pred = (p >= threshold).astype(int)
    if len(np.unique(y01)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y01, p))
    if len(y01) == 0:
        return {"auc": float("nan"), "macro_f1": float("nan"), "f1_pos": float("nan"),
                "f1_neg": float("nan"), "accuracy": float("nan")}
    return {
        "auc": auc,
        "macro_f1": float(f1_score(y01, pred, average="macro", zero_division=0)),
        "f1_pos": float(f1_score(y01, pred, pos_label=1, zero_division=0)),
        "f1_neg": float(f1_score(y01, pred, pos_label=0, zero_division=0)),
        "accuracy": float(accuracy_score(y01, pred)),
    }


def brier_score(y_true, prob_pos) -> float:
    """Mean squared error between P(sign = +1) and the 0/1 outcome (NaN when empty)."""
    y = (np.asarray(y_true).ravel() > 0).astype(np.float64)
    p = np.asarray(prob_pos, dtype=np.float64).ravel()
    if y.shape != p.shape:
        raise ValueError("y_true and prob_pos must have the same length")
    if len(y) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def macro_f1_threshold(y_val, prob_val, n_quantiles: int = 99) -> float:
    """Decision threshold maximising macro-F1 on a validation set.

    Candidates are the ``n_quantiles`` empirical quantiles (k / (n_quantiles + 1))
    of ``prob_val``; ties go to the smallest threshold. Used to pick thresholds on
    validation data only.
    """
    p = np.asarray(prob_val, dtype=np.float64).ravel()
    if len(p) == 0:
        return 0.5
    qs = np.arange(1, n_quantiles + 1) / (n_quantiles + 1)
    cands = np.unique(np.quantile(p, qs))
    best_thr, best = float(cands[0]), -1.0
    for thr in cands:
        f1 = evaluate(y_val, p, threshold=float(thr))["macro_f1"]
        if f1 > best + 1e-12:
            best, best_thr = f1, float(thr)
    return best_thr
