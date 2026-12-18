"""Tests for lsp.stats: DeLong (fast vs slow reference), paired bootstrap, Holm, Wilcoxon guard."""

import numpy as np
from sklearn.metrics import roc_auc_score

from lsp.stats import (auc_from_scores, bootstrap_auc, ci95, delong_cov, delong_cov_slow,
                       delong_p, holm, seed_wilcoxon)


def _random_scores(seed: int = 0, m: int = 30, n: int = 40, k: int = 3):
    """Correlated scores with ties (rounded to one decimal) on random labels."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.ones(m, dtype=int), np.zeros(n, dtype=int)])
    rng.shuffle(y)
    base = rng.normal(size=y.size) + 0.8 * y
    P = np.column_stack([base + 0.5 * rng.normal(size=y.size) for _ in range(k)])
    P = np.round(P, 1)
    return y, P


def test_fast_delong_matches_slow_reference_and_sklearn():
    y, P = _random_scores(seed=1)
    auc_f, S_f = delong_cov(y, P)
    auc_s, S_s = delong_cov_slow(y, P)
    np.testing.assert_allclose(auc_f, auc_s, atol=1e-12)
    np.testing.assert_allclose(S_f, S_s, atol=1e-12)
    for r in range(P.shape[1]):
        assert abs(auc_f[r] - roc_auc_score(y, P[:, r])) < 1e-12
        assert abs(auc_from_scores(y, P[:, r]) - roc_auc_score(y, P[:, r])) < 1e-12


def test_fast_delong_pvalue_matches_slow_reference():
    y, P = _random_scores(seed=2, k=2)
    auc_f, S_f = delong_cov(y, P)
    auc_s, S_s = delong_cov_slow(y, P)
    p_fast = delong_p(auc_f, S_f, 0, 1)
    p_slow = delong_p(auc_s, S_s, 0, 1)
    assert np.isfinite(p_fast) and 0 < p_fast <= 1
    assert abs(p_fast - p_slow) < 1e-12


def test_delong_identical_and_constant_scores():
    y, P = _random_scores(seed=3, k=1)
    Q = np.column_stack([P[:, 0], P[:, 0]])
    auc, S = delong_cov(y, Q)
    assert delong_p(auc, S, 0, 1) == 1.0
    C = np.column_stack([np.full(y.size, 0.5), np.full(y.size, 0.5)])
    auc_c, S_c = delong_cov(y, C)
    assert delong_p(auc_c, S_c, 0, 1) == 1.0


def test_paired_bootstrap_detects_better_model_and_is_paired():
    rng = np.random.default_rng(4)
    n = 400
    y = (rng.random(n) < 0.5).astype(int)
    good = y + 0.6 * rng.normal(size=n)
    noise = rng.normal(size=n)
    P = np.column_stack([good, noise])
    B = bootstrap_auc(y, P, n_boot=200, seed=7)
    diff = B[:, 0] - B[:, 1]
    lo, hi = ci95(diff)
    assert lo > 0.0 and hi > lo
    # identical columns: every paired difference is exactly zero
    B2 = bootstrap_auc(y, np.column_stack([good, good]), n_boot=50, seed=7)
    np.testing.assert_array_equal(B2[:, 0], B2[:, 1])
    # fixed seed gives identical replicates
    B3 = bootstrap_auc(y, P, n_boot=200, seed=7)
    np.testing.assert_array_equal(B, B3)


def test_holm_adjustment():
    adj = holm([0.01, 0.04, 0.03, np.nan])
    np.testing.assert_allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_seed_wilcoxon_requires_both_models_to_vary():
    a = {s: 0.80 + 0.01 * s for s in range(10)}
    b = {s: 0.70 + 0.01 * s for s in range(10)}
    assert seed_wilcoxon(a, b) < 0.01
    const = {s: 0.5 for s in range(10)}
    assert np.isnan(seed_wilcoxon(const, b))
    assert np.isnan(seed_wilcoxon({0: 0.7}, {0: 0.6}))
