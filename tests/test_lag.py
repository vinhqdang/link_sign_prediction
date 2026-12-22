"""Tests for lsp.lag: visibility limits under label delay, causality, ties and the pipeline."""

import argparse

import numpy as np
import pandas as pd
import pytest

from lsp import lag
from lsp.lag import (GROUP_FEATURES, REGIMES, _check_limit, build_lag_features,
                     columns_without, featurize_limit, lag_feature_names, regime_limits,
                     run_dataset_seed)
from lsp.run_stream import write_results
from lsp.splits import chronological_cuts
from lsp.stream import default_components, featurize

DAY = 86400


def make_stream(m: int = 400, n_nodes: int = 20, seed: int = 0):
    """Signed stream whose times fall on 6-hour slots over 120 days (many timestamp ties)."""
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 480, size=m)) * (6 * 3600)
    src = rng.integers(0, n_nodes, size=m)
    dst = (src + rng.integers(1, n_nodes, size=m)) % n_nodes  # never a self-loop
    sign = np.where(rng.random(m) < 0.6, 1, -1)
    df = pd.DataFrame({"src": src.astype(np.int64), "dst": dst.astype(np.int64),
                       "sign": sign.astype(np.int64), "time": times.astype(np.int64)})
    return df, n_nodes


def _cuts(df):
    c1, c2 = chronological_cuts(df["time"].to_numpy(), 0.7, 0.15)
    return int(c1), int(c2)


def _group_starts(T):
    return np.searchsorted(T, T, side="left")


def _flip(df, idx):
    out = df.copy()
    idx = np.atleast_1d(np.asarray(idx, dtype=np.int64))
    out.loc[out.index[idx], "sign"] = -out["sign"].to_numpy()[idx]
    return out


# ---------------------------------------------------------------------------
# Equality with the causal engine at delay 0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tau_frac", [0.3, 0.05, float("inf")])
def test_delay0_equals_featurize(tau_frac):
    df, n = make_stream()
    c1, _ = _cuts(df)
    T = df["time"].to_numpy()
    span = float(T[c1 - 1] - T[0])
    limit = regime_limits(T, c1, "delay0")
    assert np.array_equal(limit, _group_starts(T))
    X_lim, names_lim = featurize_limit(df, n, default_components(tau_frac, 0.2, 0.2, seed=1),
                                       limit, float(T[0]), span)
    X_ref, names_ref = featurize(df, n, default_components(tau_frac, 0.2, 0.2, seed=1),
                                 float(T[0]), span)
    assert names_lim == names_ref
    assert X_lim.dtype == np.float32
    np.testing.assert_array_equal(X_lim, X_ref.astype(np.float32))


# ---------------------------------------------------------------------------
# Visibility limits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("regime", REGIMES)
def test_limits_are_monotone_causal_and_on_group_boundaries(regime):
    df, _ = make_stream()
    c1, _ = _cuts(df)
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, regime)
    rows = np.arange(len(T))
    assert np.all(np.diff(lim) >= 0)
    assert np.all(lim <= _group_starts(T))  # never a row's own or a later timestamp group
    assert np.all(lim <= rows)
    _check_limit(T, lim)  # raises when a limit splits a timestamp group


@pytest.mark.parametrize("regime,days", [("delay1", 1), ("delay7", 7), ("delay30", 30),
                                         ("delay90", 90)])
def test_delay_limits_count_events_older_than_delay(regime, days):
    df, _ = make_stream()
    c1, _ = _cuts(df)
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, regime)
    for e in range(0, len(T), 37):
        visible = int(np.sum(T < T[e] - days * DAY))
        assert lim[e] == min(visible, _group_starts(T)[e])


def test_frozen_limits_are_training_only_or_snapshots():
    df, _ = make_stream()
    c1, _ = _cuts(df)
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, "delayfrozen")
    assert np.all(lim[c1:] == c1)  # validation and test rows see the training events only
    blocks = np.r_[0, np.linspace(0.2 * c1, c1, 5).astype(np.int64)[:-1]]
    allowed = set(np.searchsorted(T, T[blocks], side="left").tolist())
    assert set(lim[:c1].tolist()) <= allowed


def test_limit_checks_reject_bad_input():
    df, n = make_stream(m=60, n_nodes=8, seed=2)
    T = df["time"].to_numpy()
    with pytest.raises(ValueError):
        featurize_limit(df, n, default_components(0.3, 0.1, 0.1), np.full(len(T), 5),
                        float(T[0]), 1.0)  # sees events after its own row
    dec = _group_starts(T).copy()
    dec[5], dec[6] = 5, 0
    with pytest.raises(ValueError):
        featurize_limit(df, n, default_components(0.3, 0.1, 0.1), dec, float(T[0]), 1.0)
    with pytest.raises(ValueError):
        regime_limits(T, 10, "delay2")


# ---------------------------------------------------------------------------
# Timestamp ties
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("regime", REGIMES)
def test_ties_share_one_visibility_limit(regime):
    df, _ = make_stream()
    c1, _ = _cuts(df)
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, regime)
    for t in np.unique(T):
        idx = np.flatnonzero(T == t)
        assert len(set(lim[idx].tolist())) == 1, "rows at one timestamp must see the same state"
        assert lim[idx[0]] <= idx[0]  # no event of the same timestamp is visible


def test_split_tie_group_is_rejected():
    T = np.array([0, 10, 10, 20], dtype=np.int64)
    with pytest.raises(ValueError):
        _check_limit(T, np.array([0, 1, 1, 2]))


# ---------------------------------------------------------------------------
# Causality under delay, frozen state included
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("regime", REGIMES)
def test_flipping_invisible_signs_leaves_row_unchanged(regime):
    df, n = make_stream()
    c1, _ = _cuts(df)
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, regime)
    X0, _ = build_lag_features(df, n, c1, lim)
    for e in (0, c1 - 1, c1, len(T) - 1, len(T) // 3):
        hidden = np.arange(lim[e], len(T))  # events a query at row e cannot see
        X1, _ = build_lag_features(_flip(df, hidden), n, c1, lim)
        np.testing.assert_array_equal(X1[e], X0[e])


@pytest.mark.parametrize("regime", REGIMES)
def test_flipping_an_event_only_changes_rows_that_can_see_it(regime):
    df, n = make_stream()
    c1, _ = _cuts(df)
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, regime)
    X0, _ = build_lag_features(df, n, c1, lim)
    for j in (3, c1 - 1, c1 + 5):
        X1, _ = build_lag_features(_flip(df, j), n, c1, lim)
        changed = np.flatnonzero((X0 != X1).any(axis=1))
        assert np.all(lim[changed] > j), f"{regime}: row(s) {changed} changed without seeing {j}"


def test_frozen_val_and_test_signs_never_enter():
    df, n = make_stream()
    c1, c2 = _cuts(df)
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, "delayfrozen")
    X0, _ = build_lag_features(df, n, c1, lim)
    X1, _ = build_lag_features(_flip(df, np.arange(c1, len(T))), n, c1, lim)
    np.testing.assert_array_equal(X1, X0)


# ---------------------------------------------------------------------------
# Feature layout
# ---------------------------------------------------------------------------

def test_feature_layout_and_groups():
    df, n = make_stream(m=120, n_nodes=10, seed=5)
    c1, _ = _cuts(df)
    lim = regime_limits(df["time"].to_numpy(), c1, "delay0")
    X, names = build_lag_features(df, n, c1, lim)
    assert X.dtype == np.float32
    assert names == lag_feature_names()
    assert X.shape == (len(df), 3 * 43 + 5)
    assert len(columns_without(names, "gaps")) == 3 * 43
    assert len(columns_without(names, "counters")) == len(names) - 3 * 12
    assert len(columns_without(names, None)) == len(names)
    for g in GROUP_FEATURES:
        assert len(columns_without(names, g)) < len(names)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _args(tmp_path, **kw):
    base = dict(train_frac=0.7, val_frac=0.15, test_frac=None, dev=False, bags=2, n_trees=20,
                jobs=1, save_preds=False, stem_params_dir=str(tmp_path / "no_stem"))
    base.update(kw)
    return argparse.Namespace(**base)


def _strip(rows):
    """Comparable view of result rows (NaN-aware through pandas)."""
    keep = ["model", "state", "subset", "auc", "macro_f1", "threshold", "n"]
    return pd.DataFrame([{k: r[k] for k in keep} for r in rows])


def _same(a, b):
    return _strip(a).equals(_strip(b))


def test_lagboost_runs_end_to_end_and_is_deterministic(tmp_path):
    df, n = make_stream()
    models = ["LagBoost", "LagLogit", "OptRep", "STEM-const", "STEM-full"]
    regimes = ["delay0", "delay30", "delayfrozen"]
    rows_a = run_dataset_seed("synth", df, n, 0, models, regimes, _args(tmp_path),
                              tmp_path / "out")
    rows_b = run_dataset_seed("synth", df, n, 0, models, regimes, _args(tmp_path),
                              tmp_path / "out")
    assert _same(rows_a, rows_b)
    for model in models:
        states = {r["state"] for r in rows_a if r["model"] == model}
        assert states == set(regimes)
    lb = [r for r in rows_a if r["model"] == "LagBoost" and r["state"] == "delay0"
          and r["subset"] == "all"]
    assert len(lb) == 1 and np.isfinite(lb[0]["auc"])
    out = tmp_path / "res"
    out.mkdir()
    written = write_results(out, rows_a)
    assert set(written["model"]) == set(models)


def test_leskovec_refit_and_ablation_names(tmp_path):
    df, n = make_stream()
    rows = run_dataset_seed("synth", df, n, 0, ["leskovec-refit", "LagBoost-nogaps"],
                            ["delay0", "delayfrozen"], _args(tmp_path), tmp_path / "o")
    assert {r["model"] for r in rows} == {"leskovec-refit", "LagBoost-nogaps"}
    assert {r["state"] for r in rows} == {"delay0", "delayfrozen"}
    assert all(0.0 <= r["auc"] <= 1.0 for r in rows if np.isfinite(r["auc"]))


def test_lagboost_seed_changes_result_and_cache_matches(tmp_path):
    df, n = make_stream()
    cache = tmp_path / "cache"
    plain = run_dataset_seed("synth", df, n, 0, ["LagBoost"], ["delay0"], _args(tmp_path),
                             tmp_path / "o")
    cached = run_dataset_seed("synth", df, n, 0, ["LagBoost"], ["delay0"], _args(tmp_path),
                              tmp_path / "o", cache_dir=cache)
    reread = run_dataset_seed("synth", df, n, 0, ["LagBoost"], ["delay0"], _args(tmp_path),
                              tmp_path / "o", cache_dir=cache)
    assert _same(plain, cached) and _same(cached, reread)
    assert any(p.name.endswith(".npy") for p in cache.iterdir())
    other = run_dataset_seed("synth", df, n, 1, ["LagBoost"], ["delay0"], _args(tmp_path),
                             tmp_path / "o")
    assert not _same(other, plain)


def test_dev_mode_is_validation_only(tmp_path):
    df, n = make_stream()
    c1, c2 = _cuts(df)
    rows = run_dataset_seed("synth", df, n, 0, ["LagBoost", "OptRep"], ["delay0", "delayfrozen"],
                            _args(tmp_path, dev=True), tmp_path / "o")
    assert rows
    assert {r["subset"] for r in rows} == {"val"}
    assert {r["n"] for r in rows} == {c2 - c1}


def test_unseen_delays_are_evaluation_only():
    """delay3/14/60/180 give valid limits between their neighbours and carry no mixture weight."""
    T = np.sort(np.random.default_rng(0).integers(0, 400 * lag.DAY, 500))
    order = ["delay0", "delay1", "delay3", "delay7", "delay14", "delay30", "delay60", "delay90",
             "delay180"]
    lims = [lag.regime_limits(T, 350, r) for r in order]
    for a, b in zip(lims[:-1], lims[1:]):
        assert np.all(b <= a)
    assert not set(lag.UNSEEN_DAYS) & set(lag.REGIMES)
    assert len(lag.MIX_P) == len(lag.REGIMES)
