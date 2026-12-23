"""Tests for lsp.lag: visibility limits under label delay, causality, ties and the pipeline."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lsp import lag
from lsp.data import DATASETS
from lsp.graph import build_from_df
from lsp.lag import (GROUP_FEATURES, REGIMES, _check_limit, build_lag_features,
                     columns_without, featurize_limit, lag_feature_names, regime_limits,
                     run_dataset_seed)
from lsp.models.leskovec import LeskovecFeatures
from lsp.run_stream import EMBED_DIM, featurise_setting, stream_split, write_results
from lsp.splits import chronological_cuts
from lsp.stem import embedding_interactions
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


# ---------------------------------------------------------------------------
# leskovec-live: features on the events visible to each query
# ---------------------------------------------------------------------------

def _live_stream():
    df, n = make_stream(m=300, n_nodes=12, seed=3)  # small node set: repeated, flipped pairs
    c1, _ = _cuts(df)
    return df, n, c1


@pytest.mark.parametrize("regime", ["delay0", "delay7", "delay30", "delayfrozen"])
def test_live_features_equal_static_features_on_visible_graph(regime):
    df, n, c1 = _live_stream()
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, regime)
    rows = np.sort(np.random.default_rng(1).choice(len(T), size=80, replace=False))
    F = lag.live_leskovec_features(df, n, lim, rows)
    assert F.shape == (len(rows), 23)
    repeated = flipped = 0
    for k, i in enumerate(rows):
        L = int(lim[i])
        u, v = int(df["src"].iloc[i]), int(df["dst"].iloc[i])
        prior = df.iloc[:L]
        same = prior[(prior["src"] == u) & (prior["dst"] == v)]
        if len(same):
            repeated += 1
            flipped += int(same["sign"].nunique() > 1)
        ref = LeskovecFeatures(build_from_df(prior, n)).features(np.array([u]), np.array([v]))[0]
        np.testing.assert_array_equal(F[k], ref, err_msg=f"{regime} row {i} limit {L}")
    assert repeated >= 10 and flipped >= 3  # the check covers repeated and sign-changed pairs


def test_live_features_ignore_hidden_events():
    df, n, c1 = _live_stream()
    T = df["time"].to_numpy()
    rows = np.arange(len(T))
    rng = np.random.default_rng(7)
    for regime in ("delay7", "delayfrozen"):
        lim = regime_limits(T, c1, regime)
        F0 = lag.live_leskovec_features(df, n, lim, rows)
        for i in (0, 40, c1 - 1, c1 + 3, len(T) - 1):
            mod = df.copy()
            hidden = [j for j in range(lim[i], len(T)) if j != i]
            for j in hidden:  # rewrite the sign and the endpoints of every hidden event
                mod.loc[mod.index[j], "sign"] = -int(df["sign"].iloc[j])
                s = int(rng.integers(0, n))
                d = int((s + rng.integers(1, n)) % n)
                mod.loc[mod.index[j], "src"] = s
                mod.loc[mod.index[j], "dst"] = d
            F1 = lag.live_leskovec_features(mod, n, lim, rows)
            np.testing.assert_array_equal(F1[i], F0[i], err_msg=f"{regime} row {i}")


def test_live_features_reject_bad_limits():
    df, n, c1 = _live_stream()
    T = df["time"].to_numpy()
    with pytest.raises(ValueError):
        lag.live_leskovec_features(df, n, np.full(len(T), 5), np.arange(len(T)))  # sees itself
    lim = regime_limits(T, c1, "delay7")
    with pytest.raises(ValueError):
        lag.live_leskovec_features(df, n, lim[::-1].copy(), np.arange(10))


def test_live_refit_equals_refit_when_the_visible_graph_is_fixed():
    """Under delayfrozen every query sees the training events only, so the live features are
    the static ones and leskovec-live must equal leskovec-refit."""
    df, n, c1 = _live_stream()
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, "delayfrozen")
    P_refit = lag.refit_predictions(df, n, 0, c1, len(T), lim, T)
    P_live = lag.live_refit_predictions(df, n, 0, c1, len(T), lim, T)
    np.testing.assert_allclose(P_live, P_refit, rtol=0, atol=1e-12)


def test_live_predictions_handle_constant_models():
    df, n, c1 = _live_stream()
    F = np.ones((4, 23))
    assert np.all(lag._predict_live(lag._ConstRate(0.3), F) == 0.3)
    empty = lag._visible_model(df, n, 0, 0)  # no visible event: constant rate
    assert isinstance(empty, lag._ConstRate)
    np.testing.assert_array_equal(lag._predict_live(empty, F), np.full(4, 0.5))
    assert lag._predict_live(empty, np.zeros((0, 23))).shape == (0,)


def test_leskovec_live_and_lagboost_d_run_end_to_end(tmp_path):
    df, n = make_stream()
    rows = run_dataset_seed("synth", df, n, 0, ["leskovec-live", "LagBoost-D"],
                            ["delay0", "delay30", "delayfrozen"], _args(tmp_path),
                            tmp_path / "o")
    assert {r["model"] for r in rows} == {"leskovec-live", "LagBoost-D"}
    assert all(np.isfinite(r["auc"]) for r in rows if r["subset"] == "all")
    again = run_dataset_seed("synth", df, n, 0, ["LagBoost-D"], ["delay30"], _args(tmp_path),
                             tmp_path / "o")
    same = [r for r in rows if r["model"] == "LagBoost-D" and r["state"] == "delay30"]
    assert _same(again, same)


# ---------------------------------------------------------------------------
# LagBoost-D: staleness column
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("regime,days", [("delay0", 0), ("delay1", 1), ("delay3", 3),
                                         ("delay30", 30), ("delay180", 180)])
def test_staleness_of_finite_delays_is_the_delay(regime, days):
    df, _, c1 = _live_stream()
    col = lag.staleness_column(df["time"].to_numpy(), c1, regime)
    np.testing.assert_allclose(col, np.full(len(df), np.log1p(days)), rtol=0, atol=0)


def test_staleness_of_frozen_snapshot_is_time_since_snapshot():
    """Frozen staleness is t_i - T_freeze, T_freeze being the time of the last visible event
    (the stream start T[0] when no event is visible)."""
    df, _, c1 = _live_stream()
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, "delayfrozen")
    col = lag.staleness_column(T, c1, "delayfrozen")
    expected = []
    for i in range(len(T)):
        t_freeze = T[lim[i] - 1] if lim[i] > 0 else T[0]
        expected.append(max(0, T[i] - t_freeze) / lag.DAY)
    np.testing.assert_allclose(col, np.log1p(np.asarray(expected)), rtol=0, atol=1e-12)
    assert col.min() >= 0 and col.max() > 0
    assert np.any(lim == 0) and np.any(lim > 0)  # both branches of freeze_time are exercised
    np.testing.assert_array_equal(lag.freeze_time(T, lim)[lim > 0], T[lim[lim > 0] - 1])
    with pytest.raises(ValueError):
        lag.staleness_column(T, c1, "delay2")


def test_staleness_ignores_timestamps_of_hidden_events():
    """With the limits fixed, moving the timestamps of events hidden from row i (order kept)
    leaves row i's staleness unchanged. Its own time, the last visible event and, for an empty
    snapshot, the stream start are the only timestamps it may read."""
    df, _, c1 = _live_stream()
    T = df["time"].to_numpy()
    m = len(T)
    lim = regime_limits(T, c1, "delayfrozen")
    col = lag.staleness_column(T, c1, "delayfrozen", limit=lim)
    rng = np.random.default_rng(11)
    rows = sorted(set([0, 1, c1 - 1, c1, c1 + 1, m - 1] + list(rng.choice(m, 20, replace=False))))
    for i in rows:
        for _ in range(3):
            T2 = T.copy()
            lo = int(lim[i])
            ref_idx = lo - 1 if lo > 0 else 0
            # events between the snapshot and row i (hidden, earlier than i): squeeze into
            # [T_freeze, T[i]] by a monotone integer map; the snapshot event itself stays put
            base = T[ref_idx]
            for j in range(max(lo, ref_idx + 1), i):
                T2[j] = base + (T[j] - base) // 2
            # hidden events after row i: shift all of them by one common positive amount
            shift = int(rng.integers(1, 10 * lag.DAY))
            T2[i + 1:] = T[i + 1:] + shift
            assert np.all(np.diff(T2) >= 0)
            col2 = lag.staleness_column(T2, c1, "delayfrozen", limit=lim)
            assert col2[i] == col[i], f"row {i}: staleness read a hidden timestamp"
    # the visible snapshot time is read: moving it changes the staleness of a row that has one
    i = c1 + 1
    assert lim[i] > 1
    T3 = T.copy()
    T3[lim[i] - 1] -= 1
    assert lag.staleness_column(T3, c1, "delayfrozen", limit=lim)[i] != col[i]


# ---------------------------------------------------------------------------
# STEM-N: inputs under a visibility limit
# ---------------------------------------------------------------------------

def test_stemn_inputs_at_delay0_equal_the_stream_engine_inputs():
    df, n = make_stream()
    c1, c2 = _cuts(df)
    split = stream_split(df)
    hp = {"tau_frac": 0.3, "eta_s": 0.1, "eta_x": 0.1}
    X, _, E, _ = featurise_setting(df, n, hp, 0, split)
    ref = np.hstack([X, embedding_interactions(E, EMBED_DIM)])
    lim = regime_limits(df["time"].to_numpy(), c1, "delay0")
    mine, _ = lag.build_stemn_inputs(df, n, c1, lim, 0.3, 0.1, 0.1, seed=0)
    np.testing.assert_allclose(mine, ref, rtol=0, atol=1e-12)


def test_stemn_inputs_do_not_use_hidden_events():
    df, n = make_stream()
    c1, _ = _cuts(df)
    T = df["time"].to_numpy()
    lim = regime_limits(T, c1, "delay30")
    X0, _ = lag.build_stemn_inputs(df, n, c1, lim, 0.3, 0.1, 0.1, seed=0)
    for e in (0, c1 - 1, c1, len(T) // 2):
        X1, _ = lag.build_stemn_inputs(_flip(df, np.arange(lim[e], len(T))), n, c1, lim,
                                       0.3, 0.1, 0.1, seed=0)
        np.testing.assert_array_equal(X1[e], X0[e])


def test_new_models_dev_mode_is_validation_only(tmp_path):
    df, n = make_stream()
    c1, c2 = _cuts(df)
    rows = run_dataset_seed("synth", df, n, 0, ["STEM-N", "LagBoost-D", "leskovec-live"],
                            ["delay0", "delayfrozen"], _args(tmp_path, dev=True), tmp_path / "o")
    assert {r["model"] for r in rows} == {"STEM-N", "LagBoost-D", "leskovec-live"}
    assert {r["subset"] for r in rows} == {"val"}
    assert {r["n"] for r in rows} == {c2 - c1}


def test_stemn_runs_under_regimes(tmp_path):
    df, n = make_stream()
    rows = run_dataset_seed("synth", df, n, 0, ["STEM-N"], ["delay0", "delay30", "delayfrozen"],
                            _args(tmp_path), tmp_path / "o")
    assert {r["state"] for r in rows if r["model"] == "STEM-N"} == {
        "delay0", "delay30", "delayfrozen"}
    assert all(np.isfinite(r["auc"]) for r in rows if r["subset"] == "all")


@pytest.mark.skipif(not DATASETS["bitcoin-alpha"].cache_path().exists(),
                    reason="bitcoin-alpha data not present")
def test_stemn_delay0_matches_stored_stream_result(tmp_path):
    """STEM-N at delay0 against results/stream (bitcoin-alpha, seed 0, stream state, all)."""
    from lsp.data import load_dataset
    root = Path(__file__).resolve().parents[1]
    stored = pd.read_csv(root / "results" / "stream" / "results.csv")
    ref = stored[(stored["dataset"] == "bitcoin-alpha") & (stored["model"] == "STEM-N")
                 & (stored["seed"] == 0) & (stored["subset"] == "all")
                 & (stored["state"] == "stream")]["auc"].item()
    df, n = load_dataset("bitcoin-alpha")
    rows = run_dataset_seed("bitcoin-alpha", df, n, 0, ["STEM-N"], ["delay0"],
                            _args(tmp_path, bags=2,
                                  stem_params_dir=str(root / "results" / "stream")),
                            tmp_path / "o")
    got = [r for r in rows if r["subset"] == "all"][0]["auc"]
    assert abs(got - ref) < 1e-3, (got, ref)
