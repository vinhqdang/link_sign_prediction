"""Tests for lsp.lag_ext: cutoff clock, arrival processes, late-tolerant updates, restoration."""


import numpy as np
import pandas as pd
import pytest

from lsp import lag, lag_ext
from lsp.lag import DAY, REGIMES, _check_limit, build_lag_features, regime_limits
from lsp.run_stream import stream_split
from lsp.stream import (NodeCounters, PairMemory, SignedSpring, SignedSpringRank,
                        TriadEvidence, _decay)

from lsp.lag_ext import (LateGaps, LateNodeCounters, LatePairMemory, LateSignedSpring,
                         LateSignedSpringRank, LateTriadEvidence, arrival_times,
                         build_arrival_features, build_clock_features, clock_reference,
                         refresh_limits, replay_arrivals)


def make_stream(m: int = 300, n_nodes: int = 14, seed: int = 0):
    """Signed stream on 6-hour slots over 120 days (many timestamp ties), no self-loops."""
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 480, size=m)) * (6 * 3600)
    src = rng.integers(0, n_nodes, size=m)
    dst = (src + rng.integers(1, n_nodes, size=m)) % n_nodes
    sign = np.where(rng.random(m) < 0.6, 1, -1)
    df = pd.DataFrame({"src": src.astype(np.int64), "dst": dst.astype(np.int64),
                       "sign": sign.astype(np.int64), "time": times.astype(np.int64)})
    return df, n_nodes


def _cut(df):
    s = stream_split(df, 0.7, 0.15)
    return int(s["c1"]), int(s["c2"]), int(s["n"])


def _perturb(df, idx, rng, n_nodes):
    """Flip signs and redraw endpoints of the events ``idx`` (times and order unchanged)."""
    out = df.copy()
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) == 0:
        return out
    out.loc[out.index[idx], "sign"] = -out["sign"].to_numpy()[idx]
    s = rng.integers(0, n_nodes, size=len(idx))
    d = (s + rng.integers(1, n_nodes, size=len(idx))) % n_nodes
    out.loc[out.index[idx], "src"] = s
    out.loc[out.index[idx], "dst"] = d
    return out


# ---------------------------------------------------------------------------
# Late-tolerant components
# ---------------------------------------------------------------------------

def _events(m=120, n_nodes=6, seed=4):
    rng = np.random.default_rng(seed)
    T = np.sort(rng.integers(0, 60, size=m)) * 3600 + 1000
    src = rng.integers(0, n_nodes, size=m)
    dst = (src + rng.integers(1, n_nodes, size=m)) % n_nodes
    sig = np.where(rng.random(m) < 0.5, 1, -1).astype(np.int64)
    return src.astype(np.int64), dst.astype(np.int64), sig, T.astype(np.int64)


def _state_features(comps, src, dst, idx_order, sig, T, t_query):
    """Apply events in the order ``idx_order`` (one at a time) and read the features of the
    pairs (0, 1), ..., at time ``t_query`` (after every event)."""
    for c in comps:
        c.reset(6, float(T.min()), 1.0 + float(T.max() - T.min()))
    for i in idx_order:
        for c in comps:
            c.apply(src[[i]], dst[[i]], sig[[i]], float(T[i]), np.array([i]))
    qs = np.array([0, 1, 2, 3, 4, 5, 0, 2])
    qd = np.array([1, 0, 3, 2, 5, 4, 2, 4])
    return np.hstack([c.features(qs, qd, float(t_query)) for c in comps])


@pytest.mark.parametrize("tau_frac", [0.3, float("inf")])
def test_late_components_in_time_order_equal_the_original_components(tau_frac):
    src, dst, sig, T = _events()
    order = np.argsort(T, kind="stable")
    for late_cls, base_cls, kw in [
        (LateNodeCounters, NodeCounters, {}), (LatePairMemory, PairMemory, {}),
        (LateTriadEvidence, TriadEvidence, {"seed": 0}),
        (LateSignedSpringRank, SignedSpringRank, {"eta_s": 0.1}),
        (LateSignedSpring, SignedSpring, {"eta_x": 0.1, "seed": 0}),
    ]:
        late = _state_features([late_cls(tau_frac, **kw)], src, dst, order, sig, T, T.max() + 1)
        base = late_cls.__mro__[1](tau_frac, **kw)
        base.reset(6, float(T.min()), 1.0 + float(T.max() - T.min()))
        # the original components update one timestamp group at a time
        starts = np.flatnonzero(np.r_[True, np.diff(T[order]) != 0])
        ends = np.r_[starts[1:], len(order)]
        for a, b in zip(starts, ends):
            sel = order[a:b]
            base.update(src[sel], dst[sel], sig[sel], float(T[sel[0]]))
        ref = base.features(np.array([0, 1, 2, 3, 4, 5, 0, 2]), np.array([1, 0, 3, 2, 5, 4, 2, 4]),
                            float(T.max() + 1))
        np.testing.assert_array_equal(late, ref, err_msg=late_cls.__name__)


@pytest.mark.parametrize("tau_frac", [0.3, float("inf")])
def test_counts_pairs_triads_and_gaps_do_not_depend_on_arrival_order(tau_frac):
    """Events applied in a random order (late ones included) give the in-order features."""
    src, dst, sig, T = _events(seed=9)
    rng = np.random.default_rng(3)
    order = np.argsort(T, kind="stable")
    shuffled = rng.permutation(len(T))
    tq = T.max() + 1
    for cls, kw in [(LateNodeCounters, {}), (LatePairMemory, {}),
                    (LateTriadEvidence, {"seed": 0})]:
        a = _state_features([cls(tau_frac, **kw)], src, dst, order, sig, T, tq)
        b = _state_features([cls(tau_frac, **kw)], src, dst, shuffled, sig, T, tq)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-10, err_msg=cls.__name__)
    a = _state_features([LateGaps(0.0)], src, dst, order, sig, T, tq)
    b = _state_features([LateGaps(0.0)], src, dst, shuffled, sig, T, tq)
    np.testing.assert_array_equal(b, a)


def test_counter_late_event_adds_its_decayed_weight():
    comp = LateNodeCounters(0.3)
    comp.reset(3, 0.0, 100.0)
    tau = comp.tau
    comp.apply(np.array([0]), np.array([1]), np.array([1]), 50.0, np.array([0]))
    comp.apply(np.array([0]), np.array([2]), np.array([1]), 20.0, np.array([1]))  # late
    assert comp.last_out[0] == 50.0
    assert comp.out_pos[0] == pytest.approx(1.0 + _decay(30.0, tau))


# ---------------------------------------------------------------------------
# Equalities named in the protocol
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("regime", ["delay0", "delay7"])
def test_cutoff_clock_at_delay0_equals_build_lag_features(regime):
    df, n = make_stream()
    c1, _, _ = _cut(df)
    T = df["time"].to_numpy()
    limit = regime_limits(T, c1, regime)
    X_ref, names = build_lag_features(df, n, c1, limit)
    X, names2 = build_clock_features(df, n, c1, limit, T)  # query clock = event clock
    assert names2 == names
    np.testing.assert_array_equal(X, X_ref)


def test_arrival_at_event_time_equals_build_lag_features_delay0():
    df, n = make_stream()
    c1, _, _ = _cut(df)
    T = df["time"].to_numpy()
    X_ref, names = build_lag_features(df, n, c1, regime_limits(T, c1, "delay0"))
    X, names2 = build_arrival_features(df, n, c1, T, np.arange(len(T)))
    assert names2 == names
    np.testing.assert_array_equal(X, X_ref)


@pytest.mark.parametrize("days", [1, 7])
def test_arrival_after_a_constant_delay_equals_the_delay_features(days):
    df, n = make_stream()
    c1, _, _ = _cut(df)
    T = df["time"].to_numpy()
    X_ref, _ = build_lag_features(df, n, c1, regime_limits(T, c1, f"delay{days}"))
    X, _ = build_arrival_features(df, n, c1, T + days * DAY, np.arange(len(T)))
    np.testing.assert_array_equal(X, X_ref)


def test_clock_reference_must_not_precede_the_visible_events():
    df, n = make_stream()
    c1, _, _ = _cut(df)
    T = df["time"].to_numpy()
    limit = regime_limits(T, c1, "delay7")
    bad = T - 8 * DAY  # earlier than the last visible event of the late rows
    with pytest.raises(ValueError):
        build_clock_features(df, n, c1, limit, bad)


def test_arrival_before_own_time_is_rejected():
    df, n = make_stream()
    c1, _, _ = _cut(df)
    T = df["time"].to_numpy()
    with pytest.raises(ValueError):
        replay_arrivals(df, n, lag_ext.lag_components(float(T[c1 - 1] - T[0])), T - 1,
                        np.arange(len(T)), float(T[0]), float(T[c1 - 1] - T[0]))


# ---------------------------------------------------------------------------
# Causality of the new builders
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("regime", ["delay7", "delayfrozen"])
def test_cutoff_clock_rows_ignore_hidden_events(regime):
    df, n = make_stream()
    c1, _, _ = _cut(df)
    T = df["time"].to_numpy()
    limit = regime_limits(T, c1, regime)
    ref = clock_reference(T, regime, limit)
    X0, _ = build_clock_features(df, n, c1, limit, ref)
    rng = np.random.default_rng(5)
    for e in (0, c1 - 1, c1 + 2, len(T) - 1):
        hidden = np.arange(limit[e], len(T))
        hidden = hidden[hidden != e]  # the query's own event is its input
        X1, _ = build_clock_features(_perturb(df, hidden, rng, n), n, c1, limit, ref)
        np.testing.assert_array_equal(X1[e], X0[e], err_msg=f"{regime} row {e}")


@pytest.mark.parametrize("process", ["rand7", "neg30", "rand90"])
def test_arrival_rows_ignore_events_that_have_not_arrived(process):
    df, n = make_stream()
    c1, _, _ = _cut(df)
    T = df["time"].to_numpy()
    E = np.random.default_rng(12345).exponential(1.0, size=len(T))
    arrival = arrival_times(process, T, df["sign"].to_numpy(), E)
    rows = np.arange(len(T))
    X0, _ = build_arrival_features(df, n, c1, arrival, rows)
    rng = np.random.default_rng(6)
    for e in (c1, c1 + 5, len(T) - 1, len(T) // 2):
        hidden = np.flatnonzero(arrival >= T[e])
        hidden = hidden[hidden != e]  # the query's own event is its input
        X1, _ = build_arrival_features(_perturb(df, hidden, rng, n), n, c1, arrival, rows)
        np.testing.assert_array_equal(X1[e], X0[e], err_msg=f"{process} row {e}")


def test_refresh_limits_are_causal_snapshots():
    df, n = make_stream()
    T = df["time"].to_numpy()
    for days in (1, 7):
        lim = refresh_limits(T, days)
        _check_limit(T, lim)
        assert np.all(np.diff(lim) >= 0) and np.all(lim <= np.arange(len(T)))
        snap = T[0] + ((T - T[0]) // (days * DAY)) * (days * DAY)
        for e in range(0, len(T), 29):
            assert lim[e] == min(int(np.sum(T < snap[e])), int(np.searchsorted(T, T[e], "left")))


def test_arrival_processes_have_the_stated_delays():
    df, _ = make_stream()
    T = df["time"].to_numpy()
    sign = df["sign"].to_numpy()
    E = np.random.default_rng(12345).exponential(1.0, size=len(T))
    neg = arrival_times("neg7", T, sign, E) - T
    np.testing.assert_array_equal(neg, np.where(sign < 0, 7 * DAY, 0))
    rnd = arrival_times("rand30", T, sign, E) - T
    assert np.all(rnd >= 0)
    np.testing.assert_array_equal(rnd, np.trunc(E * 30 * DAY).astype(np.int64))
    with pytest.raises(ValueError):
        arrival_times("refresh7", T, sign, E)


# ---------------------------------------------------------------------------
# Experiments on a small stream
# ---------------------------------------------------------------------------

def _D(df, n, c1, c2, n_rows):
    return lag_ext._Data(df, n, c1, c2, n_rows, seed=0, bags=2, n_trees=20)


def _feats(df, n, exp):
    c1, c2, nr = _cut(df)
    E = np.random.default_rng(lag_ext.ARRIVAL_SEED).exponential(1.0, size=nr) \
        if exp == "arrival" else None
    feats, _ = lag_ext.load_features(exp, df, n, c1, nr, "synth", None, E, 1)
    return feats, c1, c2, nr


def test_restore_all_equals_the_delay0_predictions():
    df, n = make_stream()
    feats, c1, c2, nr = _feats(df, n, "restore")
    rows = lag_ext.exp_restore(_D(df, n, c1, c2, nr), feats)
    fresh0 = [r for r in rows if r[0] == "delay0" and r[1] == "FreshBoost"][0]
    for state in REGIMES[1:]:
        allr = [r for r in rows if r[0] == state and r[1] == "Restore-all"][0]
        np.testing.assert_array_equal(allr[2], fresh0[2])
        np.testing.assert_array_equal(allr[3], fresh0[3])
    fb = {r[0]: r for r in rows if r[1] == "FreshBoost"}
    assert set(fb) == set(REGIMES)
    some = [r for r in rows if r[1] == "Restore-gaps" and r[0] == "delay7"][0]
    assert not np.array_equal(some[3], fb["delay7"][3])  # the delayed gaps are not restored


def test_ladder_column_sets_are_nested():
    names = lag.lag_feature_names()
    sets = []
    for _, groups in lag_ext.LADDER_STEPS:
        bases = [b for g in groups for b in lag.GROUP_FEATURES[g]]
        sets.append(set(lag_ext.columns_for(names, bases).tolist()))
    assert all(a < b for a, b in zip(sets[:-1], sets[1:]))
    assert sets[-1] == set(range(len(names))) - set(
        lag_ext.columns_for(names, lag.GROUP_FEATURES["spring"]).tolist())


@pytest.mark.parametrize("exp", ["clock", "ladder", "restore", "arrival"])
def test_experiment_functions_produce_valid_predictions(exp):
    df, n = make_stream()
    feats, c1, c2, nr = _feats(df, n, exp)
    preds = lag_ext.EXP_FUNCS[exp](_D(df, n, c1, c2, nr), feats)
    states = {p[0] for p in preds}
    models = {p[1] for p in preds}
    if exp == "clock":
        assert models == set(lag_ext.CLOCK_MODELS) and states == set(REGIMES)
    elif exp == "ladder":
        assert models == {m for m, _ in lag_ext.LADDER_STEPS} and states == set(REGIMES)
    elif exp == "restore":
        assert models == {"FreshBoost"} | set(lag_ext.RESTORE_SETS)
    else:
        assert states == set(lag_ext.ARRIVAL_STATES) and models == {"LagBoost", "FreshBoost"}
    for _, _, p_va, p_te, _, _ in preds:
        assert len(p_va) == c2 - c1 and len(p_te) == nr - c2
        assert np.all((p_te >= 0) & (p_te <= 1))


def test_run_dataset_seed_writes_result_rows_and_predictions(tmp_path, monkeypatch):
    """The real scoring path, with the macro-F1 threshold search replaced by a fixed threshold
    (a test-time speed-up; the search is covered by tests/test_metrics.py)."""
    from lsp import run_stream
    monkeypatch.setattr(run_stream, "macro_f1_threshold", lambda y, p: 0.5)
    df, n = make_stream()
    rows = lag_ext.run_dataset_seed("synth", df, n, 0, "arrival", tmp_path / "o",
                                    cache_dir=tmp_path / "cache", save_preds=True, jobs=1,
                                    bags=2, n_trees=20)
    assert {r["state"] for r in rows} == set(lag_ext.ARRIVAL_STATES)
    assert {r["model"] for r in rows} == {"LagBoost", "FreshBoost"}
    assert set(rows[0]) == set(run_stream.RESULT_COLUMNS)
    assert all(np.isfinite(r["auc"]) for r in rows if r["subset"] == "all")
    assert len(list((tmp_path / "o" / "preds_val").glob("*.npz"))) == 2 * len(lag_ext.ARRIVAL_STATES)
    assert list((tmp_path / "cache").glob("*arr__rand7.npy"))
    assert list((tmp_path / "cache").glob("*lag__delay0.npy"))
