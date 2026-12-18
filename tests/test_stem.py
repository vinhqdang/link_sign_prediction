import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from lsp.diagnostics import closed_triad_balance, window_edges
from lsp.metrics import brier_score, evaluate, macro_f1_threshold
from lsp.run_stream import GRIDS, parse_args, run_dataset_seed, select_setting, stream_split
from lsp.stem import (CORE_FEATURES, STEMConst, STEMNeural, STEMTime, embedding_interactions,
                      hat_basis)
from lsp.stream import default_components, feature_index, featurize
from lsp.synthetic import generate, true_beta_at


def test_synthetic_generator_is_reproducible_and_has_increasing_beta():
    a, ta = generate(n_nodes=40, n_events=400, seed=3)
    b, _ = generate(n_nodes=40, n_events=400, seed=3)
    assert a.equals(b)
    assert set(a["sign"].unique()) <= {-1, 1}
    assert a["time"].is_monotonic_increasing and (a["src"] != a["dst"]).all()
    assert np.all(np.diff(ta["beta"]) > 0)
    np.testing.assert_allclose(true_beta_at(ta, np.array([0, len(a) - 1])),
                               [ta["beta_start"], ta["beta_end"]])


def test_hat_basis_is_partition_of_unity_and_clips():
    x = np.linspace(-0.5, 1.5, 41)
    B = hat_basis(x, 8)
    assert B.shape == (41, 8)
    inside = (x >= 0) & (x <= 1)
    np.testing.assert_allclose(B[inside].sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(B[x < 0], hat_basis(np.zeros(1), 8).repeat(int((x < 0).sum()), axis=0))


def test_stem_recovers_increasing_beta_on_small_synthetic():
    df, truth = generate(n_nodes=200, n_events=5000, seed=0)
    split = stream_split(df)
    y01 = (df["sign"].to_numpy() > 0).astype(np.int64)
    c1, c2 = split["c1"], split["c2"]
    sel = select_setting(df, 200, GRIDS["small"], 0, split, y01)
    X, names = sel["X"], sel["names"]
    core = feature_index(names, CORE_FEATURES)
    Phi = X[:, core]
    sc = STEMConst(seed=0).fit(Phi[:c1], y01[:c1])
    tau_norm = (df["time"].to_numpy(np.float64) - split["t_start"]) / split["time_scale"]
    st = STEMTime(K=8, seed=0).fit(sc.scaler.transform(Phi[:c1]), tau_norm[:c1], y01[:c1],
                                   sc.J_std, sc.h0_std)
    Z = sc.scaler.transform(Phi[c2:])
    auc = roc_auc_score(y01[c2:], st.predict_proba(Z, tau_norm[c2:]))
    assert auc > 0.75, auc
    knot_times = split["t_start"] + np.linspace(0, 1, 8) * split["time_scale"]
    learned = np.asarray(st.params(knot_times)["beta_knots"])
    rho = spearmanr(learned, true_beta_at(truth, knot_times)).statistic
    assert rho > 0.6, rho
    assert st.params(knot_times)["J_hat"]["J_b"] > 0 and st.params(knot_times)["J_hat"]["J_s"] > 0


def test_stem_time_varying_fits_at_least_as_well_as_constant():
    rng = np.random.default_rng(0)
    Phi = rng.normal(size=(300, 6))
    y = (Phi @ np.array([1.0, 0.5, 0, 0, 0.3, -0.2]) + 0.2 * rng.normal(size=300) > 0).astype(int)
    sc = STEMConst().fit(Phi, y)
    st = STEMTime(K=4, seed=0)
    st.fit(sc.scaler.transform(Phi), np.linspace(0, 1, 300), y, sc.J_std, sc.h0_std)
    # the fitted model should be at least as good as the constant-temperature model on its own data
    p_time = st.predict_proba(sc.scaler.transform(Phi), np.linspace(0, 1, 300))
    p_const = sc.predict_proba(Phi)
    from sklearn.metrics import log_loss
    assert log_loss(y, p_time) <= log_loss(y, p_const) + 0.02
    assert np.all((p_time > 0) & (p_time < 1))


def test_stem_neural_runs_and_returns_probabilities():
    df, _ = generate(n_nodes=60, n_events=1200, seed=1)
    split = stream_split(df)
    y01 = (df["sign"].to_numpy() > 0).astype(np.int64)
    comps = default_components(0.3, dim=4, seed=0)
    X, names, E = featurize(df, 60, comps, split["t_start"], split["time_scale"], return_embed=True)
    core = feature_index(names, CORE_FEATURES)
    c1, c2 = split["c1"], split["c2"]
    sc = STEMConst().fit(X[:c1][:, core], y01[:c1])
    off = sc.logit_std(X[:, core])
    Xin = np.hstack([X, embedding_interactions(E, 4)])
    net = STEMNeural(max_epochs=3, seed=0).fit(Xin[:c1], off[:c1], y01[:c1],
                                               Xin[c1:c2], off[c1:c2], y01[c1:c2])
    p = net.predict_proba(Xin[c2:], off[c2:])
    assert p.shape == (len(df) - c2,)
    assert np.all((p >= 0) & (p <= 1)) and np.all(np.isfinite(p))


def test_macro_f1_threshold_and_brier():
    y = np.array([1, 1, 1, -1, -1, -1])
    p = np.array([0.9, 0.8, 0.4, 0.5, 0.2, 0.1])
    thr = macro_f1_threshold(y, p)
    best = max(evaluate(y, p, threshold=float(t))["macro_f1"] for t in p)
    assert evaluate(y, p, threshold=thr)["macro_f1"] >= best - 1e-12
    assert (p >= thr).astype(int).tolist() == [1, 1, 1, 1, 0, 0]  # threshold 0.4 is optimal here
    assert brier_score(y, p) == np.mean((p - np.array([1, 1, 1, 0, 0, 0])) ** 2)


def test_closed_triad_balance_matches_brute_force():
    rng = np.random.default_rng(2)
    n = 7
    m = 90
    src = rng.integers(0, n, m)
    dst = rng.integers(0, n, m)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    sign = np.where(rng.random(len(src)) < 0.5, 1, -1)
    times = np.arange(len(src), dtype=np.int64)  # no shared timestamps
    closed, balanced = closed_triad_balance(src, dst, sign, times, n)
    last = {}
    for i, (u, v, s) in enumerate(zip(src, dst, sign)):
        c = b = 0
        for w in range(n):
            if w in (u, v):
                continue
            if (min(u, w), max(u, w)) in last and (min(v, w), max(v, w)) in last:
                c += 1
                b += int(s * last[(min(u, w), max(u, w))] * last[(min(v, w), max(v, w))] > 0)
        assert closed[i] == c and balanced[i] == b
        last[(min(u, v), max(u, v))] = s


def test_window_edges_cover_stream_without_splitting_groups():
    times = np.repeat(np.arange(10), 7)
    edges = window_edges(times, 4)
    assert edges[0][0] == 0 and edges[-1][1] == len(times)
    for (a, b), (c, _) in zip(edges, edges[1:]):
        assert b == c and times[b - 1] != times[b]


def test_run_dataset_seed_end_to_end_on_small_synthetic(tmp_path):
    df, _ = generate(n_nodes=80, n_events=1500, seed=4)
    args = parse_args(["--grid", "none", "--out", str(tmp_path)])
    models = ["Majority", "SignedEdgeBank+Rev", "OptRep", "DecayedBalance", "STEM-const", "STEM",
              "STEM-full"]
    rows = run_dataset_seed("synthetic-test", df, 80, 0, models, args, tmp_path)
    got = pd.DataFrame(rows)
    assert set(got["subset"]) == {"all", "new_pair", "inductive"}
    assert set(got["model"]) == set(models)
    n_test = len(df) - stream_split(df)["c2"]
    assert int(got.loc[got["subset"] == "all", "n"].iloc[0]) == n_test
    assert (got["subset"] == "all").sum() == len(models)
    assert (tmp_path / "synthetic-test_stem_params.json").exists()
    auc = got["auc"].dropna()  # single-class subsets have NaN AUC
    assert auc.between(0, 1).all()
