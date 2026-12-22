"""Tests for lsp.paper: weighted AUC, cluster bootstrap, macro names, source choice, and a tiny
end-to-end run on synthetic predictions (the dataset loader is replaced by a synthetic frame)."""

import re

import numpy as np
import pandas as pd
import pytest

from lsp import paper
from lsp.stats import auc_from_scores


def _scores_with_ties(seed: int, n: int = 40):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(np.int64)
    s = np.round(rng.normal(size=n) + 0.7 * y, 1)  # one decimal: many ties
    return y, s


def test_weighted_auc_equals_brute_force_with_repeated_rows_and_ties():
    for seed in range(5):
        y, s = _scores_with_ties(seed)
        rng = np.random.default_rng(100 + seed)
        w = rng.integers(0, 4, size=y.size)  # zero weights included
        rep = np.repeat(np.arange(y.size), w)
        if len(np.unique(y[rep])) < 2:
            continue
        brute = auc_from_scores(y[rep], s[rep])
        assert abs(paper.weighted_auc(y, s, w) - brute) < 1e-12


def test_weighted_auc_unit_weights_match_rank_auc_and_batch_rows_agree():
    y, s = _scores_with_ties(7, n=60)
    assert abs(paper.weighted_auc(y, s, np.ones(y.size)) - auc_from_scores(y, s)) < 1e-12
    prep = paper._prepare(y, s)
    W = np.random.default_rng(3).integers(0, 3, size=(4, y.size)).astype(np.float64)
    batch = paper._auc_rows(W, prep)
    for r in range(W.shape[0]):
        single = paper.weighted_auc(y, s, W[r])
        assert abs(batch[r] - single) < 1e-12 or (np.isnan(batch[r]) and np.isnan(single))


def test_weighted_auc_is_nan_when_a_class_has_no_weight():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.1, 0.4, 0.2, 0.9])
    assert np.isnan(paper.weighted_auc(y, s, np.array([1.0, 1.0, 0.0, 0.0])))


def test_cluster_bootstrap_with_one_event_per_node_is_the_ordinary_bootstrap():
    """Every source node has one event: resampling nodes = resampling events."""
    n, n_boot, seed = 50, 60, 11
    rng = np.random.default_rng(5)
    y = (rng.random(n) < 0.5).astype(np.int64)
    s = rng.normal(size=n) + 0.5 * y
    codes = np.arange(n)
    draws = paper.cluster_auc_draws(y, {"m": s}, codes, n, n_boot=n_boot, seed=seed)["m"]
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))  # ordinary bootstrap
    for b in range(n_boot):
        yb, sb = y[idx[b]], s[idx[b]]
        if 0 < yb.sum() < yb.size:
            assert abs(draws[b] - auc_from_scores(yb, sb)) < 1e-12
        else:
            assert np.isnan(draws[b])


def test_cluster_bootstrap_weights_are_source_multiplicities():
    """Events of a drawn source count with the multiplicity of that draw (brute force)."""
    rng = np.random.default_rng(21)
    n, U, n_boot, seed = 80, 12, 30, 4
    codes = rng.integers(0, U, size=n)
    codes[:U] = np.arange(U)  # every node has at least one event
    y = (rng.random(n) < 0.5).astype(np.int64)
    s = np.round(rng.normal(size=n) + 0.6 * y, 1)
    draws = paper.cluster_auc_draws(y, {"m": s}, codes, U, n_boot=n_boot, seed=seed)["m"]
    counts = np.random.default_rng(seed).integers(0, U, size=(n_boot, U))
    for b in range(n_boot):
        mult = np.bincount(counts[b], minlength=U)
        rep = np.repeat(np.arange(n), mult[codes])
        if len(np.unique(y[rep])) < 2:
            assert np.isnan(draws[b])
        else:
            assert abs(draws[b] - auc_from_scores(y[rep], s[rep])) < 1e-12


def test_macro_names_are_letters_only_unique_and_spelled_out():
    lookup = {}
    models = ["LagBoost", "LagBoost-uniform", "LagBoost-matched", "STEM-const", "STEM-full",
              "SignDyG-reimpl", "SignedEdgeBank+Rev", "LagBoost-nocounters", "OptRep"]
    for ds in paper.DATASETS:
        for st in paper.STATES:
            for m in models:
                lookup[(ds, st, m, "auc")] = (0.6, 0.0, 10)
    text = paper.numbers_tex(lookup)
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{", text)
    assert len(names) == len(set(names)) == len(lookup)
    assert all(re.fullmatch(r"[A-Za-z]+", n) for n in names)
    assert "\\newcommand{\\aucLagBoostAlphaZero}{0.600}" in text
    assert "\\newcommand{\\aucLagBoostuniformOtcOneEighty}{" in text
    assert "\\newcommand{\\aucSignedEdgeBankRevWikiFrozen}{" in text
    assert "\\newcommand{\\aucLagBoostnocountersRedditThirty}{" in text


def test_macro_name_collision_is_an_error():
    lookup = {("bitcoin-alpha", "delay0", "A-B", "auc"): (0.5, 0.0, 10),
              ("bitcoin-alpha", "delay0", "AB", "auc"): (0.6, 0.0, 10)}
    with pytest.raises(ValueError, match="collision"):
        paper.numbers_tex(lookup)


def test_choose_takes_the_source_with_most_seeds_then_the_earlier_one():
    key = ("bitcoin-alpha", "delay0", "M")
    a = paper.Source("lag", True, preds={key: {0: "a0"}}, results={})
    b = paper.Source("stream", False, preds={key: {0: "b0", 1: "b1"}}, results={})
    assert paper.choose([a, b], key).source.name == "stream"
    c = paper.Source("lag2", True, preds={key: {0: "c0", 1: "c1"}}, results={})
    assert paper.choose([a, c, b], key).source.name == "lag2"  # tie of 2: the earlier one
    assert paper.choose([a, b], key, lag_only=True).source.name == "lag"
    assert paper.choose([a, b], ("x", "delay0", "M")) is None


# ---------------------------------------------------------------------------
# Tiny synthetic end-to-end run
# ---------------------------------------------------------------------------

def _toy_df(seed: int = 0, n_nodes: int = 60, n_edges: int = 900):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n_nodes, n_edges)
    dst = rng.integers(0, n_nodes, n_edges)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    faction = rng.integers(0, 2, n_nodes)
    sign = np.where(faction[src] == faction[dst], 1, -1)
    sign = np.where(rng.random(sign.size) < 0.1, -sign, sign)
    time = np.sort(rng.integers(0, 400, sign.size)).astype(np.int64)  # ties in time
    df = pd.DataFrame({"src": src.astype(np.int64), "dst": dst.astype(np.int64),
                       "sign": sign.astype(np.int64), "time": time})
    return df, n_nodes


def _save_run(root, lag: bool, ds: str, states, models, seeds, y_test, rng, boost=0.6):
    preds = root / "preds"
    preds.mkdir(parents=True, exist_ok=True)
    rows = []
    for st in states:
        for m in models:
            for s in seeds:
                p = np.clip(0.5 + boost * (y_test - 0.5) + 0.35 * (rng.random(y_test.size) - 0.5),
                            0.001, 0.999).astype(np.float32)
                mind = rng.random(y_test.size) < 0.5
                name = f"{ds}_{st}_{m}_s{s}.npz" if lag else f"{ds}_stream_{m}_s{s}.npz"
                np.savez_compressed(preds / name, p=p, y=y_test.astype(np.int8),
                                    m_all=np.ones(y_test.size, bool), m_inductive=mind)
                auc = auc_from_scores(y_test, p.astype(np.float64))
                rows.append({"dataset": ds, "model": m, "seed": s, "subset": "all",
                             "state": st if lag else "stream", "cut": "0.70/0.15",
                             "n": y_test.size, "auc": auc, "macro_f1": 0.5, "f1_neg": 0.4})
    pd.DataFrame(rows).to_csv(root / "results.csv", index=False)


@pytest.fixture()
def toy_runs(tmp_path):
    df, n_nodes = _toy_df()
    ts = paper.build_testset("bitcoin-alpha", df, n_nodes)
    rng = np.random.default_rng(9)
    lag = tmp_path / "lag_a"
    stream = tmp_path / "stream"
    _save_run(lag, True, "bitcoin-alpha", paper.SIX, ["LagBoost", "FreshBoost"], [0, 1, 2],
              ts.y, rng, boost=0.8)
    _save_run(lag, True, "bitcoin-alpha", ["delay0"], ["DyGFormer"], [0], ts.y, rng, boost=0.5)
    _save_run(stream, False, "bitcoin-alpha", ["delay0"], ["TGN", "DyGFormer", "STEM-full"],
              [0, 1, 2, 3], ts.y, rng, boost=0.6)
    return df, n_nodes, lag, stream


def test_end_to_end_on_synthetic_runs(toy_runs, tmp_path):
    df, n_nodes, lag, stream = toy_runs
    def loader(name):  # other datasets fail to load and show as --
        if name != "bitcoin-alpha":
            raise KeyError(name)
        return df, n_nodes

    res = paper.build_all([str(lag)], str(stream), ["bitcoin-alpha", "wiki-rfa"], n_boot=200,
                          boot_seed=0, loader=loader)
    assert res["tests_loaded"] == ["bitcoin-alpha"]
    lk = res["lookup"]
    # LagBoost comes from the lag run (only source); its AUC is the mean of the three seeds
    long = res["long"]
    lb_auc = long[(long["model"] == "LagBoost") & (long["state"] == "delay0")
                  & (long["metric"] == "auc")]
    assert len(lb_auc) == 3 and lb_auc["source"].nunique() == 1
    assert abs(lk[("bitcoin-alpha", "delay0", "LagBoost", "auc")][0]
               - lb_auc["value"].mean()) < 1e-12
    # the recomputed AUC agrees with results.csv (both from the same predictions)
    d = long.pivot_table(index=["state", "model", "seed"], columns="metric", values="value")
    assert np.nanmax(np.abs(d["auc"] - d["auc_recomputed"])) < 1e-6
    # delay0 sources: TGN and STEM-full have 4 seeds in the stream run; DyGFormer has 1 seed in
    # the lag run and 4 in the stream run, so the stream run is chosen (most seeds)
    assert lk[("bitcoin-alpha", "delay0", "TGN", "auc")][2] == 4
    assert lk[("bitcoin-alpha", "delay0", "DyGFormer", "auc")][2] == 4
    assert long[(long["model"] == "DyGFormer") & (long["state"] == "delay0")]["source"].eq(
        "stream").all()
    # tests: family A rows for the dataset, finite CI and Holm >= raw p
    t = res["tests"]
    ok = t[(t.family == "A") & (t.status == "ok")]
    assert set(ok.model_b) >= {"TGN", "STEM-full", "DyGFormer"}
    assert ok[["ci_lo", "ci_hi", "delong_p", "holm_p"]].notna().all().all()
    assert (ok.holm_p >= ok.delong_p - 1e-12).all()
    assert (ok.ci_lo <= ok.ci_hi).all()
    # the toy predictions are not tied after float32 storage, so the stored-probability gap is ~0
    assert ok["float32_gap_b"].lt(1e-6).all() and ok["float32_gap_a"].lt(1e-6).all()
    assert (t.dataset == "wiki-rfa").sum() == 0  # no test set for wiki-rfa: no rows for it
    # decomposition: no delay-0 gap, and the identity remaining = drop - recovered
    dec = res["decomp"]
    assert dec.loc[dec.regime == "delay0", "auc_fresh_drop"].abs().max() < 1e-12
    assert np.allclose(dec.auc_remaining, dec.auc_fresh_drop - dec.auc_recovered, equal_nan=True)
    assert np.allclose(dec.logloss_remaining, dec.logloss_fresh_drop - dec.logloss_recovered,
                       equal_nan=True)
    # cold start: shares are nested
    cs = res["coldstart"]
    assert (cs.share_neither <= cs.share_no_visible_src + 1e-12).all()
    assert (cs.share_neither <= cs.share_no_visible_dst + 1e-12).all()
    assert cs.loc[cs.regime == "delay0", "share_no_visible_src"].between(0, 1).all()


def test_build_writes_latex_with_booktabs_and_labels(toy_runs):
    df, n_nodes, lag, stream = toy_runs
    res = paper.build_all([str(lag)], str(stream), ["bitcoin-alpha"], n_boot=50, boot_seed=0,
                          loader=lambda name: (df, n_nodes))
    fresh = res["tex"]["fresh.tex"]
    assert "\\toprule" in fresh and "\\bottomrule" in fresh and "\\label{tab:fresh}" in fresh
    assert "\\begin{table}[t]" in fresh and "\\caption{" in fresh
    assert "LagBoost" in fresh and "CausalLR" in fresh
    assert "\\label{tab:delay}" in res["tex"]["delay.tex"]
    assert "\\label{tab:ablation}" in res["tex"]["ablation.tex"]
    assert "\\label{tab:unseen}" in res["tex"]["unseen.tex"]
    assert "\\label{tab:tests}" in res["tex"]["tests.tex"]
    assert "\\label{tab:metrics}" in res["tex"]["metrics_fresh.tex"]
    for name, text in res["tex"].items():
        assert text.count("{") == text.count("}"), name
    assert "\\newcommand{\\aucLagBoostAlphaZero}{" in res["numbers"]


def test_label_mismatch_between_run_and_split_is_an_error(toy_runs, tmp_path):
    df, n_nodes, lag, stream = toy_runs
    ts = paper.build_testset("bitcoin-alpha", df, n_nodes)
    bad = tmp_path / "bad"
    _save_run(bad, True, "bitcoin-alpha", ["delay0"], ["M"], [0], 1 - ts.y,
              np.random.default_rng(1))
    with pytest.raises(ValueError, match="alignment"):
        paper.seed_table([paper.load_source(bad, lag=True)], {"bitcoin-alpha": ts},
                         lag_only=True)


def test_cli_writes_all_outputs(toy_runs, tmp_path, monkeypatch):
    df, n_nodes, lag, stream = toy_runs
    monkeypatch.setattr(paper, "load_dataset", lambda name: (df, n_nodes))
    out, csv, numbers = tmp_path / "tables", tmp_path / "csv", tmp_path / "numbers.tex"
    rc = paper.main(["--lag", str(lag), "--stream", str(stream), "--out", str(out),
                     "--csv", str(csv), "--numbers", str(numbers),
                     "--datasets", "bitcoin-alpha", "--boot", "50"])
    assert rc == 0
    for f in ["metrics.csv", "metrics_summary.csv", "tests.csv", "decomp.csv", "coldstart.csv"]:
        assert (csv / f).is_file(), f
    for f in ["fresh.tex", "delay.tex", "metrics_fresh.tex", "ablation.tex", "unseen.tex",
              "tests.tex"]:
        assert (out / f).is_file(), f
    assert numbers.read_text().count("\\newcommand") > 0
    tidy = pd.read_csv(csv / "metrics.csv")
    assert set(tidy.columns) == {"dataset", "state", "model", "seed", "source", "metric", "value"}


def test_pigeonhole_weights_are_wider_and_reduce_to_one_way():
    from lsp.paper import cluster_auc_draws
    rng = np.random.default_rng(0)
    n = 4000
    src, dst = rng.integers(0, 60, n), rng.integers(0, 60, n)
    eff = rng.normal(size=60)
    y = (eff[dst] + rng.normal(size=n) > 0).astype(int)
    s = {"a": eff[dst] + rng.normal(size=n)}
    one = cluster_auc_draws(y, s, src, 60, 200, 0)["a"]
    two = cluster_auc_draws(y, s, src, 60, 200, 0, codes2=dst, n_codes2=60)["a"]
    assert np.std(two) > np.std(one)  # target-level variation is only seen by the two-way draws
    const = cluster_auc_draws(y, s, src, 60, 50, 0, codes2=np.zeros(n, dtype=int), n_codes2=1)["a"]
    # a single target cluster always has multiplicity one, so the AUC stays a one-way draw
    assert np.isfinite(const).all() and abs(const.mean() - one.mean()) < 0.02
