"""Protocol tests for the external baselines lsp/ext (IDP-DSN, PolarDSN).

They need the authors' code in third_party_ext/ (scripts/fetch_ext.sh) and are skipped otherwise.
Checked for each model:

* the test rows are in run_stream order and their labels match run_stream's;
* a query i sees exactly the events with time strictly before t_i (brute force), so no event at
  time >= t_i and no same-timestamp event is visible; earlier events of the same batch with
  time < t_i are visible (the test checks that such an event exists);
* flipping the signs of every event with time >= t_i leaves the score of query i unchanged;
* changing the rating magnitude of every event leaves the graph arrays and the scores unchanged.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lsp import dyg_sign as dg
from lsp.ext import common
from lsp.run_stream import stream_split

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "IDP-DSN": ("idp_dsn", "dypolar/model.py", "lsp.ext.idp_dsn"),
    "PolarDSN": ("polardsn", "PolarDSN/module.py", "lsp.ext.polardsn"),
}


def _skip_if_missing(model):
    checkout, marker, _ = MODELS[model]
    if not (common.EXT_ROOT / checkout / marker).exists():
        pytest.skip(f"{common.EXT_ROOT / checkout} not fetched (scripts/fetch_ext.sh)")


def _ties_df(seed=0, n_nodes=30, m=600, n_levels=40, rating=False):
    """A signed stream with many events sharing a timestamp; sorted by time (stable)."""
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n_nodes, m)
    dst = rng.integers(0, n_nodes, m)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    sign = np.where(rng.random(len(src)) < 0.6, 1, -1)
    time = np.sort(rng.integers(0, n_levels, len(src))) * 10
    df = pd.DataFrame({"src": src.astype(np.int64), "dst": dst.astype(np.int64),
                       "sign": sign.astype(np.int64), "time": time.astype(np.int64)})
    if rating:
        df["rating"] = rng.integers(1, 10, len(df))
    return df, n_nodes


def _args():
    return SimpleNamespace(epochs=1, max_train_batches=0, patience=5, save_preds=False,
                           device="cpu")


def _adapter(model, g, n_nodes, seed=0):
    mod = importlib.import_module(MODELS[model][2])
    common.set_seed(seed)
    return mod.make_adapter(g, n_nodes, "cpu", _args(), "bitcoin-alpha", seed)


def _scores(model, g, n_nodes, seed=0):
    """Probabilities for the whole stream, scored batch by batch as in the protocol."""
    return common.eval_stream(_adapter(model, g, n_nodes, seed), g, 0, len(g["y"]))


def _visible_edge_ids(model, ad, g, i):
    """Edge ids (1-based stream ids) of the events that query i may see, for its source node."""
    node, t, e = int(g["src"][i]), g["times"][i], int(g["edge_ids"][i])
    if model == "IDP-DSN":
        return {c[5] for c in ad.finder.get_candidates(node, t, e)}
    _, ngh_e, *_ = ad.finder.find_before(node, t, e_idx=e)
    return set(int(x) for x in ngh_e)


@pytest.mark.parametrize("model", list(MODELS))
def test_test_rows_follow_run_stream_order(model):
    _skip_if_missing(model)
    df, n = _ties_df()
    split = stream_split(df)
    g = common.build_graph(df, n, split)
    ctx = dg.make_ctx(df, n, split, 0, 0.0)
    assert np.array_equal(g["y"][split["c2"]:], ctx.y01[ctx.te])
    assert np.array_equal(g["y"][split["c1"]:split["c2"]], ctx.y01[ctx.va])
    assert np.all(np.diff(g["times"]) >= 0)
    assert np.array_equal(g["src"] - 1, df["src"].to_numpy())  # node ids only shifted to 1-based


@pytest.mark.parametrize("model", list(MODELS))
def test_query_sees_exactly_the_events_strictly_before_its_time(model):
    _skip_if_missing(model)
    df, n = _ties_df()
    split = stream_split(df)
    g = common.build_graph(df, n, split)
    ad = _adapter(model, g, n)
    times, src, dst, eid = g["times"], g["src"], g["dst"], g["edge_ids"]
    same_batch_visible = 0
    for a, b in dg.chunks(times, 0, len(times)):
        for i in range(a, b):
            seen = _visible_edge_ids(model, ad, g, i)
            # brute force: events at either endpoint of query i with time strictly before t_i
            endpoint = (src == src[i]) | (dst == src[i])
            expected = set(int(x) for x in eid[endpoint & (times < times[i])])
            assert seen == expected, (model, i)
            same_batch_visible += len(seen & set(int(x) for x in eid[a:b]))
    assert same_batch_visible > 0  # earlier events of the same batch are visible, as intended


@pytest.mark.parametrize("model", list(MODELS))
def test_flipping_signs_at_or_after_query_time_leaves_query_unchanged(model):
    _skip_if_missing(model)
    df, n = _ties_df()
    split = stream_split(df)
    g = common.build_graph(df, n, split)
    base = _scores(model, g, n)
    starts = [a for a, _ in dg.chunks(g["times"], 0, len(g["y"]))]
    for i in (starts[1], starts[1] + 37, starts[2] + 5):
        flipped = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                   for k, v in g.items()}
        future = g["times"] >= g["times"][i]  # includes the query's own event and same-timestamp ones
        flipped["sign"][future] *= -1
        flipped["y"] = (flipped["sign"] > 0).astype(np.int64)
        p = _scores(model, flipped, n)
        assert base[i] == p[i], (model, i, base[i], p[i])


@pytest.mark.parametrize("model", list(MODELS))
def test_rating_magnitude_never_reaches_the_model(model):
    _skip_if_missing(model)
    df_a, n = _ties_df(rating=True)
    df_b = df_a.copy()
    rng = np.random.default_rng(7)
    df_b["rating"] = rng.integers(1, 1000, len(df_b))
    split = stream_split(df_a)
    ga = common.build_graph(df_a, n, split)
    gb = common.build_graph(df_b, n, split)
    for key in ("src", "dst", "sign", "times", "edge_ids", "weight"):
        assert np.array_equal(ga[key], gb[key]), key
    assert np.array_equal(_scores(model, ga, n), _scores(model, gb, n))


def test_missing_checkout_message_names_the_fetch_script(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "EXT_ROOT", tmp_path)
    with pytest.raises(SystemExit, match="fetch_ext.sh"):
        common.require_checkout("idp_dsn", "dypolar/model.py")


@pytest.mark.parametrize("model", list(MODELS))
def test_check_reference_on_bitcoin_alpha(model):
    _skip_if_missing(model)
    from lsp.data import load_dataset
    from lsp.run_stream import subset_masks
    ref = ROOT / "results" / "stream" / "preds" / "bitcoin-alpha_stream_y.npz"
    raw = ROOT / "data" / "raw" / "bitcoin-alpha.csv.gz"
    if not (ref.exists() and raw.exists()):
        pytest.skip("bitcoin-alpha raw data or run_stream reference labels not present")
    df, n = load_dataset("bitcoin-alpha")
    split = stream_split(df)
    ctx = dg.make_ctx(df, n, split, 0, 0.0)
    assert dg.check_reference("bitcoin-alpha", ctx.y01[ctx.te], subset_masks(ctx))
