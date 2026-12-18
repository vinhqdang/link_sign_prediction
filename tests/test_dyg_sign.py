"""Tests for lsp.dyg_sign: DyGLib sampler causality, batch order, and an end-to-end CPU run."""

import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from lsp import dyg_sign as dg
from lsp.data import load_dataset
from lsp.run_stream import RESULT_COLUMNS, save_predictions, stream_split, subset_masks, write_results
from lsp.third_party.dyglib.models.modules import MergeLayer


def _ties_df(seed=0, n_nodes=12, m=500, n_levels=25):
    """Random signed stream where many events share a timestamp (stable time order)."""
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n_nodes, m)
    dst = rng.integers(0, n_nodes, m)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    sign = np.where(rng.random(len(src)) < 0.6, 1, -1)
    time = np.sort(rng.integers(0, n_levels, len(src))) * 10
    df = pd.DataFrame({"src": src.astype(np.int64), "dst": dst.astype(np.int64),
                       "sign": sign.astype(np.int64), "time": time.astype(np.int64)})
    return df, n_nodes


def _graph(df, n_nodes):
    return dg.build_graph(df, n_nodes, {"t_start": float(df["time"].iloc[0])})


def test_sampler_returns_only_events_strictly_before_query_time():
    df, n = _ties_df()
    g = _graph(df, n)
    t_rel = g["times"]
    sampler = g["sampler"]
    for i in range(len(df)):
        for node in (g["src"][i], g["dst"][i]):
            t = t_rel[i]
            ids, eids, times, _ = sampler.find_neighbors_before(node, t)
            assert np.all(times < t)
            assert np.all(t_rel[eids - 1] < t)  # edge id -> event row -> its time
            assert (i + 1) not in set(eids.tolist())  # the query's own event is excluded
            touching = ((g["src"] == node) | (g["dst"] == node)) & (t_rel < t)
            assert len(ids) == int(touching.sum())


def test_batched_sampler_output_is_strictly_before_and_pads_with_zero():
    df, n = _ties_df(seed=1)
    g = _graph(df, n)
    rng = np.random.default_rng(0)
    rows = rng.choice(len(df), size=80, replace=False)
    nodes = g["src"][rows]
    times = g["times"][rows]
    # DyGFormer path: all first-hop neighbours
    nb_ids, nb_eids, nb_times = g["sampler"].get_all_first_hop_neighbors(node_ids=nodes,
                                                                         node_interact_times=times)
    for k in range(len(rows)):
        assert np.all(nb_times[k] < times[k])
        assert np.all(g["times"][nb_eids[k] - 1] < times[k])
    # TGN path: most recent k neighbours, zero-padded on the left
    ids, eids, ts = g["sampler"].get_historical_neighbors(node_ids=nodes, node_interact_times=times,
                                                          num_neighbors=6)
    for k in range(len(rows)):
        real = eids[k] != 0
        assert np.all(ts[k][real] < times[k])
        assert np.all(ids[k][~real] == 0)
        assert np.all(g["times"][eids[k][real] - 1] < times[k])


def test_edge_feature_of_neighbour_is_its_past_sign_and_padding_is_zero():
    df, n = _ties_df(seed=2)
    g = _graph(df, n)
    assert np.all(g["edge_raw"][0] == 0)
    real = g["edge_raw"][1:]
    np.testing.assert_array_equal(real[:, 0], np.where(df["sign"].to_numpy() > 0, 1.0, -1.0))
    np.testing.assert_array_equal(real[:, 1], np.ones(len(df)))
    assert g["src"].min() >= 1 and g["dst"].min() >= 1  # 1-based node ids; 0 is padding


def test_batches_never_split_a_timestamp():
    df, n = _ties_df(seed=3)
    times = _graph(df, n)["times"]
    bounds = [(a, b) for a, b in dg.chunks(times, 0, len(df))]
    assert bounds[0][0] == 0 and bounds[-1][1] == len(df)
    for (a, b), (c, _) in zip(bounds[:-1], bounds[1:]):
        assert b == c
        assert times[b - 1] < times[b]  # next batch starts on a new timestamp
    assert max(b - a for a, b in bounds) >= dg.BATCH_SIZE - 1


def _logits_at(name, g, a, b, seed=0):
    """Logits of rows [a, b) after scoring every earlier batch (TGN memory updated as in a run)."""
    dg.set_random_seed(seed)
    bb = dg.build_backbone(name, g, "cpu")
    head = MergeLayer(input_dim1=dg.NODE_DIM, input_dim2=dg.NODE_DIM, hidden_dim=dg.NODE_DIM,
                      output_dim=1)
    bb.eval()
    head.eval()
    with torch.no_grad():
        for x, y in dg.chunks(g["times"], 0, a):
            dg.batch_logits(name, bb, head, g, x, y)
        return dg.batch_logits(name, bb, head, g, a, b).numpy().copy()


@pytest.mark.parametrize("name", ["DyGFormer", "TGN"])
def test_each_query_ignores_events_at_or_after_its_own_time(name):
    """Flip the sign of every event with time >= t_i; the logit of row i must not change.

    Earlier rows of the same batch may legitimately enter a later row's history (strictly
    earlier time), so only the events at or after the probed row's own time are flipped.
    """
    df, n = _ties_df(seed=4)
    g = _graph(df, n)
    t = g["times"]
    starts = [a for a, _ in dg.chunks(t, 0, len(df))]
    a = starts[len(starts) // 2]
    b = next((s for s in starts if s > a), len(df))
    base = _logits_at(name, g, a, b)
    for i in (a, a + (b - a) // 2, b - 1):
        later = np.flatnonzero(t >= t[i])  # row indices; edge id = row + 1 = edge_raw index
        flipped = g["edge_raw"].copy()
        flipped[later + 1, 0] *= -1
        out = _logits_at(name, dict(g, edge_raw=flipped), a, b)
        assert abs(out[i - a] - base[i - a]) < 1e-6, f"row {i} sees an event at or after its time"
    # sanity: the sign of past events does enter the output
    past = g["edge_raw"].copy()
    past[1:a + 1, 0] *= -1
    assert np.abs(_logits_at(name, dict(g, edge_raw=past), a, b) - base).max() > 1e-6


def test_end_to_end_tiny_synthetic_matches_run_stream_order(tmp_path, monkeypatch):
    df_full, n = load_dataset("synthetic")
    df = df_full.iloc[:1500].reset_index(drop=True)
    split = stream_split(df)
    g = dg.build_graph(df, n, split)
    ctx = dg.make_ctx(df, n, split, seed=0, graph_s=0.0)
    # same cut points and test rows as run_stream's _Ctx
    assert (ctx.te.start, ctx.te.stop) == (split["c2"], split["n"])
    y_te = (df["sign"].to_numpy()[split["c2"]:] > 0).astype(np.int64)
    np.testing.assert_array_equal(ctx.y01[ctx.te], y_te)

    args = SimpleNamespace(epochs=1, max_train_batches=3, save_preds=True, patience=20)
    out = tmp_path / "out"
    out.mkdir()
    rows = []
    for name in ["DyGFormer", "TGN"]:
        rows += dg.run_model(name, "synthetic", g, ctx, split, 0, args, "cpu", out)
    assert {r["model"] for r in rows} == {"DyGFormer", "TGN"}
    assert all(r["state"] == "stream" for r in rows)
    assert all(r["n"] == len(y_te) for r in rows if r["subset"] == "all")
    assert all(np.isfinite(r["auc"]) for r in rows if r["subset"] == "all")
    combined = write_results(out, rows)
    assert list(combined.columns) == RESULT_COLUMNS

    npz = np.load(out / "preds" / "synthetic_stream_y.npz")
    np.testing.assert_array_equal(npz["y"].astype(np.int64), y_te)

    # the reference check accepts the run_stream file and rejects a reordered one
    ref_dir = tmp_path / "ref" / "preds"
    ref_dir.mkdir(parents=True)
    ref_file = ref_dir / "synthetic_stream_y.npz"
    shutil.copy(out / "preds" / "synthetic_stream_y.npz", ref_file)
    monkeypatch.setattr(dg, "REFERENCE_DIR", tmp_path / "ref")
    assert dg.check_reference("synthetic", ctx.y01[ctx.te], subset_masks(ctx)) is True
    arrays = {k: npz[k] for k in npz.files}
    arrays["y"] = arrays["y"][::-1].copy()
    np.savez_compressed(ref_file, **arrays)
    with pytest.raises(AssertionError):
        dg.check_reference("synthetic", ctx.y01[ctx.te], subset_masks(ctx))
    # save_predictions from run_stream writes the same layout the reference check reads
    save_predictions(tmp_path / "again", "synthetic", "stream", "TGN", 0,
                     np.zeros(len(y_te)), y_te, subset_masks(ctx))
    assert (tmp_path / "again" / "preds" / "synthetic_stream_TGN_s0.npz").exists()
