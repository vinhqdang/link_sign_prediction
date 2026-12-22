"""Tests for lsp.dyg_sign: DyGLib sampler causality, batch order, and an end-to-end CPU run."""

import json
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


# ---------------------------------------------------------------------------
# --state frozen versus --state stream
# ---------------------------------------------------------------------------

TOL = 1e-5  # run-to-run float noise on CPU is about 1e-7


def _split_df(seed: int, m: int = 1500, n_nodes: int = 20):
    """Signed stream split 70/15/15. Node ``n_nodes`` occurs only in validation and test rows,
    so it has no training history and must still be a valid query in frozen mode."""
    df, _ = _ties_df(seed=seed, n_nodes=n_nodes, m=m, n_levels=600)
    split = stream_split(df)
    late = np.flatnonzero(np.arange(len(df)) >= split["c1"])[::7]
    df.loc[late, "src"] = n_nodes
    return df, n_nodes + 1, split


def _with_signs(df, rows, flip: bool):
    """Copy of df with the signs of the given row indices negated (or left alone)."""
    out = df.copy()
    if flip:
        out.loc[rows, "sign"] = -out.loc[rows, "sign"]
    return out


def _model(name: str, g: dict, seed: int = 0):
    dg.set_random_seed(seed)
    bb = dg.build_backbone(name, g, "cpu")
    head = MergeLayer(input_dim1=dg.NODE_DIM, input_dim2=dg.NODE_DIM, hidden_dim=dg.NODE_DIM,
                      output_dim=1).to("cpu")
    return bb, head


def _train_one_epoch(name: str, g: dict, split: dict, seed: int = 0):
    """One training epoch on rows [0, c1) with run_model's optimiser and loss."""
    c1 = split["c1"]
    bb, head = _model(name, g, seed)
    weights = [p for k, p in bb.named_parameters() if not k.startswith("memory_bank.")]
    opt = torch.optim.Adam(weights + list(head.parameters()), lr=dg.LR)
    n_pos = int(g["y"][:c1].sum())
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((c1 - n_pos) / n_pos))
    dg.train_epoch(name, bb, head, opt, crit, g, 0, c1, "cpu", 0)
    return bb, head


def _memory_snapshot(bb):
    """TGN memory, last update times and pending raw messages (None for DyGFormer)."""
    if not hasattr(bb, "memory_bank"):
        return None
    mb = bb.memory_bank
    pending = {k: len(v) for k, v in mb.node_raw_messages.items() if len(v) > 0}
    return mb.node_memories.detach().clone(), mb.node_last_updated_times.detach().clone(), pending


def _score_in_random_batches(name, bb, head, g, lo, hi, seed: int, size: int = 40):
    """Scores of rows [lo, hi) computed in a random batch order with smaller batches."""
    rng = np.random.default_rng(seed)
    spans = list(dg.chunks(g["times"], lo, hi, size=size))
    out = np.empty(hi - lo, dtype=np.float64)
    bb.eval()
    head.eval()
    with torch.no_grad():
        for i in rng.permutation(len(spans)):
            a, b = spans[i]
            logit = dg.batch_logits(name, bb, head, g, a, b, update_memory=False)
            out[a - lo:b - lo] = torch.sigmoid(logit).numpy()
    return out


def test_frozen_sampler_holds_training_events_only():
    df, n, split = _split_df(seed=7)
    c1 = split["c1"]
    g = dg.build_graph(df, n, split, "frozen")
    late_nodes = g["src"][c1:]
    for node in np.unique(late_nodes):
        for t in g["times"][c1:c1 + 20]:
            _, eids, times, _ = g["sampler"].find_neighbors_before(node, t)
            assert np.all(eids <= c1)  # edge id e is row e - 1; only training rows are indexed
            assert np.all(times < t)
    # the node that occurs only after the cut has an empty history at every query time
    unseen = n  # 1-based id of the last 0-based node
    _, eids, _, _ = g["sampler"].find_neighbors_before(unseen, g["times"][-1] + 1)
    assert len(eids) == 0
    assert np.all(g["edge_raw"][c1 + 1:] == 0)


@pytest.mark.parametrize("name", ["DyGFormer", "TGN"])
def test_frozen_val_and_test_scores_ignore_their_signs_and_batch_order(name):
    df, n, split = _split_df(seed=5)
    c1, c2, n_rows = split["c1"], split["c2"], split["n"]
    rest = np.arange(c1, n_rows)
    g = dg.build_graph(df, n, split, "frozen")
    g_flip = dg.build_graph(_with_signs(df, rest, flip=True), n, split, "frozen")
    assert not np.array_equal(g["y"][c1:], g_flip["y"][c1:])  # the labels really differ

    bb, head = _train_one_epoch(name, g, split)
    bb_f, head_f = _train_one_epoch(name, g_flip, split)
    # training reads training rows only; CPU kernels differ by ~1e-7 between runs, hence the tolerance
    for (k, v), (_, v_f) in zip(bb.state_dict().items(), bb_f.state_dict().items()):
        torch.testing.assert_close(v, v_f, rtol=0, atol=TOL, msg=f"training used a val/test sign: {k}")

    before = _memory_snapshot(bb)
    p_va = dg.eval_stream(name, bb, head, g, c1, c2, update_memory=False)
    p_te = dg.eval_stream(name, bb, head, g, c2, n_rows, update_memory=False)
    after = _memory_snapshot(bb)
    if before is not None:  # evaluation neither writes memory nor stores raw messages
        assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
        assert before[2] == after[2]

    p_va_f = dg.eval_stream(name, bb_f, head_f, g_flip, c1, c2, update_memory=False)
    p_te_f = dg.eval_stream(name, bb_f, head_f, g_flip, c2, n_rows, update_memory=False)
    np.testing.assert_allclose(p_va, p_va_f, rtol=0, atol=TOL)
    np.testing.assert_allclose(p_te, p_te_f, rtol=0, atol=TOL)

    # permuted test batches (and different batch sizes) give the same scores
    p_te_perm = _score_in_random_batches(name, bb, head, g, c2, n_rows, seed=1)
    np.testing.assert_allclose(p_te_perm, p_te, rtol=0, atol=TOL)
    p_te_perm_f = _score_in_random_batches(name, bb_f, head_f, g_flip, c2, n_rows, seed=2)
    np.testing.assert_allclose(p_te_perm_f, p_te, rtol=0, atol=TOL)


@pytest.mark.parametrize("name", ["DyGFormer", "TGN"])
def test_stream_val_signs_change_test_scores(name):
    """Sanity for the frozen test above: in stream mode validation events enter the history."""
    df, n, split = _split_df(seed=6)
    c1, c2, n_rows = split["c1"], split["c2"], split["n"]
    g = dg.build_graph(df, n, split, "stream")
    g_flip = dg.build_graph(_with_signs(df, np.arange(c1, c2), flip=True), n, split, "stream")
    bb, head = _train_one_epoch(name, g, split)
    bb_f, head_f = _train_one_epoch(name, g_flip, split)
    dg.eval_stream(name, bb, head, g, c1, c2)  # stream: validation is absorbed after scoring
    dg.eval_stream(name, bb_f, head_f, g_flip, c1, c2)
    p_te = dg.eval_stream(name, bb, head, g, c2, n_rows)
    p_te_f = dg.eval_stream(name, bb_f, head_f, g_flip, c2, n_rows)
    assert np.abs(p_te - p_te_f).max() > 1e-3  # far above TOL: the test above is not vacuous


# ---------------------------------------------------------------------------
# label delay: --eval-delays and --train-delays
# ---------------------------------------------------------------------------

def _rel_times(df, split):
    return df["time"].to_numpy(np.float64) - split["t_start"]


@pytest.mark.parametrize("name", ["DyGFormer", "TGN"])
def test_delay0_rows_equal_stream_rows(tmp_path, name):
    df, n, split = _split_df(seed=9)
    g = dg.build_graph(df, n, split, "stream")
    ctx = dg.make_ctx(df, n, split, seed=0, graph_s=0.0)
    args = SimpleNamespace(epochs=1, max_train_batches=3, save_preds=False, patience=20,
                           state="stream", eval_regimes=[dg.parse_regime("0")], train_regimes=[])
    rows = dg.run_model(name, "synthetic", g, ctx, split, 0, args, "cpu", tmp_path)
    stream = [r for r in rows if r["model"] == name and r["state"] == "stream"]
    delay0 = [r for r in rows if r["model"] == name and r["state"] == "delay0"]
    assert len(stream) == len(delay0) > 0
    for a, b in zip(stream, delay0):
        for key in ("subset", "n", "auc", "macro_f1", "brier", "threshold", "val_auc"):
            assert a[key] == b[key], key


def test_parse_regime_names_and_bounds():
    assert dg.parse_regime("0") == dg.Regime("delay0", "delay", 0.0)
    assert dg.parse_regime("7").seconds == 7 * 86400
    assert dg.parse_regime("1.5").name == "delay1.5"
    assert dg.parse_regime("frozen").kind == "frozen"
    for bad in ("-1", "abc", "nan"):
        with pytest.raises(ValueError):
            dg.parse_regime(bad)
    with pytest.raises(ValueError):
        dg.parse_regimes(["1", "1.0"])  # both name delay1


@pytest.mark.parametrize("name", ["DyGFormer", "TGN"])
def test_delay_window_flip_leaves_far_test_row_unchanged(name):
    """Events in (t - d, t] are not visible to a query at t under delay d. Flip all of them for
    the last test row (the farthest query) and check that its score, and every earlier test
    score, is unchanged. Flipping the events before t - d must change it (sanity)."""
    df, n, split = _split_df(seed=10)
    c1, c2, n_rows = split["c1"], split["c2"], split["n"]
    T = _rel_times(df, split)
    i = n_rows - 1
    d = float((T[i] - T[c2]) / 2)  # window (T[i]-d, T[i]] lies inside the test span
    regime = dg.Regime("delayx", "delay", d)
    lo = T[i] - d
    rows = np.arange(len(df))
    window = np.flatnonzero((T > lo) & (T <= T[i]) & (rows >= c2))
    before = np.flatnonzero((T < lo) & (rows >= c2))
    assert len(window) > 0 and len(before) > 0

    g = dg.build_graph(df, n, split, "stream")
    g_win = dg.build_graph(_with_signs(df, window, flip=True), n, split, "stream")
    g_bef = dg.build_graph(_with_signs(df, before, flip=True), n, split, "stream")
    bb, head = _train_one_epoch(name, g, split)
    bb_w, head_w = _train_one_epoch(name, g_win, split)
    bb_b, head_b = _train_one_epoch(name, g_bef, split)

    _, p_te = dg.score_regime(name, bb, head, g, split, regime, None)
    _, p_te_w = dg.score_regime(name, bb_w, head_w, g_win, split, regime, None)
    _, p_te_b = dg.score_regime(name, bb_b, head_b, g_bef, split, regime, None)
    assert np.all(T[c2:] <= T[i])  # so every test row is one this check covers
    np.testing.assert_allclose(p_te_w, p_te, rtol=0, atol=TOL)
    assert abs(p_te_b[-1] - p_te[-1]) > 1e-4  # real effect, about 100x the CPU noise


def test_train_delay_plan_cuts_are_never_after_the_query_time():
    df, n, split = _split_df(seed=11)
    T = _rel_times(df, split)
    c1 = split["c1"]
    regimes = [dg.Regime("delay0", "delay", 0.0), dg.Regime("delay300", "delay", 300.0),
               dg.Regime("delayfrozen", "frozen", 0.0)]
    plan = dg.TrainDelays(regimes, df["time"].to_numpy(np.float64) - split["t_start"], c1)
    picks = np.concatenate([plan.new_epoch(e, seed=0) for e in (1, 2)])
    assert np.all(plan.cuts <= T[:c1])
    assert set(np.unique(picks)) == {0, 1, 2}  # every regime is drawn
    # the frozen snapshot cut is the time of a block start, i.e. a group start at or before the row
    frozen_rows = plan.new_epoch(3, seed=0) == 2
    snap = plan.cuts[frozen_rows]
    assert np.all(np.isin(snap, T[plan.starts]))


def test_train_delays_run_and_never_request_a_cut_after_the_query(tmp_path, monkeypatch):
    df, n, split = _split_df(seed=12)
    g = dg.build_graph(df, n, split, "stream")
    ctx = dg.make_ctx(df, n, split, seed=0, graph_s=0.0)
    seen = []
    original = dg.CutSampler._cut

    def spy(self, node_ids, times):
        out = original(self, node_ids, times)  # raises if any cut is after its query
        seen.append((len(out), bool(self.queue)))
        return out

    monkeypatch.setattr(dg.CutSampler, "_cut", spy)
    args = SimpleNamespace(epochs=2, max_train_batches=3, save_preds=True, patience=20,
                           state="stream", eval_regimes=[dg.Regime("delay300", "delay", 300.0)],
                           train_regimes=[dg.Regime("delay0", "delay", 0.0),
                                          dg.Regime("delay300", "delay", 300.0),
                                          dg.Regime("delayfrozen", "frozen", 0.0)])
    rows = dg.run_model("DyGFormer", "synthetic", g, ctx, split, 0, args, "cpu", tmp_path)
    assert {r["model"] for r in rows} == {"DyGFormer-delay"}
    assert {r["state"] for r in rows} == {"stream", "delay300"}
    assert any(q for _, q in seen)  # training used the explicit per-row plan
    assert len(seen) > 0
    with pytest.raises(SystemExit):
        dg.parse_args(["--train-delays", "7", "--eval-delays", "1", "--model", "TGN"])


# ---------------------------------------------------------------------------
# TGN-timely: span-limited query batches under a delay
# ---------------------------------------------------------------------------

def _chunks_span_reference(times, lo, hi, size, span):
    """Naive batching: grow to size, move to the group end, stop at the span end."""
    out, a = [], lo
    while a < hi:
        cut = min(a + size, hi)
        while cut < hi and times[cut] == times[cut - 1]:
            cut += 1
        end = a
        while end < len(times) and times[end] <= times[a] + span:
            end += 1
        b = min(cut, end, hi)
        out.append((a, b))
        a = b
    return out


def test_chunks_span_covers_rows_in_order_respects_groups_and_span():
    df, n = _ties_df(seed=20, m=800, n_levels=300)
    times = _graph(df, n)["times"]
    m = len(df)
    for lo, hi in ((0, m), (97, 613)):
        for span in (0.0, 15.0, 50.0, 400.0):
            for size in (1, 7, 200):
                bounds = list(dg.chunks_span(times, lo, hi, size, span))
                assert bounds[0][0] == lo and bounds[-1][1] == hi  # covers the range
                for (a, b), (c, _) in zip(bounds[:-1], bounds[1:]):
                    assert b == c  # contiguous, in order
                for a, b in bounds:
                    assert b > a  # always advances
                    assert times[b - 1] <= times[a] + span  # no row beyond the span
                    if b < hi:  # cut never splits a timestamp group
                        assert times[b - 1] < times[b]
                assert bounds == _chunks_span_reference(times, lo, hi, size, span)
    # span 0 leaves exactly the timestamp groups (within the size limit of 200 rows)
    for a, b in dg.chunks_span(times, 0, m, 200, 0.0):
        assert np.all(times[a:b] == times[a])
    # a huge span is chunks()
    assert list(dg.chunks_span(times, 0, m, 200, 1e18)) == list(dg.chunks(times, 0, m, 200))
    assert list(dg.chunks_span(times, 0, m, 200, None)) == list(dg.chunks(times, 0, m, 200))
    with pytest.raises(ValueError):
        list(dg.chunks_span(times, 0, m, 200, -1.0))


def test_timely_scores_equal_present_scores_for_a_very_large_span():
    df, n, split = _split_df(seed=21, m=900)
    c1, c2, n_rows = split["c1"], split["c2"], split["n"]
    g = dg.build_graph(df, n, split, "stream")
    bb, head = _model("TGN", g)
    regime = dg.parse_regime("0.01")
    p_va, p_te = dg.score_regime("TGN", bb, head, g, split, regime, None)
    p_va_t, p_te_t = dg.score_regime("TGN", bb, head, g, split, regime, None, max_span_s=1e18)
    np.testing.assert_allclose(p_va_t, p_va, rtol=0, atol=TOL)
    np.testing.assert_allclose(p_te_t, p_te, rtol=0, atol=TOL)
    # a small span does change the scores: the test above is not vacuous
    p_va_s, p_te_s = dg.score_regime("TGN", bb, head, g, split, regime, None, max_span_s=50.0)
    assert np.abs(np.concatenate([p_va_s, p_te_s]) - np.concatenate([p_va, p_te])).max() > 1e-6
    assert len(p_va_s) == c2 - c1 and len(p_te_s) == n_rows - c2


def test_timely_never_absorbs_an_event_at_or_after_t_minus_delay(monkeypatch):
    """Spy on every batch_logits call. Absorbed rows are the prefix [0, k) of the stream, and
    every absorbed row is strictly older than t - delay for each query row scored after it."""
    df, n, split = _split_df(seed=22, m=900)
    c1, c2, n_rows = split["c1"], split["c2"], split["n"]
    g = dg.build_graph(df, n, split, "stream")
    T = g["times"]
    delay = 200.0
    regime = dg.Regime("delay200", "delay", delay)
    bb, head = _model("TGN", g)
    real = dg.batch_logits
    absorbed, query_spans = [], []

    def spy(name, bb_, head_, g_, a, b, update_memory=True):
        if update_memory:
            assert a == len(absorbed)  # absorption continues the prefix, no gaps
            absorbed.extend(range(a, b))
        else:
            query_spans.append((a, b))
            if absorbed:
                assert np.array_equal(np.array(absorbed), np.arange(len(absorbed)))
                newest = T[absorbed].max()
                for q in range(a, b):
                    assert newest < T[q] - delay, f"row {q} scored with an event at t-delay or later"
        return real(name, bb_, head_, g_, a, b, update_memory=update_memory)

    monkeypatch.setattr(dg, "batch_logits", spy)
    bb.memory_bank.__init_memory_bank__()
    dg._tgn_delayed_scores("TGN", bb, head, g, c1, c2, n_rows, delay, max_span_s=50.0)
    assert len(query_spans) > 1 and len(absorbed) > 0
    assert all(T[b - 1] - T[a] <= 50.0 for a, b in query_spans)  # the query batches are span-limited
    assert [q for a, b in query_spans for q in range(a, b)] == list(range(c1, n_rows))
    # without the span the same guarantee holds for the present evaluation
    absorbed.clear()
    query_spans.clear()
    bb.memory_bank.__init_memory_bank__()  # memory must start empty for a fresh run
    dg._tgn_delayed_scores("TGN", bb, head, g, c1, c2, n_rows, delay)
    assert len(query_spans) >= 1 and len(absorbed) > 0


def test_run_model_emits_tgn_and_tgn_timely_rows(tmp_path):
    df, n, split = _split_df(seed=23, m=900)
    g = dg.build_graph(df, n, split, "stream")
    ctx = dg.make_ctx(df, n, split, seed=0, graph_s=0.0)
    regimes = dg.parse_regimes(["0", "0.01", "frozen"])
    args = SimpleNamespace(epochs=1, max_train_batches=2, save_preds=True, patience=20,
                           state="stream", eval_regimes=regimes, train_regimes=[],
                           save_ckpt=True)
    rows = dg.run_model("TGN", "synthetic", g, ctx, split, 0, args, "cpu", tmp_path)
    tgn = {r["state"] for r in rows if r["model"] == "TGN"}
    timely = {r["state"] for r in rows if r["model"] == "TGN-timely"}
    assert tgn == {"stream", "delay0", "delay0.01", "delayfrozen"}
    assert timely == {"delay0", "delay0.01"}  # every delay regime, never the frozen one
    for r in rows:
        if r["model"] == "TGN-timely":
            hp = json.loads(r["hyperparams"])
            assert hp["max_span_s"] == max(3600.0, 0.02 * hp["delay_s"])
        else:
            assert "max_span_s" not in json.loads(r["hyperparams"])
    assert all(np.isfinite(r["auc"]) for r in rows if r["subset"] == "all")
    assert any("TGN-timely" in p.name for p in (tmp_path / "preds").iterdir())
    ckpt = torch.load(tmp_path / "synthetic_TGN_s0.pt", weights_only=False)
    assert set(ckpt) == {"state", "head", "mem"}
    assert all(v.device.type == "cpu" for v in ckpt["head"].values())


def test_run_model_without_save_ckpt_writes_no_checkpoint(tmp_path):
    df, n, split = _split_df(seed=24, m=900)
    g = dg.build_graph(df, n, split, "stream")
    ctx = dg.make_ctx(df, n, split, seed=0, graph_s=0.0)
    args = SimpleNamespace(epochs=1, max_train_batches=2, save_preds=False, patience=20,
                           state="stream", eval_regimes=[], train_regimes=[])
    dg.run_model("TGN", "synthetic", g, ctx, split, 0, args, "cpu", tmp_path)
    assert not list(tmp_path.glob("*.pt"))


# ---------------------------------------------------------------------------
# --resume: an interrupted and resumed run equals an uninterrupted one
# ---------------------------------------------------------------------------

class _Killed(RuntimeError):
    """Stands in for a crash between two epochs."""


def _resume_args(**kw):
    base = dict(epochs=4, max_train_batches=2, save_preds=True, patience=20, state="stream",
                eval_regimes=[], train_regimes=[], resume=False)
    base.update(kw)
    return SimpleNamespace(**base)


def _run(name, g, ctx, split, out, args):
    return dg.run_model(name, "synthetic", g, ctx, split, 0, args, "cpu", out)


def _interrupt_after(monkeypatch, k: int):
    """Make the (k+1)-th call to train_epoch crash, i.e. after epoch k has been saved."""
    real = dg.train_epoch
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == k + 1:
            raise _Killed()
        return real(*a, **kw)

    monkeypatch.setattr(dg, "train_epoch", flaky)
    return real


def _assert_same_outputs(a_dir, b_dir, a_rows, b_rows):
    """Metrics and hyperparameters equal (timings excluded), test probabilities bitwise equal."""
    drop = {"fit_s", "featurize_s"}
    assert len(a_rows) == len(b_rows) > 0
    for ra, rb in zip(a_rows, b_rows):
        np.testing.assert_equal({k: v for k, v in ra.items() if k not in drop},
                                {k: v for k, v in rb.items() if k not in drop})
    a_files = sorted(p.name for p in (a_dir / "preds").iterdir())
    assert a_files == sorted(p.name for p in (b_dir / "preds").iterdir())
    for fname in a_files:
        za, zb = np.load(a_dir / "preds" / fname), np.load(b_dir / "preds" / fname)
        assert sorted(za.files) == sorted(zb.files)
        for key in za.files:
            np.testing.assert_array_equal(za[key], zb[key], err_msg=f"{fname}:{key}")


@pytest.fixture(autouse=True)
def _one_thread():
    """The resume tests compare runs exactly; threaded kernels sum in a varying order."""
    k = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(k)


RESUME_CASES = {
    "TGN": ("TGN", [], []),
    "DyGFormer": ("DyGFormer", [], []),
    "DyGFormer-delay": ("DyGFormer", ["0", "1"], ["0", "1"]),
}


@pytest.mark.parametrize("case", list(RESUME_CASES))
def test_interrupted_then_resumed_run_equals_uninterrupted(tmp_path, monkeypatch, case):
    name, eval_tok, train_tok = RESUME_CASES[case]
    df, n, split = _split_df(seed=31, m=900)
    g = dg.build_graph(df, n, split, "stream")
    ctx = dg.make_ctx(df, n, split, seed=0, graph_s=0.0)
    eval_regimes = dg.parse_regimes(eval_tok)
    train_regimes = dg.parse_regimes(train_tok, repeats=True)

    base_dir, res_dir = tmp_path / "base", tmp_path / "resumed"
    base_rows = _run(name, g, ctx, split, base_dir,
                     _resume_args(eval_regimes=eval_regimes, train_regimes=train_regimes))
    assert not list(base_dir.glob("*.resume.pt"))  # without the flag nothing is written

    real = _interrupt_after(monkeypatch, k=2)
    with pytest.raises(_Killed):
        _run(name, g, ctx, split, res_dir,
             _resume_args(eval_regimes=eval_regimes, train_regimes=train_regimes, resume=True))
    monkeypatch.setattr(dg, "train_epoch", real)
    label = "DyGFormer-delay" if train_regimes else name
    resume_file = res_dir / f"synthetic_{label}_s0.resume.pt"
    assert resume_file.exists() and not list(res_dir.glob("*.tmp"))

    res_rows = _run(name, g, ctx, split, res_dir,
                    _resume_args(eval_regimes=eval_regimes, train_regimes=train_regimes,
                                 resume=True))
    assert resume_file.exists()  # kept after the run
    _assert_same_outputs(base_dir, res_dir, base_rows, res_rows)


def test_resume_file_with_other_configuration_starts_fresh(tmp_path, monkeypatch, caplog):
    df, n, split = _split_df(seed=32, m=900)
    g = dg.build_graph(df, n, split, "stream")
    ctx = dg.make_ctx(df, n, split, seed=0, graph_s=0.0)
    real = _interrupt_after(monkeypatch, k=2)
    with pytest.raises(_Killed):
        _run("TGN", g, ctx, split, tmp_path, _resume_args(epochs=4, resume=True))
    monkeypatch.setattr(dg, "train_epoch", real)

    # a different epoch budget does not match the file: the run starts over
    fresh_rows = _run("TGN", g, ctx, split, tmp_path / "fresh", _resume_args(epochs=3))
    caplog.set_level("WARNING", logger="lsp.dyg_sign")
    rows = _run("TGN", g, ctx, split, tmp_path, _resume_args(epochs=3, resume=True))
    assert any("different configuration" in r.message and "max_epochs" in r.message
               for r in caplog.records)
    _assert_same_outputs(tmp_path / "fresh", tmp_path, fresh_rows, rows)


def test_resume_after_early_stop_skips_training(tmp_path, monkeypatch):
    df, n, split = _split_df(seed=33, m=900)
    g = dg.build_graph(df, n, split, "stream")
    ctx = dg.make_ctx(df, n, split, seed=0, graph_s=0.0)
    first = _run("DyGFormer", g, ctx, split, tmp_path,
                 _resume_args(epochs=8, patience=1, resume=True))
    assert json.loads(first[0]["hyperparams"])["epochs_run"] < 8  # early stopping happened

    calls = []
    real = dg.train_epoch
    monkeypatch.setattr(dg, "train_epoch", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    again = _run("DyGFormer", g, ctx, split, tmp_path,
                 _resume_args(epochs=8, patience=1, resume=True))
    assert calls == []  # the stop is remembered, so no epoch is trained again
    _assert_same_outputs(tmp_path, tmp_path, first, again)
