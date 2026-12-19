"""Tests for lsp.signdyg: brute-force checks of Eqs. 1-4 and 7-10, strict-before causality, and a
CPU end-to-end run on the synthetic dataset."""

import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from lsp import dyg_sign as dg
from lsp import signdyg as sd
from lsp.data import load_dataset
from lsp.run_stream import RESULT_COLUMNS, stream_split, subset_masks, write_results
from lsp.third_party.dyglib.models.DyGFormer import NeighborCooccurrenceEncoder


def _stream(seed=0, n_nodes=8, m=160, levels=20):
    """Random signed stream with ties in time (many events share a timestamp)."""
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n_nodes, m)
    dst = (src + rng.integers(1, n_nodes, m)) % n_nodes  # never a self-loop
    sign = np.where(rng.random(m) < 0.6, 1, -1)
    times = np.sort(rng.integers(0, levels, m)).astype(np.float64) * 10
    return src.astype(np.int64), dst.astype(np.int64), sign.astype(np.int64), times, n_nodes


def _df(src, dst, sign, times):
    return pd.DataFrame({"src": src, "dst": dst, "sign": sign,
                         "time": times.astype(np.int64)})


def _edge_raw(sign):
    e = np.zeros((len(sign) + 1, 2), dtype=np.float32)
    e[1:, 0] = np.where(sign > 0, 1.0, -1.0)
    e[1:, 1] = 1.0
    return e


def _brute_anchors(src, dst, times, u, v, t):
    """Eqs. 1-4 on the raw event list, strictly before t. Returns event row sets (A_u, A_v)."""
    past = [r for r in range(len(times)) if times[r] < t]

    def ends(r):
        return (src[r], dst[r])

    def other(r, x):
        a, b = ends(r)
        return b if a == x else a

    def touches(r, x):
        return x in ends(r)

    n_v = {other(r, v) for r in past if touches(r, v)}  # neighbours of v before t
    n_u = {other(r, u) for r in past if touches(r, u)}
    c_u = {r for r in past if touches(r, u) and other(r, u) in n_v
           and other(r, u) not in (u, v)}  # Eq. 1
    c_v = {r for r in past if touches(r, v) and other(r, v) in n_u
           and other(r, v) not in (u, v)}  # Eq. 2
    r_pair = {r for r in past if set(ends(r)) == {u, v}}  # Eqs. 3-4
    return c_u | r_pair, c_v | r_pair


def _brute_bte(nid_a, sg_a, nid_b, sg_b, cp, U, V):
    """Explicit Cartesian-product count of Eqs. 7-10 for one sequence."""
    out = np.zeros((len(nid_a), 2), dtype=int)
    common = ({x for x in nid_a if x > 0} & {x for x in nid_b if x > 0}) - {U, V}
    for k, x in enumerate(nid_a):
        if x == 0:
            continue
        if x in common:
            prods = [sg_a[j] * sg_b[l] for j, xa in enumerate(nid_a) if xa == x
                     for l, xb in enumerate(nid_b) if xb == x]
            out[k, 0] += sum(p > 0 for p in prods)
            out[k, 1] += sum(p < 0 for p in prods)
        if x == cp:
            if sg_a[k] > 0:
                out[k, 0] += 1
            else:
                out[k, 1] += 1
    return out


def _arrays(src, dst, sign, times, n_nodes, history):
    arr, _ = sd.precompute_sequences(src, dst, sign, times, n_nodes, history)
    return arr


def _event_rows(eid_row):
    return {int(e) - 1 for e in eid_row if e > 0}


@pytest.mark.parametrize("history", [100, 5])
def test_anchors_equal_bruteforce_eqs_1_to_4(history):
    """Branch B holds exactly A*(t) (no truncation for N=100); with N=5 it is PadTop of it."""
    src, dst, sign, times, n = _stream(seed=1)
    arr = _arrays(src, dst, sign, times, n, history)
    for i in range(len(times)):
        u, v, t = int(src[i]), int(dst[i]), times[i]
        bu, bv = _brute_anchors(src, dst, times, u, v, t)
        got_u, got_v = _event_rows(arr["eid"][2, i]), _event_rows(arr["eid"][3, i])
        exp_u = sorted(bu)[-history:]
        exp_v = sorted(bv)[-history:]
        assert sorted(got_u) == exp_u, f"B_u differs at row {i}"
        assert sorted(got_v) == exp_v, f"B_v differs at row {i}"
        # right-aligned: real anchors occupy the last positions in time order
        real = arr["eid"][2, i] > 0
        assert not np.any(real[: history - real.sum()])
        assert list(np.flatnonzero(real)) == list(range(history - len(exp_u), history))


@pytest.mark.parametrize("history", [100, 6])
def test_branch_a_is_endpoint_plus_recent_window(history):
    """Branch A is the endpoint at position 0 and the N-1 most recent strictly earlier events."""
    src, dst, sign, times, n = _stream(seed=2)
    arr = _arrays(src, dst, sign, times, n, history)
    for i in range(len(times)):
        for slot, node in ((0, int(src[i])), (1, int(dst[i]))):
            past = [r for r in range(len(times)) if times[r] < times[i]
                    and node in (src[r], dst[r])]
            expect = past[-(history - 1):]
            assert arr["eid"][slot, i, 0] == 0 and arr["nid"][slot, i, 0] == node + 1
            assert _event_rows(arr["eid"][slot, i]) == set(expect)
            got_order = [int(e) - 1 for e in arr["eid"][slot, i, 1:] if e > 0]
            assert got_order == expect  # oldest first, as DyGLib orders them


def test_branch_a_matches_dyglib_neighbour_sampler():
    """The window of branch A is DyGLib's first-hop history, restricted to the last N-1 events."""
    src, dst, sign, times, n = _stream(seed=3)
    df = _df(src, dst, sign, times)
    g = dg.build_graph(df, n, {"t_start": float(times[0])})
    arr = _arrays(src, dst, sign, times, n, 8)
    for i in range(0, len(times), 7):
        node_ids = np.array([g["src"][i]])
        _, eids, _ = g["sampler"].get_all_first_hop_neighbors(node_ids=node_ids,
                                                              node_interact_times=np.array([g["times"][i]]))
        dyg = list(eids[0])[-7:]
        ours = [int(e) for e in arr["eid"][0, i, 1:] if e > 0]
        assert ours == dyg


def test_bte_counts_match_bruteforce_cartesian_product():
    src, dst, sign, times, n = _stream(seed=4, m=220, levels=10)
    history = 12
    arr = _arrays(src, dst, sign, times, n, history)
    checked_direct = checked_indirect = 0
    for i in range(0, len(times), 3):
        U, V = int(src[i]) + 1, int(dst[i]) + 1
        for slot_u, slot_v in ((0, 1), (2, 3)):  # branch A, then branch B
            signs = {s: np.where(arr["eid"][s, i] > 0,
                                 sign[np.maximum(arr["eid"][s, i] - 1, 0)], 0)
                     for s in (slot_u, slot_v)}
            # u's sequence: counterpart is v; v's sequence: counterpart is u
            for side, other, cp in ((slot_u, slot_v, V), (slot_v, slot_u, U)):
                exp = _brute_bte(arr["nid"][side, i], signs[side], arr["nid"][other, i],
                                 signs[other], cp, U, V)
                np.testing.assert_array_equal(arr["bte"][side, i].astype(int), exp)
                checked_direct += int(np.sum(arr["nid"][side, i] == cp))
                na, nb = arr["nid"][side, i], arr["nid"][other, i]
                checked_indirect += int(len(set(na[na > 0]) & set(nb[nb > 0]) - {U, V}))
    assert checked_direct > 0 and checked_indirect > 0  # both evidence types are exercised


def test_cne_counts_match_dyglib_cooccurrence_encoder():
    """Our counts give the same encoder output as DyGLib's count_nodes_appearances + MLP.

    DyGLib orders the two count channels differently for the two endpoints (src: [own, other],
    dst: [other, own]). The encoder applies one MLP per channel and sums them, so the order does
    not change the feature. The test compares the encoded features, which is what the model uses.
    """
    src, dst, sign, times, n = _stream(seed=5)
    history = 10
    arr = _arrays(src, dst, sign, times, n, history)
    enc = NeighborCooccurrenceEncoder(neighbor_co_occurrence_feat_dim=4)
    for slot_a, slot_b in ((0, 1), (2, 3)):
        ids_a = arr["nid"][slot_a].astype(np.int64)
        ids_b = arr["nid"][slot_b].astype(np.int64)
        fa, fb = enc(src_padded_nodes_neighbor_ids=ids_a, dst_padded_nodes_neighbor_ids=ids_b)
        for slot, feat in ((slot_a, fa), (slot_b, fb)):
            ours = enc.neighbor_co_occurrence_encode_layer(
                torch.from_numpy(arr["cne"][slot].astype(np.float32)).unsqueeze(-1)).sum(dim=2)
            torch.testing.assert_close(ours, feat)
    # the raw counts are also the multiset of DyGLib's two channels (same counts, either order)
    ca, cb = enc.count_nodes_appearances(src_padded_nodes_neighbor_ids=arr["nid"][0].astype(np.int64),
                                         dst_padded_nodes_neighbor_ids=arr["nid"][1].astype(np.int64))
    np.testing.assert_array_equal(np.sort(arr["cne"][0].astype(np.float32), -1), np.sort(ca.numpy(), -1))
    np.testing.assert_array_equal(np.sort(arr["cne"][1].astype(np.float32), -1), np.sort(cb.numpy(), -1))


def test_no_sequence_contains_an_event_at_or_after_the_query_time():
    src, dst, sign, times, n = _stream(seed=6)
    arr = _arrays(src, dst, sign, times, n, 16)
    for slot in range(4):
        for i in range(len(times)):
            rows = _event_rows(arr["eid"][slot, i])
            assert all(times[r] < times[i] for r in rows)
            has_event = arr["eid"][slot, i] > 0  # branch A's endpoint position has no event
            assert np.all(arr["dt"][slot, i][has_event] > 0)  # gap to a strictly earlier event
            assert np.all(arr["dt"][slot, i][~has_event] == 0)


def test_flipping_signs_at_or_after_query_time_leaves_its_logit_unchanged():
    src, dst, sign, times, n = _stream(seed=7)
    history = 12
    node_raw = np.zeros((n + 1, sd.NODE_DIM), dtype=np.float32)
    torch.manual_seed(0)
    model = sd.SignDyG(node_raw, _edge_raw(sign), history=history, device="cpu").eval()
    y = (sign > 0).astype(np.int64)

    def logit(sgn, i):
        arr = _arrays(src, dst, sgn, times, n, history)
        store = sd._Store(arr, y, "cpu")
        model.edge_raw = torch.from_numpy(_edge_raw(sgn))
        with torch.no_grad():
            return model(store.gather(torch.tensor([i]))).item()

    for i in (5, 40, 90, len(times) - 1):
        base = logit(sign, i)
        flipped = sign.copy()
        flipped[times >= times[i]] *= -1
        assert abs(logit(flipped, i) - base) < 1e-6, f"row {i} sees an event at or after its time"
    # sanity: flipping events strictly before the query does change its logit
    past = sign.copy()
    past[times < times[90]] *= -1
    assert abs(logit(past, 90) - logit(sign, 90)) > 1e-6


@pytest.mark.parametrize("use_evidence,use_bte", [(True, True), (False, True), (True, False),
                                                  (False, False)])
def test_model_variants_run_and_name_the_ablations(use_evidence, use_bte):
    src, dst, sign, times, n = _stream(seed=8)
    history = 8
    arr = _arrays(src, dst, sign, times, n, history)
    store = sd._Store(arr, (sign > 0).astype(np.int64), "cpu")
    node_raw = np.zeros((n + 1, sd.NODE_DIM), dtype=np.float32)
    model = sd.SignDyG(node_raw, _edge_raw(sign), history=history, use_evidence=use_evidence,
                       use_bte=use_bte, device="cpu")
    out = model(store.gather(torch.arange(0, 40)))
    assert out.shape == (40,) and torch.isfinite(out).all()
    name = sd.model_name(use_evidence, use_bte)
    expect = {(True, True): "SignDyG-reimpl", (False, True): "SignDyG-reimpl-noEB",
              (True, False): "SignDyG-reimpl-noBTE", (False, False): "SignDyG-reimpl-noEB-noBTE"}
    assert name == expect[(use_evidence, use_bte)]


def test_end_to_end_synthetic_one_epoch(tmp_path, monkeypatch):
    df_full, n = load_dataset("synthetic")
    df = df_full.iloc[:1500].reset_index(drop=True)
    split = stream_split(df)
    g = dg.build_graph(df, n, split)
    arrays, secs = sd.load_or_precompute("synthetic", df, g, n, 16, tmp_path / "cache")
    # a second call reads the cache written by the first
    arrays2, secs2 = sd.load_or_precompute("synthetic", df, g, n, 16, tmp_path / "cache")
    assert secs2 == pytest.approx(secs)
    np.testing.assert_array_equal(arrays["bte"], arrays2["bte"])

    store = sd._Store(arrays, g["y"], "cpu")
    ctx = dg.make_ctx(df, n, split, seed=0, graph_s=0.0)
    assert (ctx.te.start, ctx.te.stop) == (split["c2"], split["n"])
    args = SimpleNamespace(epochs=1, patience=20, max_train_batches=3, save_preds=True,
                           no_evidence=False, no_bte=False, history=16, no_pos_weight=False)
    out = tmp_path / "out"
    out.mkdir()
    rows = sd.run_model("synthetic", store, g, ctx, split, 0, args, "cpu", out, secs)
    assert {r["model"] for r in rows} == {"SignDyG-reimpl"}
    assert all(r["state"] == "stream" for r in rows)
    assert all(np.isfinite(r["auc"]) for r in rows)
    assert all(r["n"] == split["n"] - split["c2"] for r in rows if r["subset"] == "all")
    combined = write_results(out, rows)
    assert list(combined.columns) == RESULT_COLUMNS

    ref_dir = tmp_path / "ref" / "preds"
    ref_dir.mkdir(parents=True)
    npz = np.load(out / "preds" / "synthetic_stream_y.npz")
    shutil.copy(out / "preds" / "synthetic_stream_y.npz", ref_dir / "synthetic_stream_y.npz")
    monkeypatch.setattr(dg, "REFERENCE_DIR", tmp_path / "ref")
    assert dg.check_reference("synthetic", ctx.y01[ctx.te], subset_masks(ctx)) is True
    np.testing.assert_array_equal(npz["y"].astype(np.int64), ctx.y01[ctx.te])
