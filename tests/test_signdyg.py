"""Tests for lsp.signdyg: brute-force checks of Eqs. 1-4 and 7-10, strict-before causality, and a
CPU end-to-end run on the synthetic dataset."""

import json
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


# ---------------------------------------------------------------------------
# Observation-delay regimes (--eval-delays, --train-delays)
# ---------------------------------------------------------------------------

def _daily_stream(seed=0, n_nodes=10, m=300):
    """Signed stream over 30 days with hourly time stamps (many ties), so that the 1 and 7 day
    delays hide real history. Times are int seconds, as in the dataset frames."""
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n_nodes, m)
    dst = (src + rng.integers(1, n_nodes, m)) % n_nodes
    sign = np.where(rng.random(m) < 0.6, 1, -1)
    times = np.sort(rng.integers(0, 30 * 24, m)) * 3600
    return src.astype(np.int64), dst.astype(np.int64), sign.astype(np.int64), times.astype(np.int64), n_nodes


def _cut(times, row):
    """First row of the time group of ``row``: a valid chronological cut."""
    return int(np.searchsorted(times, times[row], side="left"))


def _limits_for(times, c1, regime):
    from lsp import lag  # lazy: lsp.lag imports lightgbm and numba
    return lag.regime_limits(times, c1, regime)


def test_limit_must_be_within_the_strict_before_cut():
    src, dst, sign, times, n = _daily_stream(seed=1, m=60)
    lo = np.searchsorted(times.astype(float), times.astype(float), side="left")
    with pytest.raises(ValueError, match="limit"):
        sd.precompute_sequences(src, dst, sign, times.astype(float), n, 8, limit=lo + 1)
    with pytest.raises(ValueError, match="limit"):
        sd.precompute_sequences(src, dst, sign, times.astype(float), n, 8, limit=lo[:-1])
    with pytest.raises(ValueError, match="limit"):
        sd.precompute_sequences(src, dst, sign, times.astype(float), n, 8, limit=lo * 0 - 1)


def test_delay0_limit_is_the_strict_before_cut_and_arrays_are_unchanged():
    """delay0 limits equal lo, so limit=lo and limit=None give the same arrays (the stream
    protocol). The cache file name and fingerprint of delay0 are those of the stream-only cache."""
    src, dst, sign, times, n = _daily_stream(seed=2)
    tf = times.astype(float)
    lo = np.searchsorted(tf, tf, side="left")
    np.testing.assert_array_equal(_limits_for(times, _cut(times, 150), "delay0"), lo)
    a0, _ = sd.precompute_sequences(src, dst, sign, tf, n, 10)
    a1, _ = sd.precompute_sequences(src, dst, sign, tf, n, 10, limit=lo)
    for k in sd.SEQ_FIELDS:
        np.testing.assert_array_equal(a0[k], a1[k], err_msg=k)
    fp_old = sd._fingerprint(src, dst, sign, tf, n, 10)
    assert fp_old == sd._fingerprint(src, dst, sign, tf, n, 10, "delay0", None)
    assert sd.regime_history_limit(None, 0, "delay0") is None


@pytest.mark.parametrize("regime", ["delay1", "delay7", "delay30", "delay90", "delayfrozen"])
def test_regime_histories_hold_only_visible_events_with_true_gaps(regime):
    src, dst, sign, times, n = _daily_stream(seed=3)
    history = 12
    c1 = _cut(times, 200)
    limit = _limits_for(times, c1, regime)
    tf = times.astype(float)
    arr, _ = sd.precompute_sequences(src, dst, sign, tf, n, history, limit=limit)
    assert np.any(limit < np.searchsorted(tf, tf, side="left"))  # the regime really hides events
    for i in range(len(times)):
        for slot, node in ((0, int(src[i])), (1, int(dst[i]))):
            visible = [r for r in range(limit[i]) if node in (src[r], dst[r])]
            expect = visible[-(history - 1):]
            assert _event_rows(arr["eid"][slot, i]) == set(expect)
            got_order = [int(e) - 1 for e in arr["eid"][slot, i, 1:] if e > 0]
            assert got_order == expect
        has = arr["eid"][2:, i] > 0
        rows = arr["eid"][2:, i].astype(np.int64) - 1
        gaps = arr["dt"][2:, i][has]
        assert np.all(gaps == (tf[i] - tf[rows[has]]).astype(np.float32))  # true elapsed time
        assert np.all(arr["dt"][2:, i][~has] == 0)


@pytest.mark.parametrize("regime", ["delay1", "delay7", "delayfrozen"])
def test_hidden_events_cannot_reach_a_sequence(regime):
    """Changing the endpoints and sign of the first hidden event of a row leaves that row's
    sequences unchanged, so nothing hidden under the regime enters the history."""
    src, dst, sign, times, n = _daily_stream(seed=4)
    history = 12
    tf = times.astype(float)
    c1 = _cut(times, 200)
    limit = _limits_for(times, c1, regime)
    lo = np.searchsorted(tf, tf, side="left")
    base, _ = sd.precompute_sequences(src, dst, sign, tf, n, history, limit=limit)
    rows = [i for i in range(len(times)) if limit[i] < lo[i]][:12]
    assert rows
    for i in rows:
        j = int(limit[i])  # first event hidden from row i
        src2, dst2, sign2 = src.copy(), dst.copy(), sign.copy()
        src2[j] = (src[j] + 3) % n
        dst2[j] = (src[j] + 5) % n
        sign2[j] = -sign[j]
        pert, _ = sd.precompute_sequences(src2, dst2, sign2, tf, n, history, limit=limit)
        for k in sd.SEQ_FIELDS:
            np.testing.assert_array_equal(pert[k][:, i], base[k][:, i], err_msg=f"{k} row {i}")


@pytest.mark.parametrize("regime", ["delay1", "delay7"])
def test_moving_a_visible_event_does_change_the_history(regime):
    """The perturbation test above is not vacuous: moving a visible event off the endpoint of a
    row changes that row's branch-A window."""
    src, dst, sign, times, n = _daily_stream(seed=4)
    tf = times.astype(float)
    limit = _limits_for(times, _cut(times, 200), regime)
    history = 100  # the whole visible window fits, so the event is inside it
    base, _ = sd.precompute_sequences(src, dst, sign, tf, n, history, limit=limit)
    done = 0
    for i in np.flatnonzero(limit > 0)[::7]:
        touching = [r for r in range(int(limit[i])) if src[i] in (src[r], dst[r])]
        if not touching:
            continue
        j = touching[-1]
        src2, dst2 = src.copy(), dst.copy()
        src2[j] = (src[j] + 3) % n
        dst2[j] = (src[j] + 5) % n
        pert, _ = sd.precompute_sequences(src2, dst2, sign, tf, n, history, limit=limit)
        assert not np.array_equal(pert["eid"][0, i], base["eid"][0, i]), f"row {i}"
        done += 1
        if done == 3:
            break
    assert done == 3


def test_frozen_histories_of_validation_and_test_rows_hold_training_events_only():
    src, dst, sign, times, n = _daily_stream(seed=5)
    tf = times.astype(float)
    c1, c2 = _cut(times, 200), _cut(times, 250)
    limit = _limits_for(times, c1, "delayfrozen")
    arr, _ = sd.precompute_sequences(src, dst, sign, tf, n, 12, limit=limit)
    for i in range(c1, len(times)):
        for slot in range(4):
            rows = _event_rows(arr["eid"][slot, i])
            assert all(r < c1 for r in rows), f"row {i} sees a validation or test event"
    assert np.all(limit[c1:] <= c1)
    assert c2 > c1


def test_mix_draws_are_reproducible_and_follow_mix_p():
    from lsp import lag
    a = sd.mix_draws(0, 3, 50000)
    b = sd.mix_draws(0, 3, 50000)
    assert torch.equal(a, b)
    assert not torch.equal(a, sd.mix_draws(0, 4, 50000))
    assert not torch.equal(a, sd.mix_draws(1, 3, 50000))
    freq = np.bincount(a.numpy(), minlength=6) / len(a)
    np.testing.assert_allclose(freq, lag.MIX_P, atol=0.01)


def test_mixed_gather_equals_the_per_row_reference():
    from lsp import lag
    src, dst, sign, times, n = _daily_stream(seed=6, m=220)
    tf = times.astype(float)
    y = (sign > 0).astype(np.int64)
    history = 10
    c1 = _cut(times, 150)
    arrays = []
    for r in lag.REGIMES:
        lim = None if r == "delay0" else _limits_for(times, c1, r)
        a, _ = sd.precompute_sequences(src, dst, sign, tf, n, history, limit=lim)
        arrays.append(a)
    mixed = sd._Store(arrays, y, "cpu", names=lag.REGIMES)
    singles = [sd._Store(a, y, "cpu", names=[r]) for a, r in zip(arrays, lag.REGIMES)]
    gen = np.random.default_rng(0)
    idx = torch.from_numpy(gen.integers(0, len(times), 60))
    reg = torch.from_numpy(gen.integers(0, 6, 60))
    got = mixed.gather(idx, reg)
    for k in range(len(idx)):
        ref = singles[int(reg[k])].gather(idx[k:k + 1])
        for f in sd.SEQ_FIELDS:
            torch.testing.assert_close(got[f][:, k:k + 1], ref[f], rtol=0, atol=0)
    with pytest.raises(ValueError):
        mixed.gather(idx)  # several regimes need the regime index


def _run_setup(mixed: bool, history: int = 12, seed_stream: int = 7):
    """Daily stream with a split, six or one regime store, and the arguments of run_model."""
    from lsp import lag
    src, dst, sign, times, n = _daily_stream(seed=seed_stream, m=300)
    df = _df(src, dst, sign, times)
    split = stream_split(df)
    g = dg.build_graph(df, n, split)
    y = g["y"]

    def loader(regime):
        lim = sd.regime_history_limit(df, split["c1"], regime)
        arr, _ = sd.precompute_sequences(src, dst, sign, g["times"], n, history, limit=lim)
        return arr

    names = lag.REGIMES if mixed else ("delay0",)
    store = sd._Store.from_loader(names, loader, y, "cpu")

    def load_regime(regime):
        return sd._Store.from_loader([regime], loader, y, "cpu")

    args = SimpleNamespace(epochs=3, patience=20, max_train_batches=2, save_preds=True,
                           no_evidence=False, no_bte=False, history=history, no_pos_weight=False,
                           train_delays=mixed, eval_names=["delay0", "delay1", "delayfrozen"])
    return df, n, split, g, store, load_regime, args


def _frame(rows):
    return pd.DataFrame(rows).drop(columns=[c for c in pd.DataFrame(rows).columns
                                            if "fit" in c or c.endswith("_s")], errors="ignore")


@pytest.mark.parametrize("mixed,embargo", [(False, None), (True, None), (False, 1.0), (True, 1.0)])
def test_resumed_run_equals_uninterrupted_run(tmp_path, monkeypatch, mixed, embargo):
    torch.set_num_threads(1)
    df, n, split, g, store, load_regime, args = _run_setup(mixed)
    args.val_embargo = embargo
    ctx = dg.make_ctx(df, n, split, 0, 0.0)
    nv = 6 if mixed else 1
    name = sd.model_name(True, True) + ("-delay" if mixed else "")

    out_a = tmp_path / "a"
    out_a.mkdir()
    rows_a = sd.run_model("daily", store, g, ctx, split, 0, args, "cpu", out_a, 0.0, load_regime)

    # the process dies in the first validation pass of epoch 3: epochs 1 and 2 are on disk
    real_predict = sd.predict
    calls = {"n": 0}

    def dies_in_epoch_3(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2 * nv + 1:
            raise RuntimeError("interrupted")
        return real_predict(*a, **k)

    out_b = tmp_path / "b"
    out_b.mkdir()
    monkeypatch.setattr(sd, "predict", dies_in_epoch_3)
    with pytest.raises(RuntimeError, match="interrupted"):
        sd.run_model("daily", store, g, ctx, split, 0, args, "cpu", out_b, 0.0, load_regime)
    monkeypatch.setattr(sd, "predict", real_predict)
    ck = torch.load(out_b / f"ckpt_daily_{name}_s0.pt", weights_only=False)
    assert ck["epoch"] == 2 and not ck["stopped"]

    rows_b = sd.run_model("daily", store, g, ctx, split, 0, args, "cpu", out_b, 0.0, load_regime)
    pd.testing.assert_frame_equal(_frame(rows_a), _frame(rows_b))
    for sub in ("preds", "preds_val"):
        files = sorted(p.name for p in (out_a / sub).glob("*.npz"))
        assert files and files == sorted(p.name for p in (out_b / sub).glob("*.npz"))
        for f in files:
            with np.load(out_a / sub / f) as za, np.load(out_b / sub / f) as zb:
                assert set(za.files) == set(zb.files)
                for k in za.files:
                    np.testing.assert_array_equal(za[k], zb[k], err_msg=f"{sub}/{f}/{k}")
    ck_b = torch.load(out_b / f"ckpt_daily_{name}_s0.pt", weights_only=False)
    assert ck_b["epoch"] == 3


def test_resume_file_with_other_settings_is_ignored_with_a_warning(tmp_path, caplog):
    torch.set_num_threads(1)
    df, n, split, g, store, load_regime, args = _run_setup(False)
    ctx = dg.make_ctx(df, n, split, 0, 0.0)
    out = tmp_path / "o"
    out.mkdir()
    sd.run_model("daily", store, g, ctx, split, 0, args, "cpu", out, 0.0, load_regime)
    other = SimpleNamespace(**{**vars(args), "max_train_batches": 1, "epochs": 2})
    with caplog.at_level("WARNING"):
        sd.run_model("daily", store, g, ctx, split, 0, other, "cpu", out, 0.0, load_regime)
    assert any("different configuration" in r.getMessage() for r in caplog.records)


def _daily_df_and_n():
    src, dst, sign, times, n = _daily_stream(seed=11, m=400)
    return _df(src, dst, sign, times), n


def _cli(monkeypatch, tmp_path, df, n, extra):
    monkeypatch.setattr(sd, "load_dataset", lambda name: (df, n))
    monkeypatch.setattr(sd.dg, "check_reference", lambda *a, **k: True)  # no reference here
    out = tmp_path / "out"
    argv = ["--dataset", "synthetic", "--seeds", "0", "--out", str(out),
            "--cache-dir", str(tmp_path / "cache"), "--epochs", "2", "--max-train-batches", "3",
            "--history", "12", "--save-preds"] + extra
    assert sd.main(argv) == 0
    return out


def test_cli_eval_delays_writes_one_row_set_and_predictions_per_regime(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    df, n = _daily_df_and_n()
    c = stream_split(df)
    out = _cli(monkeypatch, tmp_path, df, n, ["--eval-delays", "0", "1", "7", "30", "90", "frozen"])
    res = pd.read_csv(out / "results.csv")
    assert set(res["model"]) == {"SignDyG-reimpl"}
    states = {"stream", "delay0", "delay1", "delay7", "delay30", "delay90", "delayfrozen"}
    assert set(res["state"]) == states
    for st in states:
        assert (out / "preds" / f"synthetic_{st}_SignDyG-reimpl_s0.npz").exists()
        with np.load(out / "preds_val" / f"synthetic_{st}_SignDyG-reimpl_s0.npz") as z:
            assert set(z.files) == {"p", "y"} and len(z["p"]) == c["c2"] - c["c1"]
    assert (out / "ckpt_synthetic_SignDyG-reimpl_s0.pt").exists()


def test_cli_train_delays_uses_the_mixture_and_the_delay_suffix(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    df, n = _daily_df_and_n()
    out = _cli(monkeypatch, tmp_path, df, n, ["--train-delays"])
    res = pd.read_csv(out / "results.csv")
    model = "SignDyG-reimpl-delay"
    assert set(res["model"]) == {model}
    states = {"stream", "delay0", "delay1", "delay7", "delay30", "delay90", "delayfrozen"}
    assert set(res["state"]) == states  # --train-delays alone evaluates the six regimes
    for st in states:
        assert (out / "preds" / f"synthetic_{st}_{model}_s0.npz").exists()
        assert (out / "preds_val" / f"synthetic_{st}_{model}_s0.npz").exists()
    assert (out / f"ckpt_synthetic_{model}_s0.pt").exists()


def test_cli_eval_only_loads_other_regimes_and_keeps_the_plain_name(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    df, n = _daily_df_and_n()
    out = _cli(monkeypatch, tmp_path, df, n, ["--eval-delays", "0", "frozen"])
    res = pd.read_csv(out / "results.csv")
    assert set(res["model"]) == {"SignDyG-reimpl"}
    assert set(res["state"]) == {"stream", "delay0", "delayfrozen"}
    assert not any(p.name.startswith("ckpt_") and "delay" in p.name for p in out.iterdir())


# ---------------------------------------------------------------------------
# --val-embargo: a second checkpoint selection on the validation rows far from the test start
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("patience", [20, 1])
def test_standard_selection_is_unchanged_by_the_embargo(tmp_path, mixed, patience):
    torch.set_num_threads(1)
    df, n, split, g, store, load_regime, args = _run_setup(mixed)
    args.patience = patience
    ctx = dg.make_ctx(df, n, split, 0, 0.0)
    out_off, out_on = tmp_path / "off", tmp_path / "on"
    out_off.mkdir()
    out_on.mkdir()
    rows_off = sd.run_model("daily", store, g, ctx, split, 0, args, "cpu", out_off, 0.0,
                            load_regime)
    on_args = SimpleNamespace(**{**vars(args), "val_embargo": 1.0})
    rows_on = sd.run_model("daily", store, g, ctx, split, 0, on_args, "cpu", out_on, 0.0,
                           load_regime)
    std_on = [r for r in rows_on if not r["model"].endswith("-emb1")]
    emb_on = [r for r in rows_on if r["model"].endswith("-emb1")]
    assert emb_on and len(std_on) == len(rows_off)
    pd.testing.assert_frame_equal(_frame(rows_off), _frame(std_on))
    for sub in ("preds", "preds_val"):
        files_off = sorted(p.name for p in (out_off / sub).glob("*.npz"))
        assert files_off
        assert files_off == sorted(p.name for p in (out_on / sub).glob("*.npz")
                                   if "-emb1" not in p.name)
        for f in files_off:
            with np.load(out_off / sub / f) as za, np.load(out_on / sub / f) as zb:
                for k in za.files:
                    np.testing.assert_array_equal(za[k], zb[k], err_msg=f"{sub}/{f}/{k}")


@pytest.mark.parametrize("mixed", [False, True])
def test_embargoed_rows_exist_for_every_eval_regime(tmp_path, mixed):
    torch.set_num_threads(1)
    df, n, split, g, store, load_regime, args = _run_setup(mixed)
    args.val_embargo = 1.0
    ctx = dg.make_ctx(df, n, split, 0, 0.0)
    out = tmp_path / "o"
    out.mkdir()
    rows = sd.run_model("daily", store, g, ctx, split, 0, args, "cpu", out, 0.0, load_regime)
    name = sd.model_name(True, True) + ("-delay" if mixed else "") + "-emb1"
    emb = [r for r in rows if r["model"] == name]
    assert {r["state"] for r in emb} == {"stream", *args.eval_names}
    for st in {r["state"] for r in emb}:
        assert (out / "preds" / f"daily_{st}_{name}_s0.npz").exists()
        assert (out / "preds_val" / f"daily_{st}_{name}_s0.npz").exists()
    hyper = json.loads(emb[0]["hyperparams"])
    assert hyper["val_embargo_days"] == 1.0 and hyper["val_embargo_rows"] > 0
    assert hyper["backbone"] == name
    std = json.loads([r for r in rows if r["model"] != name][0]["hyperparams"])
    assert "val_embargo_days" not in std


def test_embargo_mask_excludes_rows_at_or_after_the_cutoff():
    from lsp import lag
    day = float(lag.DAY)
    # validation rows 2, 3, 4 at days 2, 3, 4; the first test row (c2 = 5) is at day 5
    times = np.arange(7, dtype=np.float64) * day
    np.testing.assert_array_equal(sd.embargo_mask(times, 2, 5, 2.0), [True, False, False])
    np.testing.assert_array_equal(sd.embargo_mask(times, 2, 5, 1.5), [True, True, False])
    np.testing.assert_array_equal(sd.embargo_mask(times, 2, 5, 0.0), [True, True, True])


def test_embargo_without_rows_or_with_one_sign_raises(tmp_path):
    torch.set_num_threads(1)
    df, n, split, g, store, load_regime, args = _run_setup(False)
    args.val_embargo = 1000.0  # no validation row lies that long before the test start
    ctx = dg.make_ctx(df, n, split, 0, 0.0)
    out = tmp_path / "o"
    out.mkdir()
    with pytest.raises(ValueError, match="empty or hold one sign"):
        sd.run_model("daily", store, g, ctx, split, 0, args, "cpu", out, 0.0, load_regime)
