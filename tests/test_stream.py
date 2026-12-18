import math

import numpy as np
import pandas as pd
import pytest

from lsp.splits import chronological_cuts, group_boundary, inductive_mask
from lsp.stream import (NodeCounters, PairMemory, SignedSpring, SignedSpringRank,
                        TriadEvidence, default_components, feature_index, featurize)


def _stream(n_nodes=25, m=500, n_levels=120, seed=0):
    """Random signed stream with many events sharing a timestamp."""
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


def _components(kind: str, tau_frac: float):
    if kind == "all":
        return default_components(tau_frac, eta_s=0.2, eta_x=0.2, dim=4, seed=1)
    return {
        "counters": [NodeCounters(tau_frac)],
        "pair": [PairMemory(tau_frac)],
        "triads": [TriadEvidence(tau_frac, seed=1)],
        "status": [SignedSpringRank(tau_frac, eta_s=0.2)],
        "spring": [SignedSpring(tau_frac, eta_x=0.2, dim=4, seed=1)],
    }[kind]


def _span(df):
    t0 = int(df["time"].iloc[0])
    return t0, float(df["time"].iloc[-1] - t0)


@pytest.mark.parametrize("kind", ["counters", "pair", "triads", "status", "spring", "all"])
@pytest.mark.parametrize("tau_frac", [0.3, float("inf")])
def test_causality_no_future_or_same_batch_leakage(kind, tau_frac):
    """Features of event i must not change when any event with time >= t_i changes sign."""
    df, n = _stream()
    t_start, scale = _span(df)
    X0, names = featurize(df, n, _components(kind, tau_frac), t_start, scale)
    times = df["time"].to_numpy()
    rng = np.random.default_rng(5)
    for i in rng.choice(len(df), size=12, replace=False):
        flip = times >= times[i]  # includes i itself and same-timestamp events
        mod = df.copy()
        mod.loc[flip, "sign"] = -mod.loc[flip, "sign"]
        X1, _ = featurize(mod, n, _components(kind, tau_frac), t_start, scale)
        assert np.allclose(X0[i], X1[i], atol=1e-12, equal_nan=True), (
            f"{kind}: row {i} changed when later events were flipped")
        earlier = times < times[i]
        assert np.allclose(X0[earlier], X1[earlier], atol=1e-12), "earlier rows changed"
    assert len(names) == X0.shape[1]


def test_same_timestamp_events_do_not_inform_each_other():
    """Two events at the same time: the second must not see the first one's sign."""
    df = pd.DataFrame({"src": [0, 1, 0, 0], "dst": [1, 0, 1, 2],
                       "sign": [1, 1, -1, 1], "time": [5, 5, 5, 9]})
    X, names = featurize(df, 3, default_components(float("inf"), dim=2), 0, 10)
    i_last = feature_index(names, ["pair_last_sign"])[0]
    # rows 0..2 share t=5: nothing has been observed before t=5
    assert np.all(X[:3, feature_index(names, ["pair_has", "rev_has"])] == 0)
    assert X[:3, i_last].tolist() == [0, 0, 0]
    # row 3 (t=9) sees all three earlier events
    assert X[3, feature_index(names, ["pair_has"])[0]] == 0  # pair 0->2 is new
    assert X[3, feature_index(names, ["rev_has"])[0]] == 0


def test_featurize_shapes_and_embedding_output():
    df, n = _stream(m=200)
    comps = default_components(0.3, dim=6)
    X, names, E = featurize(df, n, comps, return_embed=True)
    assert X.shape == (len(df), len(names))
    assert E.shape == (len(df), 2 * 6)
    assert np.all(np.isfinite(X))
    assert len(set(names)) == len(names)


def _last_signs(df):
    last = {}
    for u, v, s in zip(df["src"], df["dst"], df["sign"]):
        last[(int(u), int(v))] = int(s)
    return last


def test_triad_evidence_matches_brute_force_without_decay():
    rng = np.random.default_rng(11)
    n = 8
    m = 120
    src = rng.integers(0, n, m)
    dst = rng.integers(0, n, m)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    sign = np.where(rng.random(len(src)) < 0.5, 1, -1)
    df = pd.DataFrame({"src": src, "dst": dst, "sign": sign,
                       "time": np.arange(len(src), dtype=np.int64)})
    comp = TriadEvidence(float("inf"), seed=0)
    comp.reset(n, 0.0, 1.0)
    comp.update(df["src"].to_numpy(), df["dst"].to_numpy(), df["sign"].to_numpy(), 1e6)
    last = _last_signs(df)
    tol = 1e-9
    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            counts = np.zeros(16)
            for w in range(n):
                if w in (u, v):
                    continue
                pats = [((u, w), (w, v)), ((u, w), (v, w)), ((w, u), (w, v)), ((w, u), (v, w))]
                for d, (e1, e2) in enumerate(pats):
                    if e1 in last and e2 in last:
                        i = (0 if last[e1] > 0 else 2) + (0 if last[e2] > 0 else 1)
                        counts[4 * d + i] += 1
            got = comp.features(np.array([u]), np.array([v]), 2e6)[0]
            assert np.allclose(got[:16], np.log1p(counts), atol=tol), (u, v)
            bal = [counts[4 * d] + counts[4 * d + 3] - counts[4 * d + 1] - counts[4 * d + 2]
                   for d in range(4)]
            for d in range(4):
                assert math.isclose(got[16 + d], math.copysign(math.log1p(abs(bal[d])), bal[d]),
                                    abs_tol=tol)
            total = sum(bal)
            assert math.isclose(got[20], math.copysign(math.log1p(abs(total)), total), abs_tol=tol)


def test_springrank_direction_follows_signed_status():
    comp = SignedSpringRank(float("inf"), eta_s=0.1)
    comp.reset(2, 0.0, 1.0)
    for k in range(50):
        comp.update(np.array([0]), np.array([1]), np.array([1]), float(k + 1))
    assert comp.s[1] > comp.s[0]
    assert abs((comp.s[1] - comp.s[0]) - 1.0) < 0.05  # converges to sigma = +1

    neg = SignedSpringRank(float("inf"), eta_s=0.1)
    neg.reset(2, 0.0, 1.0)
    for k in range(50):
        neg.update(np.array([0]), np.array([1]), np.array([-1]), float(k + 1))
    assert neg.s[1] < neg.s[0]


def test_spring_positive_shrinks_negative_expands_to_rest_length():
    comp = SignedSpring(float("inf"), eta_x=0.2, dim=4, seed=0)
    comp.reset(2, 0.0, 1.0)

    def set_distance(d):
        comp.x[0] = 0.0
        comp.x[1] = 0.0
        comp.x[1, 0] = d

    def dist():
        return float(np.linalg.norm(comp.x[0] - comp.x[1]))

    set_distance(3.0)  # beyond l_pos = 0.5: positive events pull together
    prev = dist()
    for k in range(10):
        comp.update(np.array([0]), np.array([1]), np.array([1]), float(k + 1))
        assert dist() < prev
        prev = dist()

    set_distance(0.3)  # inside l_neg = 2: negative events push apart, not beyond l_neg
    prev = dist()
    for k in range(30):
        comp.update(np.array([0]), np.array([1]), np.array([-1]), float(k + 1))
        assert dist() >= prev - 1e-12
        prev = dist()
    assert dist() <= comp.l_neg + 1e-6

    set_distance(5.0)  # beyond l_neg: a negative event exerts no force
    before = comp.x.copy()
    comp.update(np.array([0]), np.array([1]), np.array([-1]), 100.0)
    assert np.allclose(before, comp.x)


def test_chronological_cuts_never_split_a_timestamp_group():
    times = np.array([1, 1, 2, 2, 2, 3, 4, 4, 5, 6])
    for tf, vf in [(0.5, 0.2), (0.3, 0.3), (0.7, 0.15)]:
        c1, c2 = chronological_cuts(times, tf, vf)
        assert 0 <= c1 <= c2 <= len(times)
        for c in (c1, c2):
            if 0 < c < len(times):
                assert times[c - 1] != times[c]
    assert group_boundary(times, 4) == 5
    assert group_boundary(times, 0) == 0
    assert group_boundary(times, 10) == 10


def test_inductive_mask_on_toy_stream():
    train_src = np.array([0, 1])
    train_dst = np.array([1, 2])
    src = np.array([0, 3, 2, 4])
    dst = np.array([2, 1, 0, 5])
    mask = inductive_mask(src, dst, train_src, train_dst, n_nodes=6)
    # (0,2): both seen -> transductive; (3,1): 3 unseen -> inductive;
    # (2,0): both seen -> transductive; (4,5): both unseen -> inductive
    assert mask.tolist() == [False, True, False, True]


def test_new_pair_mask_matches_pair_has_feature():
    df = pd.DataFrame({"src": [0, 0, 1], "dst": [1, 1, 0], "sign": [1, -1, 1],
                       "time": [1, 2, 3]})
    X, names = featurize(df, 2, [PairMemory(float("inf"))], 1, 2)
    has = X[:, feature_index(names, ["pair_has"])[0]]
    assert has.tolist() == [0, 1, 0]  # the second 0->1 event sees the first one; 1->0 is new


def test_triad_common_neighbour_skips_the_endpoints():
    """A common neighbour equal to u or v is not a triad (self-loops would create one)."""
    comp = TriadEvidence(float("inf"), seed=0)
    comp.reset(3, 0.0, 1.0)
    # w == v: u=0 -> 1 and the self-loop 1 -> 1 would make 1 a common neighbour of (0, 1)
    comp.update(np.array([0, 1]), np.array([1, 1]), np.array([1, 1]), 1.0)
    f = comp.features(np.array([0]), np.array([1]), 2.0)[0]
    assert np.all(f[:16] == 0.0) and np.all(f[16:] == 0.0)
    # w == u: the self-loop 0 -> 0 and 0 -> 1 would make 0 a common neighbour of (0, 1)
    comp = TriadEvidence(float("inf"), seed=0)
    comp.reset(3, 0.0, 1.0)
    comp.update(np.array([0, 0]), np.array([0, 1]), np.array([1, 1]), 1.0)
    f = comp.features(np.array([0]), np.array([1]), 2.0)[0]
    assert np.all(f[:16] == 0.0) and np.all(f[16:] == 0.0)
    # a genuine triad (w = 2) is still counted
    comp = TriadEvidence(float("inf"), seed=0)
    comp.reset(3, 0.0, 1.0)
    comp.update(np.array([0, 2]), np.array([2, 1]), np.array([1, 1]), 1.0)
    f = comp.features(np.array([0]), np.array([1]), 2.0)[0]
    assert np.isclose(f[:16].sum(), np.log1p(1.0))


def test_self_loops_do_not_move_status_or_embedding():
    status = SignedSpringRank(float("inf"), eta_s=0.2)
    status.reset(2, 0.0, 1.0)
    status.update(np.array([0, 1]), np.array([0, 1]), np.array([1, -1]), 1.0)
    assert status.s == [0.0, 0.0]
    assert status.last == [0.0, 0.0]

    spring = SignedSpring(float("inf"), eta_x=0.2, dim=4, seed=0)
    spring.reset(2, 0.0, 1.0)
    before = spring.x.copy()
    spring.update(np.array([0]), np.array([0]), np.array([1]), 1.0)
    assert np.array_equal(before, spring.x)
    assert spring.last.tolist() == [0.0, 0.0]


def test_frozen_featurisation_uses_training_state_only():
    """Val/test rows are queried from the state at the train cut: their signs never enter."""
    from lsp.run_stream import featurize_frozen

    df, n = _stream(m=600)
    c1 = 400
    split = {"c1": c1, "n": len(df), "t_start": float(df["time"].iloc[0]),
             "time_scale": float(df["time"].iloc[c1 - 1] - df["time"].iloc[0])}
    comps = default_components(0.3, dim=4, seed=1)
    X, names, E = featurize_frozen(df, n, comps, split)
    assert X.shape == (len(df), len(names)) and E.shape == (len(df), 2 * 4)
    X_train, _ = featurize(df.iloc[:c1], n, default_components(0.3, dim=4, seed=1),
                           split["t_start"], split["time_scale"])
    assert np.allclose(X[:c1], X_train)

    flipped = df.copy()
    flipped.loc[c1:, "sign"] = -flipped.loc[c1:, "sign"]
    X2, _, E2 = featurize_frozen(flipped, n, default_components(0.3, dim=4, seed=1), split)
    assert np.allclose(X[c1:], X2[c1:], equal_nan=True)
    assert np.allclose(E[c1:], E2[c1:])
