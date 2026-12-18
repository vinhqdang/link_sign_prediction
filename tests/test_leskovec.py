import numpy as np
import pandas as pd
import pytest

from lsp.graph import build_from_df
from lsp.models.leskovec import FEATURE_NAMES, LeskovecFeatures
from tests.conftest import make_synthetic


def brute_force_features(edges, u, v):
    """Reference implementation by enumeration. edges: dict (a, b) -> sign (last wins)."""
    others = {(a, b): s for (a, b), s in edges.items() if (a, b) != (u, v)}
    in_pos_v = sum(1 for (a, b), s in others.items() if b == v and s > 0)
    in_neg_v = sum(1 for (a, b), s in others.items() if b == v and s < 0)
    out_pos_u = sum(1 for (a, b), s in others.items() if a == u and s > 0)
    out_neg_u = sum(1 for (a, b), s in others.items() if a == u and s < 0)
    out_u = sum(1 for (a, b) in others if a == u)
    in_v = sum(1 for (a, b) in others if b == v)
    nbr_u = {b if a == u else a for (a, b) in edges if u in (a, b)}
    nbr_v = {b if a == v else a for (a, b) in edges if v in (a, b)}
    common = len((nbr_u & nbr_v) - {u, v})

    nodes = {x for e in edges for x in e}
    triads = [0] * 16
    for w in nodes - {u, v}:
        # type index for the u--w relation: 0 u->w+, 1 u->w-, 2 w->u+, 3 w->u-
        rel_uw = []
        if (u, w) in edges:
            rel_uw.append(0 if edges[(u, w)] > 0 else 1)
        if (w, u) in edges:
            rel_uw.append(2 if edges[(w, u)] > 0 else 3)
        # type index for the w--v relation: 0 w->v+, 1 w->v-, 2 v->w+, 3 v->w-
        rel_wv = []
        if (w, v) in edges:
            rel_wv.append(0 if edges[(w, v)] > 0 else 1)
        if (v, w) in edges:
            rel_wv.append(2 if edges[(v, w)] > 0 else 3)
        for i in rel_uw:
            for j in rel_wv:
                triads[4 * i + j] += 1
    return [in_pos_v, in_neg_v, out_pos_u, out_neg_u, common, out_u, in_v] + triads


def _edges_dict(df):
    return {(int(s), int(d)): int(g) for s, d, g in df[["src", "dst", "sign"]].to_numpy()}


def test_feature_names_length():
    assert len(FEATURE_NAMES) == 23


def test_triads_match_bruteforce_small_graph():
    rng = np.random.default_rng(1)
    n = 12
    rows = []
    seen = set()
    for _ in range(60):
        a, b = rng.integers(0, n, 2)
        if a == b or (a, b) in seen:
            continue
        seen.add((a, b))
        rows.append((a, b, 1 if rng.random() < 0.6 else -1))
    df = pd.DataFrame(rows, columns=["src", "dst", "sign"]).assign(time=np.arange(len(rows)))
    A = build_from_df(df, n)
    feats = LeskovecFeatures(A)
    edges = _edges_dict(df)
    pairs = [(u, v) for u in range(n) for v in range(n) if u != v][:80]
    us = np.array([p[0] for p in pairs])
    vs = np.array([p[1] for p in pairs])
    got = feats.features(us, vs)
    for k, (u, v) in enumerate(pairs):
        ref = brute_force_features(edges, u, v)
        np.testing.assert_allclose(got[k], ref, err_msg=f"pair {(u, v)}")


def test_own_edge_correction_on_hand_made_graph():
    # 0 -> 1 (+), 0 -> 2 (-), 3 -> 1 (+), 1 -> 2 (+), 2 -> 0 (+)
    df = pd.DataFrame({"src": [0, 0, 3, 1, 2], "dst": [1, 2, 1, 2, 0],
                       "sign": [1, -1, 1, 1, 1], "time": [0, 1, 2, 3, 4]})
    A = build_from_df(df, 4)
    feats = LeskovecFeatures(A)
    # training edge (0,1,+): out_pos(0) = 1 - 1 = 0 ; in_pos(1) = 2 - 1 = 1
    f = feats.features(np.array([0]), np.array([1]))[0]
    assert f[0] == 1  # in_pos(v=1)
    assert f[1] == 0  # in_neg(1)
    assert f[2] == 0  # out_pos(u=0): the only positive out-edge is the pair itself
    assert f[3] == 1  # out_neg(0): the (0,2,-) edge
    assert f[5] == 1  # out(0): only 0->2 remains
    assert f[6] == 1  # in(1): only 3->1 remains
    # non-train pair (3,0): no own-edge correction
    g = feats.features(np.array([3]), np.array([0]))[0]
    assert g[5] == 1 and g[6] == 1 and g[2] == 1  # 3->1 is a positive out-edge of 3


def test_leskovec_features_equal_on_graph_without_own_edge():
    df, n = make_synthetic(n=40, n_edges=400, seed=5)
    A = build_from_df(df, n)
    feats = LeskovecFeatures(A)
    us = df["src"].to_numpy()[:50]
    vs = df["dst"].to_numpy()[:50]
    sgn = df["sign"].to_numpy()[:50]
    got = feats.features(us, vs)
    for k in range(len(us)):
        mask = ~((df["src"].to_numpy() == us[k]) & (df["dst"].to_numpy() == vs[k]))
        A2 = build_from_df(df[mask], n)
        ref = LeskovecFeatures(A2).features(np.array([us[k]]), np.array([vs[k]]))[0]
        # identical except that the pair itself is now absent from the graph; triads never use it
        np.testing.assert_allclose(got[k], ref, err_msg=f"row {k} sign {sgn[k]}")
