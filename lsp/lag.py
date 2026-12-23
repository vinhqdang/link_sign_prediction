"""Sign prediction under observation delay.

In practice a sign label becomes known some time after the interaction happened. A query
at row e made at time t therefore sees only the leading ``limit[e]`` events of the stream.
Regimes (``limit`` for every row):

* ``delay<d>`` (d = 0, 1, 7, 30, 90 days): events with time < t - d are visible, and never
  events of t's own timestamp group. ``delay0`` is the ordinary streaming protocol;
* ``delayfrozen``: rows >= c1 (validation and test) see the training events only. Training
  rows (< c1) see a snapshot: the state is frozen at the latest of the block starts 0 and
  ``np.linspace(0.2*c1, c1, 5).astype(int)[:-1]`` (moved to timestamp-group starts).

Features are the causal components of ``lsp.stream`` (three decay settings, concatenated)
plus five gap features (time since the last visible out/in event of the endpoints, and time
since the last visible event). Every feature of row e depends only on events with index
< limit[e]; ``tests/test_lag.py`` checks this.

Models (see ``MODEL_NAMES``): LagBoost, FreshBoost, LagBoost-uniform, LagBoost-matched,
LagLogit, FreshLogit, OptRep, STEM-const, STEM-full, leskovec-refit, and the feature-group
ablations LagBoost-no<group>. Baselines are trained on delay0 features (refit: on the events
visible at the chunk's first query under the regime) and evaluated under each regime.
Three further models: LagBoost-D (LagBoost plus the input log1p(staleness in days)),
leskovec-live (the refit weights, with each query's features computed on the events visible
to that query) and STEM-N (trained on delay0 inputs, applied under each regime with its
spring embedding computed on the visible events).

    python -m lsp.lag --dataset bitcoin-alpha --models all --seeds 0 1 2 --out results/lag \
        --cache DIR --jobs 4
    python -m lsp.lag --dataset bitcoin-alpha --dev      # validation only, no test metrics

The seed controls the models (bagging, mixture draws, STEM); feature components use the
fixed seed 0 (spring initialisation, triad sampler), so the features do not change with it.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from .data import DATASETS, load_dataset  # noqa: E402
from .metrics import brier_score, evaluate, macro_f1_threshold  # noqa: E402
from .models import MODELS  # noqa: E402
from .models.base import sigmoid  # noqa: E402
from .run_stream import (EMBED_DIM, RESULT_COLUMNS, SPRING_DIM, refit_chunk_edges,  # noqa: E402
                         save_predictions, score_rows, stream_split, subset_masks,
                         write_results, write_summary)
from .stem import (CORE_FEATURES, STEMConst, STEMNeural,  # noqa: E402
                   embedding_interactions)
from .stream import (NodeCounters, PairMemory, SignedSpring, SignedSpringRank,  # noqa: E402
                     TriadEvidence, default_components, feature_index)
from .temporal import ColumnLogistic, build_heuristic  # noqa: E402

LOG = logging.getLogger("lsp.lag")

DAY = 86400  # seconds
REGIMES = ("delay0", "delay1", "delay7", "delay30", "delay90", "delayfrozen")
REGIME_DAYS = {"delay0": 0, "delay1": 1, "delay7": 7, "delay30": 30, "delay90": 90}
# Delays never used in training: evaluation only (robustness to unseen delays).
UNSEEN_DAYS = {"delay3": 3, "delay14": 14, "delay60": 60, "delay180": 180}
ALL_REGIMES = REGIMES + tuple(UNSEEN_DAYS)
# Mixture weights of the training regimes (REGIMES order): half delay0, a tenth each else.
MIX_P = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
UNIFORM_P = np.full(len(REGIMES), 1.0 / len(REGIMES))
FINITE_P = np.array([0.5, 0.125, 0.125, 0.125, 0.125, 0.0])  # no frozen snapshots
FRESH_P = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
assert abs(MIX_P.sum() - 1) < 1e-12 and abs(UNIFORM_P.sum() - 1) < 1e-12

ETA_S = 0.1
ETA_X = 0.1
TAU_SET_TAGS = ("x", "s", "l")  # 1 day / time_scale, 0.05, inf
GAP_NAMES = ["gap_out_u", "gap_in_v", "gap_in_u", "gap_out_v", "gap_global"]
GROUP_FEATURES = {
    "counters": NodeCounters.feature_names,
    "pair": PairMemory.feature_names,
    "triads": TriadEvidence.feature_names,
    "status": SignedSpringRank.feature_names,
    "spring": SignedSpring.feature_names,
    "gaps": GAP_NAMES,
}
DEFAULT_BASE_HP = {"tau_frac": 0.3, "eta_s": 0.1, "eta_x": 0.1}
BOOST_PARAMS = dict(learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8,
                    subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, n_jobs=1, verbose=-1)
N_TREES = 150
BAGS = 8

LAG_MODELS = ["LagBoost", "FreshBoost", "LagBoost-uniform", "LagBoost-finite", "LagBoost-matched", "LagLogit",
              "FreshLogit", "LagBoost-D"]
BASE_MODELS = ["OptRep", "STEM-const", "STEM-full"]
REFIT_MODELS = ["leskovec-refit", "leskovec-live"]
STEMN_MODELS = ["STEM-N"]
MODEL_NAMES = LAG_MODELS + BASE_MODELS + REFIT_MODELS + STEMN_MODELS
ABLATION_PREFIX = "LagBoost-no"
MAIN_MODELS = list(MODEL_NAMES)

_MODEL_SPECS = {
    "LagBoost": ("boost", MIX_P),
    "FreshBoost": ("boost", FRESH_P),
    "LagBoost-uniform": ("boost", UNIFORM_P),
    "LagBoost-finite": ("boost", FINITE_P),
    "LagBoost-matched": ("matched", None),
    "LagLogit": ("logit", MIX_P),
    "FreshLogit": ("logit", FRESH_P),
    "LagBoost-D": ("boostD", MIX_P),
}


# ---------------------------------------------------------------------------
# Visibility limits
# ---------------------------------------------------------------------------

def regime_limits(time_col: np.ndarray, c1: int, regime: str) -> np.ndarray:
    """Number of leading events visible to the query of each row under ``regime``.

    ``time_col`` must be sorted ascending (int seconds); ``c1`` must be a timestamp-group
    boundary (``lsp.splits.chronological_cuts`` guarantees this).
    """
    if regime not in ALL_REGIMES:
        raise ValueError(f"unknown regime {regime!r}; choose from {ALL_REGIMES}")
    T = np.asarray(time_col, dtype=np.int64)
    m = len(T)
    rows = np.arange(m, dtype=np.int64)
    gstart = np.searchsorted(T, T, side="left").astype(np.int64)
    if regime == "delayfrozen":
        blocks = np.r_[0, np.linspace(0.2 * c1, c1, 5).astype(np.int64)[:-1]]
        block_start = np.searchsorted(T, T[blocks], side="left").astype(np.int64)
        snap = block_start[np.searchsorted(block_start, rows, side="right") - 1]
        train_lim = np.minimum(snap, gstart)
        lim = np.where(rows < c1, train_lim, np.minimum(c1, gstart))
    else:
        lag = {**REGIME_DAYS, **UNSEEN_DAYS}[regime] * DAY
        lim = np.minimum(np.searchsorted(T, T - lag, side="left"), gstart)
    return lim.astype(np.int64)


def _check_limit(T: np.ndarray, limit: np.ndarray) -> None:
    m = len(T)
    if limit.shape != (m,):
        raise ValueError("limit must have one entry per row")
    if m and np.any(np.diff(limit) < 0):
        raise ValueError("limit must be nondecreasing")
    if m and (limit.min() < 0 or np.any(limit > np.arange(m))):
        raise ValueError("limit must lie in [0, row]")
    inner = limit[(limit > 0) & (limit < m)]
    if np.any(T[inner - 1] == T[inner]):
        raise ValueError("limit must fall on a timestamp-group boundary")


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _replay(df: pd.DataFrame, n_nodes: int, components: list, limit, t_start: float,
            time_scale: float, dtype, embed: bool):
    """Causal replay with per-row visibility (the engine behind ``featurize_limit``).

    Returns ``(X, E, names)``. ``E`` holds the ``embed`` outputs of the components that define
    one (as ``lsp.stream.featurize`` does, taken at the query time before the update), and is
    None unless ``embed``.
    """
    src = df["src"].to_numpy(np.int64)
    dst = df["dst"].to_numpy(np.int64)
    sign = df["sign"].to_numpy()
    T = df["time"].to_numpy(np.int64)
    m = len(T)
    limit = np.asarray(limit, dtype=np.int64)
    _check_limit(T, limit)
    sigma = np.where(sign > 0, 1, -1).astype(np.int64)
    names: list[str] = []
    for c in components:
        c.reset(n_nodes, t_start, time_scale)
        names.extend(c.feature_names)
    embedders = [c for c in components if hasattr(c, "embed")] if embed else []
    X = np.empty((m, len(names)), dtype=dtype)
    E = np.empty((m, sum(2 * c.dim for c in embedders)), dtype=dtype) if embed else None
    if m == 0:
        return X, E, names
    tf = T.astype(np.float64)
    change = np.flatnonzero((np.diff(T) != 0) | (np.diff(limit) != 0)) + 1
    starts = np.concatenate([[0], change]).tolist()
    ends = np.concatenate([change, [m]]).tolist()
    ptr = 0
    for s, e in zip(starts, ends):
        L = int(limit[s])
        while ptr < L:
            q = ptr + 1
            while q < L and T[q] == T[ptr]:
                q += 1
            t = float(tf[ptr])
            for c in components:
                c.update(src[ptr:q], dst[ptr:q], sigma[ptr:q], t)
            ptr = q
        t = float(tf[s])
        col = 0
        for c in components:
            X[s:e, col:col + c.n_features] = c.features(src[s:e], dst[s:e], t)
            col += c.n_features
        if E is not None:
            ecol = 0
            for c in embedders:
                w = 2 * c.dim
                E[s:e, ecol:ecol + w] = c.embed(src[s:e], dst[s:e], t)
                ecol += w
    return X, E, names


def featurize_limit(df: pd.DataFrame, n_nodes: int, components: list, limit,
                    t_start: float, time_scale: float):
    """``lsp.stream.featurize`` with per-row visibility ``limit``.

    Events are replayed in timestamp groups up to ``limit[s]`` before the rows of each
    segment (rows sharing a limit and a timestamp) are queried. With ``limit`` equal to the
    timestamp-group start of every row the result equals ``featurize`` exactly (float32).
    Returns ``(X float32, names)``.
    """
    X, _, names = _replay(df, n_nodes, components, limit, t_start, time_scale, np.float32,
                          embed=False)
    return X, names


@nb.njit(cache=True)
def _gap_kernel(src, dst, T, lim, n_nodes):
    m = len(src)
    F = np.full((m, 5), -1.0)
    last_out = np.full(n_nodes, -1.0)
    last_in = np.full(n_nodes, -1.0)
    p = 0
    for e in range(m):
        while p < lim[e]:
            last_out[src[p]] = T[p]
            last_in[dst[p]] = T[p]
            p += 1
        u = src[e]
        v = dst[e]
        t = T[e]
        if last_out[u] >= 0.0:
            F[e, 0] = np.log1p(t - last_out[u])
        if last_in[v] >= 0.0:
            F[e, 1] = np.log1p(t - last_in[v])
        if last_in[u] >= 0.0:
            F[e, 2] = np.log1p(t - last_in[u])
        if last_out[v] >= 0.0:
            F[e, 3] = np.log1p(t - last_out[v])
        if p > 0:
            F[e, 4] = np.log1p(t - T[p - 1])
    return F


def gap_features(src, dst, time_col, limit, n_nodes: int) -> np.ndarray:
    """Five gap features from visible events only (times relative to the first event)."""
    T = np.asarray(time_col, dtype=np.float64)
    if len(T) == 0:
        return np.zeros((0, 5))
    return _gap_kernel(np.asarray(src, np.int64), np.asarray(dst, np.int64), T - T[0],
                       np.asarray(limit, np.int64), int(n_nodes))


def lag_feature_names() -> list[str]:
    names = []
    for tag in TAU_SET_TAGS:
        for c in default_components(1.0, ETA_S, ETA_X, seed=0):
            names += [f"{n}@{tag}" for n in c.feature_names]
    return names + GAP_NAMES


def base_feature_names() -> list[str]:
    return [n for c in default_components(0.3, ETA_S, ETA_X, seed=0) for n in c.feature_names]


def build_lag_features(df: pd.DataFrame, n_nodes: int, c1: int, limit):
    """Three decay settings (x: 1 day, s: 0.05, l: no decay) and the gap features.

    The time scale is the span of the training rows, T[c1-1] - T[0].
    """
    T = df["time"].to_numpy(np.int64)
    t_start = float(T[0])
    span = float(T[c1 - 1] - T[0])
    if span <= 0:
        raise ValueError("training span is empty")
    taus = {"x": DAY / span, "s": 0.05, "l": math.inf}
    blocks, names = [], []
    for tag in TAU_SET_TAGS:
        comps = default_components(taus[tag], ETA_S, ETA_X, seed=0)
        Xs, nm = featurize_limit(df, n_nodes, comps, limit, t_start, span)
        blocks.append(Xs)
        names += [f"{n}@{tag}" for n in nm]
    gaps = gap_features(df["src"].to_numpy(), df["dst"].to_numpy(), T, limit, n_nodes)
    blocks.append(gaps.astype(np.float32))
    names += GAP_NAMES
    return np.hstack(blocks).astype(np.float32), names


def build_base_features(df: pd.DataFrame, n_nodes: int, c1: int, limit, tau_frac: float,
                        eta_s: float, eta_x: float, seed: int):
    """One causal component set (the lsp.stream engine) for the baselines."""
    T = df["time"].to_numpy(np.int64)
    t_start = float(T[0])
    span = float(T[c1 - 1] - T[0])
    comps = default_components(tau_frac, eta_s, eta_x, seed=seed)
    return featurize_limit(df, n_nodes, comps, limit, t_start, span)


def build_stemn_inputs(df: pd.DataFrame, n_nodes: int, c1: int, limit, tau_frac: float,
                       eta_s: float, eta_x: float, seed: int):
    """STEM-N inputs under a visibility limit (float64): the base features of
    ``build_base_features``, then the spring interactions [x_u, x_v, x_u * x_v] of the
    query-time positions, as ``lsp.run_stream._stem_n_inputs``. The positions come from the
    same replay, so they use only events with index < limit[row]."""
    T = df["time"].to_numpy(np.int64)
    t_start = float(T[0])
    span = float(T[c1 - 1] - T[0])
    comps = default_components(tau_frac, eta_s, eta_x, dim=SPRING_DIM, seed=seed)
    X, E, names = _replay(df, n_nodes, comps, limit, t_start, span, np.float64, embed=True)
    return np.hstack([X, embedding_interactions(E, EMBED_DIM)]), names


def freeze_time(T, limit) -> np.ndarray:
    """Snapshot time of each row: the time of the last visible event, T[limit[i] - 1], which is
    the snapshot time of the state the row sees. A row with limit 0 sees no event and gets the
    stream start T[0] (the reference time of the components, as ``build_lag_features`` uses).
    Only visible event times are read, apart from that stream-start convention."""
    T = np.asarray(T, dtype=np.int64)
    lim = np.asarray(limit, dtype=np.int64)
    if len(T) == 0:
        return np.zeros(len(lim), dtype=np.int64)
    last_visible = T[np.maximum(lim - 1, 0)]
    return np.where(lim > 0, last_visible, T[0]).astype(np.int64)


def staleness_column(times, c1: int, regime: str, limit=None) -> np.ndarray:
    """LagBoost-D input column log1p(staleness in days), one value per row under ``regime``.

    Finite delays: the staleness of every row is its delay (0 for delay0). ``delayfrozen``:
    the staleness of row i is t_i - T_freeze(i), where T_freeze = ``freeze_time`` of its
    limit, the time of the last event in its snapshot (the stream start when the snapshot is
    empty), clipped at 0. ``limit`` (the ``delayfrozen`` limits) defaults to
    ``regime_limits(times, c1, regime)``; pass it to hold the visibility fixed.
    """
    T = np.asarray(times, dtype=np.int64)
    m = len(T)
    if regime == "delayfrozen":
        if m == 0:
            return np.zeros(0)
        lim = regime_limits(T, c1, regime) if limit is None else np.asarray(limit, np.int64)
        days = np.maximum(T - freeze_time(T, lim), 0).astype(np.float64) / DAY
    elif regime in REGIME_DAYS or regime in UNSEEN_DAYS:
        days = np.full(m, float({**REGIME_DAYS, **UNSEEN_DAYS}[regime]))
    else:
        raise ValueError(f"unknown regime {regime!r}; choose from {ALL_REGIMES}")
    return np.log1p(days)


def live_leskovec_features(df: pd.DataFrame, n_nodes: int, limit, rows) -> np.ndarray:
    """The 23 LeskovecFeatures of query rows, each computed on the events visible to it.

    For ``rows[k]`` (a df row; its pair is (src, dst)) the result equals
    ``LeskovecFeatures(build_from_df(df[:limit[row]])).features`` for that pair: raw counts in
    the same column order. Events are replayed incrementally in row order. A repeated ordered
    pair overwrites its sign (last occurrence wins, as in build_from_df); self-loops are
    ignored. The pair's own edge is excluded from the degree counts, and triads and C(u, v)
    are summed over common undirected neighbours (iterating over the smaller neighbourhood).
    Requires ``limit[rows]`` nondecreasing and ``limit[row] <= row``. Returns (len(rows), 23).
    """
    src = df["src"].to_numpy(np.int64).tolist()
    dst = df["dst"].to_numpy(np.int64).tolist()
    sgn = np.where(df["sign"].to_numpy() > 0, 1, -1).tolist()
    limit = np.asarray(limit, dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    lim_q = limit[rows]
    if np.any(np.diff(lim_q) < 0):
        raise ValueError("limit must be nondecreasing along the query rows")
    if np.any(lim_q > rows):
        raise ValueError("a query row cannot see its own or later events")
    out_adj = [dict() for _ in range(n_nodes)]  # out_adj[u][w]: sign of u -> w
    in_adj = [dict() for _ in range(n_nodes)]   # in_adj[v][w]: sign of w -> v
    und = [set() for _ in range(n_nodes)]       # undirected neighbours
    op, on = [0] * n_nodes, [0] * n_nodes       # out-degree: positive / negative
    ip, ineg = [0] * n_nodes, [0] * n_nodes     # in-degree: positive / negative
    F = np.zeros((len(rows), 23), dtype=np.float64)
    ptr = 0
    for k in range(len(rows)):
        while ptr < lim_q[k]:
            u, v, s = src[ptr], dst[ptr], sgn[ptr]
            ptr += 1
            if u == v:
                continue
            old = out_adj[u].get(v, 0)
            if old == s:
                continue
            if old > 0:
                op[u] -= 1
                ip[v] -= 1
            elif old < 0:
                on[u] -= 1
                ineg[v] -= 1
            if s > 0:
                op[u] += 1
                ip[v] += 1
            else:
                on[u] += 1
                ineg[v] += 1
            out_adj[u][v] = s
            in_adj[v][u] = s
            if v not in und[u]:
                und[u].add(v)
                und[v].add(u)
        r = int(rows[k])
        u, v = src[r], dst[r]
        ou, iu = out_adj[u], in_adj[u]
        ov, iv = out_adj[v], in_adj[v]
        own = ou.get(v, 0)
        own_pos, own_neg, own_any = int(own > 0), int(own < 0), int(own != 0)
        cand, other = (und[u], und[v]) if len(und[u]) <= len(und[v]) else (und[v], und[u])
        C = 0
        tri = [0] * 16
        for w in cand:
            if w not in other:
                continue
            C += 1
            ow, iw = ou.get(w, 0), iu.get(w, 0)  # u -> w, w -> u
            vw, vo = iv.get(w, 0), ov.get(w, 0)  # w -> v, v -> w
            a = (ow > 0, ow < 0, iw > 0, iw < 0)
            b = (vw > 0, vw < 0, vo > 0, vo < 0)
            for i in range(4):
                if a[i]:
                    for j in range(4):
                        if b[j]:
                            tri[4 * i + j] += 1
        F[k, :7] = (ip[v] - own_pos, ineg[v] - own_neg, op[u] - own_pos, on[u] - own_neg, C,
                    op[u] + on[u] - own_any, ip[v] + ineg[v] - own_any)
        F[k, 7:] = tri
    return F


def columns_without(names: list[str], group: str | None) -> np.ndarray:
    """Column indices of the features that are not in ``group`` (all of them if None)."""
    if group is None:
        return np.arange(len(names))
    if group not in GROUP_FEATURES:
        raise ValueError(f"unknown feature group {group!r}; choose from {list(GROUP_FEATURES)}")
    drop = set(GROUP_FEATURES[group])
    return np.array([i for i, n in enumerate(names) if n.split("@")[0] not in drop], dtype=np.int64)


def _feature_job(job: dict):
    """Compute (or load from cache) one feature matrix. Returns (X, seconds)."""
    path = job["cache"]
    if path and Path(path).exists():
        return np.load(path), 0.0
    t0 = time.perf_counter()
    df = job["df"]
    limit = regime_limits(df["time"].to_numpy(np.int64), job["c1"], job["regime"])
    if job["kind"] == "lag":
        X, _ = build_lag_features(df, job["n_nodes"], job["c1"], limit)
    elif job["kind"] == "stemn":
        hp = job["hp"]
        X, _ = build_stemn_inputs(df, job["n_nodes"], job["c1"], limit, hp["tau_frac"],
                                  hp["eta_s"], hp["eta_x"], job["seed"])
    else:
        hp = job["hp"]
        X, _ = build_base_features(df, job["n_nodes"], job["c1"], limit, hp["tau_frac"],
                                   hp["eta_s"], hp["eta_x"], job["seed"])
    secs = time.perf_counter() - t0
    if path:
        np.save(path, X)
    return X, secs


def compute_features(jobs: list[dict], n_jobs: int) -> list:
    if n_jobs <= 1 or len(jobs) <= 1:
        return [_feature_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        return list(pool.map(_feature_job, jobs))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class _ConstRate:
    """Constant probability (cold start of a refit baseline with no visible labels)."""

    def __init__(self, p: float):
        self.p = float(p)

    def predict_proba(self, pairs):
        return np.full(len(pairs), self.p, dtype=np.float64)


def fit_boost(stack: np.ndarray, y: np.ndarray, probs, seed: int, bags: int, cols: np.ndarray,
              n_trees: int = N_TREES) -> list:
    """``bags`` LightGBM members. Each training row draws its regime (plane of ``stack``) from
    ``probs`` independently in every member; the member seed is 1000 * seed + b."""
    c1 = len(y)
    probs = np.asarray(probs, dtype=np.float64)
    boosters = []
    for b in range(bags):
        ms = 1000 * seed + b
        draw = np.random.default_rng(ms).choice(len(probs), size=c1, p=probs)
        Xb = stack[draw, np.arange(c1)][:, cols]
        clf = lgb.LGBMClassifier(n_estimators=n_trees, random_state=ms, **BOOST_PARAMS)
        clf.fit(Xb, y)
        boosters.append(clf.booster_)
    return boosters


def predict_boost(boosters: list, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0)
    raw = np.mean([b.predict(X, raw_score=True) for b in boosters], axis=0)
    return sigmoid(raw)


def fit_logit(stack: np.ndarray, y: np.ndarray, probs, seed: int, cols: np.ndarray):
    """StandardScaler + logistic regression on one mixture draw (member seed 1000 * seed)."""
    c1 = len(y)
    probs = np.asarray(probs, dtype=np.float64)
    draw = np.random.default_rng(1000 * seed).choice(len(probs), size=c1, p=probs)
    Xb = stack[draw, np.arange(c1)][:, cols]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return pipe.fit(Xb, y)


def predict_logit(pipe, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0)
    return pipe.predict_proba(X)[:, 1]


def _visible_model(df: pd.DataFrame, n_nodes: int, n_visible: int, seed: int):
    """LeskovecLR on the first ``n_visible`` events; a constant rate when there is no usable
    fit (no visible event, or a single sign class)."""
    if n_visible == 0:
        return _ConstRate(0.5)
    y = (df["sign"].to_numpy()[:n_visible] > 0).astype(np.int64)
    if y.min() == y.max():
        return _ConstRate(float(y.mean()))
    return MODELS["leskovec"](seed=seed).fit(df.iloc[:n_visible], n_nodes)


def refit_predictions(df: pd.DataFrame, n_nodes: int, seed: int, c1: int, n: int,
                      limit: np.ndarray, times: np.ndarray) -> np.ndarray:
    """leskovec-refit under a regime: each chunk of rows [c1, n) is predicted by a model fitted
    on the events visible at the chunk's first query row under the regime."""
    edges = refit_chunk_edges(times, c1, n)
    pairs = df[["src", "dst"]].to_numpy(np.int64)
    P = np.empty(n - c1, dtype=np.float64)
    cache: dict[int, object] = {}
    for a, b in zip(edges[:-1], edges[1:]):
        L = int(limit[a])
        if L not in cache:
            cache[L] = _visible_model(df, n_nodes, L, seed)
        P[a - c1:b - c1] = cache[L].predict_proba(pairs[a:b])
    return P


def _predict_live(model, F: np.ndarray) -> np.ndarray:
    """Probabilities of a chunk model (``_visible_model``) on live feature rows ``F``."""
    if len(F) == 0:
        return np.zeros(0)
    if isinstance(model, _ConstRate):
        return np.full(len(F), model.p, dtype=np.float64)
    if model.clf is None:  # LeskovecLR with a single sign class after deduplication
        return np.full(len(F), model.const, dtype=np.float64)
    return model.clf.predict_proba(model.scaler.transform(np.log1p(F)))[:, 1]


def live_refit_predictions(df: pd.DataFrame, n_nodes: int, seed: int, c1: int, n: int,
                           limit: np.ndarray, times: np.ndarray) -> np.ndarray:
    """leskovec-live under a regime. The weights of each chunk are those of leskovec-refit
    (fitted on the events visible at the chunk's first query row); each row's 23 features are
    computed on the events visible to that row (``live_leskovec_features``)."""
    edges = refit_chunk_edges(times, c1, n)
    F = live_leskovec_features(df, n_nodes, limit, np.arange(c1, n))
    P = np.empty(n - c1, dtype=np.float64)
    cache: dict[int, object] = {}
    for a, b in zip(edges[:-1], edges[1:]):
        L = int(limit[a])
        if L not in cache:
            cache[L] = _visible_model(df, n_nodes, L, seed)
        P[a - c1:b - c1] = _predict_live(cache[L], F[a - c1:b - c1])
    return P


class _EvalCtx:
    """The attributes ``score_rows`` and ``subset_masks`` read (one regime per instance)."""

    def __init__(self, df, n_nodes, c1, c2, n, y01, seed, state, cut, featurize_s):
        self.df = df
        self.n_nodes = n_nodes
        self.tr = slice(0, c1)
        self.va = slice(c1, c2)
        self.te = slice(c2, n)
        self.y01 = y01
        self.seed = seed
        self.state = state
        self.cut = cut
        self.featurize_s = featurize_s


def dev_rows(ctx: _EvalCtx, p_va, dataset: str, model: str, hyper: dict, fit_s: float) -> list:
    """Validation-only row (``--dev``): AUC and macro-F1 on the validation rows."""
    y = ctx.y01[ctx.va]
    thr = macro_f1_threshold(y, p_va)
    ev = evaluate(np.where(y > 0, 1, -1), p_va, threshold=thr)
    return [{
        "dataset": dataset, "model": model, "seed": ctx.seed, "subset": "val", "state": ctx.state,
        "cut": ctx.cut, "n": int(len(y)), "auc": ev["auc"], "macro_f1": ev["macro_f1"],
        "f1_pos": ev["f1_pos"], "f1_neg": ev["f1_neg"], "accuracy": ev["accuracy"],
        "brier": brier_score(y, p_va), "threshold": thr, "val_auc": ev["auc"],
        "val_used_for_es": False, "fit_s": round(fit_s, 3),
        "featurize_s": round(ctx.featurize_s, 3), "hyperparams": json.dumps(hyper, sort_keys=True),
    }]


def lag_model_spec(model: str) -> tuple[str, np.ndarray | None, str | None]:
    """(kind, mixture weights, ablated group) of a LagBoost-family model name."""
    if model.startswith(ABLATION_PREFIX):
        group = model[len(ABLATION_PREFIX):]
        if group not in GROUP_FEATURES:
            raise ValueError(f"unknown ablation {model!r}")
        return "boost", MIX_P, group
    kind, probs = _MODEL_SPECS[model]
    return kind, probs, None


def is_lag_model(model: str) -> bool:
    return model in _MODEL_SPECS or model.startswith(ABLATION_PREFIX)


def stem_hyperparams(stem_dir: Path, dataset: str, c1: int, c2: int) -> tuple[dict, str]:
    """tau_frac / eta settings of the STEM baselines: the stored selection of this dataset's
    stream run when it matches the cut, otherwise the grid point tau 0.3, eta 0.1 / 0.1."""
    path = Path(stem_dir) / f"{dataset}_stem_params.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        if (d.get("state", "stream") == "stream" and d.get("n_train") == c1
                and d.get("n_val") == c2 - c1):
            hp = d["hyperparams"]
            return ({"tau_frac": float(hp["tau_frac"]), "eta_s": float(hp["eta_s"]),
                     "eta_x": float(hp["eta_x"])}, str(path))
        LOG.warning("%s does not match this cut; using the default baseline setting", path)
    return dict(DEFAULT_BASE_HP), "default"


def _cut_args(args) -> tuple[float, float, float | None]:
    return (getattr(args, "train_frac", 0.7), getattr(args, "val_frac", 0.15),
            getattr(args, "test_frac", None))


def run_dataset_seed(dataset: str, df_full: pd.DataFrame, n_nodes: int, seed: int,
                     models: list[str], regimes: list[str], args, out: Path,
                     cache_dir: Path | None = None) -> list[dict]:
    """All requested models for one dataset and seed. Returns result rows (see RESULT_COLUMNS).

    With ``args.dev`` the stream is cut after the validation part, so no test row is ever
    featurised or scored.
    """
    split = stream_split(df_full, *_cut_args(args))
    c1, c2 = split["c1"], split["c2"]
    n = c2 if getattr(args, "dev", False) else split["n"]
    split = dict(split, n=n)
    df = df_full.iloc[:n].reset_index(drop=True)
    times = df["time"].to_numpy(np.int64)
    y01 = (df["sign"].to_numpy() > 0).astype(np.int64)
    bags = int(getattr(args, "bags", BAGS))
    n_trees = int(getattr(args, "n_trees", N_TREES))
    dev = bool(getattr(args, "dev", False))
    n_jobs = int(getattr(args, "jobs", 1))
    stem_hp, stem_source = stem_hyperparams(Path(args.stem_params_dir), dataset, c1, c2)
    need_lag = any(is_lag_model(m) for m in models)
    need_base = any(m in BASE_MODELS for m in models)
    need_stemn = any(m in STEMN_MODELS for m in models)
    eval_regimes = [r for r in ALL_REGIMES if r in regimes]
    base_regimes = [r for r in ALL_REGIMES if r in set(eval_regimes) | {"delay0"}]
    key = f"{dataset}__{split['tag'] or 'std'}__c1-{c1}__n-{n}"
    base_tag = f"base-s{seed}-tf{stem_hp['tau_frac']:g}-es{stem_hp['eta_s']:g}-ex{stem_hp['eta_x']:g}"

    def cache_path(kind_tag: str, regime: str):
        if cache_dir is None:
            return None
        return str(Path(cache_dir) / f"{key}__{kind_tag}__{regime}.npy")

    jobs, slots = [], []
    if need_lag:
        for r in REGIMES + tuple(r for r in eval_regimes if r in UNSEEN_DAYS):
            jobs.append({"kind": "lag", "regime": r, "df": df, "n_nodes": n_nodes, "c1": c1,
                         "seed": seed, "hp": None, "cache": cache_path("lag", r)})
            slots.append(("lag", r))
    if need_base:
        for r in base_regimes:
            jobs.append({"kind": "base", "regime": r, "df": df, "n_nodes": n_nodes, "c1": c1,
                         "seed": seed, "hp": stem_hp, "cache": cache_path(base_tag, r)})
            slots.append(("base", r))
    if need_stemn:
        for r in base_regimes:
            jobs.append({"kind": "stemn", "regime": r, "df": df, "n_nodes": n_nodes, "c1": c1,
                         "seed": seed, "hp": stem_hp,
                         "cache": cache_path("stemn-" + base_tag, r)})
            slots.append(("stemn", r))
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    feats, featurize_s = {}, 0.0
    for slot, (X, secs) in zip(slots, compute_features(jobs, n_jobs)):
        feats[slot] = X
        featurize_s += secs
    LOG.info("%s seed=%d cut=%s n=%d cuts=(%d, %d): features %.1fs (%d jobs, %d workers)",
             dataset, seed, split["cut"], n, c1, c2, featurize_s, len(jobs), n_jobs)

    ctx_base = dict(df=df, n_nodes=n_nodes, c1=c1, c2=c2, n=n, y01=y01, seed=seed,
                    cut=split["cut"], featurize_s=featurize_s)
    masks = None if dev else subset_masks(_EvalCtx(state="", **ctx_base))
    rows: list[dict] = []
    y_te_all = y01[c2:n]

    def emit(regime: str, model: str, p_va, p_te, fit_s: float, hyper: dict):
        ctx = _EvalCtx(state=regime, **ctx_base)
        if dev:
            new = dev_rows(ctx, p_va, dataset, model, hyper, fit_s)
        else:
            new = score_rows(ctx, p_va, p_te, masks, dataset, model, hyper, fit_s)
            if getattr(args, "save_preds", False):
                save_predictions(out, dataset, regime, model, seed, p_te, y_te_all, masks,
                                 tag=split["tag"])
                vdir = Path(out) / "preds_val"  # for calibration (scripts/paper_rev.py)
                vdir.mkdir(parents=True, exist_ok=True)
                tag = f"__{split['tag']}" if split["tag"] else ""
                np.savez_compressed(vdir / f"{dataset}{tag}_{regime}_{model}_s{seed}.npz",
                                    p=np.asarray(p_va, dtype=np.float32), y=y01[c1:c2])
        r = new[0]
        LOG.info("RESULT %-18s %-9s seed=%d %s auc=%.4f macro_f1=%.4f fit=%.2fs", dataset, regime,
                 seed, model, r["auc"], r["macro_f1"], fit_s)
        rows.extend(new)

    for model in models:
        if is_lag_model(model):
            _run_lag(model, feats, y01, c1, c2, n, seed, bags, n_trees, eval_regimes,
                     lambda r, pv, pt, fs, h: emit(r, model, pv, pt, fs, h), times=times)
        elif model in BASE_MODELS:
            _run_base(model, feats, y01, c1, c2, n, seed, eval_regimes, stem_hp, stem_source,
                      lambda r, pv, pt, fs, h: emit(r, model, pv, pt, fs, h))
        elif model in STEMN_MODELS:
            _run_stemn(model, feats, y01, c1, c2, n, seed, eval_regimes, stem_hp, stem_source,
                       lambda r, pv, pt, fs, h: emit(r, model, pv, pt, fs, h))
        elif model in REFIT_MODELS:
            for r in eval_regimes:
                t0 = time.perf_counter()
                limit_r = regime_limits(times, c1, r)
                if model == "leskovec-live":
                    P = live_refit_predictions(df, n_nodes, seed, c1, n, limit_r, times)
                    hyper = {"regime": r, "chunks": 20, "visible_at_chunk_start": True,
                             "features": "visible_to_query"}
                else:
                    P = refit_predictions(df, n_nodes, seed, c1, n, limit_r, times)
                    hyper = {"regime": r, "chunks": 20, "visible_at_chunk_start": True}
                emit(r, model, P[:c2 - c1], P[c2 - c1:], time.perf_counter() - t0, hyper)
        else:
            raise KeyError(model)
    return rows


def _run_lag_staleness(model, feats, y01, c1, c2, n, seed, bags, n_trees, eval_regimes, times,
                       emit):
    """LagBoost-D: the LagBoost mixture with one extra column log1p(staleness in days). Each
    training row takes the staleness of its drawn regime; the evaluation rows take the
    staleness of the evaluated regime. Draws and seeds are those of LagBoost."""
    _, probs, _ = lag_model_spec(model)
    planes = [i for i, p in enumerate(probs) if p > 0]
    pvec = probs[planes]
    stack = np.stack([np.hstack([feats[("lag", REGIMES[i])][:c1],
                                 staleness_column(times, c1, REGIMES[i])[:c1, None]])
                      for i in planes])
    t0 = time.perf_counter()
    boosters = fit_boost(stack, y01[:c1], pvec, seed, bags, np.arange(stack.shape[2]), n_trees)
    fit_s = time.perf_counter() - t0
    mix = {REGIMES[i]: float(probs[i]) for i in planes}
    for r in eval_regimes:
        X = np.hstack([feats[("lag", r)], staleness_column(times, c1, r)[:, None]])
        hyper = {"features": "lag+log_staleness", "mixture": mix, "bags": bags,
                 "n_trees": n_trees, "ablate": None}
        emit(r, predict_boost(boosters, X[c1:c2]), predict_boost(boosters, X[c2:n]), fit_s, hyper)


def _run_lag(model, feats, y01, c1, c2, n, seed, bags, n_trees, eval_regimes, emit, times=None):
    kind, probs, group = lag_model_spec(model)
    names = lag_feature_names()
    cols = columns_without(names, group)
    if kind == "boostD":
        if times is None:
            raise ValueError("LagBoost-D needs the event times")
        return _run_lag_staleness(model, feats, y01, c1, c2, n, seed, bags, n_trees,
                                  eval_regimes, times, emit)
    if kind == "matched":
        for r in eval_regimes:
            X = feats[("lag", r)]
            t0 = time.perf_counter()
            stack = X[:c1][None]
            boosters = fit_boost(stack, y01[:c1], [1.0], seed, bags, cols, n_trees)
            fit_s = time.perf_counter() - t0
            hyper = {"features": "lag", "trained_on": r, "bags": bags, "n_trees": n_trees,
                     "ablate": group}
            emit(r, predict_boost(boosters, X[c1:c2][:, cols]),
                 predict_boost(boosters, X[c2:n][:, cols]), fit_s, hyper)
        return
    planes = [i for i, p in enumerate(probs) if p > 0]
    pvec = probs[planes]
    stack = np.stack([feats[("lag", REGIMES[i])][:c1] for i in planes])
    t0 = time.perf_counter()
    if kind == "boost":
        model_obj = fit_boost(stack, y01[:c1], pvec, seed, bags, cols, n_trees)
        predict = predict_boost
    else:
        model_obj = fit_logit(stack, y01[:c1], pvec, seed, cols)
        predict = predict_logit
    fit_s = time.perf_counter() - t0
    mix = {REGIMES[i]: float(probs[i]) for i in planes}
    for r in eval_regimes:
        X = feats[("lag", r)]
        hyper = {"features": "lag", "mixture": mix, "bags": bags if kind == "boost" else 1,
                 "n_trees": n_trees if kind == "boost" else None, "ablate": group}
        emit(r, predict(model_obj, X[c1:c2][:, cols]), predict(model_obj, X[c2:n][:, cols]),
             fit_s, hyper)


def _nonempty(pred, X):
    """Apply a fitted scaler-based predictor, returning an empty array for no rows."""
    return pred(X) if len(X) else np.zeros(0)


def _run_base(model, feats, y01, c1, c2, n, seed, eval_regimes, stem_hp, stem_source, emit):
    names = base_feature_names()
    X0 = feats[("base", "delay0")]
    core = feature_index(names, CORE_FEATURES)
    t0 = time.perf_counter()
    if model == "OptRep":
        fitted = build_heuristic("OptRep", names, seed=seed).fit(X0[:c1], y01[:c1])
        pred = lambda X: fitted.predict_proba(X)  # noqa: E731
    elif model == "STEM-const":
        fitted = STEMConst(seed=seed).fit(X0[:c1][:, core], y01[:c1])
        pred = lambda X: fitted.predict_proba(X[:, core])  # noqa: E731
    else:  # STEM-full
        fitted = ColumnLogistic(list(range(len(names))), seed=seed).fit(X0[:c1], y01[:c1])
        pred = lambda X: fitted.predict_proba(X)  # noqa: E731
    fit_s = time.perf_counter() - t0
    hyper = {"features": "base", "trained_on": "delay0", **stem_hp, "hp_source": stem_source}
    for r in eval_regimes:
        X = feats[("base", r)]
        emit(r, _nonempty(pred, X[c1:c2]), _nonempty(pred, X[c2:n]), fit_s, hyper)


def _run_stemn(model, feats, y01, c1, c2, n, seed, eval_regimes, stem_hp, stem_source, emit,
               es_mask=None):
    """STEM-N as ``run_stream._fit_stem_n``: the STEM-const offset and the residual network are
    fitted on the delay0 inputs (early stopping on the delay0 validation rows). The fixed
    model is then applied to the inputs of each regime, whose spring positions and features
    use the regime's visibility limit. ``es_mask`` (optional, boolean over the validation rows
    c1..c2) keeps only the marked validation rows for early stopping; None uses all of them."""
    names = base_feature_names()
    nb = len(names)
    core = feature_index(names, CORE_FEATURES)
    X0 = feats[("stemn", "delay0")]
    va = slice(c1, c2) if es_mask is None else np.flatnonzero(np.asarray(es_mask, bool)) + c1
    t0 = time.perf_counter()
    sc = STEMConst(seed=seed).fit(X0[:c1, :nb][:, core], y01[:c1])
    offset0 = sc.logit_std(X0[:, :nb][:, core])
    net = STEMNeural(seed=seed)
    net.fit(X0[:c1], offset0[:c1], y01[:c1], X0[va], offset0[va], y01[va])
    fit_s = time.perf_counter() - t0
    hyper = {"features": "stemn", "trained_on": "delay0", **stem_hp, "hp_source": stem_source}
    for r in eval_regimes:
        Xr = feats[("stemn", r)]
        off = sc.logit_std(Xr[:, :nb][:, core])
        p_va = net.predict_proba(Xr[c1:c2], off[c1:c2])
        p_te = net.predict_proba(Xr[c2:n], off[c2:n]) if n > c2 else np.zeros(0)  # dev: none
        emit(r, p_va, p_te, fit_s, hyper)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sign prediction under observation delay.")
    p.add_argument("--dataset", default="bitcoin-alpha",
                   help="temporal dataset(s), comma-separated")
    p.add_argument("--models", default="all",
                   help="comma-separated names or 'all' (" + ", ".join(MODEL_NAMES) + "); "
                   "LagBoost-no<group> names are accepted")
    p.add_argument("--ablate", nargs="*", default=[], choices=sorted(GROUP_FEATURES),
                   help="add LagBoost with these feature groups dropped (LagBoost-no<group>)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--regimes", nargs="+", default=list(REGIMES), choices=list(ALL_REGIMES),
                   help="regimes to evaluate; training always mixes the six standard ones")
    p.add_argument("--out", default="results/lag", help="output directory")
    p.add_argument("--cache", default=None, help="directory for cached feature matrices")
    p.add_argument("--jobs", type=int, default=1, help="processes for feature computation")
    p.add_argument("--train-frac", type=float, default=0.7)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=None)
    p.add_argument("--dev", action="store_true",
                   help="validation only: the stream is cut after the validation part and no "
                   "test metric is computed (results in dev_results.csv)")
    p.add_argument("--bags", type=int, default=BAGS, help="LightGBM members (default 8)")
    p.add_argument("--save-preds", action="store_true",
                   help="save test probabilities to <out>/preds/ (as lsp.run_stream)")
    p.add_argument("--stem-params-dir", default="results/stream",
                   help="where <dataset>_stem_params.json holds the STEM settings")
    return p.parse_args(argv)


def resolve_models(arg: str, ablate: list[str]) -> list[str]:
    names = list(MAIN_MODELS) if arg == "all" else [s.strip() for s in arg.split(",") if s.strip()]
    for name in names:
        if name not in MODEL_NAMES and not name.startswith(ABLATION_PREFIX):
            raise SystemExit(f"unknown model {name!r}; known: {MODEL_NAMES}")
        if name.startswith(ABLATION_PREFIX):
            lag_model_spec(name)  # validates the group
    for g in ablate:
        name = ABLATION_PREFIX + g
        if name not in names:
            names.append(name)
    return names


def resolve_datasets(arg: str) -> list[str]:
    names = [s.strip() for s in arg.split(",") if s.strip()]
    for n in names:
        if n not in DATASETS or not DATASETS[n].temporal:
            raise SystemExit(f"{n!r} is not a temporal dataset; known: "
                             f"{[k for k, v in DATASETS.items() if v.temporal]}")
    return names


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    datasets = resolve_datasets(args.dataset)
    models = resolve_models(args.models, args.ablate)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache) if args.cache else None
    regimes = [r for r in ALL_REGIMES if r in set(args.regimes)]
    all_rows: list[dict] = []
    for ds in datasets:
        df, n_nodes = load_dataset(ds)
        LOG.info("%s: %d events, %d nodes", ds, len(df), n_nodes)
        for seed in args.seeds:
            all_rows += run_dataset_seed(ds, df, n_nodes, seed, models, regimes, args, out,
                                         cache_dir)
    if not all_rows:
        LOG.error("no results produced")
        return 1
    if args.dev:
        path = out / "dev_results.csv"
        pd.DataFrame(all_rows, columns=RESULT_COLUMNS).to_csv(path, index=False)
        LOG.info("wrote %s (validation only)", path)
    else:
        combined = write_results(out, all_rows)
        LOG.info("wrote %s and %s", out / "results.csv", write_summary(out, combined))
    return 0


if __name__ == "__main__":
    sys.exit(main())
