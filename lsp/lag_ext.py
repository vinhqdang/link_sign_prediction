"""Revision experiments of ``docs/lag_protocol.md`` on top of ``lsp.lag``.

Experiments (``--exp``), all on the standard split (0.70 / 0.15 / rest), with the member seeds
and mixture weights of ``lsp.lag``:

* ``clock``: cutoff-clock features (decay measured from the cutoff instead of the query time),
  the LagBoost-D staleness input on them, and the no-decay columns at the query clock;
* ``ladder``: mixture models on nested feature groups, counters up to status;
* ``restore``: FreshBoost applied to delayed features in which one group is replaced by its
  delay-0 values (no retraining);
* ``arrival``: LagBoost and FreshBoost, fitted by ``lsp.lag``, evaluated when events arrive
  at other times (random delays, late negatives, periodic refresh);
* ``cost``: feature, training and inference time and peak memory, one fresh process per job.

    python -m lsp.lag_ext --dataset bitcoin-alpha --seeds 0 --exp clock --out DIR \\
        --cache DIR --save-preds --jobs 2

Late-tolerant components: ``Late*`` classes subclass the ``lsp.stream`` components and keep
their feature methods. Their ``apply(us, vs, sigmas, t, idx)`` accepts events in any order
(``idx`` is the original row index, which breaks ties). On events in time order the state
follows the same arithmetic as the originals, so the features are identical.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import lag  # noqa: E402
from .data import DATASETS, load_dataset  # noqa: E402
from .lag import (BAGS, DAY, DEFAULT_BASE_HP, ETA_S, ETA_X, FRESH_P, GAP_NAMES,  # noqa: E402
                  GROUP_FEATURES, MIX_P, N_TREES, REGIMES, REGIME_DAYS, TAU_SET_TAGS,
                  UNSEEN_DAYS, _EvalCtx, build_base_features, build_lag_features,
                  freeze_time, lag_feature_names, regime_limits)
from .run_stream import (save_predictions, score_rows, stream_split, subset_masks,  # noqa: E402
                         write_results, write_summary)
from .stream import (NodeCounters, PairMemory, SignedSpring, SignedSpringRank,  # noqa: E402
                     TriadEvidence, Component, _decay)
from .temporal import ColumnLogistic  # noqa: E402

LOG = logging.getLogger("lsp.lag_ext")
ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = ("clock", "ladder", "restore", "arrival", "cost")
COST_MODELS = ("FreshBoost", "LagBoost", "CausalLR")
CLOCK_MODELS = ("FreshBoost-cutoff", "LagBoost-cutoff", "LagBoost-cutoff-D", "FreshBoost-nodecay",
                "LagBoost-nodecay")
LADDER_STEPS = (
    ("Ladder1-counters", ("counters",)),
    ("Ladder2-pair", ("counters", "pair")),
    ("Ladder3-gaps", ("counters", "pair", "gaps")),
    ("Ladder4-triads", ("counters", "pair", "gaps", "triads")),
    ("Ladder5-status", ("counters", "pair", "gaps", "triads", "status")),
)
_COUNTER_NAMES = NodeCounters.feature_names
RESTORE_SETS = {
    "Restore-src": [n for n in _COUNTER_NAMES if n.endswith("_u")],
    "Restore-dst": [n for n in _COUNTER_NAMES if n.endswith("_v")],
    "Restore-pair": GROUP_FEATURES["pair"],
    "Restore-triads": GROUP_FEATURES["triads"],
    "Restore-statusspring": GROUP_FEATURES["status"] + GROUP_FEATURES["spring"],
    "Restore-gaps": GROUP_FEATURES["gaps"],
    "Restore-all": [n for g in GROUP_FEATURES.values() for n in g],
}
ARRIVAL_DAYS = (1, 7, 30, 90)
ARRIVAL_PROCESSES = tuple(f"{k}{d}" for k in ("rand", "neg", "refresh") for d in ARRIVAL_DAYS)
ARRIVAL_SEED = 12345
ARRIVAL_STATES = ("delay0",) + ARRIVAL_PROCESSES
_ARRIVAL_RE = re.compile(r"(rand|neg|refresh)(\d+)$")


# ---------------------------------------------------------------------------
# Late-tolerant components
# ---------------------------------------------------------------------------

class LateNodeCounters(NodeCounters):
    """Counters whose decayed sums are exact for events applied in any order: a late event
    (t below the node's last update) adds exp(-(last - t) / tau) to the stored count."""

    def apply(self, us, vs, sigmas, t, idx):
        tau = self.tau
        for u, v, s in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                           np.asarray(sigmas).tolist()):
            lo = self.last_out[u]
            if t >= lo:
                f = _decay(t - lo, tau)
                self.out_pos[u] *= f
                self.out_neg[u] *= f
                self.last_out[u] = t
                w_out = 1.0
            else:
                w_out = _decay(lo - t, tau)
            li = self.last_in[v]
            if t >= li:
                f = _decay(t - li, tau)
                self.in_pos[v] *= f
                self.in_neg[v] *= f
                self.last_in[v] = t
                w_in = 1.0
            else:
                w_in = _decay(li - t, tau)
            if s > 0:
                self.out_pos[u] += w_out
                self.in_pos[v] += w_in
            else:
                self.out_neg[u] += w_out
                self.in_neg[v] += w_in


class LatePairMemory(PairMemory):
    """Entries [last_sign, last_time, decayed_pos, decayed_neg, last_idx]. The last sign and
    time are those of the latest event by (time, original index); decayed counts are exact sums."""

    def apply(self, us, vs, sigmas, t, idx):
        n = self.n
        tau = self.tau
        for u, v, s, i in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                              np.asarray(sigmas).tolist(), np.asarray(idx).tolist()):
            key = u * n + v
            e = self.table.get(key)
            if e is None:
                self.table[key] = [s, t, 1.0 if s > 0 else 0.0, 1.0 if s < 0 else 0.0, i]
                continue
            old_t, old_i = e[1], e[4]
            if t > old_t:
                f = _decay(t - old_t, tau)
                e[2] *= f
                e[3] *= f
                e[1] = t
                e[0] = s
                e[4] = i
                w = 1.0
            elif t == old_t:
                if i > old_i:
                    e[0] = s
                    e[4] = i
                w = 1.0
            else:
                w = _decay(old_t - t, tau)
            if s > 0:
                e[2] += w
            else:
                e[3] += w


class LateTriadEvidence(TriadEvidence):
    """Neighbour entries keep the event with the latest (time, original index)."""

    def apply(self, us, vs, sigmas, t, idx):
        for u, v, s, i in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                              np.asarray(sigmas).tolist(), np.asarray(idx).tolist()):
            cur = self.out_nbrs[u].get(v)
            if cur is None or (t, i) > (cur[1], cur[2]):
                self.out_nbrs[u][v] = (int(s), t, i)
                self.in_nbrs[v][u] = (int(s), t, i)


class LateSignedSpringRank(SignedSpringRank):
    """Status updates at max(last_u, last_v, t): both states are decayed up to that time."""

    def apply(self, us, vs, sigmas, t, idx):
        eta = self.eta_s
        tau = self.tau
        for u, v, sig in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                             np.asarray(sigmas).tolist()):
            if u == v:
                continue
            tt = max(self.last[u], self.last[v], t)
            s_u = self.s[u] * _decay(tt - self.last[u], tau)
            s_v = self.s[v] * _decay(tt - self.last[v], tau)
            err = s_v - s_u - sig
            self.s[u] = s_u + eta * err
            self.s[v] = s_v - eta * err
            self.last[u] = tt
            self.last[v] = tt


class LateSignedSpring(SignedSpring):
    """Spring updates at max(last_u, last_v, t), as ``LateSignedSpringRank``."""

    def apply(self, us, vs, sigmas, t, idx):
        for u, v, sig in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                             np.asarray(sigmas).tolist()):
            if u == v:
                continue
            tt = max(float(self.last[u]), float(self.last[v]), t)
            xu = self._cur(u, tt)
            xv = self._cur(v, tt)
            self.x[u] = xu
            self.last[u] = tt
            self.x[v] = xv
            self.last[v] = tt
            r = xu - xv
            d = float(np.linalg.norm(r)) + 1e-9
            if sig > 0:
                f = self.k * (d - self.l_pos)
            else:
                f = self.k * min(0.0, d - self.l_neg)
            step = (self.eta_x * f / d) * r
            nrm = float(np.linalg.norm(step))
            if nrm > self.max_step:
                step *= self.max_step / nrm
            self.x[u] = xu - step
            self.x[v] = xv + step


class LateGaps(Component):
    """The five gap features: last times are maxima over the applied events."""

    name = "gaps"
    feature_names = list(GAP_NAMES)

    def reset(self, n_nodes, t0, time_scale):
        super().reset(n_nodes, t0, time_scale)
        self.last_out = [-math.inf] * self.n
        self.last_in = [-math.inf] * self.n
        self.last_all = -math.inf

    def features(self, us, vs, t):
        us = np.asarray(us).tolist()
        vs = np.asarray(vs).tolist()
        out = np.full((len(us), 5), -1.0)
        for k, (u, v) in enumerate(zip(us, vs)):
            if self.last_out[u] > -math.inf:
                out[k, 0] = math.log1p(t - self.last_out[u])
            if self.last_in[v] > -math.inf:
                out[k, 1] = math.log1p(t - self.last_in[v])
            if self.last_in[u] > -math.inf:
                out[k, 2] = math.log1p(t - self.last_in[u])
            if self.last_out[v] > -math.inf:
                out[k, 3] = math.log1p(t - self.last_out[v])
            if self.last_all > -math.inf:
                out[k, 4] = math.log1p(t - self.last_all)
        return out

    def apply(self, us, vs, sigmas, t, idx):
        for u, v in zip(np.asarray(us).tolist(), np.asarray(vs).tolist()):
            if t > self.last_out[u]:
                self.last_out[u] = t
            if t > self.last_in[v]:
                self.last_in[v] = t
        if t > self.last_all:
            self.last_all = t


def late_components(tau_frac: float, eta_s: float, eta_x: float, seed: int = 0) -> list:
    """The five late components of one decay setting (the order of ``default_components``)."""
    return [LateNodeCounters(tau_frac), LatePairMemory(tau_frac),
            LateTriadEvidence(tau_frac, seed=seed), LateSignedSpringRank(tau_frac, eta_s=eta_s),
            LateSignedSpring(tau_frac, eta_x=eta_x, seed=seed)]


def lag_components(span: float) -> list:
    """Components of ``build_lag_features`` (decay settings x, s, l, then the gaps), late-tolerant."""
    taus = {"x": DAY / span, "s": 0.05, "l": math.inf}
    comps: list = []
    for tag in TAU_SET_TAGS:
        comps += late_components(taus[tag], ETA_S, ETA_X, seed=0)
    return comps + [LateGaps(0.0)]


# ---------------------------------------------------------------------------
# Replays
# ---------------------------------------------------------------------------

def _columns(df: pd.DataFrame):
    src = df["src"].to_numpy(np.int64)
    dst = df["dst"].to_numpy(np.int64)
    sigma = np.where(df["sign"].to_numpy() > 0, 1, -1).astype(np.int64)
    T = df["time"].to_numpy(np.int64)
    return src, dst, sigma, T


def _apply_events(components, src, dst, sigma, T, ev) -> None:
    """Apply events ``ev`` (indices, in application order) to every component. Consecutive
    events with one event time form a batch, passed to ``apply`` in one call."""
    ev = np.asarray(ev, dtype=np.int64)
    if len(ev) == 0:
        return
    brk = np.flatnonzero(np.diff(T[ev]) != 0) + 1
    starts = np.concatenate([[0], brk]).tolist()
    ends = np.concatenate([brk, [len(ev)]]).tolist()
    for a, b in zip(starts, ends):
        sel = ev[a:b]
        t = float(T[sel[0]])
        su, sv, ss = src[sel], dst[sel], sigma[sel]
        for c in components:
            c.apply(su, sv, ss, t, sel)


def _write_features(X, components, us, vs, t: float, a: int, b: int) -> None:
    col = 0
    for c in components:
        X[a:b, col:col + c.n_features] = c.features(us, vs, t)
        col += c.n_features


def _replay_ref(df, n_nodes, components, limit, ref, t_start, time_scale):
    """Causal replay with visibility ``limit`` (events with index < limit are applied, in row
    order) and a query clock ``ref`` per row: features are read at ref, the state is updated
    with the event times. ref must not precede the last visible event of its row."""
    src, dst, sigma, T = _columns(df)
    m = len(T)
    limit = np.asarray(limit, dtype=np.int64)
    ref = np.asarray(ref, dtype=np.int64)
    lag._check_limit(T, limit)
    names = []
    for c in components:
        c.reset(n_nodes, t_start, time_scale)
        names.extend(c.feature_names)
    X = np.empty((m, len(names)), dtype=np.float32)
    if m == 0:
        return X, names
    pos = limit > 0
    if np.any(ref[pos] < T[limit[pos] - 1]):
        raise ValueError("the query clock precedes the last visible event")
    change = np.flatnonzero((np.diff(T) != 0) | (np.diff(limit) != 0) | (np.diff(ref) != 0)) + 1
    starts = np.concatenate([[0], change]).tolist()
    ends = np.concatenate([change, [m]]).tolist()
    ptr = 0
    for s, e in zip(starts, ends):
        L = int(limit[s])
        _apply_events(components, src, dst, sigma, T, np.arange(ptr, L))
        ptr = max(ptr, L)
        _write_features(X, components, src[s:e], dst[s:e], float(ref[s]), s, e)
    return X, names


def replay_arrivals(df: pd.DataFrame, n_nodes: int, components: list, arrival, rows,
                    t_start: float, time_scale: float) -> np.ndarray:
    """Features of ``rows`` when event i reaches the state at ``arrival[i]`` (int seconds,
    arrival[i] >= T[i]). A query at row r sees the events with arrival < T[r]; because
    arrival >= T, every such event is strictly earlier than r. Events are applied in order of
    (arrival, original index), so an event may be older than the state it meets (late).
    Returns float32 features (len(rows), n_features); the query time is T[r]."""
    src, dst, sigma, T = _columns(df)
    m = len(T)
    arrival = np.asarray(arrival, dtype=np.int64)
    if arrival.shape != (m,):
        raise ValueError("arrival must have one entry per event")
    if np.any(arrival < T):
        raise ValueError("an event cannot arrive before its own time")
    rows = np.asarray(rows, dtype=np.int64)
    if np.any(np.diff(rows) < 0):
        raise ValueError("rows must be sorted")
    names = []
    for c in components:
        c.reset(n_nodes, t_start, time_scale)
        names.extend(c.feature_names)
    X = np.empty((len(rows), len(names)), dtype=np.float32)
    if len(rows) == 0:
        return X
    order = np.lexsort((np.arange(m), arrival))
    arr_sorted = arrival[order]
    tq = T[rows]
    change = np.flatnonzero(np.diff(tq) != 0) + 1
    starts = np.concatenate([[0], change]).tolist()
    ends = np.concatenate([change, [len(rows)]]).tolist()
    ptr = 0
    for a, b in zip(starts, ends):
        t_q = int(tq[a])
        L = int(np.searchsorted(arr_sorted, t_q, side="left"))
        _apply_events(components, src, dst, sigma, T, order[ptr:L])
        ptr = max(ptr, L)
        r = rows[a:b]
        _write_features(X, components, src[r], dst[r], float(t_q), a, b)
    return X


def clock_reference(T, regime: str, limit) -> np.ndarray:
    """Query clock of the cutoff-clock features: T - d days for a finite delay d (0 for
    delay0, so the query clock is the event clock), the snapshot time for delayfrozen."""
    T = np.asarray(T, dtype=np.int64)
    if regime == "delayfrozen":
        return freeze_time(T, limit)
    days = {**REGIME_DAYS, **UNSEEN_DAYS}.get(regime)
    if days is None:
        raise ValueError(f"unknown regime {regime!r}")
    return T - days * DAY


def build_clock_features(df: pd.DataFrame, n_nodes: int, c1: int, limit, ref):
    """``build_lag_features`` with the query clock ``ref`` (cutoff clock, gaps included)."""
    T = df["time"].to_numpy(np.int64)
    span = float(T[c1 - 1] - T[0])
    if span <= 0:
        raise ValueError("training span is empty")
    X, _ = _replay_ref(df, n_nodes, lag_components(span), limit, ref, float(T[0]), span)
    return X, lag_feature_names()


def build_arrival_features(df: pd.DataFrame, n_nodes: int, c1: int, arrival, rows):
    T = df["time"].to_numpy(np.int64)
    span = float(T[c1 - 1] - T[0])
    if span <= 0:
        raise ValueError("training span is empty")
    X = replay_arrivals(df, n_nodes, lag_components(span), arrival, rows, float(T[0]), span)
    return X, lag_feature_names()


def refresh_limits(T, days: int) -> np.ndarray:
    """Periodic refresh: the state is the snapshot at s = T[0] + floor((t - T[0]) / P) * P, so
    an event is visible to a query at t when its time is below s (prefix limits, capped at the
    timestamp-group start of the query)."""
    T = np.asarray(T, dtype=np.int64)
    P = int(days) * DAY
    snap = T[0] + ((T - T[0]) // P) * P
    gstart = np.searchsorted(T, T, side="left")
    return np.minimum(np.searchsorted(T, snap, side="left"), gstart).astype(np.int64)


def arrival_times(process: str, T, sign, E) -> np.ndarray:
    """Arrival time (int seconds) of each event for a random-delay or late-negative process.
    ``rand<d>``: T + int(E * d days), E the exponential vector of the dataset (mean 1);
    ``neg<d>``: T + d days for negative events, T for positive ones."""
    m = _ARRIVAL_RE.match(process)
    if m is None or m.group(1) not in ("rand", "neg"):
        raise ValueError(f"no arrival times for {process!r}")
    d = int(m.group(2))
    T = np.asarray(T, dtype=np.int64)
    if m.group(1) == "rand":
        D = np.trunc(np.asarray(E) * d * DAY).astype(np.int64)
    else:
        D = np.where(np.asarray(sign) < 0, d * DAY, 0).astype(np.int64)
    return T + D


# ---------------------------------------------------------------------------
# Feature jobs and cache (file names of lsp.lag, plus lagcut and arr)
# ---------------------------------------------------------------------------

def _ext_job(job: dict):
    """(X, seconds) for one feature job; loads the cache when present, saves it otherwise."""
    if job["kind"] == "lag":
        return lag._feature_job({"kind": "lag", "regime": job["regime"], "df": job["df"],
                                 "n_nodes": job["n_nodes"], "c1": job["c1"], "seed": 0,
                                 "hp": None, "cache": job["cache"]})
    path = job["cache"]
    if path and Path(path).exists():
        return np.load(path), 0.0
    t0 = time.perf_counter()
    df, n_nodes, c1, n = job["df"], job["n_nodes"], job["c1"], job["n"]
    T = df["time"].to_numpy(np.int64)
    if job["kind"] == "lagcut":
        limit = regime_limits(T, c1, job["regime"])
        X, _ = build_clock_features(df, n_nodes, c1, limit,
                                    clock_reference(T, job["regime"], limit))
    elif job["kind"] == "arr":
        proc = job["regime"]
        if proc.startswith("refresh"):
            X, _ = build_lag_features(df, n_nodes, c1,
                                      refresh_limits(T, int(proc[len("refresh"):])))
        else:
            arrival = arrival_times(proc, T, df["sign"].to_numpy(), job["E"])
            X, _ = build_arrival_features(df, n_nodes, c1, arrival, np.arange(c1, n))
    else:
        raise KeyError(job["kind"])
    secs = time.perf_counter() - t0
    if path:
        np.save(path, X)
    return X, secs


def _compute(jobs: list[dict], n_jobs: int) -> list:
    if n_jobs <= 1 or len(jobs) <= 1:
        return [_ext_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(jobs))) as pool:
        return list(pool.map(_ext_job, jobs))


def load_features(exp: str, df, n_nodes: int, c1: int, n: int, key: str, cache_dir, E,
                  n_jobs: int):
    """Feature matrices needed by an experiment: ``("lag", r)`` for every regime, plus
    ``("lagcut", r)`` (clock) or ``("arr", p)`` (arrival). Returns (dict, featurize seconds)."""
    def path(tag):
        return None if cache_dir is None else str(Path(cache_dir) / f"{key}__{tag}.npy")

    base = dict(df=df, n_nodes=n_nodes, c1=c1, n=n, E=E)
    jobs, slots = [], []
    for r in REGIMES:
        jobs.append({**base, "kind": "lag", "regime": r, "cache": path(f"lag__{r}")})
        slots.append(("lag", r))
    if exp == "clock":
        for r in REGIMES[1:]:  # delay0 is identical to the lag features and reuses that file
            jobs.append({**base, "kind": "lagcut", "regime": r, "cache": path(f"lagcut__{r}")})
            slots.append(("lagcut", r))
    if exp == "arrival":
        for p in ARRIVAL_PROCESSES:
            jobs.append({**base, "kind": "arr", "regime": p, "cache": path(f"arr__{p}")})
            slots.append(("arr", p))
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    feats, secs_total = {}, 0.0
    for slot, (X, secs) in zip(slots, _compute(jobs, n_jobs)):
        feats[slot] = X
        secs_total += secs
    if exp == "clock":
        feats[("lagcut", "delay0")] = feats[("lag", "delay0")]
    return feats, secs_total


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class _Data:
    """Per dataset and seed: labels, cut points, the feature names and member settings."""

    def __init__(self, df, n_nodes, c1, c2, n, seed, bags, n_trees):
        self.df = df
        self.n_nodes = n_nodes
        self.c1, self.c2, self.n = c1, c2, n
        self.seed, self.bags, self.n_trees = seed, bags, n_trees
        self.T = df["time"].to_numpy(np.int64)
        self.y = (df["sign"].to_numpy() > 0).astype(np.int64)
        self.names = lag_feature_names()
        self._stale: dict = {}

    def stale(self, regime: str) -> np.ndarray:
        if regime not in self._stale:
            self._stale[regime] = lag.staleness_column(self.T, self.c1, regime)
        return self._stale[regime]


class _Fitted:
    def __init__(self, boosters, view, fit_s, hyper):
        self.boosters = boosters
        self.view = view
        self.fit_s = fit_s
        self.hyper = hyper


def columns_for(names: list[str], bases) -> np.ndarray:
    bases = set(bases)
    return np.array([i for i, nm in enumerate(names) if nm.split("@")[0] in bases],
                    dtype=np.int64)


def fit_mixture(D: _Data, mats: dict, probs, cols=None, stale: bool = False) -> _Fitted:
    """LagBoost-family fit with the mixture of ``probs`` over REGIMES. ``mats[r]`` is the
    training matrix of regime r; the member seeds and draws are those of ``lsp.lag.fit_boost``.
    ``cols`` selects columns; ``stale`` appends the LagBoost-D staleness column of each regime."""
    probs = np.asarray(probs, dtype=np.float64)
    idx = [i for i, p in enumerate(probs) if p > 0]
    pvec = probs[idx]

    def view(M, regime):
        X = np.hstack([M, D.stale(regime)[:, None]]) if stale else M
        return X if cols is None else X[:, cols]

    t0 = time.perf_counter()
    stack = np.stack([view(mats[REGIMES[i]], REGIMES[i])[:D.c1] for i in idx])
    boosters = lag.fit_boost(stack, D.y[:D.c1], pvec, D.seed, D.bags,
                             np.arange(stack.shape[2]), D.n_trees)
    fit_s = time.perf_counter() - t0
    hyper = {"mixture": {REGIMES[i]: float(probs[i]) for i in idx}, "bags": D.bags,
             "n_trees": D.n_trees, "columns": int(stack.shape[2]), "staleness_input": stale}
    return _Fitted(boosters, view, fit_s, hyper)


def evaluate(D: _Data, fitted: _Fitted, mats: dict, states, model: str, extra: dict) -> list:
    """Predictions of a fitted model on the validation and test rows of each state. ``mats[s]``
    has either all n rows or only the rows from c1 on (arrival caches)."""
    out = []
    for s in states:
        X = fitted.view(mats[s], s)
        if X.shape[0] != D.n - D.c1:
            X = X[D.c1:]
        p_va = lag.predict_boost(fitted.boosters, X[:D.c2 - D.c1])
        p_te = lag.predict_boost(fitted.boosters, X[D.c2 - D.c1:])
        hyper = {**fitted.hyper, **extra}
        out.append((s, model, p_va, p_te, fitted.fit_s, hyper))
    return out


def exp_clock(D: _Data, feats: dict) -> list:
    lagm = {r: feats[("lag", r)] for r in REGIMES}
    cutm = {r: feats[("lagcut", r)] for r in REGIMES}
    nodecay = np.array([i for i, nm in enumerate(D.names) if nm.endswith("@l")], dtype=np.int64)
    out = []
    out += evaluate(D, fit_mixture(D, cutm, FRESH_P), cutm, REGIMES, "FreshBoost-cutoff",
                    {"features": "lagcut"})
    out += evaluate(D, fit_mixture(D, cutm, MIX_P), cutm, REGIMES, "LagBoost-cutoff",
                    {"features": "lagcut"})
    out += evaluate(D, fit_mixture(D, cutm, MIX_P, stale=True), cutm, REGIMES,
                    "LagBoost-cutoff-D", {"features": "lagcut+log_staleness"})
    out += evaluate(D, fit_mixture(D, lagm, FRESH_P, cols=nodecay), lagm, REGIMES,
                    "FreshBoost-nodecay", {"features": "lag@l", "clock": "query"})
    out += evaluate(D, fit_mixture(D, lagm, MIX_P, cols=nodecay), lagm, REGIMES,
                    "LagBoost-nodecay", {"features": "lag@l", "clock": "query"})
    return out


def exp_ladder(D: _Data, feats: dict) -> list:
    lagm = {r: feats[("lag", r)] for r in REGIMES}
    out = []
    for model, groups in LADDER_STEPS:
        bases = [b for g in groups for b in GROUP_FEATURES[g]]
        cols = columns_for(D.names, bases)
        fitted = fit_mixture(D, lagm, MIX_P, cols=cols)
        out += evaluate(D, fitted, lagm, REGIMES, model, {"groups": list(groups)})
    return out


def exp_restore(D: _Data, feats: dict) -> list:
    lagm = {r: feats[("lag", r)] for r in REGIMES}
    fresh = fit_mixture(D, lagm, FRESH_P)
    out = evaluate(D, fresh, lagm, REGIMES, "FreshBoost", {"restored": None})
    for model, bases in RESTORE_SETS.items():
        cols = columns_for(D.names, bases)
        for r in REGIMES[1:]:
            M = lagm[r].copy()
            M[:, cols] = lagm["delay0"][:, cols]
            out += evaluate(D, fresh, {r: M}, [r], model,
                            {"restored_from": "delay0", "columns": len(cols)})
    return out


def exp_arrival(D: _Data, feats: dict) -> list:
    lagm = {r: feats[("lag", r)] for r in REGIMES}
    mats = {"delay0": lagm["delay0"], **{p: feats[("arr", p)] for p in ARRIVAL_PROCESSES}}
    out = []
    out += evaluate(D, fit_mixture(D, lagm, MIX_P), mats, ARRIVAL_STATES, "LagBoost",
                    {"features": "lag", "arrival": True})
    out += evaluate(D, fit_mixture(D, lagm, FRESH_P), mats, ARRIVAL_STATES, "FreshBoost",
                    {"features": "lag", "arrival": True})
    return out


EXP_FUNCS = {"clock": exp_clock, "ladder": exp_ladder, "restore": exp_restore,
             "arrival": exp_arrival}


# ---------------------------------------------------------------------------
# Dataset x seed driver
# ---------------------------------------------------------------------------

def run_dataset_seed(dataset: str, df_full: pd.DataFrame, n_nodes: int, seed: int, exp: str,
                     out: Path, cache_dir: Path | None = None, save_preds: bool = False,
                     jobs: int = 1, bags: int = BAGS, n_trees: int = N_TREES) -> list[dict]:
    """Result rows (``RESULT_COLUMNS``) of one experiment, dataset and seed."""
    split = stream_split(df_full, 0.7, 0.15)
    c1, c2, n = split["c1"], split["c2"], split["n"]
    df = df_full.iloc[:n].reset_index(drop=True)
    key = f"{dataset}__{split['tag'] or 'std'}__c1-{c1}__n-{n}"
    E = np.random.default_rng(ARRIVAL_SEED).exponential(1.0, size=n) if exp == "arrival" else None
    feats, featurize_s = load_features(exp, df, n_nodes, c1, n, key, cache_dir, E, jobs)
    LOG.info("%s seed=%d %s: features %.1fs", dataset, seed, exp, featurize_s)
    D = _Data(df, n_nodes, c1, c2, n, seed, bags, n_trees)
    preds = EXP_FUNCS[exp](D, feats)
    masks = subset_masks(_EvalCtx(df=df, n_nodes=n_nodes, c1=c1, c2=c2, n=n, y01=D.y,
                                  seed=seed, state="", cut=split["cut"],
                                  featurize_s=featurize_s))
    y_te_all = D.y[c2:n]
    rows: list[dict] = []
    for state, model, p_va, p_te, fit_s, hyper in preds:
        ctx = _EvalCtx(df=df, n_nodes=n_nodes, c1=c1, c2=c2, n=n, y01=D.y, seed=seed,
                       state=state, cut=split["cut"], featurize_s=featurize_s)
        new = score_rows(ctx, p_va, p_te, masks, dataset, model, hyper, fit_s)
        rows.extend(new)
        if save_preds:
            save_predictions(out, dataset, state, model, seed, p_te, y_te_all, masks,
                             tag=split["tag"])
            vdir = out / "preds_val"
            vdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(vdir / f"{dataset}_{state}_{model}_s{seed}.npz",
                                p=np.asarray(p_va, dtype=np.float32),
                                y=D.y[c1:c2].astype(np.int8))
        LOG.info("RESULT %-18s %-12s seed=%d %s auc=%.4f fit=%.2fs", dataset, state, seed,
                 model, new[0]["auc"], fit_s)
    return rows


# ---------------------------------------------------------------------------
# Cost (each job in a fresh single-threaded process)
# ---------------------------------------------------------------------------

def _maxrss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def cost_worker(spec: dict) -> dict:
    """Run one cost job in this process and return its measurements."""
    ds = spec["dataset"]
    df_full, n_nodes = load_dataset(ds)
    split = stream_split(df_full, 0.7, 0.15)
    c1, c2, n = split["c1"], split["c2"], split["n"]
    df = df_full.iloc[:n].reset_index(drop=True)
    T = df["time"].to_numpy(np.int64)
    y = (df["sign"].to_numpy() > 0).astype(np.int64)
    res = {"job": spec["job"], "dataset": ds, "n_rows": n, "n_train": c1, "n_test": n - c2,
           "rss_start_mb": round(_maxrss_mb(), 1)}
    if spec["job"] == "features":
        limit = regime_limits(T, c1, spec["regime"])
        t0 = time.perf_counter()
        X, _ = build_lag_features(df, n_nodes, c1, limit)
        res.update(regime=spec["regime"], seconds=time.perf_counter() - t0,
                   columns=int(X.shape[1]))
    elif spec["job"] == "fit":
        model = spec["model"]
        if model == "CausalLR":
            limit0 = regime_limits(T, c1, "delay0")
            t0 = time.perf_counter()
            X, _ = build_base_features(df, n_nodes, c1, limit0, DEFAULT_BASE_HP["tau_frac"],
                                       DEFAULT_BASE_HP["eta_s"], DEFAULT_BASE_HP["eta_x"], 0)
            feature_s = time.perf_counter() - t0
            rss_mid = _maxrss_mb()
            t0 = time.perf_counter()
            clf = ColumnLogistic(list(range(X.shape[1])), seed=0).fit(X[:c1], y[:c1])
            fit_s = time.perf_counter() - t0
            predict = clf.predict_proba
            Xt = X[c2:n]
        else:
            t0 = time.perf_counter()
            mats = {r: build_lag_features(df, n_nodes, c1, regime_limits(T, c1, r))[0]
                    for r in (REGIMES if model == "LagBoost" else ("delay0",))}
            feature_s = time.perf_counter() - t0
            rss_mid = _maxrss_mb()
            probs = MIX_P if model == "LagBoost" else FRESH_P
            t0 = time.perf_counter()
            fitted = fit_mixture(_Data(df, n_nodes, c1, c2, n, 0, BAGS, N_TREES), mats, probs)
            fit_s = time.perf_counter() - t0
            predict = lambda Xq: lag.predict_boost(fitted.boosters, Xq)  # noqa: E731
            Xt = mats["delay0"][c2:n]
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            predict(Xt)
            times.append(time.perf_counter() - t0)
        res.update(model=model, feature_s=feature_s, fit_s=fit_s,
                   predict_s=min(times), rss_after_features_mb=round(rss_mid, 1))
    else:
        raise KeyError(spec["job"])
    res["rss_peak_mb"] = round(_maxrss_mb(), 1)
    return res


def run_cost(dataset: str, out: Path) -> Path:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}

    def spawn(spec: dict) -> dict:
        proc = subprocess.run([sys.executable, "-m", "lsp.lag_ext", "--cost-worker",
                               json.dumps(spec)], cwd=str(ROOT), env=env, capture_output=True,
                              text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"cost job {spec} failed:\n{proc.stderr[-2000:]}")
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("COSTJSON ")][-1]
        return json.loads(line[len("COSTJSON "):])

    feats = {r: spawn({"job": "features", "dataset": dataset, "regime": r}) for r in REGIMES}
    models = {m: spawn({"job": "fit", "dataset": dataset, "model": m}) for m in COST_MODELS}
    delay0_s = feats["delay0"]["seconds"]
    report = {
        "dataset": dataset, "cpu_model": cpu_model_name(), "threads": 1,
        "rows": feats["delay0"]["n_rows"], "n_train": feats["delay0"]["n_train"],
        "n_test": feats["delay0"]["n_test"], "columns_lag": feats["delay0"]["columns"],
        "memory": "ru_maxrss (MB) of a fresh process: start_rss_mb after the imports and the "
                  "data load, peak_rss_mb at the end of the job (features, fit and the "
                  "prediction matrices of that job)",
        "inference": "per 1000 test queries: excluding features (predict only) and including "
                     "features (delay0 replay of the whole prefix plus the prediction)",
        "features": {
            "delay0_s": delay0_s,
            "regimes_s": {r: feats[r]["seconds"] for r in REGIMES},
            "six_regimes_total_s": sum(feats[r]["seconds"] for r in REGIMES),
            "peak_rss_mb": {r: feats[r]["rss_peak_mb"] for r in REGIMES},
            "start_rss_mb": {r: feats[r]["rss_start_mb"] for r in REGIMES},
        },
        "models": {},
    }
    for name, res in models.items():
        feat_s = res["feature_s"]
        replay_s = res["feature_s"] if name == "CausalLR" else delay0_s
        per_k = 1000.0 / res["n_test"]
        report["models"][name] = {
            "training_features_s": feat_s,
            "fit_s": res["fit_s"],
            "fit_plus_features_s": feat_s + res["fit_s"],
            "predict_per_1000_excl_features_s": res["predict_s"] * per_k,
            "predict_per_1000_incl_features_s": (replay_s + res["predict_s"]) * per_k,
            "peak_rss_mb": res["rss_peak_mb"],
            "rss_after_features_mb": res["rss_after_features_mb"],
            "start_rss_mb": res["rss_start_mb"],
        }
    report["models"]["CausalLR"]["note"] = "STEM-full of lsp.lag: base features at default hp"
    report["models"]["LagBoost"]["note"] = "features of all six regimes are in training_features_s"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"cost_{dataset}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Revision experiments of the observation-delay study.")
    p.add_argument("--dataset", default="bitcoin-alpha", help="temporal dataset(s), comma-separated")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--exp", choices=EXPERIMENTS, default=None, help="experiment to run")
    p.add_argument("--out", default="results/lag_ext", help="output directory")
    p.add_argument("--cache", default=None, help="directory for cached feature matrices")
    p.add_argument("--save-preds", action="store_true",
                   help="save test probabilities (<out>/preds) and validation probabilities "
                   "(<out>/preds_val)")
    p.add_argument("--jobs", type=int, default=1, help="processes for feature computation")
    p.add_argument("--cost-worker", default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def resolve_datasets(arg: str) -> list[str]:
    names = [s.strip() for s in arg.split(",") if s.strip()]
    for n in names:
        if n not in DATASETS or not DATASETS[n].temporal:
            raise SystemExit(f"{n!r} is not a temporal dataset; known: "
                             f"{[k for k, v in DATASETS.items() if v.temporal]}")
    return names


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.cost_worker is not None:
        print("COSTJSON " + json.dumps(cost_worker(json.loads(args.cost_worker))), flush=True)
        return 0
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    if args.exp is None:
        raise SystemExit("--exp is required")
    datasets = resolve_datasets(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.exp == "cost":
        for ds in datasets:
            LOG.info("cost: wrote %s", run_cost(ds, out))
        return 0
    cache_dir = Path(args.cache) if args.cache else None
    all_rows: list[dict] = []
    for ds in datasets:
        df, n_nodes = load_dataset(ds)
        LOG.info("%s: %d events, %d nodes", ds, len(df), n_nodes)
        for seed in args.seeds:
            all_rows += run_dataset_seed(ds, df, n_nodes, seed, args.exp, out, cache_dir,
                                         save_preds=args.save_preds, jobs=args.jobs)
    if not all_rows:
        LOG.error("no results produced")
        return 1
    combined = write_results(out, all_rows)
    LOG.info("wrote %s and %s", out / "results.csv", write_summary(out, combined))
    return 0


if __name__ == "__main__":
    sys.exit(main())
