"""Causal event-stream engine for dynamic signed directed networks.

The stream is a table of events (src, dst, sign, time) sorted by time. Events that
share a timestamp form a *batch*. For every batch the engine

1. asks every component for the query features of every event in the batch, using
   only the state built from strictly earlier batches, and then
2. updates every component with all events of the batch, in row order.

So no event's own sign, nor the sign of a later or same-timestamp event, can enter
its features. ``tests/test_stream.py`` checks this property for every component.

Decay constants are fractions of the training span ``time_scale`` (see
``Component.reset``): ``tau = tau_frac * time_scale``; ``tau_frac = inf`` disables
decay. An item last touched at ``t_e`` and queried at ``t`` has weight
``exp(-(t - t_e) / tau)``.

Components keep their state in plain Python lists and dicts because the loops run
over single events; numpy is used for the spring positions and for the output
matrix.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

_INF = math.inf


def tau_of(tau_frac: float, time_scale: float) -> float:
    """Absolute decay time for a fractional setting (``inf`` = no decay)."""
    if not np.isfinite(tau_frac):
        return _INF
    return float(tau_frac) * max(float(time_scale), 1.0)


def _decay(dt: float, tau: float) -> float:
    """exp(-dt / tau), with dt >= 0 (1.0 for dt <= 0 or no decay)."""
    if dt <= 0.0:
        return 1.0
    return math.exp(-dt / tau)


class Component:
    """Base class for one block of causal query features.

    Subclasses set ``feature_names`` (class attribute) and implement ``features``
    and ``update``. ``features`` must not change the state.
    """

    name = "component"
    feature_names: list[str] = []

    def __init__(self, tau_frac: float):
        self.tau_frac = float(tau_frac)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def reset(self, n_nodes: int, t0: float, time_scale: float) -> None:
        self.n = int(n_nodes)
        self.t0 = float(t0)
        self.time_scale = max(float(time_scale), 1.0)
        self.tau = tau_of(self.tau_frac, self.time_scale)

    def features(self, us: np.ndarray, vs: np.ndarray, t: float) -> np.ndarray:
        raise NotImplementedError

    def update(self, us: np.ndarray, vs: np.ndarray, sigmas: np.ndarray, t: float) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. Per-node decayed counters (optimism / reputation)
# ---------------------------------------------------------------------------

class NodeCounters(Component):
    """Lazily decayed out+/out-/in+/in- counts per node.

    Query features for (u, v): log1p of the four counts of u and v, optimism(u),
    reputation(v), and their centred versions h_out(u) = 2*optimism - 1 and
    h_in(v) = 2*reputation - 1.
    """

    name = "node_counters"
    feature_names = [
        "log1p_out_pos_u", "log1p_out_neg_u", "log1p_in_pos_v", "log1p_in_neg_v",
        "log1p_in_pos_u", "log1p_in_neg_u", "log1p_out_pos_v", "log1p_out_neg_v",
        "optimism_u", "reputation_v", "h_out_u", "h_in_v",
    ]

    def reset(self, n_nodes, t0, time_scale):
        super().reset(n_nodes, t0, time_scale)
        n = self.n
        self.out_pos = [0.0] * n
        self.out_neg = [0.0] * n
        self.in_pos = [0.0] * n
        self.in_neg = [0.0] * n
        self.last_out = [self.t0] * n
        self.last_in = [self.t0] * n

    def features(self, us, vs, t):
        us = np.asarray(us).tolist()
        vs = np.asarray(vs).tolist()
        out = np.empty((len(us), self.n_features), dtype=np.float64)
        tau = self.tau
        for k, (u, v) in enumerate(zip(us, vs)):
            fu_out = _decay(t - self.last_out[u], tau)
            fv_out = _decay(t - self.last_out[v], tau)
            fu_in = _decay(t - self.last_in[u], tau)
            fv_in = _decay(t - self.last_in[v], tau)
            op_u = self.out_pos[u] * fu_out
            on_u = self.out_neg[u] * fu_out
            op_v = self.out_pos[v] * fv_out
            on_v = self.out_neg[v] * fv_out
            ip_u = self.in_pos[u] * fu_in
            in_u = self.in_neg[u] * fu_in
            ip_v = self.in_pos[v] * fv_in
            in_v = self.in_neg[v] * fv_in
            optimism = (op_u + 1.0) / (op_u + on_u + 2.0)
            reputation = (ip_v + 1.0) / (ip_v + in_v + 2.0)
            out[k] = (math.log1p(op_u), math.log1p(on_u), math.log1p(ip_v), math.log1p(in_v),
                      math.log1p(ip_u), math.log1p(in_u), math.log1p(op_v), math.log1p(on_v),
                      optimism, reputation, 2.0 * optimism - 1.0, 2.0 * reputation - 1.0)
        return out

    def update(self, us, vs, sigmas, t):
        tau = self.tau
        for u, v, s in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                           np.asarray(sigmas).tolist()):
            f = _decay(t - self.last_out[u], tau)
            self.out_pos[u] *= f
            self.out_neg[u] *= f
            self.last_out[u] = t
            f = _decay(t - self.last_in[v], tau)
            self.in_pos[v] *= f
            self.in_neg[v] *= f
            self.last_in[v] = t
            if s > 0:
                self.out_pos[u] += 1.0
                self.in_pos[v] += 1.0
            else:
                self.out_neg[u] += 1.0
                self.in_neg[v] += 1.0


# ---------------------------------------------------------------------------
# 2. Pair memory (last sign, decayed signed count of (u,v) and of (v,u))
# ---------------------------------------------------------------------------

class PairMemory(Component):
    """Memory of the ordered pair (u, v) and its reverse (v, u).

    Each entry is [last_sign, last_time, decayed_pos, decayed_neg].
    """

    name = "pair_memory"
    feature_names = ["pair_has", "pair_last_sign", "pair_decayed_diff",
                     "rev_has", "rev_last_sign", "rev_decayed_diff", "pair_log1p_dt"]

    def reset(self, n_nodes, t0, time_scale):
        super().reset(n_nodes, t0, time_scale)
        self.table: dict[int, list] = {}

    def _read(self, key: int, t: float):
        e = self.table.get(key)
        if e is None:
            return None
        f = _decay(t - e[1], self.tau)
        return e[0], e[1], (e[2] - e[3]) * f

    def features(self, us, vs, t):
        us = np.asarray(us).tolist()
        vs = np.asarray(vs).tolist()
        n = self.n
        out = np.zeros((len(us), self.n_features), dtype=np.float64)
        for k, (u, v) in enumerate(zip(us, vs)):
            fwd = self._read(u * n + v, t)
            rev = self._read(v * n + u, t)
            if fwd is not None:
                last_sign, last_t, diff = fwd
                out[k, 0] = 1.0
                out[k, 1] = last_sign
                out[k, 2] = diff
                out[k, 6] = math.log1p((t - last_t) / self.time_scale)
            if rev is not None:
                out[k, 3] = 1.0
                out[k, 4] = rev[0]
                out[k, 5] = rev[2]
        return out

    def update(self, us, vs, sigmas, t):
        n = self.n
        tau = self.tau
        for u, v, s in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                           np.asarray(sigmas).tolist()):
            key = u * n + v
            e = self.table.get(key)
            if e is None:
                self.table[key] = [s, t, 1.0 if s > 0 else 0.0, 1.0 if s < 0 else 0.0]
                continue
            f = _decay(t - e[1], tau)
            e[2] *= f
            e[3] *= f
            e[1] = t
            e[0] = s
            if s > 0:
                e[2] += 1.0
            else:
                e[3] += 1.0


# ---------------------------------------------------------------------------
# 3. Triad evidence over the four directed common-neighbour patterns
# ---------------------------------------------------------------------------

TRIAD_DIRS = ("d1", "d2", "d3", "d4")
TRIAD_SIGNS = ("pp", "pm", "mp", "mm")  # first edge sign, second edge sign


class TriadEvidence(Component):
    """Decayed signed triad counts for a query (u, v).

    For a common neighbour w the four direction patterns are
    d1: u->w, w->v;  d2: u->w, v->w;  d3: w->u, w->v;  d4: w->u, v->w.
    The counter key is (pattern, sign of first edge, sign of second edge), and the
    weight is decay(t_first) * decay(t_second). Features: log1p of the 16 counters,
    the balance channels B_d = (++ + --) - (+- + -+) with signed log, and their sum.

    Neighbour dictionaries store the last sign and time per neighbour. For hubs
    where both sides have more than ``cap`` neighbours, a fixed-size sample of
    ``cap`` neighbours of the smaller side is used and counts are rescaled by
    |small| / cap. The sample is seeded by (seed, u, v, pattern), so it does not
    depend on the order of queries.
    """

    name = "triads"
    cap = 5000
    feature_names = ([f"tri_{d}_{s}" for d in TRIAD_DIRS for s in TRIAD_SIGNS]
                     + [f"bal_{d}" for d in TRIAD_DIRS] + ["bal_total"])

    def __init__(self, tau_frac: float, seed: int = 0, cap: int | None = None):
        super().__init__(tau_frac)
        self.seed = int(seed)
        if cap is not None:
            self.cap = int(cap)

    def reset(self, n_nodes, t0, time_scale):
        super().reset(n_nodes, t0, time_scale)
        self.out_nbrs: list[dict] = [dict() for _ in range(self.n)]
        self.in_nbrs: list[dict] = [dict() for _ in range(self.n)]

    @staticmethod
    def _sign_index(s_first: int, s_second: int) -> int:
        return (0 if s_first > 0 else 2) + (0 if s_second > 0 else 1)

    def _common(self, A: dict, B: dict, u: int, v: int, d: int):
        """Return (entries_A, entries_B, scale) for neighbours w present in both dicts."""
        if len(A) <= len(B):
            small, big, small_is_a = A, B, True
        else:
            small, big, small_is_a = B, A, False
        scale = 1.0
        if len(A) > self.cap and len(B) > self.cap:
            keys = list(small.keys())
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, u, v, d]))
            pick = rng.choice(len(keys), size=self.cap, replace=False)
            keys = [keys[i] for i in pick]
            scale = len(small) / self.cap
        else:
            keys = small.keys()
        pairs = []
        for w in keys:
            if w == u or w == v:  # a common neighbour must differ from both endpoints
                continue
            other = big.get(w)
            if other is None:
                continue
            mine = small[w]
            pairs.append((mine, other) if small_is_a else (other, mine))
        return pairs, scale

    def features(self, us, vs, t):
        us = np.asarray(us).tolist()
        vs = np.asarray(vs).tolist()
        out = np.zeros((len(us), self.n_features), dtype=np.float64)
        tau = self.tau
        for k, (u, v) in enumerate(zip(us, vs)):
            out_u, in_u = self.out_nbrs[u], self.in_nbrs[u]
            out_v, in_v = self.out_nbrs[v], self.in_nbrs[v]
            patterns = ((out_u, in_v), (out_u, out_v), (in_u, in_v), (in_u, out_v))
            counts = [0.0] * 16
            for d, (A, B) in enumerate(patterns):
                if not A or not B:
                    continue
                pairs, scale = self._common(A, B, u, v, d)
                for ea, eb in pairs:
                    wgt = _decay(t - ea[1], tau) * _decay(t - eb[1], tau) * scale
                    counts[4 * d + self._sign_index(ea[0], eb[0])] += wgt
            total = 0.0
            for d in range(4):
                c = counts[4 * d:4 * d + 4]
                bal = (c[0] + c[3]) - (c[1] + c[2])
                total += bal
                out[k, 16 + d] = math.copysign(math.log1p(abs(bal)), bal)
            out[k, :16] = [math.log1p(c) for c in counts]
            out[k, 20] = math.copysign(math.log1p(abs(total)), total)
        return out

    def update(self, us, vs, sigmas, t):
        for u, v, s in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                           np.asarray(sigmas).tolist()):
            self.out_nbrs[u][v] = (int(s), t)
            self.in_nbrs[v][u] = (int(s), t)


# ---------------------------------------------------------------------------
# 4. Signed SpringRank status
# ---------------------------------------------------------------------------

class SignedSpringRank(Component):
    """Status potentials s_i with lazy decay toward 0.

    Feature: status_gap = s_v - s_u. Update on (u, v, sigma):
    err = s_v - s_u - sigma; s_v -= eta_s * err; s_u += eta_s * err
    (a stochastic gradient step on 1/2 (s_v - s_u - sigma)^2).
    """

    name = "signed_springrank"
    feature_names = ["status_gap"]

    def __init__(self, tau_frac: float, eta_s: float = 0.1):
        super().__init__(tau_frac)
        self.eta_s = float(eta_s)

    def reset(self, n_nodes, t0, time_scale):
        super().reset(n_nodes, t0, time_scale)
        self.s = [0.0] * self.n
        self.last = [self.t0] * self.n

    def features(self, us, vs, t):
        us = np.asarray(us).tolist()
        vs = np.asarray(vs).tolist()
        out = np.empty((len(us), 1), dtype=np.float64)
        for k, (u, v) in enumerate(zip(us, vs)):
            s_u = self.s[u] * _decay(t - self.last[u], self.tau)
            s_v = self.s[v] * _decay(t - self.last[v], self.tau)
            out[k, 0] = s_v - s_u
        return out

    def update(self, us, vs, sigmas, t):
        eta = self.eta_s
        for u, v, sig in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                             np.asarray(sigmas).tolist()):
            if u == v:  # self-loops carry no status information
                continue
            s_u = self.s[u] * _decay(t - self.last[u], self.tau)
            s_v = self.s[v] * _decay(t - self.last[v], self.tau)
            err = s_v - s_u - sig
            self.s[u] = s_u + eta * err
            self.s[v] = s_v - eta * err
            self.last[u] = t
            self.last[v] = t


# ---------------------------------------------------------------------------
# 5. Signed spring embedding
# ---------------------------------------------------------------------------

class SignedSpring(Component):
    """Node positions x_i in R^dim with two-sided positive and one-sided negative springs.

    Lazy relaxation toward the origin: x_i <- x_i * exp(-dt / tau). On (u, v, sigma):
    r = x_u - x_v, d = |r|; f = k (d - l_pos) if sigma = +1, else k min(0, d - l_neg);
    step = eta_x f r / d, clipped to norm 0.5; x_u -= step; x_v += step.

    Features: distance d and spring term phi = (l_pos + l_neg)/2 - d. ``embed``
    returns the positions [x_u, x_v] at query time (used by STEM-N).
    """

    name = "signed_spring"
    feature_names = ["spring_dist", "spring_phi"]
    max_step = 0.5

    def __init__(self, tau_frac: float, eta_x: float = 0.1, dim: int = 16,
                 l_pos: float = 0.5, l_neg: float = 2.0, k: float = 1.0, seed: int = 0):
        super().__init__(tau_frac)
        self.eta_x = float(eta_x)
        self.dim = int(dim)
        self.l_pos = float(l_pos)
        self.l_neg = float(l_neg)
        self.k = float(k)
        self.seed = int(seed)

    def reset(self, n_nodes, t0, time_scale):
        super().reset(n_nodes, t0, time_scale)
        rng = np.random.default_rng(self.seed)
        self.x = rng.normal(0.0, 0.1, size=(self.n, self.dim))
        self.last = np.full(self.n, self.t0)

    def _cur(self, i: int, t: float) -> np.ndarray:
        return self.x[i] * _decay(t - self.last[i], self.tau)

    def features(self, us, vs, t):
        us = np.asarray(us).tolist()
        vs = np.asarray(vs).tolist()
        out = np.empty((len(us), 2), dtype=np.float64)
        rest = 0.5 * (self.l_pos + self.l_neg)
        for k, (u, v) in enumerate(zip(us, vs)):
            d = float(np.linalg.norm(self._cur(u, t) - self._cur(v, t)))
            out[k] = (d, rest - d)
        return out

    def embed(self, us, vs, t) -> np.ndarray:
        us = np.asarray(us).tolist()
        vs = np.asarray(vs).tolist()
        out = np.empty((len(us), 2 * self.dim), dtype=np.float64)
        for k, (u, v) in enumerate(zip(us, vs)):
            out[k, :self.dim] = self._cur(u, t)
            out[k, self.dim:] = self._cur(v, t)
        return out

    def update(self, us, vs, sigmas, t):
        for u, v, sig in zip(np.asarray(us).tolist(), np.asarray(vs).tolist(),
                             np.asarray(sigmas).tolist()):
            if u == v:  # self-loops carry no embedding information
                continue
            xu = self._cur(u, t)
            xv = self._cur(v, t)
            self.x[u] = xu
            self.last[u] = t
            self.x[v] = xv
            self.last[v] = t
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


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def default_components(tau_frac: float = 0.3, eta_s: float = 0.1, eta_x: float = 0.1,
                       dim: int = 16, seed: int = 0) -> list[Component]:
    """The full set of causal components with one hyperparameter setting."""
    return [
        NodeCounters(tau_frac),
        PairMemory(tau_frac),
        TriadEvidence(tau_frac, seed=seed),
        SignedSpringRank(tau_frac, eta_s=eta_s),
        SignedSpring(tau_frac, eta_x=eta_x, dim=dim, seed=seed),
    ]


def featurize(df: pd.DataFrame, n_nodes: int, components: list[Component],
              t_start: float | None = None, time_scale: float | None = None,
              return_embed: bool = False):
    """One causal pass over the event stream.

    ``df`` must have columns src, dst, sign, time and be sorted by time. Rows of the
    output are aligned with the rows of ``df``. ``t_start`` and ``time_scale`` are
    normally the first time and (time of last training event - first time); when
    omitted they default to the span of ``df``.

    Returns ``(X, names)``, or ``(X, names, E)`` with ``return_embed=True`` where E
    holds the embeddings of the components that define ``embed`` (rows aligned).
    """
    src = df["src"].to_numpy(np.int64)
    dst = df["dst"].to_numpy(np.int64)
    sign = df["sign"].to_numpy()
    time_int = df["time"].to_numpy(np.int64)
    m = len(df)
    tf = time_int.astype(np.float64)
    if t_start is None:
        t_start = float(tf[0]) if m else 0.0
    if time_scale is None:
        time_scale = float(tf[-1] - tf[0]) if m else 1.0
    sigma = np.where(sign > 0, 1, -1).astype(np.int64)

    names: list[str] = []
    for c in components:
        c.reset(n_nodes, t_start, time_scale)
        names.extend(c.feature_names)
    X = np.empty((m, len(names)), dtype=np.float64)

    embedders = [c for c in components if hasattr(c, "embed")]
    E = None
    if return_embed:
        emb_dim = sum(2 * c.dim for c in embedders)
        E = np.zeros((m, emb_dim), dtype=np.float64)

    if m:
        change = np.flatnonzero(np.diff(time_int)) + 1
        starts = np.concatenate([[0], change]).tolist()
        ends = np.concatenate([change, [m]]).tolist()
        for s, e in zip(starts, ends):
            t = float(tf[s])
            us = src[s:e]
            vs = dst[s:e]
            col = 0
            for c in components:
                X[s:e, col:col + c.n_features] = c.features(us, vs, t)
                col += c.n_features
            if E is not None:
                ecol = 0
                for c in embedders:
                    w = 2 * c.dim
                    E[s:e, ecol:ecol + w] = c.embed(us, vs, t)
                    ecol += w
            sg = sigma[s:e]
            for c in components:
                c.update(us, vs, sg, t)

    if return_embed:
        return X, names, E
    return X, names


def feature_index(names: list[str], wanted: list[str]) -> list[int]:
    """Column indices of ``wanted`` in ``names`` (raises KeyError on unknown names)."""
    pos = {n: i for i, n in enumerate(names)}
    return [pos[w] for w in wanted]
