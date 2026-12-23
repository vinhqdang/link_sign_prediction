"""Tables, macros and CSV files for the paper, built from saved test predictions.

    python -m lsp.paper --lag DIR [DIR ...] --out paper/tables --csv results/lag

Sources, in priority order: the ``--lag`` run directories in the order given (``lsp.lag
--save-preds``: ``preds/`` and ``results.csv``), then the stream run ``--stream`` (default
``results/stream``, ``lsp.run_stream`` output). The stream ``stream`` state is the delay-0
protocol and is read as ``delay0``; its ``frozen`` state is not used.

Each (dataset, state, model) takes one source: the one with the most seeds, ties going to the
earlier source. All seeds of a model come from that source, so runs are never mixed. The
delay tables, ablations, unseen-delay table and the decomposition use lag directories only.

Per seed, metrics are: ``auc`` (results.csv, subset all; recomputed from the predictions when a
run has no results.csv), ``macro_f1`` and ``f1_neg`` (results.csv only: the threshold is chosen
on validation, which the predictions do not contain), ``auc_recomputed`` (from the predictions,
for checking), ``ap_neg`` (average precision with negatives as the positive class, score 1 - p),
``logloss`` (p clipped to [1e-6, 1 - 1e-6]) and ``auc_inductive`` (mask m_inductive).

Every prediction file is checked against the test labels of its dataset, rebuilt from the raw
data with the default 70/15/15 split. A mismatch raises an error. A dataset that cannot be
loaded, and a model or regime without predictions, shows as ``--``.

Outputs. ``--csv`` receives metrics.csv (per seed, long), metrics_summary.csv (mean, sd, n),
tests.csv, decomp.csv and coldstart.csv. ``--out`` receives fresh.tex, delay.tex,
metrics_fresh.tex, ablation.tex, unseen.tex and tests.tex. ``--numbers`` receives the
``\\newcommand`` macros of the mean AUCs.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score

from .data import load_dataset
from .lag import REGIMES, UNSEEN_DAYS, regime_limits
from .run_stream import DEFAULT_CUT_LABEL, stream_split
from .stats import (auc_from_scores, ci95, delong_cov, delong_p, holm, index_predictions,
                    seed_averaged)

LOG = logging.getLogger("lsp.paper")

DATASETS = ["bitcoin-alpha", "bitcoin-otc", "wiki-rfa", "reddit-body"]
DS_LABEL = {"bitcoin-alpha": "Alpha", "bitcoin-otc": "OTC", "wiki-rfa": "Wiki",
            "reddit-body": "Reddit"}
DS_MACRO = {"bitcoin-alpha": "Alpha", "bitcoin-otc": "Otc", "wiki-rfa": "Wiki",
            "reddit-body": "Reddit"}
SIX = list(REGIMES)                 # delay0, delay1, delay7, delay30, delay90, delayfrozen
UNSEEN = list(UNSEEN_DAYS)          # delay3, delay14, delay60, delay180
STATES = SIX + UNSEEN
REGIME_LABEL = {"delay0": "0", "delay1": "1", "delay7": "7", "delay30": "30", "delay90": "90",
                "delayfrozen": "frozen", "delay3": "3", "delay14": "14", "delay60": "60",
                "delay180": "180"}
REGIME_MACRO = {"delay0": "Zero", "delay1": "One", "delay3": "Three", "delay7": "Seven",
                "delay14": "Fourteen", "delay30": "Thirty", "delay60": "Sixty",
                "delay90": "Ninety", "delay180": "OneEighty", "delayfrozen": "Frozen"}
DIGIT_WORD = dict(zip("0123456789", "Zero One Two Three Four Five Six Seven Eight Nine".split()))
FULL_SEEDS = 10
CLIP = 1e-6
N_BOOT = 1000
BOOT_SEED = 0
METRICS = ["auc", "macro_f1", "f1_neg", "ap_neg", "logloss", "auc_inductive", "auc_recomputed"]

MODEL_LABEL = {
    "SEMBA": "SEMBA", "PolarDSN": "PolarDSN", "IDP-DSN": "IDP-DSN",
    "SignDyG-reimpl": "SignDyG (reimpl.)", "SignDyG-reimpl-noPW": "SignDyG (reimpl., no class weight)", "SignDyG-reimpl-noPW-delay": "SignDyG-delay", "SignDyG-published": "SignDyG (published)",
    "TGN": "TGN (batch memory)", "TGN-timely": "TGN (timely memory)", "DyGFormer": "DyGFormer", "DyGFormer-delay": "DyGFormer-delay",
    "leskovec-static": "Degree+triad LR, frozen", "leskovec-refit": "Degree+triad LR, refitted",
    "leskovec-live": "Degree+triad LR", "LagBoost-D": "LagBoost-D",
    "OptRep": "OptRep", "STEM-const": "CausalLR-6", "STEM-full": "CausalLR",
    "STEM-N": "CausalNN", "FreshBoost": "FreshBoost", "LagBoost": "LagBoost",
    "LagBoost-matched": "LagBoost-matched", "LagBoost-uniform": "LagBoost-uniform",
    "LagBoost-finite": "LagBoost-finite",
    "FreshLogit": "FreshLogit", "LagLogit": "LagLogit",
}
FRESH_GROUPS = [
    ("Published dynamic signed models",
     ["SEMBA", "PolarDSN", "IDP-DSN", "SignDyG-reimpl", "SignDyG-reimpl-noPW", "SignDyG-published"]),
    ("Temporal graph models", ["TGN", "TGN-timely", "DyGFormer"]),
    ("Feature models", ["leskovec-static", "leskovec-live", "OptRep", "STEM-const", "STEM-full",
                        "STEM-N"]),
    ("This paper", ["FreshBoost", "LagBoost"]),
]
SIGNDYG_PUBLISHED_AUC = {"bitcoin-alpha": 0.811, "bitcoin-otc": 0.896}
DELAY_MODELS = ["TGN-timely", "DyGFormer", "DyGFormer-delay", "SignDyG-reimpl-noPW",
                "SignDyG-reimpl-noPW-delay", "leskovec-live", "OptRep", "STEM-full",
                "STEM-N", "FreshLogit", "LagLogit", "FreshBoost", "LagBoost", "LagBoost-D",
                "LagBoost-uniform", "LagBoost-matched"]
METRICS_FRESH_MODELS = ["SignDyG-reimpl", "SignDyG-reimpl-noPW", "TGN", "TGN-timely", "DyGFormer", "STEM-full", "STEM-N", "FreshBoost",
                        "LagBoost"]
ABLATION_GROUPS = ["counters", "pair", "triads", "status", "spring", "gaps"]
STRONG_OTHERS_A = ["TGN", "TGN-timely", "DyGFormer", "SignDyG-reimpl", "SignDyG-reimpl-noPW", "STEM-full", "STEM-N"]
FAMILY_D_OTHERS = ["DyGFormer", "TGN-timely", "leskovec-live", "STEM-full", "STEM-N", "LagLogit", "DyGFormer-delay",
                   "SignDyG-reimpl-noPW", "SignDyG-reimpl-noPW-delay"]

_LAG_RE = re.compile(r"^(?P<ds>[^_]+)_(?P<st>delay[a-z0-9]+)_(?P<model>.+)_s(?P<seed>\d+)\.npz$")
_CUT_PREFIX = re.compile(r"^cut\d")


# ---------------------------------------------------------------------------
# Sources: predictions and results.csv of each run directory
# ---------------------------------------------------------------------------

@dataclass
class Source:
    name: str
    lag: bool
    preds: dict = field(default_factory=dict)    # (ds, state, model) -> {seed: Path}
    results: dict = field(default_factory=dict)  # (ds, state, model) -> {seed: (auc, f1, f1neg)}


@dataclass
class Choice:
    source: Source
    files: dict
    results: dict


def index_lag_preds(preds_dir: Path) -> dict:
    """Index of ``lsp.lag`` prediction files (cut-tagged names are not used)."""
    out: dict = {}
    if not preds_dir.is_dir():
        return out
    for f in sorted(preds_dir.glob("*.npz")):
        m = _LAG_RE.match(f.name)
        if m is None or _CUT_PREFIX.match(m["model"]):
            continue
        out.setdefault((m["ds"], m["st"], m["model"]), {})[int(m["seed"])] = f
    return out


def _is_missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _load_results(path: Path, lag: bool) -> dict:
    out: dict = {}
    if not path.is_file():
        return out
    df = pd.read_csv(path)
    if "subset" in df.columns:
        df = df[df["subset"].astype(str) == "all"]
    if lag and "cut" in df.columns:
        df = df[df["cut"].astype(str) == DEFAULT_CUT_LABEL]
    for r in df.to_dict("records"):
        if lag:
            st = "stream" if _is_missing(r.get("state")) else str(r["state"])
        else:
            raw = "stream" if _is_missing(r.get("state")) else str(r["state"])
            if raw != "stream":
                continue
            st = "delay0"
        if st not in STATES:
            continue
        key = (str(r["dataset"]), st, str(r["model"]))
        seed = int(r["seed"])
        d = out.setdefault(key, {})
        if seed in d:
            LOG.warning("duplicate results row %s seed %d in %s; keeping the last", key, seed, path)
        d[seed] = (float(r.get("auc", np.nan)), float(r.get("macro_f1", np.nan)),
                   float(r.get("f1_neg", np.nan)))
    return out


def load_source(path, lag: bool) -> Source:
    path = Path(path)
    if lag:
        preds = index_lag_preds(path / "preds")
    else:
        raw = index_predictions(path / "preds")  # lsp.stats: stream and frozen states
        preds = {(d, "delay0", m): files for (d, st, m), files in raw.items() if st == "stream"}
    return Source(name=path.name, lag=lag, preds=preds,
                  results=_load_results(path / "results.csv", lag))


def choose(sources: list, key: tuple, lag_only: bool = False) -> Choice | None:
    """The source with the most seeds for ``key``; ties go to the earlier source."""
    best = None
    best_n = -1
    for src in sources:
        if lag_only and not src.lag:
            continue
        files = src.preds.get(key, {})
        res = src.results.get(key, {})
        n = len(set(files) | set(res))
        if n and n > best_n:
            best, best_n = Choice(src, files, res), n
    return best


# ---------------------------------------------------------------------------
# Test sets: labels, visibility and cluster structure of the test rows
# ---------------------------------------------------------------------------

@dataclass
class TestSet:
    name: str
    n_nodes: int
    c1: int
    c2: int
    n: int
    times: np.ndarray       # int64 seconds, rows [0, n)
    src: np.ndarray         # int64, rows [0, n)
    dst: np.ndarray
    y: np.ndarray           # int64 labels of the test rows [c2, n)
    first_src: np.ndarray   # first row index of each node as source (n if none)
    first_dst: np.ndarray   # first row index of each node as target (n if none)
    codes: np.ndarray       # test row -> index of its source node among test sources
    n_codes: int
    codes_dst: np.ndarray | None = None
    n_codes_dst: int = 0


def build_testset(name: str, df_full: pd.DataFrame, n_nodes: int) -> TestSet:
    split = stream_split(df_full)
    c1, c2, n = split["c1"], split["c2"], split["n"]
    df = df_full.iloc[:n].reset_index(drop=True)
    src = df["src"].to_numpy(np.int64)
    dst = df["dst"].to_numpy(np.int64)
    times = df["time"].to_numpy(np.int64)
    y = (df["sign"].to_numpy() > 0).astype(np.int64)[c2:n]
    first_src = np.full(n_nodes, n, dtype=np.int64)
    np.minimum.at(first_src, src, np.arange(n, dtype=np.int64))
    first_dst = np.full(n_nodes, n, dtype=np.int64)
    np.minimum.at(first_dst, dst, np.arange(n, dtype=np.int64))
    uniq, codes = np.unique(src[c2:n], return_inverse=True)
    uniq_d, codes_d = np.unique(dst[c2:n], return_inverse=True)
    return TestSet(name=name, n_nodes=n_nodes, c1=c1, c2=c2, n=n, times=times, src=src, dst=dst,
                   y=y, first_src=first_src, first_dst=first_dst,
                   codes=codes.astype(np.int64), n_codes=int(uniq.size),
                   codes_dst=codes_d.astype(np.int64), n_codes_dst=int(uniq_d.size))


# ---------------------------------------------------------------------------
# Per-file metrics
# ---------------------------------------------------------------------------

def _file_metrics(path: Path, y_true: np.ndarray, cache: dict) -> dict:
    key = str(path)
    if key in cache:
        return cache[key]
    with np.load(path) as z:
        p = z["p"].astype(np.float64)
        y = z["y"].astype(np.int64)
        ind = z["m_inductive"].astype(bool) if "m_inductive" in z.files else None
    if y.shape != y_true.shape or not np.array_equal(y, y_true):
        raise ValueError(f"{path}: labels do not match the test rows of its dataset "
                         "(alignment error between the run and the split)")
    auc = auc_from_scores(y, p)
    if 0 < int(y.sum()) < y.size:
        ap = float(average_precision_score(1 - y, 1 - p))
    else:
        ap = float("nan")
    pc = np.clip(p, CLIP, 1.0 - CLIP)
    ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1.0 - pc)))
    if ind is not None and ind.any():
        auc_ind = auc_from_scores(y[ind], p[ind])
    else:
        auc_ind = float("nan")
    out = {"auc_recomputed": auc, "ap_neg": ap, "logloss": ll, "auc_inductive": auc_ind}
    cache[key] = out
    return out


def seed_table(sources: list, tests: dict, lag_only: bool,
               cache: dict | None = None) -> pd.DataFrame:
    """One row per (dataset, state, model, seed) from the chosen source of each model."""
    keys: set = set()
    for src in sources:
        if lag_only and not src.lag:
            continue
        keys |= set(src.preds) | set(src.results)
    cache = {} if cache is None else cache
    rows = []
    nan = float("nan")
    for key in sorted(keys):
        ds, st, model = key
        if ds not in tests or st not in STATES:
            continue
        ch = choose(sources, key, lag_only)
        if ch is None:
            continue
        ts = tests[ds]
        for seed in sorted(set(ch.files) | set(ch.results)):
            path = ch.files.get(seed)
            m = (_file_metrics(path, ts.y, cache) if path is not None else
                 {"auc_recomputed": nan, "ap_neg": nan, "logloss": nan, "auc_inductive": nan})
            auc_r, f1, f1n = ch.results.get(seed, (nan, nan, nan))
            auc = auc_r if math.isfinite(auc_r) else m["auc_recomputed"]
            rows.append({"dataset": ds, "state": st, "model": model, "seed": seed,
                         "source": ch.source.name, "auc": auc, "macro_f1": f1, "f1_neg": f1n,
                         **m})
    cols = ["dataset", "state", "model", "seed", "source"] + METRICS
    return pd.DataFrame(rows, columns=cols)


def source_agreement(sources: list, tests: dict) -> list:
    """Max |AUC difference| between two runs of the same model and seed, where both have results."""
    by_key: dict = defaultdict(list)
    for src in sources:
        for key in set(src.preds) | set(src.results):
            by_key[key].append(src)
    out = []
    for key, srcs in sorted(by_key.items()):
        if key[0] not in tests or len(srcs) < 2:
            continue
        seeds_by = [set(s.results.get(key, {})) for s in srcs]
        common_ok = [s for s, seeds in zip(srcs, seeds_by) if seeds]
        if len(common_ok) < 2:
            continue
        a, b = common_ok[0], common_ok[1]
        common = sorted(set(a.results[key]) & set(b.results[key]))
        if not common:
            continue
        d = max(abs(a.results[key][s][0] - b.results[key][s][0]) for s in common)
        out.append((key, len(common), d))
    return out


def summarise(seed_df: pd.DataFrame):
    """Long per-seed table, summary (mean, sd, n) and a lookup of the summary."""
    long = seed_df.melt(id_vars=["dataset", "state", "model", "seed", "source"],
                        value_vars=METRICS, var_name="metric", value_name="value")
    long = long.dropna(subset=["value"]).sort_values(["dataset", "state", "model", "seed", "metric"])
    cols = ["dataset", "state", "model", "metric", "n_seeds", "mean", "sd"]
    if long.empty:
        return long, pd.DataFrame(columns=cols), {}
    g = long.groupby(["dataset", "state", "model", "metric"])["value"]
    summ = pd.DataFrame({"n_seeds": g.count(), "mean": g.mean(), "sd": g.std(ddof=1)})
    summ = summ.reset_index()[cols]
    lookup = {(r.dataset, r.state, r.model, r.metric): (float(r.mean), float(r.sd), int(r.n_seeds))
              for r in summ.itertuples(index=False)}
    return long, summ, lookup


def _stat(lookup: dict, ds: str, st: str, model: str, metric: str = "auc"):
    return lookup.get((ds, st, model, metric), (float("nan"), float("nan"), 0))


def _auc_map(seed_df: pd.DataFrame) -> dict:
    out: dict = {}
    for r in seed_df.itertuples(index=False):
        out.setdefault((r.dataset, r.state, r.model), {})[int(r.seed)] = float(r.auc)
    return out


# ---------------------------------------------------------------------------
# Weighted AUC and cluster bootstrap
# ---------------------------------------------------------------------------

def _prepare(y, s) -> dict:
    """Tie groups of a score vector and a sparse event-to-group matrix, computed once.

    Each event falls in one tie group g and contributes its weight to column g (positives)
    or G + g (negatives) of the group sums, so the group sums of any weight matrix are one
    sparse product.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    n = y.size
    order = np.argsort(s, kind="stable")
    ss = s[order]
    gid_sorted = np.cumsum(np.r_[True, ss[1:] != ss[:-1]]) - 1
    gid = np.empty(n, dtype=np.int64)
    gid[order] = gid_sorted
    G = int(gid_sorted[-1]) + 1 if n else 0
    col = np.where(y, gid, G + gid)
    M = sparse.csr_matrix((np.ones(n), (col, np.arange(n))), shape=(2 * G, n))
    return {"M": M, "G": G}


def _auc_rows(W: np.ndarray, prep: dict) -> np.ndarray:
    """Weighted AUC for each row of the weight matrix W (rows x events).

    The AUC is sum over pairs (positive i, negative j) of w_i w_j psi(s_i, s_j), with psi = 1
    if s_i > s_j, 1/2 on ties and 0 otherwise, divided by (sum w_pos)(sum w_neg). Ties are
    handled by the tie groups of the scores. NaN where a class has zero weight.
    """
    G = prep["G"]
    R = np.asarray(prep["M"] @ np.ascontiguousarray(W.T)).T  # (rows, 2G): group sums
    gp = R[:, :G]
    gn = R[:, G:]
    below = np.cumsum(gn, axis=1) - gn           # negative weight strictly below each group
    num = np.sum(gp * (below + 0.5 * gn), axis=1)
    P = gp.sum(axis=1)
    N = gn.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = num / (P * N)
    return np.where((P > 0) & (N > 0), auc, np.nan)


def weighted_auc(y, s, w) -> float:
    """AUC with non-negative event weights (ties count 1/2). Equals the AUC of the data with
    each event repeated ``w`` times, for integer weights."""
    W = np.asarray(w, dtype=np.float64)[None, :]
    return float(_auc_rows(W, _prepare(y, s))[0])


def cluster_auc_draws(y, scores: dict, codes: np.ndarray, n_codes: int, n_boot: int = N_BOOT,
                      seed: int = BOOT_SEED, chunk: int = 100, codes2=None, n_codes2: int = 0) -> dict:
    """Cluster bootstrap of the AUC of each score vector.

    With ``codes2`` (target nodes) this is the pigeonhole bootstrap: sources and targets are
    resampled independently and an event gets the product of the two multiplicities.

    Each replicate draws ``n_codes`` source nodes with replacement. An event gets the
    multiplicity of its source node as weight, so all events of a drawn node count with
    multiplicity. The same draws serve every score vector, so differences are paired.
    """
    rng = np.random.default_rng(seed)
    codes = np.asarray(codes, dtype=np.int64)
    prep = {k: _prepare(y, s) for k, s in scores.items()}
    out = {k: np.empty(n_boot) for k in scores}
    for c0 in range(0, n_boot, chunk):
        C = min(chunk, n_boot - c0)
        idx = rng.integers(0, n_codes, size=(C, n_codes))
        flat = (np.arange(C, dtype=np.int64)[:, None] * n_codes + idx).ravel()
        counts = np.bincount(flat, minlength=C * n_codes).reshape(C, n_codes).astype(np.float64)
        W = counts[:, codes]
        if codes2 is not None:
            idx2 = rng.integers(0, n_codes2, size=(C, n_codes2))
            flat2 = (np.arange(C, dtype=np.int64)[:, None] * n_codes2 + idx2).ravel()
            W = W * np.bincount(flat2, minlength=C * n_codes2).reshape(C, n_codes2)[:, codes2]
        for k, pr in prep.items():
            out[k][c0:c0 + C] = _auc_rows(W, pr)
    return out


# ---------------------------------------------------------------------------
# Paired tests (DeLong on seed-averaged probabilities, cluster bootstrap CI)
# ---------------------------------------------------------------------------

def _test_specs(sources: list, tests: dict, datasets: list) -> list:
    keys_by_ds: dict = defaultdict(set)
    for src in sources:
        for key in set(src.preds) | set(src.results):
            keys_by_ds[key[0]].add(key)
    specs = []
    for ds in datasets:
        if ds not in tests:
            continue
        # Family A: every other model of the delay-0 table (not our own variants or ablations).
        d0 = {m for _, ms in FRESH_GROUPS for m in ms} - {"LagBoost", "SignDyG-published"}
        for m in sorted(d0):
            specs.append(("A", ds, "delay0", "LagBoost", m))
        for st in SIX:
            specs.append(("B", ds, st, "LagBoost", "FreshBoost"))
        for st in SIX:
            specs.append(("C", ds, st, "DyGFormer-delay", "DyGFormer"))
            specs.append(("C", ds, st, "SignDyG-reimpl-noPW-delay", "SignDyG-reimpl-noPW"))
        for st in SIX:
            for m in FAMILY_D_OTHERS:
                specs.append(("D", ds, st, "LagBoost", m))
    return specs


def _norm_p(diff: float, se: float) -> float:
    """Two-sided normal p-value of a difference with a bootstrap standard error."""
    if not (math.isfinite(diff) and math.isfinite(se)):
        return float("nan")
    if se == 0.0:
        return 1.0 if diff == 0.0 else 0.0
    return math.erfc(abs(diff) / se / math.sqrt(2.0))


def paired_tests(sources: list, tests: dict, datasets: list, n_boot: int = N_BOOT,
                 seed: int = BOOT_SEED, gaps: dict | None = None) -> pd.DataFrame:
    """Paired tests of the families A-D. ``gaps`` maps (dataset, state, model) to the largest
    |AUC(results.csv) - AUC(stored predictions)| over seeds: the tests use the stored float32
    probabilities, so this gap is the precision the test inherits."""
    gaps = gaps or {}
    specs = _test_specs(sources, tests, datasets)
    cols = ["family", "dataset", "state", "model_a", "model_b", "status", "n_seeds_a",
            "n_seeds_b", "n_events", "auc_a", "auc_b", "diff", "ci_lo", "ci_hi", "boot_p", "delong_p",
            "holm_p", "float32_gap_a", "float32_gap_b"]
    if not specs:
        return pd.DataFrame(columns=cols)
    seed_avg_cache: dict = {}

    def avg(ds, st, m, only=None):
        """Seed-averaged predictions; ``only`` restricts them to the given seeds."""
        key = (ds, st, m) if only is None else (ds, st, m, tuple(sorted(only)))
        if key not in seed_avg_cache:
            ch = choose(sources, (ds, st, m))
            files = {} if ch is None else {s: f for s, f in ch.files.items()
                                           if only is None or s in only}
            if not files:
                seed_avg_cache[key] = None
            else:
                p, seeds = seed_averaged({(ds, st, m): files}, ds, st, m, tests[ds].y.size)
                seed_avg_cache[key] = (p, seeds)
        return seed_avg_cache[key]

    def pair(fam, ds, st, a, b):
        """Family C compares two trainings of one neural model, with few seeds: use common seeds."""
        pa, pb = avg(ds, st, a), avg(ds, st, b)
        if fam == "C" and pa is not None and pb is not None:
            both = set(pa[1]) & set(pb[1])
            if both:
                return avg(ds, st, a, both), avg(ds, st, b, both), both
        return pa, pb, None

    rows = []
    for ds in {s[1] for s in specs}:
        ts = tests[ds]
        mine = [s for s in specs if s[1] == ds]
        names: dict = {}
        for fam, _, st, a, b in mine:
            pa, pb, both = pair(fam, ds, st, a, b)
            for m, p in ((a, pa), (b, pb)):
                if p is not None:
                    names[f"{st}|{m}|{both}"] = p[0]
        boot = (cluster_auc_draws(ts.y, names, ts.codes, ts.n_codes, n_boot, seed,
                                  codes2=ts.codes_dst, n_codes2=ts.n_codes_dst)
                if names else {})
        for fam, _, st, a, b in mine:
            base = {"family": fam, "dataset": ds, "state": st, "model_a": a, "model_b": b,
                    "n_events": int(ts.y.size),
                    "float32_gap_a": gaps.get((ds, st, a), float("nan")),
                    "float32_gap_b": gaps.get((ds, st, b), float("nan"))}
            pa, pb, both = pair(fam, ds, st, a, b)
            if pa is None or pb is None:
                rows.append({**base, "status": "missing", "n_seeds_a": len(pa[1]) if pa else 0,
                             "n_seeds_b": len(pb[1]) if pb else 0, "auc_a": np.nan,
                             "auc_b": np.nan, "diff": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                             "boot_p": np.nan, "delong_p": np.nan})
                continue
            auc, S = delong_cov(ts.y, np.column_stack([pa[0], pb[0]]))
            db = boot[f"{st}|{a}|{both}"] - boot[f"{st}|{b}|{both}"]
            lo, hi = ci95(db)
            rows.append({**base, "status": "ok", "n_seeds_a": len(pa[1]), "n_seeds_b": len(pb[1]),
                         "auc_a": float(auc[0]), "auc_b": float(auc[1]),
                         "diff": float(auc[0] - auc[1]), "ci_lo": lo, "ci_hi": hi,
                         "boot_p": _norm_p(float(auc[0] - auc[1]), float(np.nanstd(db, ddof=1))),
                         "delong_p": delong_p(auc, S, 0, 1)})
    df = pd.DataFrame(rows)
    df["holm_p"] = np.nan
    for _, g in df.groupby("family"):
        df.loc[g.index, "holm_p"] = holm(g["boot_p"].to_numpy())
    df["_fam"] = df["family"].map({"A": 0, "B": 1, "C": 2, "D": 3})
    df = df.sort_values(["_fam", "dataset", "state", "model_b"], kind="stable")
    return df[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Decomposition and cold start
# ---------------------------------------------------------------------------

def decomposition(lookup: dict, datasets: list) -> pd.DataFrame:
    """Fresh drop, recovered and remaining gap between FreshBoost and LagBoost per regime.

    AUC: fresh_drop = AUC(Fresh,0) - AUC(Fresh,d); recovered = AUC(Lag,d) - AUC(Fresh,d);
    remaining = AUC(Fresh,0) - AUC(Lag,d). Logloss, with the sign flipped so that positive
    means the same thing: fresh_drop = LL(Fresh,d) - LL(Fresh,0); recovered = LL(Fresh,d) -
    LL(Lag,d); remaining = LL(Lag,d) - LL(Fresh,0). Means over seeds.
    """
    rows = []
    for ds in datasets:
        for st in SIX:
            def v(m, s, metric):
                return _stat(lookup, ds, s, m, metric)
            fa0, fad, lad = v("FreshBoost", "delay0", "auc")[0], v("FreshBoost", st, "auc")[0], \
                v("LagBoost", st, "auc")[0]
            fl0, fld, lld = v("FreshBoost", "delay0", "logloss")[0], \
                v("FreshBoost", st, "logloss")[0], v("LagBoost", st, "logloss")[0]
            rows.append({
                "dataset": ds, "regime": st,
                "n_seeds_fresh_d0": _stat(lookup, ds, "delay0", "FreshBoost")[2],
                "n_seeds_fresh_d": _stat(lookup, ds, st, "FreshBoost")[2],
                "n_seeds_lag_d": _stat(lookup, ds, st, "LagBoost")[2],
                "auc_fresh_d0": fa0, "auc_fresh_d": fad, "auc_lag_d": lad,
                "auc_fresh_drop": fa0 - fad, "auc_recovered": lad - fad,
                "auc_remaining": fa0 - lad,
                "logloss_fresh_d0": fl0, "logloss_fresh_d": fld, "logloss_lag_d": lld,
                "logloss_fresh_drop": fld - fl0, "logloss_recovered": fld - lld,
                "logloss_remaining": lld - fl0,
            })
    return pd.DataFrame(rows)


def _subset_auc_mean(sources: list, ds: str, st: str, model: str, mask: np.ndarray):
    ch = choose(sources, (ds, st, model), lag_only=True)
    if ch is None:
        return float("nan"), 0
    vals = []
    for _, path in sorted(ch.files.items()):
        with np.load(path) as z:
            p = z["p"].astype(np.float64)
            y = z["y"].astype(np.int64)
        if mask.any() and 0 < int(y[mask].sum()) < int(mask.sum()):
            vals.append(auc_from_scores(y[mask], p[mask]))
    if not vals:
        return float("nan"), 0
    return float(np.mean(vals)), len(vals)


def coldstart(sources: list, tests: dict, datasets: list) -> pd.DataFrame:
    """Share of test events whose source (u) or target (v) has no visible event, per regime,
    and the AUC of LagBoost and FreshBoost on events with both visible (mean over seeds)."""
    rows = []
    for ds in datasets:
        if ds not in tests:
            continue
        ts = tests[ds]
        test_rows = np.arange(ts.c2, ts.n)
        for st in SIX:
            lim = regime_limits(ts.times, ts.c1, st)[ts.c2:ts.n]
            no_src = ts.first_src[ts.src[test_rows]] >= lim
            no_dst = ts.first_dst[ts.dst[test_rows]] >= lim
            both = ~no_src & ~no_dst
            lag_auc, lag_n = _subset_auc_mean(sources, ds, st, "LagBoost", both)
            fresh_auc, fresh_n = _subset_auc_mean(sources, ds, st, "FreshBoost", both)
            rows.append({"dataset": ds, "regime": st, "n_test": int(test_rows.size),
                         "share_no_visible_src": float(no_src.mean()),
                         "share_no_visible_dst": float(no_dst.mean()),
                         "share_neither": float((no_src & no_dst).mean()),
                         "n_both_visible": int(both.sum()),
                         "auc_lag_both_visible": lag_auc, "auc_fresh_both_visible": fresh_auc,
                         "n_seeds_lag": lag_n, "n_seeds_fresh": fresh_n})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

def _cell(stat, bold: bool = False, under: bool = False, sd: bool = True) -> str:
    mean, s, n = stat
    if not math.isfinite(mean):
        return "--"
    txt = f"{mean:.3f}"
    if bold:
        txt = rf"\textbf{{{txt}}}"
    elif under:
        txt = rf"\underline{{{txt}}}"
    if sd and n >= 2 and math.isfinite(s):
        txt += rf"{{\scriptsize\,$\pm$\,{s:.3f}}}"
    if 0 < n != FULL_SEEDS:
        txt += rf"$^{{{n}}}$"
    return txt


def _marks(vals: dict, lower: bool = False) -> tuple[set, set]:
    """Keys holding the best and the second-best value (rounded to the printed precision)."""
    fin = {k: round(v, 3) for k, v in vals.items() if math.isfinite(v)}
    if not fin:
        return set(), set()
    distinct = sorted(set(fin.values()), reverse=not lower)
    best = distinct[0]
    second = distinct[1] if len(distinct) > 1 else None
    best_k = {k for k, v in fin.items() if v == best}
    second_k = {k for k, v in fin.items() if second is not None and v == second}
    return best_k, second_k


def _table(caption: str, label: str, colspec: str, lines: list) -> str:
    return "\n".join([r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}",
                      rf"\label{{{label}}}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
                      *lines, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def _ds_header(first: str, cols: list) -> str:
    return " & ".join([first] + [DS_LABEL[d] for d in cols]) + r" \\"


def fresh_tex(lookup: dict) -> str:
    cols = DATASETS
    values = {}
    for _, models in FRESH_GROUPS:
        for m in models:
            for d in cols:
                if m == "SignDyG-published":
                    values[(m, d)] = SIGNDYG_PUBLISHED_AUC.get(d, float("nan"))
                else:
                    values[(m, d)] = _stat(lookup, d, "delay0", m)[0]
    marks = {d: _marks({(m, d): values[(m, d)] for _, ms in FRESH_GROUPS for m in ms})
             for d in cols}
    lines = [_ds_header("Model", cols), r"\midrule"]
    for gi, (group, models) in enumerate(FRESH_GROUPS):
        if gi:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{group}}}}} \\")
        for m in models:
            cells = []
            for d in cols:
                if m == "SignDyG-published":
                    v = values[(m, d)]
                    txt = "--" if not math.isfinite(v) else f"{v:.3f}"
                    if math.isfinite(v):
                        if (m, d) in marks[d][0]:
                            txt = rf"\textbf{{{txt}}}"
                        elif (m, d) in marks[d][1]:
                            txt = rf"\underline{{{txt}}}"
                    cells.append(txt)
                    continue
                stat = _stat(lookup, d, "delay0", m)
                cells.append(_cell(stat, bold=(m, d) in marks[d][0],
                                   under=(m, d) in marks[d][1]))
            lines.append(" & ".join([MODEL_LABEL[m]] + cells) + r" \\")
    return _table(
        "Test AUC with fresh history (delay 0). Mean over seeds, small $\\pm$ is the standard "
        "deviation; superscript gives the number of seeds when it is not 10. Bold: best in each "
        "column; underlined: second best. Published SignDyG values are quoted from the original paper. The frozen degree+triad model is shown for contrast; it does not see events after the training part.",
        "tab:fresh", "lrrrr", lines)


def delay_tex(lookup: dict) -> str:
    cols = ["delay0", "delay1", "delay7", "delay30", "delay90", "delayfrozen"]
    heads = ["0", "1", "7", "30", "90", "frozen", "Mean"]
    lines = [r"Model & \multicolumn{6}{c}{Observation delay (days)} & \\",
             r"\cmidrule(lr){2-7}", " & " + " & ".join(heads) + r" \\"]
    for bi, ds in enumerate(DATASETS):
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{DS_LABEL[ds]}}}}} \\")
        means = {}
        for m in DELAY_MODELS:
            per = [_stat(lookup, ds, st, m) for st in cols]
            if all(math.isfinite(s[0]) for s in per):
                mean6 = float(np.mean([s[0] for s in per]))
            else:
                mean6 = float("nan")
            means[m] = (per, mean6)
        marks = {}
        for j, st in enumerate(cols):
            marks[j] = _marks({m: means[m][0][j][0] for m in DELAY_MODELS})
        marks["mean"] = _marks({m: means[m][1] for m in DELAY_MODELS})
        for m in DELAY_MODELS:
            per, mean6 = means[m]
            if not any(math.isfinite(x[0]) for x in per):
                continue  # not run on this dataset
            cells = [_cell(per[j], bold=m in marks[j][0]) for j in range(len(cols))]
            mtxt = "--" if not math.isfinite(mean6) else f"{mean6:.3f}"
            if math.isfinite(mean6) and m in marks["mean"][0]:
                mtxt = rf"\textbf{{{mtxt}}}"
            cells.append(mtxt)
            lines.append(" & ".join([MODEL_LABEL[m]] + cells) + r" \\")
    return _table(
        "Test AUC under observation delay. Mean over seeds, small $\\pm$ is the standard "
        "deviation; superscript gives seeds when not 10. Mean is over the six regimes and shown "
        "only for complete rows. OptRep, CausalLR and the degree+triad model are nearly "
        "deterministic and were run with one seed here, so their delay-0 values can differ by up to 0.002 "
        "from Table~\\ref{tab:fresh}; the same holds for models with fewer seeds here. TGN is scored "
        "with timely memory. Bold: best in each column within a dataset block.",
        "tab:delay", "lrrrrrrr", lines).replace(r"\small", r"\scriptsize\renewcommand{\arraystretch}{0.92}")\
        .replace(r"\begin{table}[t]", r"\begin{table}[tp]")


def metrics_fresh_tex(lookup: dict) -> str:
    specs = [("macro_f1", "Macro-F1", False), ("f1_neg", "F1 (neg)", False),
             ("ap_neg", "AP (neg)", False), ("logloss", "Log loss", True)]
    lines = ["Model & " + " & ".join(s[1] for s in specs) + r" \\"]
    for ds in DATASETS:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{DS_LABEL[ds]}}}}} \\")
        stats = {m: [_stat(lookup, ds, "delay0", m, metric) for metric, _, _ in specs]
                 for m in METRICS_FRESH_MODELS}
        marks = []
        for j, (_, _, lower) in enumerate(specs):
            marks.append(_marks({m: stats[m][j][0] for m in METRICS_FRESH_MODELS}, lower=lower))
        for m in METRICS_FRESH_MODELS:
            cells = [_cell(stats[m][j], bold=m in marks[j][0]) for j in range(len(specs))]
            lines.append(" & ".join([MODEL_LABEL[m]] + cells) + r" \\")
    return _table(
        "Other metrics at delay 0. Mean over seeds, small $\\pm$ is the standard "
        "deviation; superscript gives seeds when not 10. Macro-F1 and F1 (neg) use the "
        "validation-chosen threshold. Bold: best in each column within a dataset block (lowest "
        "for log loss).",
        "tab:metrics", "lrrrr", lines)


def _paired(auc_map: dict, ds: str, st: str, a: str, b: str):
    """Mean over the seeds present for both models of AUC(a) - AUC(b), and that seed count."""
    da = auc_map.get((ds, st, a), {})
    db = auc_map.get((ds, st, b), {})
    common = sorted(set(da) & set(db))
    if not common:
        return float("nan"), 0
    return float(np.mean([da[s] - db[s] for s in common])), len(common)


def _signed(val: tuple) -> str:
    x, n = val
    if not math.isfinite(x):
        return "--"
    txt = f"${x:+.3f}$"
    if 0 < n != FULL_SEEDS:
        txt += rf"$^{{{n}}}$"
    return txt


def ablation_tex(auc_map: dict) -> str:
    regs = list(SIX)
    lines = [r" & \multicolumn{6}{c}{Observation delay (days)} & \\", r"\cmidrule(lr){2-7}",
             r"Removed block & 0 & 1 & 7 & 30 & 90 & frozen & Mean \\"]
    for ds in DATASETS:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{DS_LABEL[ds]}}}}} \\")
        for g in ABLATION_GROUPS:
            abl = f"LagBoost-no{g}"
            vals = [_paired(auc_map, ds, r, "LagBoost", abl) for r in regs]
            if all(math.isfinite(v[0]) for v in vals):
                mean = float(np.mean([v[0] for v in vals]))
                n = min(v[1] for v in vals)
                mean_cell = _signed((mean, n))
            else:
                mean_cell = "--"
            cells = [_signed(v) for v in vals] + [mean_cell]
            lines.append(" & ".join([g.capitalize()] + cells) + r" \\")
    return _table(
        "AUC of LagBoost minus AUC of the same model without one feature block, by observation "
        "delay (positive: the block helps). Superscript: seeds in common when not 10. Mean is the "
        "average of the six regimes.",
        "tab:ablation", "lrrrrrrr", lines).replace(r"\small", r"\footnotesize\setlength{\tabcolsep}{4pt}")


def unseen_tex(lookup: dict, auc_map: dict) -> str:
    cols = ["delay3", "delay14", "delay60", "delay180"]
    heads = ["3", "14", "60", "180"]
    lines = ["Model & " + " & ".join(heads) + r" \\"]
    for ds in DATASETS:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{DS_LABEL[ds]}}}}} \\")
        for m in ["FreshBoost", "LagBoost", "LagBoost-finite"]:
            cells = [_cell(_stat(lookup, ds, st, m)) for st in cols]
            lines.append(" & ".join([m] + cells) + r" \\")
        diffs = [_paired(auc_map, ds, st, "LagBoost-finite", "FreshBoost") for st in cols]
        lines.append(" & ".join(["LagBoost-finite minus FreshBoost"]
                                + [_signed(d) for d in diffs]) + r" \\")
    return _table(
        "Test AUC at delays (in days) that are not among the training delays. LagBoost-finite is "
        "trained without frozen snapshots, so it sees only the delays 0, 1, 7, 30 and 90. "
        "Differences use the seeds present for both models. Superscript: seeds when not 10.",
        "tab:unseen", "lrrrr", lines)


def _ci_cell(row) -> str:
    if row["status"] != "ok":
        return "--"
    return f"${row['diff']:+.3f}$ [${row['ci_lo']:+.3f}$, ${row['ci_hi']:+.3f}$]"


def _p_cell(row) -> str:
    if row["status"] != "ok":
        return "--"
    return _p(row["holm_p"])


def _p(x) -> str:
    if not math.isfinite(x):
        return "--"
    if x < 0.001:
        return "$<$0.001"
    return f"{x:.3f}"


def tests_tex(tests: pd.DataFrame) -> str:
    cols = DATASETS
    lines = [_ds_header("Comparison", cols), r"\midrule",
             rf"\multicolumn{{5}}{{l}}{{\emph{{A: LagBoost vs. strongest other models, delay 0}}}} \\"]
    for m in STRONG_OTHERS_A:
        sub = tests[(tests["family"] == "A") & (tests["model_b"] == m)].set_index("dataset")
        row_ci = [(_ci_cell(sub.loc[d]) if d in sub.index else "--") for d in cols]
        row_p = [(_p_cell(sub.loc[d]) if d in sub.index else "--") for d in cols]
        lines.append(" & ".join([f"LagBoost vs. {MODEL_LABEL[m]}"]
                                + row_ci) + r" \\")
        lines.append(" & ".join(["\\quad adjusted $p$"] + row_p) + r" \\")
    lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{B: LagBoost vs. FreshBoost by regime}}}} \\")
    for st in SIX:
        sub = tests[(tests["family"] == "B") & (tests["state"] == st)].set_index("dataset")
        lab = f"delay {REGIME_LABEL[st]}" if st != "delayfrozen" else "frozen"
        row_ci = [(_ci_cell(sub.loc[d]) if d in sub.index else "--") for d in cols]
        row_p = [(_p_cell(sub.loc[d]) if d in sub.index else "--") for d in cols]
        lines.append(" & ".join([f"{lab}"] + row_ci) + r" \\")
        lines.append(" & ".join(["\\quad adjusted $p$"] + row_p) + r" \\")
    return _table(
        "Paired AUC comparisons on seed-averaged probabilities, full test set. $\\Delta$AUC is "
        "the first model minus the second. Intervals (95\\%) and $p$-values come from a pigeonhole "
        "bootstrap over source and target nodes (1000 draws); $p$ is Holm-adjusted within a family. "
        "Family A comprises LagBoost against every other model of Table~\\ref{tab:fresh} on every "
        "dataset; the strongest competitors are shown. Family B comprises the 24 comparisons shown. "
        "Averaging predictions over seeds can raise the AUC of a model, so the differences can be "
        "smaller than those between the seed means in Table~\\ref{tab:fresh}, by up to about 0.006 "
        "for the models shown.",
        "tab:tests", "lrrrr", lines).replace(r"\small", r"\scriptsize\setlength{\tabcolsep}{2.5pt}")


def _macro_token(s: str) -> str:
    s = re.sub(r"\d", lambda m: DIGIT_WORD[m.group()], s)
    return re.sub(r"[^A-Za-z]", "", s)


def numbers_tex(lookup: dict) -> str:
    macros: dict = {}
    entries = []
    for (ds, st, model, metric), (mean, _, _) in lookup.items():
        if metric != "auc" or ds not in DS_MACRO or st not in REGIME_MACRO:
            continue
        if not math.isfinite(mean):
            continue
        name = f"auc{_macro_token(model)}{DS_MACRO[ds]}{REGIME_MACRO[st]}"
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"macro name {name!r} is not letters only")
        entries.append((name, mean, (ds, st, model)))
    entries.sort()
    for name, mean, src in entries:
        if name in macros:
            raise ValueError(f"macro name collision: {name} for {macros[name]} and {src}")
        macros[name] = src
    lines = ["% Mean test AUC over seeds (3 decimals), written by lsp.paper.",
             "% Names: auc + model (letters only) + dataset + delay regime."]
    for name, mean, _ in entries:
        lines.append(rf"\newcommand{{\{name}}}{{{mean:.3f}}}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _csv_frame(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def build_all(lag_dirs: list, stream_dir: str, datasets: list, n_boot: int, boot_seed: int,
              loader=None):
    """Load everything and return the frames and LaTeX strings (no files written)."""
    loader = loader or load_dataset
    sources = [load_source(p, lag=True) for p in lag_dirs if Path(p).is_dir()]
    for p in lag_dirs:
        if not Path(p).is_dir():
            LOG.warning("lag directory %s does not exist; skipped", p)
    if Path(stream_dir).is_dir():
        sources.append(load_source(stream_dir, lag=False))
    tests: dict = {}
    for ds in datasets:
        try:
            df, n_nodes = loader(ds)
        except Exception as exc:  # a dataset that cannot be loaded shows as "--"
            LOG.warning("dataset %s could not be loaded (%s); its cells show --", ds, exc)
            continue
        tests[ds] = build_testset(ds, df, n_nodes)
    for key, n, d in source_agreement(sources, tests):
        level = logging.WARNING if d > 1e-6 else logging.INFO
        LOG.log(level, "sources agree on %s: %d common seeds, max |dAUC| = %.2e", key, n, d)
    cache: dict = {}
    full = seed_table(sources, tests, lag_only=False, cache=cache)
    lag = seed_table(sources, tests, lag_only=True, cache=cache)
    long, summary, lookup = summarise(full)
    _, _, lag_lookup = summarise(lag)
    auc_lag = _auc_map(lag)
    gaps = (full.assign(gap=(full["auc"] - full["auc_recomputed"]).abs())
            .groupby(["dataset", "state", "model"])["gap"].max())
    gaps = {k: float(v) for k, v in gaps.items() if np.isfinite(v)}
    tests_df = paired_tests(sources, tests, datasets, n_boot, boot_seed, gaps)
    decomp = decomposition(lookup, datasets)
    cold = coldstart(sources, tests, datasets)
    tex = {
        "fresh.tex": fresh_tex(lookup),
        "delay.tex": delay_tex(lag_lookup),
        "metrics_fresh.tex": metrics_fresh_tex(lookup),
        "ablation.tex": ablation_tex(auc_lag),
        "unseen.tex": unseen_tex(lag_lookup, auc_lag),
        "tests.tex": tests_tex(tests_df),
    }
    return {"long": long, "summary": summary, "lookup": lookup, "tests": tests_df,
            "decomp": decomp, "coldstart": cold, "tex": tex, "numbers": numbers_tex(lookup),
            "sources": [s.name for s in sources], "tests_loaded": sorted(tests)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Paper tables, macros and CSVs from saved predictions.")
    p.add_argument("--lag", nargs="*", default=[], metavar="DIR",
                   help="lsp.lag run directories (preds/ and results.csv), in priority order")
    p.add_argument("--stream", default="results/stream",
                   help="lsp.run_stream output directory (delay-0 source)")
    p.add_argument("--out", default="paper/tables", help="directory for the LaTeX tables")
    p.add_argument("--csv", default="results/lag", help="directory for the CSV outputs")
    p.add_argument("--numbers", default="paper/numbers.tex", help="file for the AUC macros")
    p.add_argument("--datasets", default=",".join(DATASETS), help="comma-separated datasets")
    p.add_argument("--boot", type=int, default=N_BOOT, help="cluster bootstrap draws")
    p.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if not args.lag:
        LOG.warning("no --lag directories given: only the delay-0 table can be filled")
    res = build_all(args.lag, args.stream, datasets, args.boot, args.boot_seed)
    out = Path(args.out)
    csv = Path(args.csv)
    out.mkdir(parents=True, exist_ok=True)
    _csv_frame(res["long"], csv / "metrics.csv")
    _csv_frame(res["summary"], csv / "metrics_summary.csv")
    _csv_frame(res["tests"], csv / "tests.csv")
    _csv_frame(res["decomp"], csv / "decomp.csv")
    _csv_frame(res["coldstart"], csv / "coldstart.csv")
    for name, text in res["tex"].items():
        (out / name).write_text(text, encoding="utf-8")
    numbers = Path(args.numbers)
    numbers.parent.mkdir(parents=True, exist_ok=True)
    numbers.write_text(res["numbers"], encoding="utf-8")
    LOG.info("sources: %s", ", ".join(res["sources"]) or "none")
    LOG.info("datasets with test sets: %s", ", ".join(res["tests_loaded"]) or "none")
    LOG.info("wrote %s, %s, %s, %s, %s and %d .tex files to %s; macros to %s",
             csv / "metrics.csv", csv / "metrics_summary.csv", csv / "tests.csv",
             csv / "decomp.csv", csv / "coldstart.csv", len(res["tex"]), out, numbers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
