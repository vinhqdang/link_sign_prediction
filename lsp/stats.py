"""Statistics for the streaming protocol (``lsp.run_stream``).

    python -m lsp.stats --dir results/stream --out results/stream/stats.md

Inputs in ``--dir``: ``results.csv`` (one row per dataset, model, seed, subset and state) and
``preds/`` (written by ``lsp.run_stream --save-preds``: ``<dataset>_<state>_<model>_s<seed>.npz``
with test probabilities ``p`` and ``<dataset>_<state>_y.npz`` with labels and subset masks).

Outputs: ``--out`` (markdown tables), the same path with suffix ``.csv`` (long table),
and ``cd_stream.png`` (critical-difference diagram) in ``--dir``.

What is computed, per dataset x state x subset:

* descriptive: mean and std over seeds of AUC, macro-F1 and F1 (neg) from ``results.csv``;
* 95% bootstrap CI of the AUC of the seed-averaged probabilities (``n_boot`` resamples of the
  test events; the same resample is used for every model in a cell, so differences are paired);
* paired comparison of every model against a reference (``STEM-const`` by default, and
  ``STEM-full``): difference of AUC on seed-averaged probabilities (model minus reference)
  with a paired bootstrap 95% CI, two-sided DeLong p-value (Sun and Xu 2014, fast placement
  form), Holm correction across the baselines of the same reference, and a Wilcoxon
  signed-rank test over seeds (only when both models vary across seeds);
* Friedman test on the (dataset, stream, all) cells with average ranks and a Nemenyi critical
  difference, drawn as a critical-difference diagram.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.stats import rankdata

LOG = logging.getLogger("lsp.stats")

N_BOOT = 1000
BOOT_SEED = 20260101
REFERENCES = ["STEM-const", "STEM-full"]
SUBSETS = ["all", "inductive", "new_pair"]
MODEL_ORDER = ["Majority", "SignedEdgeBank", "SignedEdgeBank+Rev", "Optimism", "Reputation",
               "OptRep", "DecayedBalance", "DecayedStatus", "STEM-const", "STEM", "STEM-full",
               "STEM-N", "leskovec-static", "sgcn-static", "leskovec-refit", "status-refit",
               "TGN", "DyGFormer", "SignDyG-reimpl", "SignDyG-reimpl-noPW",
               "SEMBA", "SEMBA-orig", "SEMBA-orig-noleak", "IDP-DSN", "PolarDSN"]
_PRED_RE = re.compile(r"^(?P<ds>.+?)_(?P<st>stream|frozen)_(?P<model>.+)_s(?P<seed>\d+)\.npz$")


# ---------------------------------------------------------------------------
# AUC, DeLong (fast and slow reference)
# ---------------------------------------------------------------------------

def auc_from_scores(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC by the Mann-Whitney rank statistic (ties get average ranks)."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _placements(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Structural components of one score: V10 (per positive) and V01 (per negative).

    V10[i] = mean_j psi(x_i, y_j) and V01[j] = mean_i psi(x_i, y_j), with psi = 1 if x > y,
    1/2 if x == y and 0 otherwise. Computed by binary search on sorted scores.
    """
    m, n = pos.size, neg.size
    sn = np.sort(neg)
    lo = np.searchsorted(sn, pos, side="left")
    hi = np.searchsorted(sn, pos, side="right")
    v10 = (lo + 0.5 * (hi - lo)) / n
    sp = np.sort(pos)
    lo2 = np.searchsorted(sp, neg, side="left")
    hi2 = np.searchsorted(sp, neg, side="right")
    v01 = ((m - hi2) + 0.5 * (hi2 - lo2)) / m
    return v10.astype(np.float64), v01.astype(np.float64)


def delong_cov(y: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AUCs and their covariance matrix for k correlated scores on the same labels (DeLong).

    ``P`` is (n, k). Returns ``auc`` (k,) and ``S`` (k, k) with
    S = S10 / m + S01 / n, S10 and S01 the sample covariances of the structural components.
    """
    y = np.asarray(y).astype(bool)
    P = np.asarray(P, dtype=np.float64)
    if P.ndim == 1:
        P = P[:, None]
    pos, neg = P[y], P[~y]
    m, n, k = pos.shape[0], neg.shape[0], P.shape[1]
    if m < 2 or n < 2:
        return np.full(k, np.nan), np.full((k, k), np.nan)
    V10 = np.empty((m, k))
    V01 = np.empty((n, k))
    for r in range(k):
        V10[:, r], V01[:, r] = _placements(pos[:, r], neg[:, r])
    auc = V10.mean(axis=0)
    S10 = np.atleast_2d(np.cov(V10, rowvar=False, ddof=1))
    S01 = np.atleast_2d(np.cov(V01, rowvar=False, ddof=1))
    return auc, S10 / m + S01 / n


def delong_cov_slow(y: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference implementation of ``delong_cov`` with explicit double loops (O(mn)).

    Used by the unit tests to check the fast version; not used in the pipeline.
    """
    y = np.asarray(y).astype(bool)
    P = np.asarray(P, dtype=np.float64)
    if P.ndim == 1:
        P = P[:, None]
    pos_idx = np.flatnonzero(y)
    neg_idx = np.flatnonzero(~y)
    m, n, k = len(pos_idx), len(neg_idx), P.shape[1]
    V10 = np.zeros((m, k))
    V01 = np.zeros((n, k))
    for i, a in enumerate(pos_idx):
        for j, b in enumerate(neg_idx):
            for r in range(k):
                x, z = P[a, r], P[b, r]
                psi = 1.0 if x > z else (0.5 if x == z else 0.0)
                V10[i, r] += psi / n
                V01[j, r] += psi / m
    auc = V10.mean(axis=0)
    S10 = np.zeros((k, k))
    S01 = np.zeros((k, k))
    for r in range(k):
        for s in range(k):
            S10[r, s] = np.sum((V10[:, r] - auc[r]) * (V10[:, s] - auc[s])) / (m - 1)
            S01[r, s] = np.sum((V01[:, r] - V01[:, r].mean()) * (V01[:, s] - V01[:, s].mean())) / (n - 1)
    return auc, S10 / m + S01 / n


def delong_p(auc: np.ndarray, S: np.ndarray, a: int, b: int) -> float:
    """Two-sided DeLong p-value for AUC[a] - AUC[b] from the covariance matrix ``S``."""
    var = S[a, a] + S[b, b] - 2.0 * S[a, b]
    diff = auc[a] - auc[b]
    if not np.isfinite(var):
        return float("nan")
    if var <= 1e-15:
        return 1.0 if abs(diff) < 1e-12 else float("nan")
    z = diff / math.sqrt(var)
    return float(2.0 * sps.norm.sf(abs(z)))


# ---------------------------------------------------------------------------
# Bootstrap, multiple comparisons, seed-level tests
# ---------------------------------------------------------------------------

def bootstrap_auc(y: np.ndarray, P: np.ndarray, n_boot: int = N_BOOT,
                  seed: int = BOOT_SEED) -> np.ndarray:
    """AUC of each column of ``P`` on ``n_boot`` resamples of the rows (with replacement).

    The resample indices are drawn once per replicate and shared by all columns, so
    differences between columns are paired. Degenerate resamples (one class) give NaN.
    """
    y = np.asarray(y).astype(bool)
    P = np.asarray(P, dtype=np.float64)
    if P.ndim == 1:
        P = P[:, None]
    rng = np.random.default_rng(seed)
    n, k = y.size, P.shape[1]
    out = np.full((n_boot, k), np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        n1 = int(yb.sum())
        if n1 == 0 or n1 == n:
            continue
        for r in range(k):
            out[b, r] = auc_from_scores(yb, P[idx, r])
    return out


def ci95(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def holm(p) -> np.ndarray:
    """Holm step-down adjustment; NaN entries are left out of the family and stay NaN."""
    p = np.asarray(p, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if ok.size == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    m = order.size
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        out[idx] = running
    return out


def seed_wilcoxon(a: dict, b: dict) -> float:
    """Two-sided Wilcoxon signed-rank test of per-seed AUCs, paired by seed.

    NaN unless both models vary across seeds (otherwise the test is not meaningful).
    """
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return float("nan")
    x = np.array([a[s] for s in common], dtype=np.float64)
    z = np.array([b[s] for s in common], dtype=np.float64)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(z))):
        return float("nan")
    if np.ptp(x) == 0 or np.ptp(z) == 0:
        return float("nan")
    d = x - z
    if np.all(d == 0):
        return float("nan")
    return float(sps.wilcoxon(x, z).pvalue)


def friedman_nemenyi(M: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Friedman test over blocks (rows, here datasets) and treatments (columns, models).

    Higher AUC is better (rank 1). Ties get average ranks. Returns the statistic, p-value,
    Iman-Davenport F and its p-value, average ranks, and the Nemenyi critical difference.
    """
    M = M.dropna(axis=1)
    N, k = M.shape
    if N < 2 or k < 3:
        return {"N": N, "k": k, "error": "need at least 2 blocks and 3 treatments"}
    R = np.vstack([rankdata(-row) for row in M.to_numpy(dtype=np.float64)])
    avg = pd.Series(R.mean(axis=0), index=M.columns)
    chi2, p = sps.friedmanchisquare(*[M[c].to_numpy() for c in M.columns])
    f_id = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) - chi2 > 0 else float("nan")
    p_id = float(sps.f.sf(f_id, k - 1, (k - 1) * (N - 1))) if np.isfinite(f_id) else float("nan")
    q = sps.studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2.0)
    cd = float(q * math.sqrt(k * (k + 1) / (6.0 * N)))
    return {"N": N, "k": k, "chi2": float(chi2), "p": float(p), "F_iman": float(f_id),
            "p_iman": p_id, "avg_rank": avg.sort_values(), "cd": cd, "alpha": alpha,
            "blocks": list(M.index)}


def plot_cd(avg_rank: pd.Series, cd: float, path: Path, title: str) -> None:
    """Critical-difference diagram (Demsar 2006 style): cliques within CD are joined."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranks = avg_rank.sort_values()
    names = list(ranks.index)
    vals = ranks.to_numpy()
    k = len(names)
    half = (k + 1) // 2
    height = 1.0 + 0.32 * half + 0.3 * 3
    fig, ax = plt.subplots(figsize=(10, height))
    lo_x, hi_x = 0.5, k + 0.5
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(-(0.6 + 0.3 * 3), half + 0.5)
    ax.axis("off")
    ax.hlines(0, 1, k, color="black", lw=1.2)
    for t in range(1, k + 1):
        ax.vlines(t, -0.05, 0.05, color="black", lw=1)
    for t in range(1, k + 1):
        if t == 1 or t == k or t % 2 == 0:
            ax.text(t, 0.12, f"{t}", ha="center", va="bottom", fontsize=8)
    for i, (name, v) in enumerate(zip(names, vals)):
        if i < half:
            y = half - i
            ax.plot([v, v], [0, y - 0.1], color="gray", lw=0.7)
            ax.plot([v, 0.75], [y - 0.1, y - 0.1], color="gray", lw=0.7)
            ax.text(0.7, y - 0.1, f"{name}  {v:.2f}", ha="right", va="center", fontsize=9)
        else:
            y = half - (i - half)
            ax.plot([v, v], [0, y - 0.1], color="gray", lw=0.7)
            ax.plot([v, k + 0.25], [y - 0.1, y - 0.1], color="gray", lw=0.7)
            ax.text(k + 0.3, y - 0.1, f"{v:.2f}  {name}", ha="left", va="center", fontsize=9)
    # cliques: maximal runs of models whose average ranks differ by less than the CD
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(c0 <= i and j <= c1 for c0, c1 in cliques):
            cliques.append((i, j))
    for level, (i, j) in enumerate(cliques):
        yb = -0.25 - 0.22 * level
        ax.plot([vals[i] - 0.03, vals[j] + 0.03], [yb, yb], color="black", lw=3)
    ax.set_title(f"{title}\nCD (Nemenyi, alpha=0.05) = {cd:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_results(path: Path) -> pd.DataFrame:
    res = pd.read_csv(path)
    res["state"] = res["state"].fillna("stream")
    return res


def index_predictions(pred_dir: Path) -> dict:
    """Map (dataset, state, model) to {seed: path} for the saved probability files."""
    index: dict = {}
    if not pred_dir.is_dir():
        return index
    for f in sorted(pred_dir.glob("*.npz")):
        m = _PRED_RE.match(f.name)
        if m is None:
            continue
        key = (m["ds"], m["st"], m["model"])
        index.setdefault(key, {})[int(m["seed"])] = f
    return index


def load_labels(pred_dir: Path, dataset: str, state: str) -> dict | None:
    path = pred_dir / f"{dataset}_{state}_y.npz"
    if not path.exists():
        return None
    z = np.load(path)
    y = z["y"].astype(np.int64)
    masks = {k[2:]: z[k].astype(bool) for k in z.files if k.startswith("m_")}
    return {"y": y, "masks": masks}


def seed_averaged(index: dict, dataset: str, state: str, model: str, n: int):
    files = index.get((dataset, state, model))
    if not files:
        return None, []
    seeds = sorted(files)
    acc = np.zeros(n, dtype=np.float64)
    for s in seeds:
        p = np.load(files[s])["p"].astype(np.float64)
        if p.size != n:
            raise ValueError(f"{files[s]} has {p.size} rows, labels have {n}")
        acc += p
    return acc / len(seeds), seeds


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _mean_std(x: pd.Series) -> tuple[float, float, int]:
    x = x.dropna()
    n = int(x.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    return float(x.mean()), (float(x.std(ddof=1)) if n > 1 else float("nan")), n


def build_tables(res: pd.DataFrame, pred_dir: Path, references: list[str], n_boot: int,
                 boot_seed: int) -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    """Return the long table, per-cell AUC matrices (for the Friedman test) and the
    per-(dataset, state, subset) bootstrap info. Paired rows are one per model and reference."""
    index = index_predictions(pred_dir)
    rows: list[dict] = []
    cells_auc: dict = {}
    for (ds, st, sub), g in res.groupby(["dataset", "state", "subset"]):
        models_here = [m for m in MODEL_ORDER if m in set(g["model"])]
        labels = load_labels(pred_dir, ds, st)
        P = {}
        if labels is not None and sub in labels["masks"]:
            mask = labels["masks"][sub]
            y_sub = labels["y"][mask]
            for m in models_here:
                p_all, seeds = seed_averaged(index, ds, st, m, labels["y"].size)
                if p_all is not None:
                    P[m] = (p_all[mask], seeds)
        else:
            y_sub = None
        boot = None
        auc_avg = {}
        S = None
        if P and y_sub is not None:
            names = list(P)
            Mx = np.column_stack([P[m][0] for m in names])
            boot = bootstrap_auc(y_sub, Mx, n_boot=n_boot, seed=boot_seed)
            auc_vec, S = delong_cov(y_sub, Mx)
            auc_avg = {m: float(auc_vec[i]) for i, m in enumerate(names)}
            boot_col = {m: boot[:, i] for i, m in enumerate(names)}
        else:
            names, boot_col = [], {}
        for m in models_here:
            gm = g[g["model"] == m]
            auc_m, auc_s, n_seeds = _mean_std(gm["auc"])
            f1_m, f1_s, _ = _mean_std(gm["macro_f1"])
            neg_m, neg_s, _ = _mean_std(gm["f1_neg"])
            lo, hi = ci95(boot_col[m]) if m in boot_col else (float("nan"), float("nan"))
            rows.append({"kind": "describe", "dataset": ds, "state": st, "subset": sub,
                         "model": m, "reference": "", "n_seeds": n_seeds,
                         "n_seeds_preds": len(P[m][1]) if m in P else 0,
                         "auc_mean": auc_m, "auc_std": auc_s, "auc_seedavg": auc_avg.get(m, float("nan")),
                         "auc_ci_lo": lo, "auc_ci_hi": hi,
                         "macro_f1_mean": f1_m, "macro_f1_std": f1_s,
                         "f1_neg_mean": neg_m, "f1_neg_std": neg_s})
        if S is not None:
            cells_auc[(ds, st, sub)] = {"names": names, "auc": auc_avg, "S": S}
        for ref in references:
            if ref not in P:
                continue
            others = [m for m in names if m != ref]
            ri = names.index(ref)
            auc_vec = np.array([auc_avg[m] for m in names])
            ps = [delong_p(auc_vec, S, names.index(m), ri) for m in others]
            p_holm = holm(ps)
            block_start = len(rows)
            for m, p_d, p_h in zip(others, ps, p_holm):
                gm = g[g["model"] == m]
                gr = g[g["model"] == ref]
                a = dict(zip(gm["seed"], gm["auc"]))
                b = dict(zip(gr["seed"], gr["auc"]))
                lo, hi = ci95(boot_col[m] - boot_col[ref])
                rows.append({"kind": "paired", "dataset": ds, "state": st, "subset": sub,
                             "model": m, "reference": ref, "n_seeds": len(a),
                             "n_seeds_preds": len(P[m][1]),
                             "auc_mean": np.nan, "auc_std": np.nan,
                             "auc_seedavg": auc_avg[m],
                             "delta_auc": auc_avg[m] - auc_avg[ref],
                             "delta_ci_lo": lo, "delta_ci_hi": hi,
                             "delong_p": p_d, "delong_p_holm": p_h,
                             "wilcoxon_p_seeds": seed_wilcoxon(a, b)})
            # Holm over the Wilcoxon p-values of the same family (this reference, this cell)
            block = rows[block_start:]
            for r, ph in zip(block, holm([r["wilcoxon_p_seeds"] for r in block])):
                r["wilcoxon_p_holm"] = ph
    long = pd.DataFrame(rows)
    return long, cells_auc, index


def friedman_section(res: pd.DataFrame, datasets: list[str]) -> dict | None:
    sub = res[(res["state"] == "stream") & (res["subset"] == "all")]
    sub = sub[sub["dataset"].isin(datasets)]
    if sub.empty:
        return None
    M = sub.groupby(["dataset", "model"])["auc"].mean().unstack("model")
    M = M.loc[[d for d in datasets if d in M.index]]
    return friedman_nemenyi(M)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _f(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def _p(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    if x < 0.001:
        return "<0.001"
    return f"{x:.3f}"


def _pm(m, s, n) -> str:
    if n < 2 or not np.isfinite(s):
        return f"{_f(m)} ± –" if np.isfinite(m) else "n/a"
    return f"{m:.3f} ± {s:.3f}"


def write_markdown(path: Path, long: pd.DataFrame, friedman: dict | None, references: list[str],
                   n_boot: int, boot_seed: int, plot_name: str | None) -> None:
    L = ["# Streaming protocol: statistics (lsp.stats)", ""]
    L += [
        f"- Test subsets: all, inductive, new_pair (omitted where equal to all). States: stream, frozen.",
        f"- AUC mean ± std: over seeds (results.csv). AUC 95% CI: bootstrap of the test events "
        f"({n_boot} resamples, RNG seed {boot_seed}) on seed-averaged probabilities. "
        "Seed-averaged AUC can differ slightly from the seed mean.",
        "- ΔAUC = AUC(model) − AUC(reference) on seed-averaged probabilities, with a paired "
        "bootstrap 95% CI (same resamples for both). Positive ΔAUC: the model ranks test events "
        "better than the reference.",
        "- DeLong p: two-sided, Sun and Xu (2014) fast form, on seed-averaged probabilities. "
        "Holm: adjusted across the baselines compared with the same reference in the same "
        "dataset × state × subset. n/a for constant predictors with an undefined variance.",
        "- Wilcoxon p (seeds): two-sided signed-rank over paired seeds; n/a unless both models vary "
        "across seeds. With 10 seeds the smallest attainable two-sided p is 0.002.",
        "- Seed-averaged probabilities use the seeds that have saved predictions; the last column "
        "of the paired table gives the seed counts (metrics / predictions). A mismatch between "
        "model and reference is a deviation.",
        "",
    ]
    desc = long[long["kind"] == "describe"].copy()
    L += ["## 1. Descriptive: mean ± std over seeds, and AUC 95% CI", "",
          "| dataset | state | subset | model | seeds | AUC | AUC 95% CI | macro-F1 | F1 (neg) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in desc.iterrows():
        ci = (f"[{_f(r['auc_ci_lo'])}, {_f(r['auc_ci_hi'])}]"
              if np.isfinite(r["auc_ci_lo"]) else "n/a")
        L.append(f"| {r['dataset']} | {r['state']} | {r['subset']} | {r['model']} | "
                 f"{int(r['n_seeds'])} | {_pm(r['auc_mean'], r['auc_std'], r['n_seeds'])} | {ci} | "
                 f"{_pm(r['macro_f1_mean'], r['macro_f1_std'], r['n_seeds'])} | "
                 f"{_pm(r['f1_neg_mean'], r['f1_neg_std'], r['n_seeds'])} |")
    L.append("")
    for ref in references:
        pr = long[(long["kind"] == "paired") & (long["reference"] == ref)].copy()
        L += [f"## 2{'a' if ref == references[0] else 'b'}. Paired comparison vs {ref}", "",
              "ΔAUC = AUC(model) − AUC(" + ref + "). DeLong p and Holm on seed-averaged probabilities; "
              "Wilcoxon over seeds.", "",
              "| dataset | state | subset | model | ΔAUC [95% CI] | DeLong p | Holm p | "
              "Wilcoxon p (seeds) | Holm (Wilcoxon) | seeds (metrics / preds) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in pr.iterrows():
            L.append(f"| {r['dataset']} | {r['state']} | {r['subset']} | {r['model']} | "
                     f"{_f(r['delta_auc'])} [{_f(r['delta_ci_lo'])}, {_f(r['delta_ci_hi'])}] | "
                     f"{_p(r['delong_p'])} | {_p(r['delong_p_holm'])} | "
                     f"{_p(r['wilcoxon_p_seeds'])} | {_p(r['wilcoxon_p_holm'])} | "
                     f"{int(r['n_seeds'])} / {int(r['n_seeds_preds'])} |")
        L.append("")
    L += ["## 3. Friedman test and average ranks (dataset cells, state stream, subset all)", ""]
    if friedman is None or "error" in friedman:
        L += ["Not run: " + (friedman.get("error", "no cells") if friedman else "no cells"), ""]
    else:
        L += [f"Blocks N = {friedman['N']} ({', '.join(friedman['blocks'])}), "
              f"treatments k = {friedman['k']} (models present in every block).", "",
              f"- Friedman χ²({friedman['k'] - 1}) = {friedman['chi2']:.2f}, p = {_p(friedman['p'])}",
              f"- Iman–Davenport F({friedman['k'] - 1}, {(friedman['k'] - 1) * (friedman['N'] - 1)}) = "
              f"{_f(friedman['F_iman'], 2)}, p = {_p(friedman['p_iman'])}",
              f"- Nemenyi critical difference (alpha = {friedman['alpha']}): CD = {friedman['cd']:.2f} "
              "ranks.",
              "- With N = 4 blocks the χ² approximation is weak; the Iman–Davenport F is the more "
              "reliable of the two. Interpret with care.", "",
              "| model | average rank |", "|---|---|"]
        for m, v in friedman["avg_rank"].items():
            L.append(f"| {m} | {v:.2f} |")
        L.append("")
        if plot_name:
            L += [f"Critical-difference diagram: `{plot_name}`.", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Statistics for the streaming protocol.")
    p.add_argument("--dir", default="results/stream", help="directory with results.csv and preds/")
    p.add_argument("--out", default="results/stream/stats.md", help="markdown output")
    p.add_argument("--references", default=",".join(REFERENCES),
                   help="comma-separated reference models for the paired tests")
    p.add_argument("--boot", type=int, default=N_BOOT, help="bootstrap resamples")
    p.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    args = p.parse_args(argv)
    d = Path(args.dir)
    out = Path(args.out)
    refs = [r.strip() for r in args.references.split(",") if r.strip()]
    res = load_results(d / "results.csv")
    pred_dir = d / "preds"
    long, cells, _ = build_tables(res, pred_dir, refs, args.boot, args.boot_seed)
    datasets = sorted(res["dataset"].unique())
    fr = friedman_section(res, datasets)
    plot_name = None
    if fr is not None and "error" not in fr:
        plot_path = d / "cd_stream.png"
        plot_cd(fr["avg_rank"], fr["cd"], plot_path,
                "Average AUC rank, stream state, subset all (Friedman + Nemenyi)")
        plot_name = plot_path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(out, long, fr, refs, args.boot, args.boot_seed, plot_name)
    long.to_csv(out.with_suffix(".csv"), index=False)
    LOG.info("wrote %s, %s%s", out, out.with_suffix(".csv"),
             f", {d / 'cd_stream.png'}" if plot_name else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
