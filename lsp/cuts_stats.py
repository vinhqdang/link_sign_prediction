"""Statistics across chronological cuts (``lsp.cuts``): ``results/cuts/cuts_stats.md``.

    python -m lsp.cuts_stats --dir results/cuts --out results/cuts/cuts_stats.md

Inputs in ``--dir``: ``results.csv`` (state stream, subset all, seed 0) and ``preds/`` with the
test probabilities of every cut (``<ds>_stream[_<tag>]_<model>_s0.npz``, labels in
``<ds>_stream[_<tag>]_y.npz``).

The statistics use the four cuts with validation 0.10 and a test window of 0.10 (train
fraction 0.50, 0.60, 0.70, 0.80). The standard 0.70/0.15 cut (test = rest of the stream) is
shown in the cut table only. Per dataset and model:

* mean ± std of test AUC over the four cuts (std with ddof = 1);
* paired comparison with STEM-const and with STEM-full over the cuts: mean ΔAUC (model minus
  reference), number of cuts where the model's AUC is higher (wins / cuts with a difference),
  and a two-sided exact sign test on the cut-wise differences (ties dropped). With four cuts
  the smallest attainable two-sided sign-test p is 0.125; the pooled test over all
  dataset × cut blocks is also reported;
* per-cut DeLong p (``lsp.stats.delong_p``, Sun and Xu fast form) for STEM-full against the
  best non-STEM model in that cut (highest test AUC among models whose name does not start
  with STEM), with Holm adjustment over the 16 comparisons;
* Friedman test over the dataset × cut blocks (N = 16) for the models present in all blocks,
  with average ranks, the Iman–Davenport F and a Nemenyi critical difference (alpha = 0.05),
  drawn as ``cd_cuts.png``.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from .cuts import CUTS
from .run_stream import DEFAULT_CUT_LABEL, cut_label, cut_tag
from .stats import MODEL_ORDER, auc_from_scores, delong_cov, delong_p, friedman_nemenyi, holm, plot_cd

LOG = logging.getLogger("lsp.cuts_stats")

STANDARD = cut_label(*CUTS[0])
STAT_CUTS = [cut_label(*c) for c in CUTS[1:]]
TAG = {cut_label(*c): cut_tag(*c) for c in CUTS}
REFS = ["STEM-const", "STEM-full"]
_PRED_RE = re.compile(r"^(?P<ds>.+?)_stream(?:_(?P<tag>cut[0-9a-z]+))?_(?P<model>.+)_s(?P<seed>\d+)\.npz$")


def _fmt(x, nd: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _pval(x) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _pm(m: float, s: float, n: int) -> str:
    if n < 2 or not np.isfinite(s):
        return f"{_fmt(m)} ± –" if np.isfinite(m) else "n/a"
    return f"{m:.3f} ± {s:.3f}"


class Cuts:
    """Results and test predictions of one cut sweep."""

    def __init__(self, directory: Path):
        self.dir = directory
        res = pd.read_csv(directory / "results.csv")
        res["state"] = res["state"].fillna("stream")
        res["cut"] = res["cut"].fillna(DEFAULT_CUT_LABEL)
        res = res[(res["state"] == "stream") & (res["subset"] == "all") & (res["seed"] == 0)]
        res = res[res["cut"].isin([STANDARD] + STAT_CUTS)]
        dup = res.duplicated(["dataset", "cut", "model"])
        if dup.any():
            raise ValueError(f"duplicate results rows: {res.loc[dup, ['dataset', 'cut', 'model']]}")
        self.res = res
        self.auc_tab = res.set_index(["dataset", "cut", "model"])["auc"]
        self.n_test = res.set_index(["dataset", "cut"])["n"].groupby(level=[0, 1]).first()
        self.datasets = sorted(res["dataset"].unique())
        models = set(res["model"])
        self.models = [m for m in MODEL_ORDER if m in models] + sorted(models - set(MODEL_ORDER))
        self.pred_index: dict = {}
        for f in sorted((directory / "preds").glob("*.npz")) if (directory / "preds").is_dir() else []:
            m = _PRED_RE.match(f.name)
            if m and int(m["seed"]) == 0:
                self.pred_index[(m["ds"], m["tag"] or "", m["model"])] = f
        self._labels: dict = {}

    def auc(self, ds: str, cut: str, model: str) -> float:
        try:
            return float(self.auc_tab.loc[(ds, cut, model)])
        except KeyError:
            return float("nan")

    def preds(self, ds: str, cut: str) -> tuple[np.ndarray, dict]:
        """Labels and {model: test probabilities} of one dataset and cut."""
        tag = TAG[cut]
        infix = f"_{tag}" if tag else ""
        key = (ds, cut)
        if key not in self._labels:
            z = np.load(self.dir / "preds" / f"{ds}_stream{infix}_y.npz")
            self._labels[key] = z["y"].astype(np.int64)
        y = self._labels[key]
        P = {}
        for (d, t, m), f in self.pred_index.items():
            if d == ds and t == tag:
                P[m] = np.load(f)["p"].astype(np.float64)
        return y, P


def paired_table(C: Cuts, ref: str) -> list[dict]:
    rows = []
    blocks_all = [(ds, c) for ds in C.datasets for c in STAT_CUTS]
    for scope in C.datasets + ["pooled"]:
        blocks = blocks_all if scope == "pooled" else [b for b in blocks_all if b[0] == scope]
        for m in C.models:
            if m == ref:
                continue
            d = np.array([C.auc(ds, c, m) - C.auc(ds, c, ref) for ds, c in blocks], dtype=float)
            d = d[np.isfinite(d)]
            if d.size == 0:
                continue
            wins = int((d > 0).sum())
            losses = int((d < 0).sum())
            n_diff = wins + losses
            p_sign = float(sps.binomtest(wins, n_diff, 0.5).pvalue) if n_diff else float("nan")
            rows.append({"ref": ref, "scope": scope, "model": m, "cuts": int(d.size),
                         "mean_delta": float(d.mean()), "wins": wins, "n_diff": n_diff,
                         "sign_p": p_sign})
    return rows


def per_cut_delong(C: Cuts) -> list[dict]:
    rows = []
    for ds in C.datasets:
        for cut in STAT_CUTS:
            y, P = C.preds(ds, cut)
            if "STEM-full" not in P:
                rows.append({"dataset": ds, "cut": cut, "error": "no STEM-full predictions"})
                continue
            cands = [m for m in P if not m.startswith("STEM") and np.isfinite(C.auc(ds, cut, m))]
            if not cands:
                rows.append({"dataset": ds, "cut": cut, "error": "no non-STEM model"})
                continue
            best = max(cands, key=lambda m: C.auc(ds, cut, m))
            auc_vec, S = delong_cov(y, np.column_stack([P["STEM-full"], P[best]]))
            rows.append({"dataset": ds, "cut": cut, "baseline": best,
                         "auc_full": C.auc(ds, cut, "STEM-full"), "auc_base": C.auc(ds, cut, best),
                         "delta": C.auc(ds, cut, "STEM-full") - C.auc(ds, cut, best),
                         "delong_p": delong_p(auc_vec, S, 0, 1),
                         "auc_check": float(auc_from_scores(y, P["STEM-full"]))
                         - C.auc(ds, cut, "STEM-full")})
    ok = [i for i, r in enumerate(rows) if "delong_p" in r]
    adj = holm([rows[i]["delong_p"] for i in ok])
    for i, a in zip(ok, adj):
        rows[i]["holm_p"] = float(a)
    return rows


def write_report(C: Cuts, paired: dict, delong_rows: list[dict], fr: dict | None,
                 plot_name: str | None, out: Path) -> None:
    L = ["# Chronological cuts: statistics (lsp.cuts_stats)", ""]
    L += [
        "- Protocol: streaming state (`--state stream`), seed 0 (one run per model), subset "
        "`all`, grid `small`, threshold on validation (macro-F1); AUC is threshold-free.",
        f"- Cuts used in the statistics: train fraction 0.50, 0.60, 0.70, 0.80 with validation 0.10 "
        "and a test window of the next 0.10 of the stream. The standard cut 0.70/0.15 "
        "(test = rest of the stream) is shown in the cut table only.",
        "- Four cuts per dataset: the sign test cannot reach p < 0.125 for one dataset; the pooled "
        "test over the 16 dataset × cut blocks is reported as well.",
        "- Models with no AUC in a block are left out of that block's comparisons.",
        "",
    ]
    # 1. cut table
    L += ["## 1. Test AUC by dataset, model and cut", "",
          "| dataset | model | " + " | ".join(
              [f"{STANDARD} (std)"] + [c for c in STAT_CUTS]) + " | mean ± std (4 cuts) |",
          "|---|---|" + "---|" * (len(STAT_CUTS) + 2)]
    for ds in C.datasets:
        for m in C.models:
            cells = [C.auc(ds, c, m) for c in [STANDARD] + STAT_CUTS]
            vals = np.array(cells[1:], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                ms = (float("nan"), float("nan"), 0)
            else:
                ms = (float(vals.mean()), float(vals.std(ddof=1)) if vals.size > 1 else float("nan"),
                      int(vals.size))
            L.append(f"| {ds} | {m} | " + " | ".join(_fmt(x) for x in cells) + " | "
                     f"{_pm(*ms)} |")
    L += ["", "Test sizes (rows of the test window, subset all):", "",
          "| dataset | " + " | ".join([STANDARD] + STAT_CUTS) + " |", "|---|" + "---|" * 5]
    for ds in C.datasets:
        L.append(f"| {ds} | " + " | ".join(
            str(int(C.n_test.get((ds, c), 0))) for c in [STANDARD] + STAT_CUTS) + " |")
    L.append("")
    # 2. paired comparisons
    for ref in REFS:
        rows = paired[ref]
        L += [f"## 2{'a' if ref == REFS[0] else 'b'}. Paired across cuts vs {ref}", "",
              f"ΔAUC = AUC(model) − AUC({ref}) per cut, averaged over the cuts. wins = cuts where "
              "the model's AUC is higher, out of the cuts with a difference. Sign test: two-sided "
              "exact binomial on wins vs losses (ties dropped). `pooled` = all 16 blocks.", "",
              "| scope | model | cuts | mean ΔAUC | wins | sign-test p |",
              "|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['scope']} | {r['model']} | {r['cuts']} | {_fmt(r['mean_delta'])} | "
                     f"{r['wins']}/{r['n_diff']} | {_pval(r['sign_p'])} |")
        L.append("")
    # 3. per-cut DeLong
    L += ["## 3. Per-cut DeLong: STEM-full vs the best non-STEM baseline in that cut", "",
          "Baseline = highest test AUC among models not named STEM*, in that cut. Two-sided DeLong "
          "p on the test predictions; Holm over the 16 comparisons. `AUC check` = AUC from the "
          "saved predictions minus the AUC in results.csv; it is 0 up to the float32 rounding of "
          "the saved probabilities (about 1e-5 at most).", "",
          "| dataset | cut | baseline | AUC STEM-full | AUC baseline | ΔAUC | DeLong p | Holm p | AUC check |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in delong_rows:
        if "error" in r:
            L.append(f"| {r['dataset']} | {r['cut']} | {r['error']} | | | | | | |")
            continue
        L.append(f"| {r['dataset']} | {r['cut']} | {r['baseline']} | {_fmt(r['auc_full'])} | "
                 f"{_fmt(r['auc_base'])} | {_fmt(r['delta'])} | {_pval(r['delong_p'])} | "
                 f"{_pval(r['holm_p'])} | {r['auc_check']:.1e} |")
    L.append("")
    # 4. Friedman
    L += ["## 4. Friedman test over dataset × cut blocks", ""]
    if fr is None or "error" in fr:
        L += ["Not run: " + (fr.get("error", "no blocks") if fr else "no blocks"), ""]
    else:
        L += [f"Blocks N = {fr['N']} (dataset × cut), treatments k = {fr['k']} (models present in "
              "every block).", "",
              f"- Friedman χ²({fr['k'] - 1}) = {fr['chi2']:.2f}, p = {_pval(fr['p'])}",
              f"- Iman–Davenport F({fr['k'] - 1}, {(fr['k'] - 1) * (fr['N'] - 1)}) = "
              f"{_fmt(fr['F_iman'], 2)}, p = {_pval(fr['p_iman'])}",
              f"- Nemenyi critical difference (alpha = {fr['alpha']}): CD = {fr['cd']:.2f} ranks.",
              "", "| model | average rank |", "|---|---|"]
        for m, v in fr["avg_rank"].items():
            L.append(f"| {m} | {v:.2f} |")
        L.append("")
        if plot_name:
            L += [f"Critical-difference diagram: `{plot_name}`.", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Statistics across chronological cuts.")
    p.add_argument("--dir", default="results/cuts")
    p.add_argument("--out", default="results/cuts/cuts_stats.md")
    args = p.parse_args(argv)
    d = Path(args.dir)
    C = Cuts(d)
    paired = {ref: paired_table(C, ref) for ref in REFS}
    delong_rows = per_cut_delong(C)
    blocks = [(ds, c) for ds in C.datasets for c in STAT_CUTS]
    M = pd.DataFrame({f"{ds}|{c}": {m: C.auc(ds, c, m) for m in C.models} for ds, c in blocks}).T
    fr = friedman_nemenyi(M)
    plot_name = None
    if "error" not in fr:
        plot_name = "cd_cuts.png"
        plot_cd(fr["avg_rank"], fr["cd"], d / plot_name,
                "Average AUC rank over dataset × cut blocks (Friedman + Nemenyi)")
    write_report(C, paired, delong_rows, fr, plot_name, Path(args.out))
    LOG.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
