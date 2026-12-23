"""Tables of the confirmation networks and of the comparisons under long delays.

usage: paper_conf.py RUN_DIR...   (output directories of lsp.lag for the two networks)
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lsp.data import load_dataset  # noqa: E402
from lsp.lag import stream_split  # noqa: E402
from lsp.paper import MODEL_LABEL, _norm_p, cluster_auc_draws, weighted_auc  # noqa: E402

NETS = [("epinions-dated", "Epinions", "Epin"), ("reddit-title", "Reddit titles", "Title")]
STATES = ["delay0", "delay1", "delay7", "delay30", "delay90", "delayfrozen"]
WORD = dict(zip(STATES, ["Zero", "One", "Seven", "Thirty", "Ninety", "Frozen"]))
MODELS = ["leskovec-live", "STEM-full", "STEM-N", "FreshBoost", "LagBoost"]


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def ptext(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def confirmation(dirs):
    res = pd.concat([pd.read_csv(Path(d) / "results.csv") for d in dirs])
    res = res[res["subset"] == "all"]
    stat = res.groupby(["dataset", "state", "model"]).auc.agg(["mean", "std", "count"])
    files = defaultdict(list)
    for d in dirs:
        for f in sorted((Path(d) / "preds").glob("*_s*.npz")):
            m = re.match(r"(.+?)_(delay[^_]+)_(.+)_s(\d+)\.npz", f.name)
            if m:
                files[m.group(1), m.group(2), m.group(3)].append(f)
    tests, mac = [], []
    for ds, _, short in NETS:
        if ds not in set(res["dataset"]):
            continue
        df, _n = load_dataset(ds)
        te = df.iloc[stream_split(df)["c2"]:]
        y = (te["sign"].to_numpy() > 0).astype(int)
        s, t = (pd.factorize(te[c])[0] for c in ("src", "dst"))
        for st in STATES:
            sc = {m: np.mean([np.load(f)["p"].astype(float) for f in files[ds, st, m]], axis=0)
                  for m in MODELS if files[ds, st, m]}
            others = MODELS[:-1] if st == "delay0" else ["FreshBoost"]
            others = [m for m in others if m in sc]
            if "LagBoost" not in sc or not others:
                continue
            for m in sc:  # the stored rows must be the rows of this test part
                assert abs(weighted_auc(y, np.load(files[ds, st, m][0])["p"].astype(float),
                                        np.ones(len(y))) - res[(res.dataset == ds) & (
                                            res.state == st) & (res.model == m)].auc.iloc[0]) < 5e-3
            draws = cluster_auc_draws(y, sc, s, s.max() + 1, codes2=t, n_codes2=t.max() + 1)
            one = np.ones(len(y))
            for m in others:
                diff = weighted_auc(y, sc["LagBoost"], one) - weighted_auc(y, sc[m], one)
                b = draws["LagBoost"] - draws[m]
                lo, hi = np.nanpercentile(b, [2.5, 97.5])
                tests.append(dict(dataset=ds, state=st, model_b=m, diff=diff, ci_lo=lo, ci_hi=hi,
                                  p=_norm_p(diff, float(np.nanstd(b, ddof=1)))))
    T = pd.DataFrame(tests)
    T["holm_p"] = holm(T["p"])
    T.to_csv(ROOT / "results/lag/confirmation_tests.csv", index=False)
    stat.reset_index().to_csv(ROOT / "results/lag/confirmation.csv", index=False)
    L = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\caption{Networks not used in development. Test AUC by observation delay, mean over three "
         r"seeds (one for the degree and triad model). The last rows give the difference on "
         r"seed-averaged predictions with 95\% intervals and $p$-values adjusted by Holm's method "
         rf"over the {len(T)} comparisons made on these networks. Bold: best in each column.}}\label{{tab:conf}}",
         r"\begin{tabular}{lrrrrrr}\toprule",
         r" & \multicolumn{6}{c}{Observation delay (days)}\\\cmidrule(l){2-7}",
         r"Model & 0 & 1 & 7 & 30 & 90 & frozen\\\midrule"]
    for ds, name, short in NETS:
        if ds not in set(res["dataset"]):
            continue
        L.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{name}}}}}\\")
        val = {(st, m): stat["mean"].get((ds, st, m), np.nan) for st in STATES for m in MODELS}
        for m in MODELS:
            cells = []
            for st in STATES:
                v = val[st, m]
                best = np.nanmax([val[st, k] for k in MODELS])
                c = "--" if np.isnan(v) else f"{v:.3f}"
                cells.append(rf"\textbf{{{c}}}" if c == f"{best:.3f}" else c)
                if not np.isnan(v):
                    key = re.sub("[^A-Za-z]", "", m)
                    mac.append(rf"\newcommand{{\conf{key}{short}{WORD[st]}}}{{{v:.3f}}}")
            L.append(f"{MODEL_LABEL[m]} & " + " & ".join(cells) + r"\\")
        q = T[(T.dataset == ds) & (T.model_b == "FreshBoost")].set_index("state")
        g = lambda f: " & ".join(f(q.loc[st]) if st in q.index else "--" for st in STATES)  # noqa: E731
        L.append("LagBoost $-$ FreshBoost & " + g(lambda r: f"${r['diff']:+.3f}$") + r"\\")
        L.append(r"\quad 95\% interval & " + g(
            lambda r: rf"\scriptsize[${r.ci_lo:+.3f}$, ${r.ci_hi:+.3f}$]") + r"\\")
        L.append(r"\quad adjusted $p$ & " + g(lambda r: ptext(r.holm_p)) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table}"]
    (ROOT / "paper/tables/conf.tex").write_text("\n".join(L) + "\n")
    fb = T[(T.model_b == "FreshBoost") & (T.state != "delayfrozen")]
    mac.append(rf"\newcommand{{\confGainMax}}{{{fb['diff'].max():.3f}}}")
    for ds, _, short in NETS:
        if ds in set(res["dataset"]):
            a = stat["mean"]
            drop = a[ds, "delay0", "FreshBoost"] - a[ds, "delay90", "FreshBoost"]
            one = a[ds, "delay0", "FreshBoost"] - a[ds, "delay1", "FreshBoost"]
            mac.append(rf"\newcommand{{\confDrop{short}}}{{{drop:.3f}}}")
            mac.append(rf"\newcommand{{\confDropOne{short}}}{{{one:.3f}}}")
    (ROOT / "paper/numbers_conf.tex").write_text("\n".join(mac) + "\n")
    print(stat["mean"].unstack("state").round(4).to_string())
    print(T.round(4).to_string())


def long_delays():
    t = pd.read_csv(ROOT / "results/lag/tests.csv")
    t = t[(t.family == "D") & t.state.isin(["delay90", "delayfrozen"]) & t["diff"].notna()]
    names = [("bitcoin-alpha", "Alpha"), ("bitcoin-otc", "OTC"), ("wiki-rfa", "Wiki"),
             ("reddit-body", "Reddit")]
    L = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\caption{LagBoost against other models at 90 days and in the frozen regime (family D). "
         r"Difference in AUC on seed-averaged predictions with 95\% intervals; $^{*}$: Holm-adjusted "
         r"$p<0.05$ over the family, which also contains the other four regimes. Negative values "
         r"mean that LagBoost is worse.}\label{tab:long}",
         r"\begin{tabular}{lrrrr}\toprule", " & " + " & ".join(n for _, n in names) + r"\\\midrule"]
    for st, lab in (("delay90", "90 days"), ("delayfrozen", "Frozen")):
        L.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{lab}}}}}\\")
        for m in ["TGN-timely", "DyGFormer", "leskovec-live", "STEM-full", "STEM-N", "LagLogit"]:
            cells = []
            for ds, _ in names:
                r = t[(t.state == st) & (t.model_b == m) & (t.dataset == ds)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                star = "$^{*}$" if r.holm_p < 0.05 else ""
                cells.append(f"${r['diff']:+.3f}$ [${r.ci_lo:+.3f}$, ${r.ci_hi:+.3f}$]{star}")
            L.append(f"{MODEL_LABEL[m]} & " + " & ".join(cells) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table}"]
    (ROOT / "paper/tables/long.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    long_delays()
    if len(sys.argv) > 1:
        confirmation(sys.argv[1:])
