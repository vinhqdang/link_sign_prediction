"""Derived numbers and the loss-decomposition table of the paper.

Reads results/lag/{decomp,coldstart,bursts}.csv (written by lsp.paper and paper_figures.py) and
writes paper/numbers_extra.tex and paper/tables/decomp.tex.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "lag"
DS = {"bitcoin-alpha": "Alpha", "bitcoin-otc": "Otc", "wiki-rfa": "Wiki", "reddit-body": "Reddit"}
LONG = {"bitcoin-alpha": "Bitcoin-Alpha", "bitcoin-otc": "Bitcoin-OTC", "wiki-rfa": "Wiki-RfA",
        "reddit-body": "Reddit"}
RG = {"delay0": "Zero", "delay1": "One", "delay7": "Seven", "delay30": "Thirty",
      "delay90": "Ninety", "delayfrozen": "Frozen"}


def main():
    d, c = pd.read_csv(R / "decomp.csv"), pd.read_csv(R / "coldstart.csv")
    out = []
    # differences in the text are those of the tables with intervals: seed-averaged predictions
    s = pd.read_csv(R / "resampling.csv")
    s = s[s.scheme == "two-way"].set_index(["quantity", "dataset", "state"])["diff"]
    for r in d.itertuples():
        k = DS[r.dataset] + RG[r.regime]
        drop = s.get(("drop", r.dataset, r.regime), 0.0)
        out += [f"\\newcommand{{\\auclagGain{k}}}{{{s['lag-fresh', r.dataset, r.regime]:.3f}}}",
                f"\\newcommand{{\\aucdropFresh{k}}}{{{drop:.3f}}}"]
    for r in c.itertuples():
        k = DS[r.dataset] + RG[r.regime]
        out += [f"\\newcommand{{\\coldDst{k}}}{{{100 * r.share_no_visible_dst:.0f}}}",
                f"\\newcommand{{\\coldSrc{k}}}{{{100 * r.share_no_visible_src:.0f}}}",
                f"\\newcommand{{\\coldBoth{k}}}{{{100 * r.share_neither:.0f}}}"]
    t = pd.read_csv(R / "tests.csv")
    for r in t[(t.family == "A") & (t.model_b == "SignDyG-reimpl")].itertuples():
        out.append(f"\\newcommand{{\\diffASignDyG{DS[r.dataset]}}}{{{r.diff:.3f}}}")
    for r in t[(t.family == "C") & t["diff"].notna()].itertuples():
        k = DS[r.dataset] + RG[r.state]
        q = "sdg" if r.model_a.startswith("SignDyG") else "dyg"
        out += [f"\\newcommand{{\\{q}Diff{k}}}{{${r.diff:+.3f}$}}",
                f"\\newcommand{{\\{q}CI{k}}}{{[${r.ci_lo:+.3f}$, ${r.ci_hi:+.3f}$]}}",
                f"\\newcommand{{\\{q}P{k}}}{{{r.holm_p:.3f}}}"]
        print("C", q, r.dataset, r.state, r.n_seeds_a, r.n_seeds_b, round(r.diff, 4), round(r.ci_lo, 4),
              round(r.ci_hi, 4), round(r.holm_p, 4))
    fd = t[(t.family == "D") & t["diff"].notna()]
    fin, fro = fd[~fd.state.isin(["delay0", "delayfrozen"])], fd[fd.state == "delayfrozen"]
    out += [f"\\newcommand{{\\famDSig}}{{{int(((fin.holm_p < .05) & (fin['diff'] > 0)).sum())}}}",
            f"\\newcommand{{\\famDAll}}{{{len(fin)}}}",
            f"\\newcommand{{\\famDFrozenSig}}{{{int((fro.holm_p < .05).sum())}}}"]
    print("family D", len(fin), "worse and significant:", int(((fd.holm_p < .05) & (fd["diff"] < 0)).sum()),
          fin[fin.holm_p < .05].groupby("state").size().to_dict())
    n = pd.read_csv(ROOT / "results/lag/metrics_summary.csv") if (ROOT / "results/lag/metrics_summary.csv").exists() else None
    q = n[(n.metric == "auc") & (n.model == "TGN-timely") & (n.dataset == "bitcoin-otc") & (n.state == "delay1")]
    out.append(f"\\newcommand{{\\nTGNtimelyOtc}}{{{ {1: 'one seed', 2: 'two seeds', 3: 'three seeds'}[int(q.n_seeds.iloc[0])]}}}")
    r = t[(t.family == "A") & (t.model_b == "DyGFormer") & (t.dataset == "bitcoin-alpha")].iloc[0]
    out.append(f"\\newcommand{{\\pADyGFormerAlpha}}{{adjusted $p={r.holm_p:.3f}$}}")
    # range of the lead over the neural models at delay 0 (the better TGN version on each network)
    a = t[(t.family == "A") & t["diff"].notna()].set_index(["dataset", "model_b"])
    rows = []
    for ds in DS:
        tgn = min((m for m in ("TGN", "TGN-timely") if (ds, m) in a.index), key=lambda m: a.loc[(ds, m), "diff"])
        rows += [a.loc[(ds, m)] for m in (tgn, "DyGFormer", "SignDyG-reimpl",
                                         "SignDyG-reimpl-noPW") if (ds, m) in a.index]
    out += [f"\\newcommand{{\\leadNeuralMin}}{{{min(r['diff'] for r in rows):.3f}}}",
            f"\\newcommand{{\\leadNeuralMax}}{{{max(r['diff'] for r in rows):.3f}}}"]
    print("neural comparisons:", len(rows), "CI excludes zero:", sum(r.ci_lo > 0 for r in rows),
          "Holm < .05:", sum(r.holm_p < .05 for r in rows))
    (ROOT / "paper" / "numbers_extra.tex").write_text("\n".join(out) + "\n")

    c = pd.read_csv(R / "drop_ci.csv")
    g = pd.read_csv(R / "resampling.csv")
    c = pd.concat([c, g[g.quantity == "lag-fresh"].assign(quantity="auc_recovered")])
    c = c[c.scheme == "two-way"].set_index(["dataset", "quantity", "state"])
    L = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\caption{Loss caused by delay for a model trained on fresh histories, and the part that "
         r"delay-randomised training recovers, with 95\% bootstrap intervals (unadjusted). Drop: \fresh{} at delay 0 minus \fresh{} at the "
         r"given delay. Recovered: \lag{} minus \fresh{} at the given delay. For the log loss the "
         r"signs are reversed, so that positive always means a loss or a recovery. Computed on predictions averaged over "
         r"seeds, so values can differ in the last digit from differences of the means in Table~\ref{tab:delay}.}\label{tab:decomp}",
         r"\begin{tabular}{llrrrrr}\toprule",
         r" & & \multicolumn{5}{c}{Observation delay (days)}\\\cmidrule(l){3-7}",
         r"Dataset & Quantity & 1 & 7 & 30 & 90 & frozen\\\midrule"]
    regs = ["delay1", "delay7", "delay30", "delay90", "delayfrozen"]
    names6 = {**LONG, "epinions-dated": "Epinions", "reddit-title": "Reddit titles"}
    for ds, long in names6.items():
        for name, q in (("AUC drop", "auc_drop"), ("AUC recovered", "auc_recovered"),
                        ("Log-loss increase", "ll_drop"), ("Log-loss recovered", "ll_recovered")):
            e = [c.loc[(ds, q, g)] if (ds, q, g) in c.index else None for g in regs]
            L.append(f"{long if q == 'auc_drop' else ''} & {name} & "
                     + " & ".join("--" if r is None else f"${r['diff']:.3f}$" for r in e) + r"\\")
            L.append(" & & " + " & ".join("" if r is None else rf"\scriptsize[${r.ci_lo:.3f}$, ${r.ci_hi:.3f}$]" for r in e) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table}"]
    (ROOT / "paper" / "tables" / "decomp.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
