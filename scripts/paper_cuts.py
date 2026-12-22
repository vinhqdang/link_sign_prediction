"""Table of the comparison on other chronological cuts.

Usage: python scripts/paper_cuts.py RESULTS_CSV [RESULTS_CSV ...]
The arguments are results.csv files of lsp.lag runs with --train-frac 0.5, 0.6 or 0.8. The
delay-0 AUC of the earlier feature models on the same cuts is read from results/cuts/results.csv.
Writes paper/tables/cuts.tex and results/lag/cuts.csv.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DS = [("bitcoin-alpha", "Bitcoin-Alpha"), ("bitcoin-otc", "Bitcoin-OTC"),
      ("wiki-rfa", "Wiki-RfA"), ("reddit-body", "Reddit")]
REG = ["delay0", "delay1", "delay7", "delay30", "delay90", "delayfrozen"]


def main(files) -> int:
    r = pd.concat([pd.read_csv(f) for f in files])
    r = r[r.subset == "all"].drop_duplicates(["dataset", "cut", "state", "model", "seed"])
    r[["dataset", "cut", "state", "model", "seed", "auc"]].to_csv(
        ROOT / "results/lag/cuts.csv", index=False)
    b = pd.read_csv(ROOT / "results/cuts/results.csv")
    b = b[b.subset == "all"].groupby(["dataset", "cut", "model"]).auc.mean()
    m = r.groupby(["dataset", "cut", "state", "model"]).auc.mean()
    lines = []
    for ds, lab in DS:
        cuts = sorted(r[r.dataset == ds].cut.unique())
        if not cuts:
            continue
        for i, c in enumerate(cuts):
            a0 = {k: m[ds, c, "delay0", k] for k in ("LagBoost", "FreshBoost")}
            row = [lab if i == 0 else "", f"{100 * float(c.split('/')[0]):.0f}\\%"]
            row += [f"{b[ds, c, k]:.3f}" for k in ("STEM-full", "STEM-N")]
            row += [f"{a0['LagBoost']:.3f}"]
            row += [f"${m[ds, c, s, 'LagBoost'] - m[ds, c, s, 'FreshBoost']:+.3f}$" for s in REG]
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    head = r"""\begin{table}[t]
\centering
\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Other chronological cuts. Train gives the share of events used for training; the next 10\% are used for validation and the following 10\% for testing. Left: AUC at delay 0. Right: AUC of LagBoost minus AUC of FreshBoost by delay. Means over three seeds for LagBoost and FreshBoost; one seed for CausalLR and CausalNN.}
\label{tab:cuts}
\begin{tabular}{llrrrrrrrrr}
\toprule
 & & \multicolumn{3}{c}{AUC, delay 0} & \multicolumn{6}{c}{LagBoost minus FreshBoost at delay (days)} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-11}
Dataset & Train & CausalLR & CausalNN & LagBoost & 0 & 1 & 7 & 30 & 90 & frozen \\
\midrule
"""
    (ROOT / "paper/tables/cuts.tex").write_text(
        head + "\n".join(lines) + "\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")
    u = m.unstack("model")
    d = (u["LagBoost"] - u["FreshBoost"]).unstack("state")
    fin = d[["delay1", "delay7", "delay30", "delay90"]]
    base = b.unstack("model")[["STEM-full", "STEM-N"]].max(axis=1)
    lead = (u["LagBoost"].xs("delay0", level="state") - base).dropna()
    mac = {"cutsPos": int((fin > 0).sum().sum()), "cutsAll": int(fin.size),
           "cutsZeroMax": f"{d['delay0'].abs().max():.3f}", "cutsLeadMin": f"{lead.min():.3f}",
           "cutsLeadMax": f"{lead.max():.3f}", "cutsN": len(d)}
    (ROOT / "paper/numbers_cuts.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()), encoding="utf-8")
    print(mac, "delay0 lead negative:", int((lead <= 0).sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
