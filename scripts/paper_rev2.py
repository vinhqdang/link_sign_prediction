"""Tables of the sensitivity checks: arrival realisations, visible validation labels, resampling units.

usage: paper_rev2.py REV_DIR NETWORK  bootstraps the realisations of one network (run first)
       paper_rev2.py REV_DIR          writes the tables

REV_DIR holds realise_*, embargo_*, sde_*, calib_*, sdf_*, sdd_* run directories.

Writes paper/tables/{realise,embargo,resample}.tex, paper/numbers_rev2.tex and
results/lag/{realisations,embargo}.csv. Parts whose runs are missing are skipped with a message.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from lsp.data import load_dataset  # noqa: E402
from lsp.lag import stream_split  # noqa: E402
from lsp.metrics import macro_f1_threshold  # noqa: E402
from lsp.paper import cluster_auc_draws  # noqa: E402
from paper_rev import KEY, SIX_NETS, mean_p, platt, pred_files, test_part  # noqa: E402

PROC = [(k, d) for k in ("rand", "refresh") for d in (1, 7, 30, 90)]
WORDS = {1: "One", 7: "Seven", 30: "Thirty", 90: "Ninety"}
N_REAL = 5
EMB_DAYS = 90


def _real_job(job):
    ds, files = job
    y, src, dst = test_part(ds)
    s, t = pd.factorize(src)[0], pd.factorize(dst)[0]
    P = {k: mean_p(v) for k, v in files.items()}
    draws = cluster_auc_draws(y, P, s, s.max() + 1, codes2=t, n_codes2=t.max() + 1)
    seed_auc = {k: np.mean([roc_auc_score(y, np.load(f)["p"]) for f in v.values()]) for k, v in files.items()}
    rows = []
    for k, d in PROC:
        st = [f"{k}{d}r{i}" for i in range(N_REAL)]
        g = np.array([seed_auc[ds, a, "LagBoost"] - seed_auc[ds, a, "FreshBoost"] for a in st])
        b = np.mean([draws[ds, a, "LagBoost"] - draws[ds, a, "FreshBoost"] for a in st], axis=0)
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        fr = np.array([seed_auc[ds, a, "FreshBoost"] for a in st])
        rows.append(dict(dataset=ds, process=k, days=d, fresh=fr.mean(), fresh_sd=fr.std(ddof=1), gain=g.mean(),
                         gain_sd=g.std(ddof=1), gain_min=g.min(), gain_max=g.max(), ci_lo=lo, ci_hi=hi))
    return rows


def bootstrap_realisations(rev, ds):
    """Slow step, one network: write REV_DIR/realise_DS/gain.csv."""
    files = pred_files([str(rev / f"realise_{ds}")])
    pd.DataFrame(_real_job((ds, files))).to_csv(rev / f"realise_{ds}/gain.csv", index=False)


def realisations(rev, com):
    parts = {d: rev / f"realise_{d}/gain.csv" for d, _ in SIX_NETS}
    nets = [d for d, f in parts.items() if f.exists()]
    if not nets:
        return print("no realisations")
    T = pd.concat([pd.read_csv(parts[d]) for d in nets], ignore_index=True)
    T.to_csv(ROOT / "results/lag/realisations.csv", index=False)
    print(T.round(4).to_string())
    x = T.set_index(["dataset", "process", "days"])
    L = [r"\begin{table}[!ht]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\caption{Gain of \lag{} over \fresh{} in AUC under random delays and periodic refresh, over five realisations "
         r"(independent draws of all delays, or five phases of the refresh). Mean $\pm$ standard deviation over realisations "
         r"of the difference of three-seed means; in brackets, the 95\% two-way bootstrap interval of the difference averaged "
         r"over realisations (unadjusted).}\label{tab:realise}",
         r"\begin{tabular}{llrrrr}\toprule", r"Network & Process & 1 day & 7 days & 30 days & 90 days\\\midrule"]
    for ds, name in SIX_NETS:
        if ds not in nets:
            continue
        for k, lab in (("rand", "Random"), ("refresh", "Refresh")):
            r = [x.loc[(ds, k, d)] for d in WORDS]
            L.append(f"{name if k == 'rand' else ''} & {lab} & "
                     + " & ".join(f"${a.gain:+.3f}\\pm{a.gain_sd:.3f}$" for a in r) + r"\\")
            L.append(" & & " + " & ".join(f"[${a.ci_lo:+.3f}$, ${a.ci_hi:+.3f}$]" for a in r) + r"\\")
            for d, a in zip(WORDS, r):
                com(f"real{k.capitalize()}{KEY[ds]}{WORDS[d]}", f"${a.gain:+.3f}$")
    (ROOT / "paper/tables/realise.tex").write_text("\n".join(L + [r"\bottomrule\end{tabular}", r"\end{table}"]) + "\n")
    com("realSdMax", f"{T.gain_sd.max():.3f}")
    com("realGainMin", f"${T.gain.min():+.3f}$")


def _logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _scaled(p, ab):
    c = np.clip(p, 1e-7, 1 - 1e-7)
    return 1 / (1 + np.exp(-(ab[0] * np.log(c / (1 - c)) + ab[1])))


def visible_mask(ds):
    """Validation rows whose label is visible to every test query at a delay of EMB_DAYS."""
    df, _ = load_dataset(ds)
    s = stream_split(df)
    T = df["time"].to_numpy(np.int64)
    return T[s["c1"]:s["c2"]] < T[s["c2"]] - EMB_DAYS * 86400


# model, label, name after selection on visible labels (None: nothing is selected on validation data)
EMB = [("STEM-N", "CausalNN", "STEM-N-emb90"),
       ("SignDyG-reimpl-noPW", "SignDyG (no class weight)", "SignDyG-reimpl-noPW-emb90"),
       ("SignDyG-reimpl-noPW-delay", "SignDyG-delay", "SignDyG-reimpl-noPW-delay-emb90"),
       ("FreshBoost", r"\fresh", None), ("LagBoost", r"\lag", None)]


def embargo(rev, com):
    paired = [d for p in ("embargo", "sde") for d in sorted(glob.glob(str(rev / f"{p}_*/")))]
    base = sorted(glob.glob(str(rev / "calib_*/")))
    te, va = pred_files(paired), pred_files(paired, "preds_val")
    for k, v in pred_files(base).items():
        if k[2] in ("FreshBoost", "LagBoost"):
            te[k], va[k] = v, pred_files(base, "preds_val")[k]
    rows, st = [], "delay90"
    for ds, _ in SIX_NETS[:4]:
        vis, y = visible_mask(ds), test_part(ds)[0]
        for m, lab, emb in EMB:
            for sel, name in (("all", m), ("visible", emb or m)):
                if (ds, st, name) not in te:
                    continue
                for s, f in te[ds, st, name].items():
                    p, v = np.load(f)["p"].astype(float), np.load(va[ds, st, name][s])
                    pv, yv = v["p"].astype(float), v["y"].astype(float)
                    assert len(pv) == len(vis)
                    k = vis if sel == "visible" else np.ones(len(vis), bool)
                    thr = macro_f1_threshold(yv[k], pv[k])
                    rows.append(dict(dataset=ds, model=m, selection=sel, seed=s, n_val=int(k.sum()), auc=roc_auc_score(y, p),
                                     macro_f1=f1_score(y, p >= thr, average="macro"),
                                     log_loss_scaled=_logloss(y, _scaled(p, platt(pv[k], yv[k])))))
    T = pd.DataFrame(rows)
    T.to_csv(ROOT / "results/lag/embargo.csv", index=False)
    g = T.groupby(["dataset", "model", "selection"])[["auc", "macro_f1", "log_loss_scaled"]].mean()
    n = T.groupby(["dataset", "model"]).seed.nunique()
    print(g.unstack("selection").round(4).to_string())
    L = [r"\begin{table}[!ht]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\caption{Selection on all validation labels against selection only on those that every test query can see, at a "
         r"delay of 90 days. The selection concerns the checkpoint (AUC column; \fresh{} and \lag{} select none), the "
         r"decision threshold and the recalibration. Means over seeds; superscript: number of seeds.}\label{tab:embargo}",
         r"\begin{tabular}{lrrrrrr}\toprule",
         r" & \multicolumn{2}{c}{AUC} & \multicolumn{2}{c}{Macro-F1} & \multicolumn{2}{c}{Scaled log loss}\\"
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
         r"Model & all & visible & all & visible & all & visible\\\midrule"]
    diffs = []
    for ds, title in SIX_NETS[:4]:
        L.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}}\\")
        for m, lab, emb in EMB:
            if (ds, m, "visible") not in g.index or (ds, m, "all") not in g.index:
                continue
            a, b = g.loc[(ds, m, "all")], g.loc[(ds, m, "visible")]
            if emb:
                diffs.append(b.auc - a.auc)
                key = {"STEM-N": "Nn", "SignDyG-reimpl-noPW": "Sdg", "SignDyG-reimpl-noPW-delay": "Sdd"}[m]
                com(f"embAll{key}{KEY[ds]}", f"{a.auc:.3f}")
                com(f"embVis{key}{KEY[ds]}", f"{b.auc:.3f}")
            L.append(f"{lab}$^{{{n[ds, m]}}}$ & {a.auc:.3f} & {f'{b.auc:.3f}' if emb else '--'} & {a.macro_f1:.3f} & {b.macro_f1:.3f} & "
                     f"{a.log_loss_scaled:.3f} & {b.log_loss_scaled:.3f}" + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    (ROOT / "paper/tables/embargo.tex").write_text("\n".join(L + [r"\end{tabular}", r"\end{table}"]) + "\n")
    if diffs:
        com("embDiffMin", f"${min(diffs):+.3f}$")
        com("embDiffMax", f"${max(diffs):+.3f}$")


SCHEMES = [("two-way", "Two-way"), ("either-role", "Either role"), ("target", "Target"), ("time-7d", "Seven days")]


def resample(com):
    R = pd.read_csv(ROOT / "results/lag/resampling.csv").set_index(["quantity", "dataset", "state", "scheme"])
    blocks = [("Loss of \\fresh{} after one day", "drop", "delay1", SIX_NETS),
              ("Gain of \\lag{} over \\fresh{} at 90 days", "lag-fresh", "delay90", SIX_NETS)]
    blocks += [(f"\\lag{{}} minus {lab} at delay 0", f"lag-{m}", "delay0",
                [n for n in SIX_NETS[:4] if (f"lag-{m}", n[0], "delay0", "two-way") in R.index])
               for m, lab in (("TGN", "TGN (batch memory)"), ("TGN-timely", "TGN (timely memory)"), ("DyGFormer", "DyGFormer"),
                              ("SignDyG-reimpl", "SignDyG"), ("SignDyG-reimpl-noPW", "SignDyG (no class weight)"))]
    L = [r"\begin{table}[!ht]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
         r"\caption{Main comparisons under four resampling schemes: difference in AUC on seed-averaged predictions and 95\% intervals "
         r"(unadjusted; 1000 draws for the two-way scheme, 2000 for the others). Two-way: sources and targets, the scheme used in the paper. Either role: every node once, for both roles. "
         r"Target: target nodes only; on Wiki-RfA these are the candidates, so whole elections are resampled. Seven days: blocks of "
         r"time.}\label{tab:resample}",
         r"\begin{tabular}{lrrrrr}\toprule",
         "Network & Diff. & " + " & ".join(n for _, n in SCHEMES) + r"\\\midrule"]
    flips = []
    for title, q, st, nets in blocks:
        L.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}}\\")
        for ds, name in nets:
            r = [R.loc[(q, ds, st, s)] for s, _ in SCHEMES]
            sig = [a.ci_lo > 0 or a.ci_hi < 0 for a in r]
            if len(set(sig)) > 1:
                flips.append((q, ds, st, sig))
            L.append(f"{name} & ${r[0]['diff']:+.3f}$ & " + " & ".join(f"[${a.ci_lo:+.3f}$, ${a.ci_hi:+.3f}$]" for a in r) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    print("schemes disagree about zero:", flips)
    (ROOT / "paper/tables/resample.tex").write_text("\n".join(L + [r"\end{tabular}", r"\end{table}"]) + "\n")


def fresh_cost(com):
    """Largest observed loss of LagBoost against FreshBoost at delay 0, on seed means and seed-averaged predictions."""
    n = pd.read_csv(ROOT / "results/lag/noninferiority.csv")
    m = pd.read_csv(ROOT / "results/lag/metrics_summary.csv")
    m = m[(m.metric == "auc") & (m.state == "delay0")].set_index(["dataset", "model"])["mean"]
    c = pd.read_csv(ROOT / "results/lag/confirmation.csv")
    c = c[c.state == "delay0"].set_index(["dataset", "model"])["mean"]
    a = pd.concat([m, c])
    worst = min([n["diff"].min()] + [a[d, "LagBoost"] - a[d, "FreshBoost"] for d, _ in SIX_NETS])
    print("largest observed loss at delay 0:", worst)
    com("freshWorst", f"{max(np.ceil(-worst * 1000), 1) / 1000:.3f}")


def clock_log_loss(rev, com):
    """Log loss of FreshBoost lost at 90 days and recovered by the cutoff clock, mean over seeds."""
    old = pred_files(sorted(glob.glob(str(rev / "calib_*/"))))
    new = pred_files([d for d in sorted(glob.glob(str(rev / "clock_*/"))) if not d.endswith(".lock/")])
    auc = pd.read_csv(ROOT / "results/lag/revision_auc.csv").set_index(["dataset", "state", "model"])["mean"]
    com("aucFreshBoostAlphaFrozenThree", f"{auc['bitcoin-alpha', 'delayfrozen', 'FreshBoost']:.3f}")
    for ds, _ in SIX_NETS:
        if (ds, "delay90", "FreshBoost") not in old:
            continue
        y = test_part(ds)[0]
        a, b, c = (np.mean([_logloss(y, np.load(f)["p"].astype(float)) for f in v.values()])
                   for v in (old[ds, "delay0", "FreshBoost"], old[ds, "delay90", "FreshBoost"],
                             new[ds, "delay90", "FreshBoost-cutoff"]))
        print("log loss at 90 days", ds, "lost", round(b - a, 4), "clock recovers", round(b - c, 4))
        com(f"clockLossLost{KEY[ds]}", f"{b - a:.3f}")
        com(f"clockLossGain{KEY[ds]}", f"{b - c:.3f}")
        com(f"clockLossShare{KEY[ds]}", f"{100 * (b - c) / (b - a):.0f}")


def main(argv):
    rev, mac = Path(argv[0]), []
    if len(argv) > 1:
        return bootstrap_realisations(rev, argv[1])
    com = lambda n, v: mac.append(rf"\newcommand{{\{n}}}{{{v}}}")  # noqa: E731
    fresh_cost(com)
    resample(com)
    embargo(rev, com)
    clock_log_loss(rev, com)
    realisations(rev, com)
    (ROOT / "paper/numbers_rev2.tex").write_text("\n".join(mac) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
