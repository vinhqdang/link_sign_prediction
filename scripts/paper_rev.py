"""Tables, figures and tests of the revision experiments (docs/lag_protocol.md).

usage: paper_rev.py MAIN_DIR... --rev REV_DIR

MAIN_DIR: lsp.lag output with LagBoost and FreshBoost (six regimes). REV_DIR holds one folder per
run of lsp.lag_ext (<exp>_<dataset>_s<seeds>), calib_<dataset> and sdf_/sdd_ SignDyG runs.
"""
import glob
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from lsp.data import load_dataset  # noqa: E402
from lsp.lag import stream_split  # noqa: E402
from lsp.paper import _norm_p, cluster_auc_draws, weighted_auc  # noqa: E402
from lsp.stats import holm  # noqa: E402
from paper_figures import CMAP, INK, MUTED, SIX_NETS, STATES, _style  # noqa: E402

SEEDS = (0, 1, 2)
KEY = {"bitcoin-alpha": "Alpha", "bitcoin-otc": "Otc", "wiki-rfa": "Wiki", "reddit-body": "Reddit",
       "epinions-dated": "Epin", "reddit-title": "Title"}
WORD = dict(zip(STATES, ["Zero", "One", "Seven", "Thirty", "Ninety", "Frozen"]))
PAIRS = [("FreshBoost-cutoff", "FreshBoost"), ("LagBoost-cutoff", "LagBoost"),
         ("LagBoost-cutoff", "FreshBoost-cutoff")]
CLOCK = [("FreshBoost", r"\fresh"), ("FreshBoost-cutoff", r"\fresh, cutoff clock"),
         ("LagBoost", r"\lag"), ("LagBoost-cutoff", r"\lag, cutoff clock"),
         ("LagBoost-cutoff-D", r"\lag, cutoff clock, $d$ as input"),
         ("FreshBoost-nodecay", r"\fresh, no decay"), ("LagBoost-nodecay", r"\lag, no decay")]
LADDER = [("Ladder1-counters", "Counters (36)"), ("Ladder2-pair", "+ pair (57)"),
          ("Ladder3-gaps", "+ gaps (62)"), ("Ladder4-triads", "+ triads (125)"),
          ("Ladder5-status", "+ status (128)"), ("LagBoost", r"+ spring = \lag{} (134)")]
RESTORE = [("Restore-src", "Counters of $u$"), ("Restore-dst", "Counters of $v$"),
           ("Restore-pair", "Pair"), ("Restore-triads", "Triads"),
           ("Restore-statusspring", "Status, spring"), ("Restore-gaps", "Gaps")]
PROC = [(k, d) for k in ("rand", "refresh", "neg") for d in (1, 7, 30, 90)]


def load(dirs):
    x = pd.concat([pd.read_csv(Path(d) / "results.csv") for d in dirs])
    return x[(x.subset == "all") & x.seed.isin(SEEDS)]


def pred_files(dirs, folder="preds"):
    out = defaultdict(dict)
    for d in dirs:
        for f in (Path(d) / folder).glob("*_s*.npz"):
            m = re.match(r"(.+?)_((?:delay|rand|neg|refresh)[^_]*)_(.+)_s(\d+)\.npz", f.name)
            if m and int(m[4]) in SEEDS:
                out[m[1], m[2], m[3]].setdefault(int(m[4]), f)
    return out


def mean_p(files):
    return np.mean([np.load(f)["p"].astype(float) for f in files.values()], axis=0)


def test_part(ds):
    df, _ = load_dataset(ds)
    te = df.iloc[stream_split(df)["c2"]:]
    return (te["sign"].to_numpy() > 0).astype(int), *(pd.factorize(te[c])[0] for c in ("src", "dst"))


def _clock_job(job):
    ds, files = job
    y, s, t = test_part(ds)
    one, rows = np.ones(len(y)), []
    for st in STATES[1:]:
        sc = {m: mean_p(files[ds, st, m]) for m in {m for p in PAIRS for m in p}}
        dr = cluster_auc_draws(y, sc, s, s.max() + 1, codes2=t, n_codes2=t.max() + 1)
        for a, b in PAIRS:
            diff = weighted_auc(y, sc[a], one) - weighted_auc(y, sc[b], one)
            v = dr[a] - dr[b]
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            rows.append(dict(dataset=ds, state=st, model_a=a, model_b=b, diff=diff, ci_lo=lo,
                             ci_hi=hi, p=_norm_p(diff, float(np.nanstd(v, ddof=1)))))
    return rows


def grid_table(val, models, states, heads, caption, label, bold=True, nets=SIX_NETS, size="footnotesize"):
    n = len(states)
    L = [rf"\begin{{table}}[!ht]\centering\{size}\setlength{{\tabcolsep}}{{4pt}}",
         rf"\caption{{{caption}}}\label{{tab:{label}}}", rf"\begin{{tabular}}{{l{'r' * n}}}\toprule",
         "Model & " + " & ".join(heads) + r"\\\midrule"]
    for ds, name in nets:
        L.append(rf"\multicolumn{{{n + 1}}}{{l}}{{\emph{{{name}}}}}\\")
        for m, lab in models:
            c = []
            for st in states:
                v = val.get((ds, st, m), np.nan)
                best = np.nanmax([val.get((ds, st, k), np.nan) for k, _ in models])
                s = "--" if np.isnan(v) else f"{v:.3f}"
                c.append(rf"\textbf{{{s}}}" if bold and s == f"{best:.3f}" else s)
            L.append(f"{lab} & " + " & ".join(c) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    (ROOT / f"paper/tables/{label}.tex").write_text("\n".join(L + [r"\end{tabular}", r"\end{table}"]) + "\n")


def recover_figure(val):
    bars = [("FreshBoost-cutoff", "cutoff clock only", "#f4a582"), ("LagBoost", "random delays only", "#8fbdf0"),
            ("LagBoost-cutoff", "both", "#0f4c97")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, st, title in zip(axes, ("delay30", "delay90"), ("30 days", "90 days")):
        for i, (ds, _) in enumerate(SIX_NETS):
            f, z = val[ds, st, "FreshBoost"], val[ds, "delay0", "FreshBoost"]
            ax.bar(i, z - f, 0.86, color="#ececec", lw=0, label="AUC lost" if i == 0 else None)
            for k, (m, lab, col) in enumerate(bars):
                ax.bar(i + 0.26 * (k - 1), val[ds, st, m] - f, 0.24, color=col, label=lab if i == 0 else None)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(range(len(SIX_NETS)), [n.replace("-", "-\n").replace(" ", "\n") for _, n in SIX_NETS], fontsize=7, color=INK)
        ax.set_title(f"Delay of {title}", fontsize=8.5)
        _style(ax)
    axes[0].set_ylabel("AUC")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(w_pad=0.6)
    fig.savefig(ROOT / "paper/figures/recover.pdf", bbox_inches="tight")


def restore_figure(val):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, st, title in zip(axes, ("delay1", "delay90"), ("1 day", "90 days")):
        z = np.full((len(RESTORE), len(SIX_NETS)), np.nan)
        for j, (ds, _) in enumerate(SIX_NETS):
            f, full = val[ds, st, "FreshBoost"], val[ds, "delay0", "FreshBoost"]
            for i, (m, _) in enumerate(RESTORE):
                z[i, j] = val[ds, st, m] - f
            z[:, j] = 100 * z[:, j] / (full - f)
            for i in range(len(RESTORE)):
                ax.text(j, i, f"{z[i, j]:.0f}".replace("-", "\u2212"), ha="center", va="center", fontsize=7.5,
                        color="white" if z[i, j] > 56 else INK)
        ax.imshow(z, cmap=CMAP, vmin=-100, vmax=100, aspect="auto")
        ax.set_xticks(range(len(SIX_NETS)), [f"{n.replace('-', '-' + chr(10)).replace(' ', chr(10))}\n({val[d, 'delay0', 'FreshBoost'] - val[d, st, 'FreshBoost']:.3f})"
                                 for d, n in SIX_NETS], fontsize=6.6, color=INK)
        ax.set_yticks(range(len(RESTORE)), [n for _, n in RESTORE], color=INK)
        ax.set_xticks(np.arange(-0.5, 6), minor=True)
        ax.set_yticks(np.arange(-0.5, len(RESTORE)), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"Delay of {title}", fontsize=8.5)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(ROOT / "paper/figures/restore.pdf", bbox_inches="tight")


def platt(p, y):
    """Two-parameter logistic recalibration on logits (Newton steps with backtracking: a step is
    halved until the validation log loss does not rise)."""
    x = np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    X, b = np.c_[x, np.ones_like(x)], np.array([1.0, 0.0])

    def loss(c):
        return float(np.sum(np.logaddexp(0, X @ c) - y * (X @ c)))

    cur = loss(b)
    for _ in range(200):
        q = 1 / (1 + np.exp(-np.clip(X @ b, -35, 35)))
        g, H = X.T @ (y - q), (X * (q * (1 - q))[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        while loss(b + step) > cur and np.abs(step).max() > 1e-10:
            step = step / 2
        if np.abs(step).max() < 1e-9 or loss(b + step) > cur:
            break
        b, cur = b + step, loss(b + step)
    return b


def calibration(dirs):
    te, va = pred_files(dirs), pred_files(dirs, "preds_val")
    rows = []
    for (ds, st, m), files in sorted(te.items()):
        if (ds, st, m) not in va or st not in STATES:
            continue
        y = test_part(ds)[0]
        for s, f in files.items():
            if s not in va[ds, st, m]:
                continue
            p, v = np.load(f)["p"].astype(float), np.load(va[ds, st, m][s])
            a, b = platt(v["p"].astype(float), v["y"].astype(float))
            c = np.clip(p, 1e-7, 1 - 1e-7)
            q = 1 / (1 + np.exp(-(a * np.log(c / (1 - c)) + b)))
            ll = lambda r: float(-np.mean(np.where(y == 1, np.log(np.clip(r, 1e-7, 1)), np.log(np.clip(1 - r, 1e-7, 1)))))  # noqa: E731
            rows.append(dict(dataset=ds, state=st, model=m, seed=s, slope=a, log_loss=ll(p), log_loss_cal=ll(q),
                             ap_neg=average_precision_score(1 - y, 1 - p), brier=np.mean((p - y) ** 2), brier_cal=np.mean((q - y) ** 2)))
    C = pd.DataFrame(rows)
    C.to_csv(ROOT / "results/lag/calibration.csv", index=False)
    return C


def cost_table(files):
    c = {json.loads(Path(f).read_text())["dataset"]: json.loads(Path(f).read_text()) for f in files}
    pd.json_normalize(list(c.values())).to_csv(ROOT / "results/lag/cost.csv", index=False)
    nets = [(d, n) for d, n in SIX_NETS if d in c]
    L = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\caption{Cost on one thread of an " + c[nets[0][0]]["cpu_model"].replace("(R)", "").replace("@", "at")
         + r". Features: replay of the whole stream, once for \fresh{} and once per regime for \lag. Query: "
         r"replay time per event plus prediction time per query. Memory: peak of the training process.}\label{tab:cost}",
         r"\begin{tabular}{lrlrrrr}\toprule",
         r"Network & Training events & Model & Features (s) & Fit (s) & Query (ms) & Memory (GB)\\\midrule"]
    for ds, name in nets:
        for m, lab in (("CausalLR", "CausalLR"), ("FreshBoost", r"\fresh"), ("LagBoost", r"\lag")):
            r = c[ds]["models"][m]
            replay = (r['predict_per_1000_incl_features_s'] - r['predict_per_1000_excl_features_s']) * c[ds]['n_test'] / 1000
            query_ms = 1000 * replay / c[ds]['rows'] + r['predict_per_1000_excl_features_s']
            head = f"{name} & {c[ds]['n_train']:,}".replace(",", "{,}") if m == "CausalLR" else " & "
            L.append(f"{head} & {lab} & {r['training_features_s']:.1f} & {r['fit_s']:.1f} & "
                     f"{query_ms:.2f} & {r['peak_rss_mb'] / 1024:.1f}" + r"\\")
    (ROOT / "paper/tables/cost.tex").write_text("\n".join(L + [r"\bottomrule\end{tabular}", r"\end{table}"]) + "\n")
    return [r["models"]["LagBoost"]["fit_plus_features_s"] for r in c.values()]


def calib_table(C, com):
    g = C.groupby(["dataset", "state", "model"])[["log_loss", "log_loss_cal", "ap_neg"]].mean()
    names = [("STEM-full", "CausalLR"), ("STEM-N", "CausalNN"), ("SignDyG-reimpl-noPW", "SignDyG (no class weight)"),
             ("SignDyG-reimpl-noPW-delay", "SignDyG-delay"), ("FreshBoost", r"\fresh"), ("LagBoost", r"\lag")]
    L = [r"\begin{table}[!ht]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\caption{Log loss before and after Platt scaling on validation predictions of the same regime, and average precision "
         r"with negatives as the target class (not affected by the scaling), at delay 0 and 90 days. Means over three seeds; for SignDyG two seeds on Wiki-RfA and one on Reddit.}\label{tab:calib}",
         r"\begin{tabular}{lrrrrrr}\toprule", r" & \multicolumn{3}{c}{Delay 0} & \multicolumn{3}{c}{90 days}\\\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"Model & Log loss & scaled & AP (neg) & Log loss & scaled & AP (neg)\\\midrule"]
    for ds, name in SIX_NETS[:4]:
        L.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{name}}}}}\\")
        for m, lab in names:
            if (ds, "delay0", m) not in g.index:
                continue
            c = []
            for st in ("delay0", "delay90"):
                r = g.loc[(ds, st, m)]
                c += [f"{r.log_loss:.3f}", f"{r.log_loss_cal:.3f}", f"{r.ap_neg:.3f}"]
                key = {"SignDyG-reimpl-noPW": "Sdg", "LagBoost": "Lag"}.get(m)
                if key:
                    com(f"calRaw{key}{KEY[ds]}{WORD[st]}", f"{r.log_loss:.3f}")
                    com(f"cal{key}{KEY[ds]}{WORD[st]}", f"{r.log_loss_cal:.3f}")
            L.append(f"{lab} & " + " & ".join(c) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    (ROOT / "paper/tables/calib.tex").write_text("\n".join(L + [r"\end{tabular}", r"\end{table}"]) + "\n")


def main(argv):
    i = argv.index("--rev")
    main_dirs, rev = argv[:i], Path(argv[i + 1])
    dirs = [d for d in sorted(glob.glob(str(rev / "*/"))) if (Path(d) / "results.csv").exists()]
    ext = [d for d in dirs if Path(d).name.split("_")[0] in ("clock", "ladder", "restore", "arrival")]
    x = pd.concat([load(main_dirs), load(ext)])
    x = x[x.state.isin(STATES) | ~x.state.str.startswith("delay")]
    x = x.drop_duplicates(["dataset", "state", "model", "seed"])
    g = x.groupby(["dataset", "state", "model"]).auc.agg(["mean", "std", "count"])
    g.reset_index().to_csv(ROOT / "results/lag/revision_auc.csv", index=False)
    print("cells without three seeds:", g[g["count"] < 3].index.tolist())
    val = g["mean"].to_dict()
    mac = []

    files = pred_files(main_dirs + ext)
    with ProcessPoolExecutor(2) as ex:
        T = pd.DataFrame([r for o in ex.map(_clock_job, [(d, {k: v for k, v in files.items() if k[0] == d})
                                                         for d, _ in SIX_NETS]) for r in o])
    T["holm_p"] = holm(T["p"].to_numpy())
    T.to_csv(ROOT / "results/lag/clock_tests.csv", index=False)
    print(T.round(4).to_string())
    for r in T.itertuples():
        a = {"FreshBoost-cutoff": "clockF", "LagBoost-cutoff": "clockL"}[r.model_a]
        a = "clockMix" if r.model_b == "FreshBoost-cutoff" else a
        mac.append(rf"\newcommand{{\{a}{KEY[r.dataset]}{WORD[r.state]}}}{{${r.diff:+.3f}$}}")

    days = ["0", "1", "7", "30", "90", "frozen"]
    grid_table(val, CLOCK, STATES, days, r"Clock of the decay: test AUC by observation delay (days), mean over the same three "
               r"seeds for all models. \emph{Cutoff clock}: ages are measured from the visibility cutoff instead of the "
               r"query time. Bold: best in each column.", "clock", size="scriptsize")
    grid_table(val, LADDER, STATES, days, r"Feature ladder: test AUC by observation delay (days) of the model trained with random "
               r"delays on growing sets of features (number of features in parentheses), three seeds.", "ladder", size="scriptsize")
    L = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3.2pt}",
         r"\caption{Other arrival processes: test AUC of \fresh{} and \lag{} without retraining, three seeds. Random: every "
         r"event has its own exponential delay with the given mean. Refresh: the history is updated once per period. Late "
         r"negatives: only negative events are delayed.}\label{tab:arrival}",
         r"\begin{tabular}{llr" + "rrrr" * 3 + r"}\toprule",
         r" & & & \multicolumn{4}{c}{Random (mean, days)} & \multicolumn{4}{c}{Refresh (period, days)} & "
         r"\multicolumn{4}{c}{Late negatives (days)}\\\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(l){12-15}",
         r"Network & Model & 0" + " & 1 & 7 & 30 & 90" * 3 + r"\\\midrule"]
    for ds, name in SIX_NETS:
        for m, lab in (("FreshBoost", r"\fresh"), ("LagBoost", r"\lag")):
            L.append(f"{name if m == 'FreshBoost' else ''} & {lab} & {val[ds, 'delay0', m]:.3f} & "
                     + " & ".join(f"{val[ds, f'{k}{d}', m]:.3f}" for k, d in PROC) + r"\\")
    (ROOT / "paper/tables/arrival.tex").write_text("\n".join(L + [r"\bottomrule\end{tabular}", r"\end{table}"]) + "\n")
    recover_figure(val)
    restore_figure(val)

    for ds, _ in SIX_NETS:
        k = KEY[ds]
        for st in STATES:
            for m, a in (("Ladder1-counters", "counterOnly"), ("LagBoost-cutoff", "aucLagCut"), ("FreshBoost-cutoff", "aucFreshCut")):
                mac.append(rf"\newcommand{{\{a}{k}{WORD[st]}}}{{{val[ds, st, m]:.3f}}}")
            if st != "delay0":
                lost = val[ds, "delay0", "FreshBoost"] - val[ds, st, "FreshBoost"]
                mac.append(rf"\newcommand{{\clockShare{k}{WORD[st]}}}{{{100 * (val[ds, st, 'FreshBoost-cutoff'] - val[ds, st, 'FreshBoost']) / lost:.0f}}}")
    com = lambda n, v: mac.append(rf"\newcommand{{\{n}}}{{{v}}}")  # noqa: E731
    W = ("delay1", "delay7", "delay30", "delay90")
    for ds, _ in SIX_NETS:
        k = KEY[ds]
        for st in ("delay1", "delay7", "delay90"):
            f, full = val[ds, st, "FreshBoost"], val[ds, "delay0", "FreshBoost"]
            for m, a in (("src", "Src"), ("dst", "Dst"), ("pair", "Pair"), ("statusspring", "Stat")):
                com(f"rest{a}{k}{WORD[st]}", f"{100 * (val[ds, st, f'Restore-{m}'] - f) / (full - f):.0f}".replace("-0", "0"))
        f, full = val[ds, "delay90", "FreshBoost"], val[ds, "delay0", "FreshBoost"]
        com(f"bothShare{k}", f"{100 * (val[ds, 'delay90', 'LagBoost-cutoff'] - f) / (full - f):.0f}")
        com(f"nodecay{k}", f"{full - val[ds, 'delay0', 'FreshBoost-nodecay']:.3f}")
        com(f"aucLagThree{k}Zero", f"{val[ds, 'delay0', 'LagBoost']:.3f}")
        com(f"arrFresh{k}Zero", f"{full:.3f}")
        com(f"arrFresh{k}NegOne", f"{val[ds, 'neg1', 'FreshBoost']:.3f}")
        com(f"arrFresh{k}ConstOne", f"{val[ds, 'delay1', 'FreshBoost']:.3f}")
    gain = {ds: val[ds, "delay0", "LagBoost"] - val[ds, "delay0", "Ladder1-counters"] for ds, _ in SIX_NETS}
    com("ladderGainMin", f"{min(gain.values()):.3f}")
    com("ladderGainMax", f"{max(gain.values()):.3f}")
    small = T[(T.model_b == "FreshBoost") & T.state.isin(W) & ~T.dataset.str.startswith("bitcoin")]
    com("clockSmallMax", f"{small['diff'].abs().max():.3f}")
    for k, a in (("rand", "Rand"), ("refresh", "Refresh"), ("neg", "Neg")):
        g3 = {(ds, d): val[ds, f"{k}{d}", "LagBoost"] - val[ds, f"{k}{d}", "FreshBoost"] for ds, _ in SIX_NETS for d in (7, 30, 90)}
        print("arrival gain", k, {key: round(v, 4) for key, v in g3.items()})
        com(f"arrGain{a}", f"{max(g3.values()):.3f}")
    worst = min(val[ds, f"{k}{d}", "LagBoost"] - val[ds, f"{k}{d}", "FreshBoost"] for ds, _ in SIX_NETS
                for k in ("rand", "refresh", "neg") for d in (7, 30, 90))
    com("arrLossMax", f"{max(0.0, -worst):.3f}")
    com("clockTests", len(T))
    ni = pd.read_csv(ROOT / "results/lag/noninferiority.csv")
    com("niWorst", f"${ni.lower_2_5.min():.4f}$")
    Dl = x[x.model == "LagBoost-D"] if (x.model == "LagBoost-D").any() else load([d for d in dirs if Path(d).name.startswith("lagD_")])
    Dm = Dl.groupby(["dataset", "state"]).auc.mean()
    dd = {k: v - val[k[0], k[1], "LagBoost"] for k, v in Dm.items() if k[1] in STATES}
    print("LagBoost-D minus LagBoost", {k: round(v, 4) for k, v in dd.items()})
    com("lagDMax", f"{max(map(abs, dd.values())):.3f}")
    (ROOT / "paper/numbers_rev.tex").write_text("\n".join(mac) + "\n")

    C = calibration([d for d in dirs if Path(d).name.split("_")[0] in ("calib", "sdf", "sdd")])
    print(C.groupby(["dataset", "model", "state"])[["log_loss", "log_loss_cal"]].mean().unstack("state").round(3).to_string())
    calib_table(C, com)
    runs = pd.concat([pd.read_csv(Path(d) / "results.csv") for d in dirs if Path(d).name.startswith("sdf_bitcoin-otc")])
    mins = runs.groupby("seed").fit_s.max() / 60
    com("costSdg", f"{mins.min():.0f} to {mins.max():.0f}")
    tot = cost_table(sorted(glob.glob(str(rev / "cost/cost_*.json"))))
    com("costLagMin", f"{min(tot):.0f}")
    com("costLagMax", f"{max(tot):.0f}")
    (ROOT / "paper/numbers_rev.tex").write_text("\n".join(mac) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
