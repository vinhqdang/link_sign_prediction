"""Figures of the observation-delay paper. Reads results/lag/metrics.csv and the raw streams.

    python scripts/paper_figures.py            # writes paper/figures/{delay,bursts,loss,gain,ablation}.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lsp.data import load_dataset  # noqa: E402

OUT = ROOT / "paper" / "figures"
DATASETS = [("bitcoin-alpha", "Bitcoin-Alpha"), ("bitcoin-otc", "Bitcoin-OTC"),
            ("wiki-rfa", "Wiki-RfA"), ("reddit-body", "Reddit")]
STATES = ["delay0", "delay1", "delay7", "delay30", "delay90", "delayfrozen"]
TICKS = ["0", "1", "7", "30", "90", "frozen"]
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SERIES = [("LagBoost", "LagBoost", "#257de0", "o", "-"),
          ("FreshBoost", "FreshBoost", "#f47230", "s", "-"),
          ("TGN-timely", "TGN", "#00b894", "^", "-"),
          ("SignDyG-reimpl-noPW", "SignDyG", "#8a8a8a", "D", "--")]
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#c4540f", "#f0f0f0", "#0f4c97"])
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "pdf.fonttype": 42})


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def delay_figure():
    m = pd.read_csv(ROOT / "results" / "lag" / "metrics.csv")
    m = m[m.metric == "auc"]
    m = m.groupby(["dataset", "model", "state", "source"])["value"].agg(["mean", "size"]).reset_index()
    m = m.sort_values("size").groupby(["dataset", "model", "state"]).last()  # most seeds
    auc = m["mean"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.25), sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS):
        for model, label, col, mk, ls in SERIES:
            y = [auc.get((ds, model, s), np.nan) for s in STATES]
            if np.sum(~np.isnan(y)) < 2:
                continue
            ax.plot(range(5), y[:5], ls, color=col, lw=1.5, marker=mk, mec="white",
                    ms=3 if model == "LagBoost" else 4.5, mew=0.4, label=label, zorder=5 if model == "LagBoost" else 3)
            ax.plot([5.4], y[5:], mk, color=col, mec="white", mew=0.4,
                    ms=3 if model == "LagBoost" else 5, zorder=5 if model == "LagBoost" else 3)
        ax.axvline(4.7, color=GRID, lw=0.8)
        ax.set_xticks([0, 1, 2, 3, 4, 5.4], TICKS)
        ax.set_title(title, fontsize=8.5)
        _style(ax)
    axes[0].set_ylabel("Test AUC")
    fig.supxlabel("Observation delay (days)", fontsize=8, y=0.1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6)
    fig.savefig(OUT / "delay.pdf", bbox_inches="tight")
    fig.savefig("/tmp/delay.png", dpi=150, bbox_inches="tight") if "--png" in sys.argv else None


EDGES = np.array([0, 1, 7, 30, 90, np.inf]) * 86400
BINS = ["<1", "1-7", "7-30", "30-90", ">90"]


def burst_table() -> pd.DataFrame:
    """P(negative | sign of the previous rating given by the source, or received by the target),
    by the time since that rating.
    Training part only (first 70% of events). Ratings with equal timestamps are skipped."""
    rows = []
    for ds, _ in DATASETS:
        df, _n = load_dataset(ds)
        df = df.iloc[: int(0.7 * len(df))]
        neg = (df["sign"].to_numpy() < 0).astype(float)
        for side in ("src", "dst"):
            g = df.groupby(side, sort=False)
            dt = g["time"].diff().to_numpy(float)
            prev = g["sign"].shift().to_numpy(float)
            for k, b in enumerate(BINS):
                for s in (-1, 1):
                    q = (dt > 0) & (dt >= EDGES[k]) & (dt < EDGES[k + 1]) & (prev == s)
                    rows.append((ds, side, b, s, int(q.sum()),
                                 neg[q].mean() if q.sum() else np.nan, neg.mean()))
    return pd.DataFrame(rows, columns=["dataset", "side", "gap_days", "previous_sign", "n",
                                       "p_negative", "base_rate"])


def burst_figure():
    t = burst_table()
    (ROOT / "results" / "lag").mkdir(parents=True, exist_ok=True)
    t.to_csv(ROOT / "results" / "lag" / "bursts.csv", index=False)
    print(t.to_string())
    fig, grid = plt.subplots(2, 4, figsize=(7.0, 3.6), sharey=True, sharex=True)
    for axes, side, who in zip(grid, ("src", "dst"), ("given by source", "received by target")):
        for ax, (ds, title) in zip(axes, DATASETS):
            d = t[(t.dataset == ds) & (t.side == side)]
            for s, lab, col, mk in ((-1, "previous rating negative", "#ec4647", "o"),
                                    (1, "previous rating positive", "#257de0", "s")):
                e = d[(d.previous_sign == s)].set_index("gap_days").reindex(BINS)
                ax.plot(range(len(BINS)), e.p_negative.where(e.n >= 30), "-", color=col, marker=mk,
                        lw=1.5, ms=4, mec="white", mew=0.5, label=lab)
            ax.axhline(d.base_rate.iloc[0], color=MUTED, lw=0.8, ls=":", label="overall share")
            ax.set_xticks(range(len(BINS)), [b.replace("-", "\u2013") for b in BINS], fontsize=7)
            ax.set_ylim(0, 0.9)
            if side == "src":
                ax.set_title(title, fontsize=8.5)
            _style(ax)
        axes[0].set_ylabel(f"P(negative)\n{who}", fontsize=7.5)
    fig.supxlabel("Days since the previous rating", fontsize=8, y=0.06)
    h, l = grid[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.6)
    fig.savefig(OUT / "bursts.pdf", bbox_inches="tight")


SIX_NETS = DATASETS + [("epinions-dated", "Epinions"), ("reddit-title", "Reddit titles")]


def _means() -> dict:
    """(dataset, state, model) -> mean test AUC, for the main and the confirmation networks."""
    m = pd.read_csv(ROOT / "results/lag/metrics.csv")
    m = m[(m.metric == "auc") & m.model.isin(["LagBoost", "FreshBoost"])]
    m = m.groupby(["dataset", "state", "model", "source"])["value"].agg(["mean", "size"]).reset_index()
    m = m.sort_values("size").groupby(["dataset", "state", "model"]).last()["mean"]
    c = pd.read_csv(ROOT / "results/lag/confirmation.csv").set_index(["dataset", "state", "model"])["mean"]
    return {**m.to_dict(), **c.to_dict()}


def loss_figure():
    """AUC lost by FreshBoost after 1 and 90 days, against the leads over neural models at delay 0."""
    a = _means()
    t = pd.read_csv(ROOT / "results/lag/tests.csv")
    t = t[(t.family == "A") & t["diff"].notna()].set_index(["dataset", "model_b"])["diff"]
    lead = []
    for ds, _ in DATASETS:
        lead.append(min(t[ds, m] for m in ("TGN", "TGN-timely") if (ds, m) in t.index))
        lead += [t[ds, m] for m in ("DyGFormer", "SignDyG-reimpl", "SignDyG-reimpl-noPW") if (ds, m) in t.index]
    drop = lambda ds, s: a[ds, "delay0", "FreshBoost"] - a[ds, s, "FreshBoost"]
    nets = sorted(SIX_NETS, key=lambda x: drop(x[0], "delay1"))
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    ax.axvspan(min(lead), max(lead), color="#d9d9d9", lw=0, zorder=0)
    ax.text(np.mean([min(lead), max(lead)]), len(nets) - 0.38, "lead over TGN, DyGFormer\nand SignDyG at delay 0",
            ha="center", va="bottom", fontsize=7, color=INK)
    for i, (ds, name) in enumerate(nets):
        for off, s, col, lab in ((0.19, "delay1", "#0f4c97", "1 day"), (-0.19, "delay90", "#8fbdf0", "90 days")):
            v = drop(ds, s)
            ax.barh(i + off, v, 0.34, color=col, label=lab if i == 0 else None, zorder=2)
            ax.text(v + 0.003, i + off, f"{v:.3f}", va="center", fontsize=7, color=INK, zorder=3,
                    bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.8))
    ax.set_yticks(range(len(nets)), [n + ("*" if d == "bitcoin-alpha" else "") for d, n in nets], color=INK)
    ax.set_xlim(0, 0.26)
    ax.set_xlabel("AUC lost by FreshBoost relative to delay 0")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(title="Observation delay", loc="center right", bbox_to_anchor=(1.0, 0.44), frameon=False, fontsize=7.5, title_fontsize=7.5)
    fig.savefig(OUT / "loss.pdf", bbox_inches="tight")


def gain_figure():
    """LagBoost minus FreshBoost by delay with 95% bootstrap intervals, six networks."""
    t = pd.read_csv(ROOT / "results/lag/tests.csv")
    t = t[t.family == "B"]
    c = pd.read_csv(ROOT / "results/lag/confirmation_tests.csv")
    c = c[c.model_b == "FreshBoost"]
    d = pd.concat([t, c])[["dataset", "state", "diff", "ci_lo", "ci_hi", "holm_p"]].set_index(["dataset", "state"])
    x = np.array([0, 1, 2, 3, 4, 5.4])
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.5), sharex=True, sharey=True)
    for ax, (ds, title) in zip(axes.flat, SIX_NETS):
        r = d.loc[ds].reindex(STATES)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(4.7, color=GRID, lw=0.8)
        ax.vlines(x, r.ci_lo, r.ci_hi, color="#257de0", lw=1.4)
        for xi, v, p in zip(x, r["diff"], r.holm_p):
            ax.plot(xi, v, "o", ms=4.8, mew=1.2, mec="#257de0", mfc="#257de0" if p < 0.05 else "white")
        ax.set_xticks(x, TICKS)
        ax.set_title(title, fontsize=8.5)
        _style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("AUC gain")
    fig.supxlabel("Observation delay (days)", fontsize=8, y=0.02)
    fig.tight_layout(rect=(0, 0.01, 1, 1), w_pad=0.6)
    fig.savefig(OUT / "gain.pdf", bbox_inches="tight")


def ablation_figure():
    """Heatmap of the AUC of LagBoost minus that of LagBoost without one block (common seeds)."""
    m = pd.read_csv(ROOT / "results/lag/metrics.csv")
    m = m[(m.metric == "auc") & (m.model.str.startswith("LagBoost-no") | (m.model == "LagBoost"))]
    size = m.groupby(["dataset", "state", "model", "source"])["seed"].transform("nunique")
    m = m.assign(size=size).sort_values("size").drop_duplicates(["dataset", "state", "model", "seed"], keep="last")
    v = m.set_index(["dataset", "state", "model", "seed"])["value"].sort_index()
    blocks = ["counters", "pair", "triads", "status", "spring", "gaps"]
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 3.9), sharex=True, sharey=True)
    for ax, (ds, title) in zip(axes.flat, DATASETS):
        z = np.array([[(v[ds, s, "LagBoost"] - v[ds, s, f"LagBoost-no{b}"]).dropna().mean() for s in STATES]
                      for b in blocks])
        z = np.column_stack([z, z.mean(axis=1)])
        ax.imshow(z, cmap=CMAP, vmin=-0.05, vmax=0.05, aspect="auto")
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                r = round(1000 * z[i, j])
                ax.text(j, i, f"{r:+d}".replace("-", "\u2212") if r else "0", ha="center", va="center",
                        fontsize=7.5, color="white" if abs(z[i, j]) > 0.028 else INK)
        ax.set_xticks(range(7), ["0", "1", "7", "30", "90", "fr.", "mean"], fontsize=7.5)
        ax.axvline(5.5, color=INK, lw=1)
        ax.set_yticks(range(6), [b.capitalize() for b in blocks], color=INK)
        ax.set_xticks(np.arange(-0.5, 7), minor=True)
        ax.set_yticks(np.arange(-0.5, 6), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=8.5)
    fig.supxlabel("Observation delay (days; fr.: frozen; mean: average of the six regimes)", fontsize=8, y=0.01)
    fig.tight_layout(rect=(0, 0.02, 1, 1), w_pad=0.3)
    fig.savefig(OUT / "ablation.pdf", bbox_inches="tight")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    burst_figure()
    if (ROOT / "results" / "lag" / "metrics.csv").exists():
        delay_figure()
        loss_figure()
        gain_figure()
        ablation_figure()
