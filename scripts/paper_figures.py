"""Figures of the observation-delay paper. Reads results/lag/metrics.csv and the raw streams.

    python scripts/paper_figures.py            # writes paper/figures/{delay,bursts}.pdf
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
          ("DyGFormer", "DyGFormer", "#8a8a8a", "D", "--")]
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


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    burst_figure()
    if (ROOT / "results" / "lag" / "metrics.csv").exists():
        delay_figure()
