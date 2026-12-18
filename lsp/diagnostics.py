"""Per-window diagnostics of the causal STEM features (RQ3 and RQ4 support).

    python -m lsp.diagnostics --dataset bitcoin-otc --windows 20 [--grid small] [--out results/stream]

The full stream is cut into W windows of (nearly) equal event count; the cuts are moved to
timestamp-group boundaries. Within each window:

* a standardised logistic regression on the STEM core features (scaler fitted on the
  training rows) gives the window couplings J_b, J_s, J_x, J_r, h_out, h_in and the norm
  |J| (over those six couplings; an inverse-temperature proxy);
* positive rate of the window's signs;
* balanced fraction: among the triangles closed by the window's events (common neighbours
  of u and v in the undirected graph of last signs, observed before the event's batch),
  the fraction whose sign product, including the event's own sign, is positive. This is
  a descriptive statistic computed from the realised signs, not a model input;
* AUC of the globally fitted STEM-const (trained on training rows) on the window's rows.
  Windows before the training cut are therefore in-sample for STEM-const.

Outputs: ``<out>/<dataset>_diagnostics.csv`` and ``<out>/<dataset>_diagnostics.png``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .data import DATASETS, load_dataset
from .run_stream import GRIDS, select_setting, stream_split
from .splits import group_boundary
from .stem import CORE_FEATURES, CORE_J_NAMES, STEMConst
from .stream import feature_index

LOG = logging.getLogger("lsp.diagnostics")


def closed_triad_balance(src: np.ndarray, dst: np.ndarray, sign: np.ndarray, times: np.ndarray,
                         n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Per event: number of closed triangles and number of balanced ones.

    The undirected graph holds the last sign of each unordered pair; events that share a
    timestamp do not see each other (same batch rule as the causal engine).
    """
    m = len(src)
    closed = np.zeros(m, dtype=np.int64)
    balanced = np.zeros(m, dtype=np.int64)
    nbrs: list[dict] = [dict() for _ in range(int(n_nodes))]
    change = np.flatnonzero(np.diff(times)) + 1
    starts = np.concatenate([[0], change]).tolist()
    ends = np.concatenate([change, [m]]).tolist()
    for s, e in zip(starts, ends):
        for i in range(s, e):
            u, v = int(src[i]), int(dst[i])
            common = nbrs[u].keys() & nbrs[v].keys()
            for w in common:
                closed[i] += 1
                prod = int(sign[i]) * nbrs[u][w] * nbrs[v][w]
                if prod > 0:
                    balanced[i] += 1
        for i in range(s, e):
            u, v, sg = int(src[i]), int(dst[i]), int(sign[i])
            nbrs[u][v] = sg
            nbrs[v][u] = sg
    return closed, balanced


def window_edges(times: np.ndarray, n_windows: int) -> list[tuple[int, int]]:
    n = len(times)
    cuts = sorted({group_boundary(times, round(n * k / n_windows)) for k in range(n_windows + 1)})
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def run_diagnostics(dataset: str, n_windows: int = 20, grid: str = "small", seed: int = 0,
                    df: pd.DataFrame | None = None, n_nodes: int | None = None) -> pd.DataFrame:
    if df is None:
        df, n_nodes = load_dataset(dataset)
    split = stream_split(df)
    y01 = (df["sign"].to_numpy() > 0).astype(np.int64)
    sel = select_setting(df, int(n_nodes), GRIDS[grid], seed, split, y01)
    X, names = sel["X"], sel["names"]
    core = feature_index(names, CORE_FEATURES)
    Phi = X[:, core]
    c1 = split["c1"]
    scaler = StandardScaler().fit(Phi[:c1])
    Z = scaler.transform(Phi)
    sc = STEMConst(seed=seed).fit(Phi[:c1], y01[:c1])

    times = df["time"].to_numpy()
    closed, balanced = closed_triad_balance(df["src"].to_numpy(), df["dst"].to_numpy(),
                                            df["sign"].to_numpy(), times, n_nodes)
    rows = []
    for w, (a, b) in enumerate(window_edges(times, n_windows)):
        idx = np.arange(a, b)
        y = y01[idx]
        row = {"window": w, "start_row": a, "end_row": b, "n": b - a,
               "t_start": float(times[a]), "t_end": float(times[b - 1]),
               "pos_rate": float(y.mean()),
               "closed_triads": int(closed[idx].sum()),
               "balanced_fraction": (float(balanced[idx].sum() / closed[idx].sum())
                                     if closed[idx].sum() > 0 else float("nan"))}
        if len(np.unique(y)) > 1:
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z[idx], y)
            coef = lr.coef_[0]
            for name, c in zip(CORE_J_NAMES, coef):
                row[name] = float(c)
            row["J_norm"] = float(np.linalg.norm(coef))
            row["auc_stem_const"] = float(roc_auc_score(y, sc.predict_proba(Phi[idx])))
        else:
            for name in CORE_J_NAMES:
                row[name] = float("nan")
            row["J_norm"] = float("nan")
            row["auc_stem_const"] = float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["selected"] = sel["hp"]
    out.attrs["val_auc"] = sel["val_auc"]
    return out


def plot_diagnostics(df: pd.DataFrame, path: Path, title: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = df["window"].to_numpy()
    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    ax = axes[0]
    for name in CORE_J_NAMES:
        ax.plot(x, df[name], marker="o", ms=3, label=name)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("window coupling J")
    ax.legend(ncol=3, fontsize=8)
    axes[1].plot(x, df["J_norm"], marker="o", ms=3, color="tab:purple")
    axes[1].set_ylabel("|J| (inverse T proxy)")
    axes[2].plot(x, df["balanced_fraction"], marker="o", ms=3, color="tab:green", label="balanced fraction")
    axes[2].plot(x, df["pos_rate"], marker="s", ms=3, color="tab:orange", label="positive rate")
    axes[2].set_ylabel("fraction")
    axes[2].legend(fontsize=8)
    axes[3].plot(x, df["auc_stem_const"], marker="o", ms=3, color="tab:red")
    axes[3].set_ylabel("AUC STEM-const")
    axes[3].set_xlabel("window (equal event count)")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Per-window STEM diagnostics.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--windows", type=int, default=20)
    p.add_argument("--grid", choices=sorted(GRIDS), default="small")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/stream")
    args = p.parse_args(argv)
    if args.dataset not in DATASETS or not DATASETS[args.dataset].temporal:
        raise SystemExit("diagnostics need a temporal dataset; known: "
                         + ", ".join(k for k, v in DATASETS.items() if v.temporal))
    df = run_diagnostics(args.dataset, args.windows, args.grid, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / f"{args.dataset}_diagnostics.csv"
    df.to_csv(csv, index=False)
    png = plot_diagnostics(df, out / f"{args.dataset}_diagnostics.png",
                           f"{args.dataset}: STEM core couplings per window "
                           f"(selected {df.attrs['selected']})")
    LOG.info("selected %s (val AUC %.4f)", df.attrs["selected"], df.attrs["val_auc"])
    LOG.info("wrote %s and %s", csv, png)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
