"""Parameter-recovery check of STEM on the synthetic generator.

    python -m lsp.synthetic_check [--n-nodes 500 --n-events 30000 --seed 0 --grid small]
    python -m lsp.synthetic_check --control

Generates a synthetic stream (lsp.synthetic.generate), runs the streaming featurisation
with the same split and validation-based grid selection as lsp.run_stream, fits STEM-const
and STEM, and compares the learned inverse temperature beta at the 8 knots of the training
span with the true beta(t).

Two runs, both written to ``<out>/synthetic_stem_check.json`` under the keys ``main`` and
``control``:

* main (default): beta(t) rises linearly from ``--beta-start`` to ``--beta-end``. Shape
  comparison: Spearman(learned beta, true beta) should be > 0.8;
* control (``--control``): beta_start == beta_end == 1.5, a constant temperature. There is no
  true trend to recover, so |Spearman(learned beta, knot index)| should be < 0.5.

The check reports numbers and PASS/FAIL labels for each criterion separately; it does not
exit with an error when a label is FAIL.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .metrics import evaluate
from .run_stream import GRIDS, select_setting, stream_split
from .stem import CORE_FEATURES, STEMConst, STEMTime
from .stream import feature_index
from .synthetic import generate, true_beta_at

LOG = logging.getLogger("lsp.synthetic_check")
CONTROL_BETA = 1.5
MAIN_THRESHOLD = 0.8
CONTROL_THRESHOLD = 0.5
CRITERION = "shape comparison: main Spearman vs true beta, control |Spearman vs time|"


def run_check(n_nodes: int = 500, n_events: int = 30000, seed: int = 0, grid: str = "small",
              J_b: float = 1.0, J_s: float = 1.0, beta_start: float = 0.5, beta_end: float = 3.0,
              control: bool = False) -> dict:
    if control:
        beta_start = beta_end = CONTROL_BETA
    df, truth = generate(n_nodes=n_nodes, n_events=n_events, J_b=J_b, J_s=J_s,
                         beta_start=beta_start, beta_end=beta_end, seed=seed)
    split = stream_split(df)
    y01 = (df["sign"].to_numpy() > 0).astype(np.int64)
    c1, c2 = split["c1"], split["c2"]
    sel = select_setting(df, int(truth["n_nodes"]), GRIDS[grid], seed, split, y01)
    X, names = sel["X"], sel["names"]
    core = feature_index(names, CORE_FEATURES)
    Phi = X[:, core]
    sc = STEMConst(seed=seed).fit(Phi[:c1], y01[:c1])
    tau_norm = (df["time"].to_numpy(np.float64) - split["t_start"]) / split["time_scale"]
    st = STEMTime(K=8, l2=1e-4, seed=seed).fit(sc.scaler.transform(Phi[:c1]), tau_norm[:c1],
                                              y01[:c1], sc.J_std, sc.h0_std)
    knot_times = split["t_start"] + np.linspace(0, 1, 8) * split["time_scale"]
    params = st.params(knot_times)
    learned = np.asarray(params["beta_knots"])
    true = true_beta_at(truth, knot_times)  # event index == time
    knot_index = np.arange(len(learned))
    rho_true = float(spearmanr(learned, true).statistic)
    rho_time = float(spearmanr(learned, knot_index).statistic)
    test_auc_const = float(roc_auc_score(y01[c2:], sc.predict_proba(Phi[c2:])))
    p_stem_test = st.predict_proba(sc.scaler.transform(Phi[c2:]), tau_norm[c2:])
    test_auc_stem = float(roc_auc_score(y01[c2:], p_stem_test))
    metrics_stem = evaluate(y01[c2:], p_stem_test)
    J_hat = params["J_hat"]
    if control:
        passed = bool(abs(rho_time) < CONTROL_THRESHOLD)
        check = f"|Spearman vs time| < {CONTROL_THRESHOLD}"
    else:
        passed = bool(rho_true > MAIN_THRESHOLD)
        check = f"Spearman vs true beta > {MAIN_THRESHOLD}"
    return {
        "mode": "control" if control else "main",
        "n_nodes": int(truth["n_nodes"]), "n_events": int(n_events), "seed": int(seed),
        "grid": grid, "beta_start": float(beta_start), "beta_end": float(beta_end),
        "selected": sel["hp"], "val_auc_stem_const": sel["val_auc"],
        "test_auc_stem_const": test_auc_const, "test_auc_stem": test_auc_stem,
        "test_macro_f1_stem": metrics_stem["macro_f1"],
        "knot_time": knot_times.tolist(), "beta_true": true.tolist(), "beta_learned": learned.tolist(),
        "T_learned": params["T_knots"],
        "spearman_vs_true_beta": rho_true, "spearman_vs_time": rho_time,
        "J_hat": J_hat, "J_b_positive": bool(J_hat["J_b"] > 0), "J_s_positive": bool(J_hat["J_s"] > 0),
        "J_std_stem_const": dict(zip(["J_b", "J_s", "J_x", "J_r", "h_out", "h_in"],
                                     map(float, sc.J_std))),
        "check": check, "passed": passed,
    }


def _print_block(res: dict) -> None:
    title = "CONTROL (beta_start = beta_end = 1.5)" if res["mode"] == "control" else "MAIN (linear beta)"
    print(f"== {title} ==")
    print(f"synthetic: nodes={res['n_nodes']} events={res['n_events']} seed={res['seed']} "
          f"grid={res['grid']} beta {res['beta_start']} -> {res['beta_end']}")
    print(f"selected setting: {json.dumps(res['selected'])}  (val AUC of STEM-const {res['val_auc_stem_const']:.4f})")
    print(f"test AUC: STEM-const {res['test_auc_stem_const']:.4f}  STEM {res['test_auc_stem']:.4f}  "
          f"(STEM macro-F1 at 0.5: {res['test_macro_f1_stem']:.4f})")
    print("\nknot  time        beta_true  beta_learned  T_learned(=2/beta)")
    for k, (t, bt, bl, T) in enumerate(zip(res["knot_time"], res["beta_true"], res["beta_learned"],
                                           res["T_learned"])):
        print(f"{k:>4}  {t:>10.1f}  {bt:>9.3f}  {bl:>12.3f}  {T:>18.3f}")
    print(f"\nSpearman(learned beta, true beta) = {res['spearman_vs_true_beta']:.3f}")
    print(f"Spearman(learned beta, knot index) = {res['spearman_vs_time']:.3f}")
    print("J_hat (unit norm): " + ", ".join(f"{k}={v:+.3f}" for k, v in res["J_hat"].items()))
    print(f"sign(J_b) positive: {res['J_b_positive']}   sign(J_s) positive: {res['J_s_positive']}")
    print(f"criterion [{CRITERION}]: {res['check']}: {'PASS' if res['passed'] else 'FAIL'}\n")


def _print_combined(res: dict) -> None:
    rows = [("main", res["main"]["spearman_vs_true_beta"], "Spearman vs true beta",
             "> 0.8", res["main"]["passed"]),
            ("control", res["control"]["spearman_vs_time"], "Spearman vs knot index",
             "|rho| < 0.5", res["control"]["passed"])]
    print(f"== COMBINED [{CRITERION}] ==")
    for name, value, label, req, ok in rows:
        print(f"{name:<8} {label:<24} = {value:+.3f}   required {req}: {'PASS' if ok else 'FAIL'}")


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING)
    p = argparse.ArgumentParser(description="STEM parameter recovery on synthetic data.")
    p.add_argument("--n-nodes", type=int, default=500)
    p.add_argument("--n-events", type=int, default=30000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grid", choices=sorted(GRIDS), default="small")
    p.add_argument("--beta-start", type=float, default=0.5)
    p.add_argument("--beta-end", type=float, default=3.0)
    p.add_argument("--control", action="store_true",
                   help=f"control run: beta_start == beta_end == {CONTROL_BETA} (overrides "
                   "--beta-start/--beta-end)")
    p.add_argument("--out", default="results/stream", help="directory for synthetic_stem_check.json")
    args = p.parse_args(argv)

    res = run_check(args.n_nodes, args.n_events, args.seed, args.grid,
                    beta_start=args.beta_start, beta_end=args.beta_end, control=args.control)
    _print_block(res)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "synthetic_stem_check.json"
    store = {}
    if path.exists():
        try:
            store = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            store = {}
        store = {k: v for k, v in store.items() if k in ("main", "control")}  # drop older layout
    store[res["mode"]] = res
    path.write_text(json.dumps(store, indent=2), encoding="utf-8")
    if "main" in store and "control" in store:
        _print_combined(store)
    return 0


if __name__ == "__main__":
    sys.exit(main())
