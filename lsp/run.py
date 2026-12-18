"""Command-line runner.

    python -m lsp.run --dataset bitcoin-otc --split temporal --models all --seed 0 --out results/

For every dataset x model x seed the script fits, predicts, evaluates and times,
appends the row to ``<out>/results.csv`` and rewrites ``<out>/summary.md``
(mean +- std over seeds per dataset x split x model).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATASETS, load_dataset
from .metrics import evaluate
from .models import MODELS
from .splits import finalize_split, random_split, temporal_split

LOG = logging.getLogger("lsp")

RESULT_COLUMNS = ["dataset", "split", "model", "seed", "auc", "macro_f1", "f1_pos", "f1_neg",
                  "accuracy", "fit_s", "pred_s", "n_train", "n_test", "pos_rate_test"]
_KEY = ["dataset", "split", "model", "seed"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Link sign prediction benchmark.")
    p.add_argument("--dataset", default="bitcoin-alpha",
                   help="dataset name, comma-separated names, or 'all'. Known: " + ", ".join(DATASETS))
    p.add_argument("--split", choices=["temporal", "random", "auto"], default="auto",
                   help="auto = temporal for temporal datasets, random otherwise")
    p.add_argument("--models", default="all", help="comma-separated model names or 'all'. Known: "
                   + ", ".join(MODELS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=None,
                   help="run seeds 0..k-1 (overrides --seed)")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--include-seen", action="store_true",
                   help="keep test pairs that also occur in train (default: drop them)")
    p.add_argument("--out", default="results", help="output directory")
    p.add_argument("--sgcn-epochs", type=int, default=200)
    return p.parse_args(argv)


def resolve_datasets(arg: str) -> list[str]:
    if arg == "all":
        return list(DATASETS)
    names = [s.strip() for s in arg.split(",") if s.strip()]
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset(s): {unknown}; known: {list(DATASETS)}")
    return names


def resolve_models(arg: str) -> list[str]:
    if arg == "all":
        return list(MODELS)
    names = [s.strip() for s in arg.split(",") if s.strip()]
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model(s): {unknown}; known: {list(MODELS)}")
    return names


def make_model(name: str, seed: int, args: argparse.Namespace):
    if name == "sgcn":
        return MODELS[name](seed=seed, epochs=args.sgcn_epochs)
    return MODELS[name](seed=seed)


def make_split(df: pd.DataFrame, split_kind: str, test_frac: float, seed: int):
    if split_kind == "temporal":
        train, _val, test = temporal_split(df, test_frac=test_frac)
        return train, test
    return random_split(df, test_frac=test_frac, seed=seed)


def run_dataset_seed(dataset: str, df: pd.DataFrame, n_nodes: int, split_kind: str, seed: int,
                     model_names: list[str], args: argparse.Namespace) -> list[dict]:
    rows: list[dict] = []
    train, test = make_split(df, split_kind, args.test_frac, seed)
    train, test, stats = finalize_split(train, test, exclude_seen=not args.include_seen)
    LOG.info("%s split=%s seed=%d: n_train=%d n_test=%d dropped_seen=%d pos_rate_test=%.3f",
             dataset, split_kind, seed, stats["n_train"], stats["n_test"],
             stats["n_test_dropped_seen"], stats["pos_rate_test"])
    pairs = test[["src", "dst"]].to_numpy(np.int64)
    y = test["sign"].to_numpy()

    for name in model_names:
        try:
            model = make_model(name, seed, args)
            t0 = time.perf_counter()
            model.fit(train, n_nodes)
            fit_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            prob = model.predict_proba(pairs)
            pred_s = time.perf_counter() - t1
            m = evaluate(y, prob)
        except Exception as exc:  # keep going with the other models
            LOG.error("%s split=%s seed=%d model=%s FAILED: %r", dataset, split_kind, seed, name, exc)
            LOG.debug("%s", traceback.format_exc())
            continue
        row = {
            "dataset": dataset, "split": split_kind, "model": name, "seed": seed,
            "auc": m["auc"], "macro_f1": m["macro_f1"], "f1_pos": m["f1_pos"],
            "f1_neg": m["f1_neg"], "accuracy": m["accuracy"],
            "fit_s": round(fit_s, 3), "pred_s": round(pred_s, 3),
            "n_train": stats["n_train"], "n_test": stats["n_test"],
            "pos_rate_test": stats["pos_rate_test"],
        }
        rows.append(row)
        LOG.info("RESULT %-16s %-8s %-13s seed=%d auc=%.4f macro_f1=%.4f f1_pos=%.4f f1_neg=%.4f "
                 "acc=%.4f fit=%.2fs pred=%.2fs", dataset, split_kind, name, seed, m["auc"],
                 m["macro_f1"], m["f1_pos"], m["f1_neg"], m["accuracy"], fit_s, pred_s)
    return rows


def write_results(out: Path, rows: list[dict]) -> pd.DataFrame:
    """Merge new rows into results.csv; a re-run replaces rows with the same dataset/split/model/seed."""
    path = out / "results.csv"
    new = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    if path.exists():
        old = pd.read_csv(path)
        old = old.merge(new[_KEY].drop_duplicates(), on=_KEY, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        combined = pd.concat([old[RESULT_COLUMNS], new], ignore_index=True)
    else:
        combined = new
    combined.to_csv(path, index=False)
    return combined


def _fmt(mean: float, std: float, n: int) -> str:
    if n < 2 or np.isnan(std):
        return f"{mean:.3f} ± –"
    return f"{mean:.3f} ± {std:.3f}"


def write_summary(out: Path, results: pd.DataFrame) -> Path:
    model_order = {m: i for i, m in enumerate(MODELS)}
    lines = ["# Results (mean ± std over seeds)", "",
             "| dataset | split | model | seeds | AUC | macro-F1 | F1 (neg) | fit s |",
             "|---|---|---|---|---|---|---|---|"]
    if len(results):
        agg = results.groupby(["dataset", "split", "model"])
        table = agg.agg(
            seeds=("seed", "nunique"),
            auc_m=("auc", "mean"), auc_s=("auc", "std"),
            f1_m=("macro_f1", "mean"), f1_s=("macro_f1", "std"),
            neg_m=("f1_neg", "mean"), neg_s=("f1_neg", "std"),
            fit_m=("fit_s", "mean"),
        ).reset_index()
        table["_order"] = table["model"].map(model_order).fillna(len(model_order))
        table = table.sort_values(["dataset", "split", "_order"])
        for _, r in table.iterrows():
            n = int(r["seeds"])
            lines.append(
                f"| {r['dataset']} | {r['split']} | {r['model']} | {n} | "
                f"{_fmt(r['auc_m'], r['auc_s'], n)} | {_fmt(r['f1_m'], r['f1_s'], n)} | "
                f"{_fmt(r['neg_m'], r['neg_s'], n)} | {r['fit_m']:.1f} |"
            )
    path = out / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    datasets = resolve_datasets(args.dataset)
    model_names = resolve_models(args.models)
    seeds = list(range(args.seeds)) if args.seeds else [args.seed]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for ds in datasets:
        try:
            LOG.info("loading dataset %s", ds)
            df, n_nodes = load_dataset(ds)
        except Exception as exc:
            LOG.error("could not load %s: %r", ds, exc)
            continue
        LOG.info("%s: %d edges, %d nodes, pos_rate=%.3f", ds, len(df), n_nodes,
                 float((df["sign"] > 0).mean()) if len(df) else float("nan"))
        split_kind = args.split
        if split_kind == "auto":
            split_kind = "temporal" if DATASETS[ds].temporal else "random"
        for seed in seeds:
            all_rows += run_dataset_seed(ds, df, n_nodes, split_kind, seed, model_names, args)

    if not all_rows:
        LOG.error("no results produced")
        return 1
    combined = write_results(out, all_rows)
    summary = write_summary(out, combined)
    LOG.info("wrote %s and %s", out / "results.csv", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
