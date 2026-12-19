"""Chronological cut sweep for the streaming protocol (``lsp.run_stream``).

    python -m lsp.cuts --dataset bitcoin-alpha,bitcoin-otc --models all --grid small \
        --state stream --seed 0 --out results/cuts --save-preds

Each cut is one (train, val, test) split of the stream, all chronological:

* the standard cut 0.70/0.15 (test = all rows after validation, as in ``lsp.run_stream``);
* train fraction f in {0.50, 0.60, 0.70, 0.80} with validation 0.10 and a test window of the
  next 0.10 of the stream, so every cut is evaluated on a different later window.

For every dataset and cut, ``lsp.run_stream.run_dataset_seed`` runs the same protocol as the
default run: causal features per cut, grid selection on the cut's validation window, time
scale from the cut's training span, threshold on validation. Rows go into ``results.csv`` in
``--out`` with a ``cut`` column; predictions of non-default cuts are named with the cut tag
(``<ds>_<state>_cut50_<model>_s<seed>.npz``). Results are merged under a file lock, so
several processes can write the same ``--out`` at once; run datasets in separate processes.
"""

from __future__ import annotations

import copy
import fcntl
import logging
import sys
from contextlib import contextmanager
from pathlib import Path

from . import run_stream as rs
from .data import load_dataset

LOG = logging.getLogger("lsp.cuts")

# (train_frac, val_frac, test_frac); test_frac None = all rows after the validation part.
CUTS = [
    (0.70, 0.15, None),
    (0.50, 0.10, 0.10),
    (0.60, 0.10, 0.10),
    (0.70, 0.10, 0.10),
    (0.80, 0.10, 0.10),
]
STANDARD_CUT = CUTS[0]


@contextmanager
def _locked(out: Path):
    """Exclusive lock on ``<out>/.lock`` while a process merges into the shared results."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def run_cuts(datasets: list[str], model_names: list[str], args, out: Path) -> None:
    seeds = list(range(args.seeds)) if args.seeds else [args.seed]
    for ds in datasets:
        LOG.info("loading dataset %s", ds)
        df, n_nodes = load_dataset(ds)
        LOG.info("%s: %d events, %d nodes", ds, len(df), n_nodes)
        for train_frac, val_frac, test_frac in CUTS:
            cut_args = copy.copy(args)
            cut_args.train_frac = train_frac
            cut_args.val_frac = val_frac
            cut_args.test_frac = test_frac
            for seed in seeds:
                rows = rs.run_dataset_seed(ds, df, n_nodes, seed, model_names, cut_args, out)
                if not rows:
                    LOG.error("%s cut=%s seed=%d: no results", ds,
                              rs.cut_label(train_frac, val_frac, test_frac), seed)
                    continue
                with _locked(out):
                    combined = rs.write_results(out, rows)
                    rs.write_summary(out, combined)
                LOG.info("merged %s cut=%s seed=%d (%d rows)", ds,
                         rs.cut_label(train_frac, val_frac, test_frac), seed, len(rows))


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = rs.parse_args(argv)
    datasets = rs.resolve_datasets(args.dataset)
    model_names = rs.resolve_models(args.models)
    out = Path(args.out)
    run_cuts(datasets, model_names, args, out)
    LOG.info("cuts done: %s", ", ".join(rs.cut_label(*c) for c in CUTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
