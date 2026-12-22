"""Shared streaming driver for the external baselines (IDP-DSN, PolarDSN).

The adapters in ``lsp/ext/idp_dsn.py`` and ``lsp/ext/polardsn.py`` import the authors' code from
``third_party_ext/`` (fetched by ``scripts/fetch_ext.sh``). This module holds everything the two
adapters share, so that both follow the protocol of ``lsp.dyg_sign`` exactly:

* data, split and test-row order: ``lsp.data.load_dataset``, ``lsp.run_stream.stream_split``,
  ``lsp.dyg_sign.make_ctx``; ``check_reference`` compares labels and subset masks with
  ``results/stream/preds`` when those files exist;
* batches: ``lsp.dyg_sign.chunks`` (up to 200 rows; a cut never splits a timestamp, so a batch
  never shares a timestamp with the next one);
* causality: each query ``(u, v, t)`` sees every event with time strictly before ``t``, and
  no event at time >= ``t``. Earlier events of the same batch are visible to it, as they are to
  STEM and DyGFormer. The state that the method keeps (IDP-DSN's node memory) is updated only at
  batch level: a batch is scored first, and then its labels are applied. So the memory of a
  query holds only batches before its own. The neighbour finders apply the per-query cut;
* edge information: the sign only (``[sign, 1.0]`` as in ``lsp.dyg_sign``). Ratings are never
  read; the constant ``1.0`` is a presence indicator, not a magnitude;
* training: binary sign loss (BCE with ``pos_weight = N_neg / N_pos``, as in ``lsp.dyg_sign``),
  the authors' optimiser, learning rate and epochs; early stopping on validation AUC with the
  authors' patience (5 in both repositories) and a restored best checkpoint;
* val and test: after training, the validation pass and then the test pass run as one stream
  from the best training state. Validation events are scored, then incorporated, before test
  events are scored; no label enters before it is scored.

Outputs match ``lsp.dyg_sign``: rows in ``<out>/results.csv``, ``summary.md`` and, with
``--save-preds``, ``<out>/preds/``.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lsp.data import load_dataset
from lsp.dyg_sign import BATCH_SIZE, DEFAULT_STATE as STATE, _auc, chunks, check_reference, make_ctx, resolve_device
from lsp.run_stream import (resolve_datasets, save_predictions, score_rows,
                            stream_split, subset_masks, write_results, write_summary)

LOG = logging.getLogger("lsp.ext")
EXT_ROOT = Path(__file__).resolve().parents[2] / "third_party_ext"
MAX_EPOCHS = 100  # both repositories: epochs default 100
PATIENCE = 5      # both repositories: early-stopping default 5


def set_seed(seed: int) -> None:  # the authors' samplers draw from numpy, random and torch
    """Seed every generator and select deterministic kernels.

    The authors' IDP-DSN memory update assigns to node rows with repeated indices (model.py,
    update_memory). With several CPU or GPU threads the surviving value then varies from run to
    run, so the deterministic kernels are selected (warn_only: an op without a deterministic
    version still runs).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_graph(df, n_nodes: int, split: dict) -> dict:
    """Arrays for one stream. Only ``src``, ``dst``, ``sign`` and ``time`` are read.

    Node ids are shifted to 1..n_nodes because both authors' codebases reserve id 0 for padding.
    Edge ids are 1..m in stream order (id 0 is the padding row). Times are relative to the stream
    start, kept as float64 so that every comparison on them is exact for integer timestamps.
    """
    m = len(df)
    sign = df["sign"].to_numpy(np.int64)
    return {
        "src": df["src"].to_numpy(np.int64) + 1,
        "dst": df["dst"].to_numpy(np.int64) + 1,
        "sign": sign,
        "y": (sign > 0).astype(np.int64),
        "times": df["time"].to_numpy(np.float64) - split["t_start"],
        "edge_ids": np.arange(1, m + 1, dtype=np.int64),
        "weight": np.ones(m, dtype=np.float32),  # presence indicator only
        "n_nodes": int(n_nodes),
        "m": m,
    }


def _copy_state(module: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def eval_stream(adapter, g: dict, lo: int, hi: int) -> np.ndarray:
    """Probabilities P(sign = +) for rows [lo, hi), scored batch by batch and then observed."""
    adapter.eval()
    adapter.begin_eval()  # fixed sampler state per pass, so that a pass is reproducible
    out = np.empty(hi - lo, dtype=np.float64)
    with torch.no_grad():
        for a, b in chunks(g["times"], lo, hi):
            logit, _ = adapter.logits(g, a, b)
            out[a - lo:b - lo] = torch.sigmoid(logit).cpu().numpy()
            adapter.observe(g, a, b)  # labels of [a, b) enter only after they were scored
            adapter.end_batch()
    return out


def train_epoch(adapter, opt, crit, g, lo, hi, device, max_batches: int, aux_weight: float) -> float:
    adapter.train()
    adapter.reset_state()
    losses = []
    for i, (a, b) in enumerate(chunks(g["times"], lo, hi)):
        if max_batches and i >= max_batches:
            break
        if hasattr(adapter, "train_loss"):  # the authors' own training objective
            loss = adapter.train_loss(g, a, b, lo, hi)
        else:
            logit, aux = adapter.logits(g, a, b)
            y = torch.from_numpy(g["y"][a:b]).float().to(device)
            loss = crit(logit, y) + aux_weight * aux
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            adapter.observe(g, a, b)  # after the update, as the authors do
        adapter.end_batch()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


def _ckpt_path(args, dataset: str, name: str, seed: int):
    d = getattr(args, "ckpt_dir", None)
    return Path(d) / f"{dataset}_{name}_s{seed}.pt" if d else None


def _save_ckpt(path: Path, epoch: int, adapter, opt, best: dict, bad: int, fit_s: float) -> None:
    """End-of-epoch checkpoint: weights, optimiser, best-so-far and early-stopping counter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"epoch": epoch, "model": adapter.module.state_dict(), "opt": opt.state_dict(),
                "best": best, "bad": bad, "fit_s": fit_s}, tmp)
    tmp.replace(path)  # atomic, so a copy taken mid-write is never half a file


def _load_ckpt(path: Path, adapter, opt, seed: int):
    """Resume after the saved epoch. Weights, optimiser and early-stopping state are exact;
    the random streams are re-seeded from (seed, epoch), so a resumed run is not bit-identical
    to an uninterrupted one."""
    c = torch.load(path, map_location="cpu", weights_only=False)
    adapter.module.load_state_dict(c["model"])
    opt.load_state_dict(c["opt"])
    set_seed(seed * 1000 + c["epoch"])
    if hasattr(adapter, "seed_rngs"):
        adapter.seed_rngs(seed * 1000 + c["epoch"])
    return c["epoch"] + 1, c["best"], c["bad"], c["fit_s"]


def run_model(name: str, adapter, g: dict, ctx, split: dict, seed: int, args, device: str,
              out: Path, dataset: str) -> list[dict]:
    set_seed(seed)
    if hasattr(adapter, "seed_rngs"):  # generators outside random/numpy/torch (numba in PolarDSN)
        adapter.seed_rngs(seed)
    c1, c2, n = split["c1"], split["c2"], split["n"]
    y = g["y"]
    n_pos = int(y[:c1].sum())
    n_neg = c1 - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("training rows contain a single sign")
    pos_weight = n_neg / n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    opt = adapter.optimizer()

    best = {"auc": -np.inf, "epoch": 0, "state": None, "mem": None}
    bad = 0
    fit_s = 0.0
    epochs_run = 0
    ckpt = _ckpt_path(args, dataset, name, seed)
    start = 1
    if ckpt is not None and ckpt.exists():
        start, best, bad, fit_s = _load_ckpt(ckpt, adapter, opt, seed)
        epochs_run = start - 1
        LOG.info("%s %s seed=%d: resumed from %s after epoch %d (best epoch %d, val AUC %.4f)",
                 dataset, name, seed, ckpt, epochs_run, best["epoch"], best["auc"])
    stopped = bad >= args.patience
    for epoch in range(start, args.epochs + 1):
        if stopped:
            break
        t0 = time.perf_counter()
        train_loss = train_epoch(adapter, opt, crit, g, 0, c1, device, args.max_train_batches,
                                 adapter.aux_weight)
        train_s = time.perf_counter() - t0
        fit_s += train_s
        train_mem = adapter.snapshot_state()
        p_va = eval_stream(adapter, g, c1, c2)  # validation events enter the state after scoring
        val_auc = _auc(y[c1:c2], p_va)
        adapter.restore_state(train_mem)        # ... and are removed again before the next epoch
        epochs_run = epoch
        LOG.info("%s %s seed=%d epoch %d: train loss %.4f, val AUC %.4f, train %.1fs",
                 dataset, name, seed, epoch, train_loss, val_auc, train_s)
        if val_auc > best["auc"] + 1e-12:
            best = {"auc": val_auc, "epoch": epoch, "state": _copy_state(adapter.module),
                    "mem": train_mem}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                LOG.info("%s %s seed=%d: early stop after epoch %d", dataset, name, seed, epoch)
                stopped = True
        if ckpt is not None:
            _save_ckpt(ckpt, epoch, adapter, opt, best, bad, fit_s)

    if best["state"] is None:
        raise RuntimeError("no epoch completed")
    adapter.module.load_state_dict(best["state"])
    adapter.restore_state(best["mem"])
    p_va = eval_stream(adapter, g, c1, c2)
    p_te = eval_stream(adapter, g, c2, n)
    val_auc = _auc(y[c1:c2], p_va)
    if abs(val_auc - best["auc"]) > 1e-4:
        LOG.warning("%s %s seed=%d: restored val AUC %.6f differs from best %.6f",
                    dataset, name, seed, val_auc, best["auc"])

    hyper = {"method": name, "state": STATE, "batch_size": BATCH_SIZE, "lr": adapter.lr,
             "max_epochs": args.epochs, "patience": args.patience, "best_epoch": best["epoch"],
             "epochs_run": epochs_run, "pos_weight": round(float(pos_weight), 6),
             "max_train_batches": args.max_train_batches, "edge_feat": "[sign, 1.0]",
             "device": device, "neighbour_cut": "per query, time strictly before the query time",
             "loss": getattr(adapter, "loss_name", "binary sign loss (BCE) on the sign logit"),
             **adapter.hyper}
    masks = subset_masks(ctx)
    rows = score_rows(ctx, p_va, p_te, masks, dataset, name, hyper, fit_s)
    if args.save_preds:
        save_predictions(out, dataset, STATE, name, seed, p_te, ctx.y01[ctx.te], masks)
    r = rows[0]
    LOG.info("RESULT %s %-10s seed=%d auc=%.4f macro_f1=%.4f f1_neg=%.4f brier=%.4f "
             "best_epoch=%d fit=%.1fs", dataset, name, seed, r["auc"], r["macro_f1"],
             r["f1_neg"], r["brier"], best["epoch"], fit_s)
    return rows


def parse_args(description: str, default_dataset: str, argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", default=default_dataset,
                   help="temporal dataset(s), comma-separated, or 'all'")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    p.add_argument("--out", default="results/stream_ext", help="output directory")
    p.add_argument("--save-preds", action="store_true",
                   help="save test probabilities and masks to <out>/preds/")
    p.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="maximum epochs")
    p.add_argument("--patience", type=int, default=PATIENCE,
                   help="early-stopping patience on val AUC")
    p.add_argument("--ckpt-dir", default=None,
                   help="save an end-of-epoch checkpoint here and resume from it if present")
    p.add_argument("--max-train-batches", type=int, default=0,
                   help="smoke tests only: train on at most K batches per epoch (0 = all)")
    return p.parse_args(argv)


def run_cli(name: str, make_adapter, argv=None, default_dataset: str = "bitcoin-alpha",
            description: str = "") -> int:
    """Driver shared by ``python -m lsp.ext.<model>``. ``make_adapter(g, n_nodes, device, args,
    dataset)`` returns the adapter for one dataset and seed."""
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(description or name, default_dataset, argv)
    device = resolve_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for ds in resolve_datasets(args.dataset):
        df, n_nodes = load_dataset(ds)
        split = stream_split(df)
        t0 = time.perf_counter()
        g = build_graph(df, n_nodes, split)
        graph_s = time.perf_counter() - t0
        LOG.info("%s: %d events, %d nodes, cuts=(%d, %d), graph built in %.2fs", ds, split["n"],
                 n_nodes, split["c1"], split["c2"], graph_s)
        for seed in args.seeds:
            ctx = make_ctx(df, n_nodes, split, seed, graph_s)
            check_reference(ds, ctx.y01[ctx.te], subset_masks(ctx))
            set_seed(seed)
            adapter = make_adapter(g, n_nodes, device, args, ds, seed)
            rows += run_model(name, adapter, g, ctx, split, seed, args, device, out, ds)

    if not rows:
        LOG.error("no results produced")
        return 1
    combined = write_results(out, rows)
    summary = write_summary(out, combined)
    LOG.info("wrote %s and %s", out / "results.csv", summary)
    return 0


def require_checkout(name: str, marker: str) -> Path:
    """Return the checkout root third_party_ext/<name>, checking that ``marker`` exists in it."""
    root = EXT_ROOT / name
    if not (root / marker).exists():
        raise SystemExit(f"{root / marker} is missing: run scripts/fetch_ext.sh first")
    return root
