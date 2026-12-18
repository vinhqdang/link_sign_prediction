"""DyGFormer and TGN (DyGLib backbones) for link-sign prediction under the streaming protocol.

    python -m lsp.dyg_sign --dataset bitcoin-alpha --model DyGFormer --seeds 0 1 2 \
        --device cuda --out results/stream_dyg/ --save-preds

The data, split, subsets, threshold and output files are those of ``lsp.run_stream``:

* ``lsp.data.load_dataset`` gives the time-sorted stream; ``run_stream.stream_split`` gives the
  70/15/15 cut points (moved to timestamp-group boundaries); test rows are [c2, n) in stream
  order; subsets come from ``run_stream.subset_masks``; metrics and the validation macro-F1
  threshold come from ``run_stream.score_rows``. The ``_Ctx`` object is the one ``run_stream``
  builds.
* History is DyGLib's ``NeighborSampler`` over the FULL stream with the 'recent' strategy. It
  returns only events with time strictly before the query time (``np.searchsorted`` with the
  default side='left'), so a query never sees its own event or any event at its timestamp.
  Each past event contributes the edge feature [sign, 1.0]. The query's own edge has the
  all-zero padding feature. Rating magnitudes are not used.
* Nodes are 1-based (0 is padding). Node features are zeros with dimension 172, and time
  features are DyGLib's ``TimeEncoder`` (dimension 100) on times relative to the stream start.
* Batches: up to 200 chronological rows. A cut moves forward to the next timestamp boundary,
  so a run of equal timestamps stays in one batch (the batch is then longer than 200). A batch
  never shares a timestamp with the next one. This matters for TGN, whose memory is updated
  after each batch and read by the next one.
* Sign head: DyGLib's ``MergeLayer`` on [h_src, h_dst] gives one logit. Loss is BCE with
  ``pos_weight = N_neg / N_pos`` on training rows. Adam with lr 1e-4, up to 50 epochs,
  early stopping on validation AUC (patience 5), and the best checkpoint is restored.
* TGN: memory is reset at the start of each epoch. Each batch is scored first and then used to
  update memory (train, then validation, then test). After the training pass the training
  memory is backed up, the validation pass runs, and the training memory is restored, so
  validation events never enter training. The final validation and test passes start from the
  training memory of the best epoch.

Outputs in ``--out``: ``results.csv`` (merged by dataset, model, seed, subset and state, as in
``run_stream``), ``summary.md``, and with ``--save-preds`` the ``preds/`` directory.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from .data import load_dataset
from .run_stream import (_Ctx, resolve_datasets, save_predictions, score_rows, stream_split,
                         subset_masks, write_results, write_summary)
from .splits import group_boundary
from .stem import CORE_FEATURES
from .third_party.dyglib.models.DyGFormer import DyGFormer
from .third_party.dyglib.models.MemoryModel import MemoryModel
from .third_party.dyglib.models.modules import MergeLayer
from .third_party.dyglib.utils.DataLoader import Data
from .third_party.dyglib.utils.utils import get_neighbor_sampler, set_random_seed

LOG = logging.getLogger("lsp.dyg_sign")

MODEL_NAMES = ("DyGFormer", "TGN")
STATE = "stream"
BATCH_SIZE = 200
LR = 1e-4
MAX_EPOCHS = 100  # DyGLib load_configs default
PATIENCE = 20  # DyGLib load_configs default
NODE_DIM = 172
TIME_DIM = 100
EDGE_DIM = 2
REFERENCE_DIR = Path(__file__).resolve().parent.parent / "results" / "stream"

# DyGLib settings. DyGFormer takes max_input_sequence_length=32 and patch_size=1 from
# load_configs for non-reddit data; its num_neighbors=32 is recorded but unused, because
# DyGLib's DyGFormer reads the whole history and keeps the last max_input_sequence_length - 1.
# TGN uses DyGLib's load_configs values (num_neighbors=10, num_layers=1).
HYPER = {
    "DyGFormer": {"num_neighbors": 32, "channel_embedding_dim": 50, "patch_size": 1,
                  "num_layers": 2, "num_heads": 2, "dropout": 0.1,
                  "max_input_sequence_length": 32},
    "TGN": {"num_neighbors": 10, "num_layers": 1, "num_heads": 2, "dropout": 0.1},
}


# ---------------------------------------------------------------------------
# Graph and batches
# ---------------------------------------------------------------------------

def build_graph(df, n_nodes: int, split: dict) -> dict:
    """DyGLib-indexed arrays for the full stream and a strict-before neighbour sampler."""
    m = len(df)
    src = df["src"].to_numpy(np.int64) + 1  # DyGLib node ids are 1-based
    dst = df["dst"].to_numpy(np.int64) + 1
    sign = df["sign"].to_numpy(np.int64)
    y = (sign > 0).astype(np.int64)
    times = df["time"].to_numpy(np.float64) - split["t_start"]
    edge_ids = np.arange(1, m + 1, dtype=np.int64)  # edge id 0 is the padding row
    edge_raw = np.zeros((m + 1, EDGE_DIM), dtype=np.float32)
    edge_raw[1:, 0] = np.where(sign > 0, 1.0, -1.0)
    edge_raw[1:, 1] = 1.0
    node_raw = np.zeros((n_nodes + 1, NODE_DIM), dtype=np.float32)
    data = Data(src_node_ids=src, dst_node_ids=dst, node_interact_times=times,
                edge_ids=edge_ids, labels=sign)
    sampler = get_neighbor_sampler(data=data, sample_neighbor_strategy="recent",
                                   time_scaling_factor=0.0, seed=None)
    return {"src": src, "dst": dst, "times": times, "edge_ids": edge_ids, "y": y,
            "edge_raw": edge_raw, "node_raw": node_raw, "sampler": sampler}


def chunks(times: np.ndarray, lo: int, hi: int, size: int = BATCH_SIZE):
    """Chronological [a, b) batches covering rows [lo, hi); cuts respect timestamp groups."""
    a = lo
    while a < hi:
        b = min(a + size, hi)
        if b < hi:
            b = min(group_boundary(times, b), hi)
        yield a, b
        a = b


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_backbone(name: str, g: dict, device: str) -> nn.Module:
    h = HYPER[name]
    if name == "DyGFormer":
        bb = DyGFormer(node_raw_features=g["node_raw"], edge_raw_features=g["edge_raw"],
                       neighbor_sampler=g["sampler"], time_feat_dim=TIME_DIM,
                       channel_embedding_dim=h["channel_embedding_dim"], patch_size=h["patch_size"],
                       num_layers=h["num_layers"], num_heads=h["num_heads"], dropout=h["dropout"],
                       max_input_sequence_length=h["max_input_sequence_length"], device=device)
    elif name == "TGN":
        bb = MemoryModel(node_raw_features=g["node_raw"], edge_raw_features=g["edge_raw"],
                         neighbor_sampler=g["sampler"], time_feat_dim=TIME_DIM, model_name="TGN",
                         num_layers=h["num_layers"], num_heads=h["num_heads"],
                         dropout=h["dropout"], device=device)
    else:
        raise KeyError(name)
    return bb.to(device)


def batch_logits(name: str, bb: nn.Module, head: nn.Module, g: dict, a: int, b: int):
    """Logits for rows [a, b). For TGN the memory is updated with these rows after scoring."""
    src, dst, times = g["src"][a:b], g["dst"][a:b], g["times"][a:b]
    if name == "DyGFormer":
        h_src, h_dst = bb.compute_src_dst_node_temporal_embeddings(src, dst, times)
    else:
        h_src, h_dst = bb.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src, dst_node_ids=dst, node_interact_times=times,
            edge_ids=g["edge_ids"][a:b], edges_are_positive=True,
            num_neighbors=HYPER["TGN"]["num_neighbors"])
    return head(h_src, h_dst).squeeze(-1)


def train_epoch(name, bb, head, opt, crit, g, lo, hi, device, max_batches: int) -> float:
    bb.train()
    head.train()
    if name == "TGN":
        bb.memory_bank.__init_memory_bank__()  # DyGLib: memory starts empty every epoch
    losses = []
    for i, (a, b) in enumerate(chunks(g["times"], lo, hi)):
        if max_batches and i >= max_batches:
            break
        logit = batch_logits(name, bb, head, g, a, b)
        y = torch.from_numpy(g["y"][a:b]).float().to(device)
        loss = crit(logit, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if name == "TGN":
            bb.memory_bank.detach_memory_bank()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def eval_stream(name, bb, head, g, lo, hi) -> np.ndarray:
    """Probabilities P(sign = +) for rows [lo, hi), scored in chronological batches."""
    bb.eval()
    head.eval()
    out = np.empty(hi - lo, dtype=np.float64)
    for a, b in chunks(g["times"], lo, hi):
        out[a - lo:b - lo] = torch.sigmoid(batch_logits(name, bb, head, g, a, b)).cpu().numpy()
    return out


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5


# ---------------------------------------------------------------------------
# One model, one seed
# ---------------------------------------------------------------------------

def make_ctx(df, n_nodes: int, split: dict, seed: int, graph_s: float):
    """The run_stream context (cut points, labels, test masks source) for one seed."""
    # names=CORE_FEATURES only lets _Ctx resolve its feature indices; no features are used.
    ctx = _Ctx(df, n_nodes, {"X": None, "E": None, "names": list(CORE_FEATURES)}, split, seed,
               SimpleNamespace(state=STATE))
    ctx.featurize_s = graph_s
    return ctx


def check_reference(dataset: str, y_te: np.ndarray, masks: dict) -> bool:
    """Assert that test labels and subset masks match the saved run_stream output, if present."""
    path = REFERENCE_DIR / "preds" / f"{dataset}_{STATE}_y.npz"
    if not path.exists():
        LOG.info("no reference labels at %s; row order not compared", path)
        return False
    ref = np.load(path)
    assert np.array_equal(ref["y"].astype(np.int64), np.asarray(y_te).astype(np.int64)), \
        "test labels differ from the run_stream order"
    ref_masks = sorted(k for k in ref.files if k.startswith("m_"))
    assert ref_masks == sorted(f"m_{s}" for s in masks), "subset set differs from run_stream"
    for sub, m in masks.items():
        assert np.array_equal(ref[f"m_{sub}"], np.asarray(m, dtype=bool)), f"mask {sub} differs"
    LOG.info("test labels and subset masks match %s", path)
    return True


def run_model(name: str, dataset: str, g: dict, ctx, split: dict, seed: int, args, device: str,
              out: Path) -> list[dict]:
    set_random_seed(seed)
    c1, c2, n = split["c1"], split["c2"], split["n"]
    y = g["y"]
    bb = build_backbone(name, g, device)
    head = MergeLayer(input_dim1=NODE_DIM, input_dim2=NODE_DIM, hidden_dim=NODE_DIM,
                      output_dim=1).to(device)
    # the TGN memory bank holds state, not weights: it is excluded from the optimiser
    weights = [p for k, p in bb.named_parameters() if not k.startswith("memory_bank.")]
    opt = torch.optim.Adam(weights + list(head.parameters()), lr=LR)
    n_pos = int(y[:c1].sum())
    n_neg = c1 - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("training rows contain a single sign")
    pos_weight = n_neg / n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    max_batches = args.max_train_batches

    best = {"auc": -np.inf, "epoch": 0, "state": None, "head": None, "mem": None}
    bad = 0
    fit_s = 0.0
    epochs_run = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_epoch(name, bb, head, opt, crit, g, 0, c1, device, max_batches)
        train_s = time.perf_counter() - t0
        fit_s += train_s
        train_mem = None
        if name == "TGN":
            train_mem = bb.memory_bank.backup_memory_bank()
        p_va = eval_stream(name, bb, head, g, c1, c2)  # TGN memory absorbs validation events
        val_auc = _auc(y[c1:c2], p_va)
        if name == "TGN":
            bb.memory_bank.reload_memory_bank(train_mem)  # validation events out of memory
        epochs_run = epoch
        LOG.info("%s %s seed=%d epoch %d: train loss %.4f, val AUC %.4f, train %.1fs",
                 dataset, name, seed, epoch, train_loss, val_auc, train_s)
        if val_auc > best["auc"] + 1e-12:
            best = {"auc": val_auc, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in bb.state_dict().items()},
                    "head": {k: v.detach().clone() for k, v in head.state_dict().items()},
                    "mem": train_mem}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                LOG.info("%s %s seed=%d: early stop after epoch %d", dataset, name, seed, epoch)
                break

    # restore the best checkpoint; the final passes stream val then test from its training memory
    bb.load_state_dict(best["state"])
    head.load_state_dict(best["head"])
    if name == "TGN":
        bb.memory_bank.reload_memory_bank(best["mem"])
    p_va = eval_stream(name, bb, head, g, c1, c2)
    p_te = eval_stream(name, bb, head, g, c2, n)
    val_auc = _auc(y[c1:c2], p_va)
    if abs(val_auc - best["auc"]) > 1e-4:
        LOG.warning("%s %s seed=%d: restored val AUC %.6f differs from best %.6f",
                    dataset, name, seed, val_auc, best["auc"])

    hyper = {"backbone": name, "state": STATE, "batch_size": BATCH_SIZE, "lr": LR,
             "max_epochs": args.epochs, "patience": args.patience, "best_epoch": best["epoch"],
             "epochs_run": epochs_run, "pos_weight": round(float(pos_weight), 6),
             "max_train_batches": max_batches, "time_feat_dim": TIME_DIM,
             "node_feat_dim": NODE_DIM, "edge_feat": "[sign, 1.0]", "device": device,
             **HYPER[name]}
    masks = subset_masks(ctx)
    rows = score_rows(ctx, p_va, p_te, masks, dataset, name, hyper, fit_s)
    if args.save_preds:
        save_predictions(out, dataset, STATE, name, seed, p_te, ctx.y01[ctx.te], masks)
    r = rows[0]
    LOG.info("RESULT %s %-9s seed=%d auc=%.4f macro_f1=%.4f f1_neg=%.4f brier=%.4f "
             "best_epoch=%d fit=%.1fs", dataset, name, seed, r["auc"], r["macro_f1"],
             r["f1_neg"], r["brier"], best["epoch"], fit_s)
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DyGFormer / TGN for link-sign prediction "
                                "(streaming protocol of lsp.run_stream).")
    p.add_argument("--dataset", default="bitcoin-alpha",
                   help="temporal dataset(s), comma-separated, or 'all'")
    p.add_argument("--model", default="all", choices=list(MODEL_NAMES) + ["all"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="seeds for torch, numpy and random, e.g. --seeds 0 1 2")
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    p.add_argument("--out", default="results/stream_dyg", help="output directory")
    p.add_argument("--save-preds", action="store_true",
                   help="save test probabilities and masks to <out>/preds/ (as run_stream does)")
    p.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="maximum epochs")
    p.add_argument("--patience", type=int, default=PATIENCE, help="early-stopping patience on val AUC")
    p.add_argument("--max-train-batches", type=int, default=0,
                   help="smoke tests only: train on at most K batches per epoch (0 = all)")
    return p.parse_args(argv)


def resolve_device(name: str) -> str:
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but CUDA is not available")
    return name


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    device = resolve_device(args.device)
    models = list(MODEL_NAMES) if args.model == "all" else [args.model]
    datasets = resolve_datasets(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for ds in datasets:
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
            for name in models:
                rows += run_model(name, ds, g, ctx, split, seed, args, device, out)

    if not rows:
        LOG.error("no results produced")
        return 1
    combined = write_results(out, rows)
    summary = write_summary(out, combined)
    LOG.info("wrote %s and %s", out / "results.csv", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
