"""SEMBA (Sharma et al., CIKM 2023) for link-sign prediction under the streaming protocol of lsp.dyg_sign.

    python -m lsp.ext.semba --dataset bitcoin-alpha --variant orig clean --seeds 0 \
        --device cuda --out results/stream_semba/ --save-preds

Both variants use SEMBA's native sign task (``sign_class``: BCE on positive events plus
``neg_wt`` times BCE on negative events, ``neg_wt`` = 1). The link and null-edge objectives of
``signlink_class`` and ``link_pred`` are not used.

* ``orig`` (reported as ``SEMBA-orig``): the authors' update semantics, kept on purpose so that
  the leak can be measured. ``STGNN.forward(..., to_update=True)`` appends a batch's own edges
  (and |rating| weights) to the seen-edge graph before the batch's embeddings are computed, so
  a batch is scored with its own edges. Edge weights are |rating| on Bitcoin, and 1 on wiki-rfa
  and reddit-body, as in the authors' loaders.
* ``clean`` (reported as ``SEMBA``): each batch is scored from memory and seen edges that hold
  only earlier batches. Then memory and seen edges take that batch with its true signs. The
  edge weight is the sign (+1 / -1), never |rating|.

Protocol (shared with lsp.dyg_sign): the split, subsets, validation macro-F1 threshold and
output files come from lsp.run_stream; batches are at most 200 rows and never split a
timestamp group; memory is reset at the start of each epoch; after the training pass the
training memory is backed up, the validation pass runs, and the training memory is restored;
early stopping is on validation AUC, and the final validation and test passes start from the
training memory of the best epoch. Outputs are results.csv, summary.md and, with
--save-preds, preds/ (state ``stream``).

SEMBA's code is not vendored. It is imported from the checkout third_party_ext/semba
(scripts/fetch_ext_semba.sh, commit SEMBA_COMMIT). Three shims are installed only when a
package is missing: ``torch.jit.script`` (an alias when this torch build does not export it),
``torch_scatter`` (pure-torch scatter sum/mean/max) and ``torch_sparse.coalesce`` (a stub; only
SEMBA's SGCN baseline calls it). The shims are recorded in ``hyperparams`` as ``backends``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from lsp import dyg_sign as dg
from lsp.data import DATASETS, _download, load_dataset
from lsp.run_stream import (save_predictions, score_rows, stream_split, subset_masks,
                            write_results, write_summary)
from lsp.third_party.dyglib.utils.utils import set_random_seed

LOG = logging.getLogger("lsp.ext.semba")
ROOT = Path(__file__).resolve().parents[2]
SEMBA_DIR = ROOT / "third_party_ext" / "semba"
SEMBA_COMMIT = "ae75932dd93e7f7bde3f88b038a2ffc9f874d56a"
STATE = dg.DEFAULT_STATE
BATCH_SIZE = dg.BATCH_SIZE
PATIENCE = 20  # the authors' parser has no early-stopping patience (early_stop_offset is unused)
NEG_WT = 1.0  # SEMBA's neg_wt default
NUM_FEATS = 8  # parser.py: num_feats 8, feat_type zeros
EMBED_DIM = 64  # parser.py embedding_dim
NUM_LAYERS = 2  # parser.py num_layers (not used by the semba branch)
# STGNN defaults, which the authors' train.py also uses: memory_dim 64, time_dim 32,
# dropout 0.5, nbr_size 10 (the last two only in the tgn-style neighbour loader).
MEMORY_DIM, TIME_DIM, DROPOUT, NBR_SIZE = 64, 32, 0.5, 10
SCHED = {"mode": "max", "factor": 0.5, "patience": 5, "min_lr": 1e-6}
# "noleak": the authors' edge weights (|rating| on Bitcoin, 1 elsewhere) but scored before the
# batch is added, as "clean" is. orig vs noleak isolates the same-batch leak; noleak vs clean
# isolates the weight semantics (past |rating| vs past sign). Analysis variant only.
VARIANTS = {"orig": "SEMBA-orig", "noleak": "SEMBA-orig-noleak", "clean": "SEMBA"}
SEEN_ATTRS = ("seen_pos_ei", "seen_neg_ei", "seen_pos_times", "seen_neg_times",
              "seen_pos_weights", "seen_neg_weights", "seen_times", "seen_weights", "seen_ei")

# Authors' settings: the sign_class row of best_run_details.csv (BitcoinAlpha-1, BitcoinOTC-1,
# wikirfa). reddit-body has no row, so parser.py's defaults (lr 0.01, 10 epochs) are used.
DATASET_CFG = {
    "bitcoin-alpha": {"lr": 0.01, "epochs": 15, "bitcoin": True},
    "bitcoin-otc": {"lr": 0.01, "epochs": 15, "bitcoin": True},
    "wiki-rfa": {"lr": 0.001, "epochs": 20, "bitcoin": False},
    "reddit-body": {"lr": 0.01, "epochs": 10, "bitcoin": False},
}

_BACKENDS: dict | None = None
_STGNN = None


# ---------------------------------------------------------------------------
# Importing SEMBA's model code
# ---------------------------------------------------------------------------

def _torch_scatter_shim() -> types.ModuleType:
    """Pure-torch scatter_sum / scatter_mean / scatter_max along dim 0 (torch_scatter API subset)."""

    def _index(index, src):
        return index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)

    def scatter_sum(src, index, dim=0, out=None, dim_size=None):
        assert dim == 0
        size = (int(dim_size) if dim_size is not None else int(index.max()) + 1,) + tuple(src.shape[1:])
        return torch.zeros(size, dtype=src.dtype, device=src.device).scatter_add_(0, _index(index, src), src)

    def scatter_mean(src, index, dim=0, out=None, dim_size=None):
        total = scatter_sum(src, index, dim=dim, dim_size=dim_size)
        count = torch.zeros(total.size(0), dtype=src.dtype, device=src.device)
        count.scatter_add_(0, index, torch.ones_like(index, dtype=src.dtype))
        return total / count.clamp(min=1).view(-1, *([1] * (src.dim() - 1)))

    def scatter_max(src, index, dim=0, out=None, dim_size=None):
        # returns (values, argmax) like torch_scatter; empty groups get 0 and argmax == src.size(0)
        assert dim == 0 and src.dim() == 1, "shim supports 1-D scatter_max only"
        size = int(dim_size) if dim_size is not None else int(index.max()) + 1
        lowest = torch.iinfo(src.dtype).min if not src.is_floating_point() else float("-inf")
        vals = torch.full((size,), lowest, dtype=src.dtype, device=src.device)
        vals.scatter_reduce_(0, index, src, reduce="amax", include_self=True)
        count = torch.zeros(size, dtype=torch.long, device=src.device).scatter_add_(
            0, index, torch.ones_like(index))
        vals = torch.where(count > 0, vals, torch.zeros_like(vals))
        positions = torch.arange(src.size(0), device=src.device)
        hit = src == vals[index]
        cand = torch.where(hit, positions, torch.full_like(positions, src.size(0)))
        argmax = torch.full((size,), src.size(0), dtype=torch.long, device=src.device)
        argmax.scatter_reduce_(0, index, cand, reduce="amin", include_self=True)
        return vals, argmax

    mod = types.ModuleType("torch_scatter")
    mod.scatter = lambda src, index, dim=0, out=None, dim_size=None, reduce="sum": (
        scatter_mean(src, index, dim, out, dim_size) if reduce == "mean" else
        scatter_sum(src, index, dim, out, dim_size))
    mod.scatter_sum = scatter_sum
    mod.scatter_mean = scatter_mean
    mod.scatter_max = scatter_max
    return mod


def _install_compat() -> dict:
    """Install the shims that are needed; real packages are always preferred."""
    global _BACKENDS
    if _BACKENDS is not None:
        return _BACKENDS
    backends = {}
    if not hasattr(torch.jit, "script") and hasattr(torch.jit._script, "script"):
        torch.jit.script = torch.jit._script.script  # this torch build does not export the alias
        backends["torch.jit.script"] = "alias"
    try:
        import torch_scatter  # noqa: F401
        backends["torch_scatter"] = "package"
    except Exception:
        sys.modules["torch_scatter"] = _torch_scatter_shim()
        backends["torch_scatter"] = "shim"
    try:
        import torch_sparse  # noqa: F401
        backends["torch_sparse"] = "package"
    except Exception:
        stub = types.ModuleType("torch_sparse")

        def coalesce(*args, **kwargs):
            raise NotImplementedError("torch_sparse.coalesce is only used by SEMBA's SGCN baseline")

        stub.coalesce = coalesce
        sys.modules["torch_sparse"] = stub
        backends["torch_sparse"] = "stub"
    _BACKENDS = backends
    return backends


def load_semba():
    """Return SEMBA's STGNN class from the checkout (raises FileNotFoundError if it is missing)."""
    global _STGNN
    if _STGNN is not None:
        return _STGNN
    if not (SEMBA_DIR / "model_wrapper.py").is_file():
        raise FileNotFoundError(f"{SEMBA_DIR} is missing; run scripts/fetch_ext_semba.sh")
    _install_compat()
    if str(SEMBA_DIR) not in sys.path:
        sys.path.insert(0, str(SEMBA_DIR))
    from model_wrapper import STGNN  # SEMBA's module; it pulls in src/semba.py and the baselines
    _STGNN = STGNN
    return STGNN


def reset_stream(model) -> None:
    """Empty memory and seen edges, with SEMBA's weight buffers in the shape the message needs.

    SEMBA's initial weight buffers are (0,) long. The message is concatenated with the time
    encoding, so an empty seen-edge set (the first batch of a stream) needs (0, 1) float.
    """
    model.reset_memory()
    dev = model.seen_ei.device
    for k in ("seen_pos_weights", "seen_neg_weights", "seen_weights"):
        setattr(model, k, torch.empty(0, 1, dtype=torch.float32, device=dev))


def build_model(STGNN, n_nodes: int, device: str, seed: int):
    """SEMBA with the authors' sign_class configuration, freshly initialised for ``seed``."""
    set_random_seed(seed)
    model = STGNN("semba", "sign_class", NUM_FEATS, n_nodes, EMBED_DIM, NUM_LAYERS,
                  memory_dim=MEMORY_DIM, time_dim=TIME_DIM, dropout=DROPOUT, nbr_size=NBR_SIZE,
                  device=device)
    model = model.to(device)
    reset_stream(model)
    return model


# ---------------------------------------------------------------------------
# Edge weights
# ---------------------------------------------------------------------------

def bitcoin_abs_rating(name: str, df: pd.DataFrame) -> np.ndarray:
    """|rating| of each row of ``load_dataset(name)``.

    lsp.data keeps only the sign of a Bitcoin rating. This replays ``read_bitcoin`` and
    ``standardize`` with the magnitude kept, and checks that the rows equal ``df`` exactly.
    """
    spec = DATASETS[name]
    path = spec.raw_path()
    if not path.exists():
        _download(spec.url, path)
    raw = pd.read_csv(path, header=None, names=["src", "dst", "rating", "time"])
    raw = raw[raw["rating"] != 0]
    sub = pd.DataFrame({
        "src": raw["src"].to_numpy(), "dst": raw["dst"].to_numpy(),
        "sign": np.where(raw["rating"].to_numpy() > 0, 1, -1),
        "time": raw["time"].to_numpy().astype(np.int64),
        "absr": np.abs(raw["rating"].to_numpy()).astype(np.float64),
    })
    sub = sub.dropna(subset=["src", "dst", "sign", "time"])
    sub = sub[sub["src"].astype(str) != sub["dst"].astype(str)]
    codes, _ = pd.factorize(pd.concat([sub["src"], sub["dst"]], ignore_index=True).astype(str))
    m = len(sub)
    out = pd.DataFrame({
        "src": codes[:m].astype(np.int64), "dst": codes[m:].astype(np.int64),
        "sign": sub["sign"].to_numpy().astype(np.int64),
        "time": sub["time"].to_numpy().astype(np.int64), "absr": sub["absr"].to_numpy(),
    })
    out = out[out["src"] != out["dst"]]
    out = out.sort_values("time", kind="stable").reset_index(drop=True)
    same = (np.array_equal(out["src"].to_numpy(), df["src"].to_numpy())
            and np.array_equal(out["dst"].to_numpy(), df["dst"].to_numpy())
            and np.array_equal(out["sign"].to_numpy(), df["sign"].to_numpy())
            and np.array_equal(out["time"].to_numpy(), df["time"].to_numpy()))
    if not same:
        raise ValueError(f"|rating| rows of {name} do not match load_dataset row by row")
    return out["absr"].to_numpy()


def edge_weights(variant: str, dataset: str, df: pd.DataFrame, abs_rating=None) -> np.ndarray:
    """Per-row edge weight. ``clean``: the sign. ``orig``: |rating| (Bitcoin) or 1 (others)."""
    sign = np.where(df["sign"].to_numpy() > 0, 1.0, -1.0)
    if variant == "clean":
        return sign
    # orig and noleak: the authors' weights
    if DATASET_CFG[dataset]["bitcoin"]:
        return np.asarray(abs_rating if abs_rating is not None else bitcoin_abs_rating(dataset, df),
                          dtype=np.float64)
    return np.ones(len(df), dtype=np.float64)


# ---------------------------------------------------------------------------
# Stream, batches and passes
# ---------------------------------------------------------------------------

class Stream:
    """The whole stream as device tensors (node ids 0..n-1, unix-second times, labels, weights)."""

    def __init__(self, df: pd.DataFrame, weights: np.ndarray, device: str):
        self.n = len(df)
        self.src = torch.tensor(np.array(df["src"], dtype=np.int64), device=device)
        self.dst = torch.tensor(np.array(df["dst"], dtype=np.int64), device=device)
        self.t = torch.tensor(np.array(df["time"], dtype=np.int64), device=device)
        self.y = torch.tensor((np.array(df["sign"]) > 0).astype(np.int64), device=device)
        self.w = torch.tensor(np.array(weights, dtype=np.float32).reshape(-1, 1), device=device)
        self.times = df["time"].to_numpy()  # batch cut points respect timestamp groups


def _batch(S: Stream, a: int, b: int) -> SimpleNamespace:
    s, d, t, y, w = S.src[a:b], S.dst[a:b], S.t[a:b], S.y[a:b], S.w[a:b]
    pos = y == 1
    neg = ~pos
    return SimpleNamespace(
        src=s, dst=d, y=y, pos_ei=torch.stack([s[pos], d[pos]]), neg_ei=torch.stack([s[neg], d[neg]]),
        t_pos=t[pos], t_neg=t[neg], w_pos=w[pos], w_neg=w[neg])


def _logits(model, x, B, variant: str):
    """Sign logits of the batch. ``orig`` updates memory and seen edges inside the forward pass."""
    z = model(x, B.pos_ei, B.neg_ei, B.t_pos, B.t_neg, B.w_pos, B.w_neg,
              to_update=(variant == "orig"))
    return model.lin(torch.cat([z[B.src], z[B.dst]], dim=1)).squeeze(-1)


def _advance(model, B, variant: str) -> None:
    """``clean``/``noleak``: add the batch to memory and seen edges, after it was scored."""
    if variant in ("clean", "noleak"):
        model.update_memory(B.pos_ei, B.neg_ei, B.t_pos, B.t_neg, B.w_pos, B.w_neg)
    model.mem_model.detach()


def sign_loss(logit, y):
    """SEMBA's sign_class loss: BCE on positive events + neg_wt * BCE on negative events."""
    pos = y == 1
    loss = logit.new_zeros(())
    if bool(pos.any()):
        loss = loss + F.binary_cross_entropy_with_logits(logit[pos], torch.ones_like(logit[pos]))
    if bool((~pos).any()):
        neg = logit[~pos]
        loss = loss + NEG_WT * F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg))
    return loss


def train_pass(model, opt, S: Stream, x, lo: int, hi: int, variant: str, max_batches: int) -> float:
    model.train()
    total, count = 0.0, 0
    for i, (a, b) in enumerate(dg.chunks(S.times, lo, hi)):
        if max_batches and i >= max_batches:
            break
        B = _batch(S, a, b)
        loss = sign_loss(_logits(model, x, B, variant), B.y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        _advance(model, B, variant)
        total += loss.detach().item() * (b - a)
        count += b - a
    return total / max(count, 1)


@torch.no_grad()
def eval_pass(model, S: Stream, x, lo: int, hi: int, variant: str):
    """Probabilities P(sign = +) for rows [lo, hi), streamed; also the mean sign loss."""
    model.eval()  # SEMBA flushes its pending messages into memory here
    p = np.empty(hi - lo, dtype=np.float64)
    total = 0.0
    for a, b in dg.chunks(S.times, lo, hi):
        B = _batch(S, a, b)
        logit = _logits(model, x, B, variant)
        total += sign_loss(logit, B.y).item() * (b - a)
        p[a - lo:b - lo] = torch.sigmoid(logit).cpu().numpy()
        _advance(model, B, variant)
    return p, total / max(hi - lo, 1)


def snapshot(model) -> dict:
    """Memory, message stores and seen edges (tensors are replaced, never edited in place)."""
    m = model.mem_model
    return {
        "mem": (m.memory_pos.clone(), m.memory_neg.clone(),
                m.last_update_pos.clone(), m.last_update_neg.clone()),
        "stores": (dict(m.msg_s_store_pos), dict(m.msg_s_store_neg),
                   dict(m.msg_d_store_pos), dict(m.msg_d_store_neg)),
        "seen": {k: getattr(model, k) for k in SEEN_ATTRS},
        "disc": list(model.disc_timecuts),
    }


def restore(model, snap: dict) -> None:
    m = model.mem_model
    with torch.no_grad():
        m.memory_pos.copy_(snap["mem"][0])
        m.memory_neg.copy_(snap["mem"][1])
        m.last_update_pos.copy_(snap["mem"][2])
        m.last_update_neg.copy_(snap["mem"][3])
    m.msg_s_store_pos, m.msg_s_store_neg, m.msg_d_store_pos, m.msg_d_store_neg = (
        dict(d) for d in snap["stores"])
    for k, v in snap["seen"].items():
        setattr(model, k, v)
    model.disc_timecuts = list(snap["disc"])


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5


def stream_scores(STGNN, variant: str, S: Stream, n_nodes: int, device: str, seed: int) -> np.ndarray:
    """Untrained model streamed over the whole stream (used by the tests and smoke checks)."""
    model = build_model(STGNN, n_nodes, device, seed)
    x = torch.zeros(n_nodes, NUM_FEATS, device=device)
    p, _ = eval_pass(model, S, x, 0, S.n, variant)
    return p


# ---------------------------------------------------------------------------
# One variant, one dataset, one seed
# ---------------------------------------------------------------------------

def run_variant(STGNN, variant: str, dataset: str, df: pd.DataFrame, n_nodes: int, split: dict,
                S: Stream, y01: np.ndarray, seed: int, args, device: str):
    """Train with early stopping on validation AUC, then stream validation and test."""
    cfg = DATASET_CFG[dataset]
    c1, c2, n = split["c1"], split["c2"], split["n"]
    max_epochs = args.epochs or cfg["epochs"]
    x = torch.zeros(n_nodes, NUM_FEATS, device=device)
    model = build_model(STGNN, n_nodes, device, seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, **SCHED)

    best = {"auc": -np.inf, "epoch": 0, "params": None, "mem": None}
    bad, fit_s, epochs_run = 0, 0.0, 0
    for epoch in range(1, max_epochs + 1):
        reset_stream(model)  # the authors reset memory at the start of every epoch
        t0 = time.perf_counter()
        train_loss = train_pass(model, opt, S, x, 0, c1, variant, args.max_train_batches)
        train_s = time.perf_counter() - t0
        fit_s += train_s
        snap = snapshot(model)  # training memory, before validation touches it
        p_va, val_loss = eval_pass(model, S, x, c1, c2, variant)
        val_auc = _auc(y01[c1:c2], p_va)
        restore(model, snap)
        model.train()
        sched.step(val_loss)
        epochs_run = epoch
        LOG.info("%s %s seed=%d epoch %d: train loss %.4f, val loss %.4f, val AUC %.4f, train %.1fs",
                 dataset, VARIANTS[variant], seed, epoch, train_loss, val_loss, val_auc, train_s)
        if val_auc > best["auc"] + 1e-12:
            best = {"auc": val_auc, "epoch": epoch,
                    "params": [p.detach().clone() for p in model.parameters()], "mem": snap}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                LOG.info("%s %s seed=%d: early stop after epoch %d", dataset, VARIANTS[variant],
                         seed, epoch)
                break
    if best["params"] is None:
        raise RuntimeError("no finite validation AUC; nothing to restore")

    with torch.no_grad():
        for p, q in zip(model.parameters(), best["params"]):
            p.copy_(q)
    restore(model, best["mem"])
    p_va, _ = eval_pass(model, S, x, c1, c2, variant)
    p_te, _ = eval_pass(model, S, x, c2, n, variant)
    val_auc = _auc(y01[c1:c2], p_va)
    if abs(val_auc - best["auc"]) > 1e-4:
        LOG.warning("%s %s seed=%d: restored val AUC %.6f differs from best %.6f", dataset,
                    VARIANTS[variant], seed, val_auc, best["auc"])

    weight_desc = {"clean": "sign",
                   "orig": "abs_rating" if cfg["bitcoin"] else "ones",
                   "noleak": "abs_rating" if cfg["bitcoin"] else "ones"}[variant]
    hyper = {"backbone": "SEMBA", "variant": variant, "task": "sign_class", "state": STATE,
             "batch_size": BATCH_SIZE, "lr": cfg["lr"], "max_epochs": max_epochs,
             "patience": PATIENCE, "best_epoch": best["epoch"], "epochs_run": epochs_run,
             "max_train_batches": args.max_train_batches, "neg_wt": NEG_WT,
             "edge_weight": weight_desc, "num_feats": NUM_FEATS, "feat_type": "zeros",
             "embedding_dim": EMBED_DIM, "memory_dim": MEMORY_DIM, "time_dim": TIME_DIM,
             "dropout": DROPOUT, "nbr_size": NBR_SIZE,
             "scheduler": "ReduceLROnPlateau(max, val loss)", "semba_commit": SEMBA_COMMIT,
             "device": device, "backends": dict(_BACKENDS or {})}
    return p_va, p_te, fit_s, hyper


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SEMBA for link-sign prediction (streaming protocol "
                                "of lsp.dyg_sign).")
    p.add_argument("--dataset", default="bitcoin-alpha",
                   help="comma-separated: " + ", ".join(DATASET_CFG))
    p.add_argument("--variant", nargs="+", default=["orig", "clean"], choices=list(VARIANTS),
                   help="orig = authors' update order (leaky); clean = protocol-correct")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    p.add_argument("--out", default="results/stream_semba", help="output directory")
    p.add_argument("--save-preds", action="store_true",
                   help="save test probabilities and masks to <out>/preds/")
    p.add_argument("--epochs", type=int, default=None,
                   help="maximum epochs (default: the authors' value for the dataset)")
    p.add_argument("--max-train-batches", type=int, default=0,
                   help="smoke tests only: train on at most K batches per epoch (0 = all)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    device = dg.resolve_device(args.device)
    datasets = [s.strip() for s in args.dataset.split(",") if s.strip()]
    unknown = [d for d in datasets if d not in DATASET_CFG]
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}; known: {list(DATASET_CFG)}")
    STGNN = load_semba()
    LOG.info("SEMBA %s, backends %s", SEMBA_COMMIT, _BACKENDS)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for ds in datasets:
        df, n_nodes = load_dataset(ds)
        split = stream_split(df)
        y01 = (df["sign"].to_numpy() > 0).astype(np.int64)
        abs_r = bitcoin_abs_rating(ds, df) if (DATASET_CFG[ds]["bitcoin"]
                                               and ({"orig", "noleak"} & set(args.variant))) else None
        LOG.info("%s: %d events, %d nodes, cuts=(%d, %d)", ds, split["n"], n_nodes,
                 split["c1"], split["c2"])
        for seed in args.seeds:
            ctx = dg.make_ctx(df, n_nodes, split, seed, graph_s=0.0)
            masks = subset_masks(ctx)
            dg.check_reference(ds, ctx.y01[ctx.te], masks)
            for variant in args.variant:
                name = VARIANTS[variant]
                S = Stream(df, edge_weights(variant, ds, df, abs_r), device)
                p_va, p_te, fit_s, hyper = run_variant(STGNN, variant, ds, df, n_nodes, split, S,
                                                       y01, seed, args, device)
                new = score_rows(ctx, p_va, p_te, masks, ds, name, hyper, fit_s)
                if args.save_preds:
                    save_predictions(out, ds, STATE, name, seed, p_te, ctx.y01[ctx.te], masks)
                rows += new
                r = new[0]
                LOG.info("RESULT %s %-10s seed=%d auc=%.4f macro_f1=%.4f f1_neg=%.4f brier=%.4f "
                         "best_epoch=%d fit=%.1fs", ds, name, seed, r["auc"], r["macro_f1"],
                         r["f1_neg"], r["brier"], hyper["best_epoch"], fit_s)
    if not rows:
        LOG.error("no results produced")
        return 1
    combined = write_results(out, rows)
    summary = write_summary(out, combined)
    LOG.info("wrote %s and %s", out / "results.csv", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
