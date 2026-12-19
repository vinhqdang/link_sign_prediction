"""IDP-DSN (Inductive Dual-Polarity modelling for dynamic signed networks, SIGIR'26) on the
link-sign streaming protocol of ``lsp.dyg_sign``.

    python -m lsp.ext.idp_dsn --dataset bitcoin-alpha --seeds 0 --device cuda \
        --out results/stream_ext --save-preds [--epochs N] [--max-train-batches K]

The model code is the authors' (``dypolar.model.IDP_DSN``, ``dypolar.data.TemporalNeighborFinder``),
imported from ``third_party_ext/idp_dsn`` (run ``scripts/fetch_ext.sh``). Nothing of it is copied
here. What this adapter changes, and why:

* Data. The authors' loader (``polar_style_split`` on ``ml_*.csv``) is replaced by the protocol's
  stream and split (``lsp.ext.common``). Node ids are shifted to 1-based, because the authors use
  0 for padding.
* Edge features. The authors feed the edge ``weight`` (the rating magnitude in Bitcoin) into the
  neighbour features, the walk features and the memory messages. Here it is the constant 1.0
  (presence), so only the sign carries information.
* Neighbourhood cut (protocol). The authors take neighbours with ``(time, idx) < (query time,
  query idx)``, which also admits same-timestamp events. The adapter's finder
  (``_StreamNeighborFinder``) uses the strict rule ``time < query time`` for every query and
  every walk hop, so same-timestamp events are never visible. Earlier events of the same batch
  with time < query time are visible, as the protocol allows.
* Memory. The authors update the node memory after each batch (``update_memory``). That order
  is kept: score, then update. Validation and test batches update the memory after they are
  scored, as the authors' eval loop does. Validation updates are removed again before the next
  training epoch, so validation events never enter training, and the final test pass starts from
  the best training state (the same handling as the TGN branch of ``lsp.dyg_sign``).
* Loss. The authors' objective (``trainer.py``): 3-way cross-entropy (negative, positive, null
  edge) on the batch plus as many sampled null edges, with their class weights, plus the
  orthogonality regulariser (``orth_lambda = 0.1``). The score is the sign logit
  ``logit_pos - logit_neg``. A binary sign BCE (as in ``lsp.dyg_sign``) was tried first; it
  stayed at the constant predictor for several epochs and then overfitted, with the same
  chronological val/test gap, so the authors' objective is kept.
* Hop times. ``sample_walks`` stores walk times in float32; a hop a few seconds before the
  query can round to after it and the time encoder's log1p then yields -inf/NaN. Relative walk
  times are clamped at zero (the adapter's finder).
* Batch size 200 (the protocol's batching) instead of the authors' 64.
* Optimiser, learning rate, weight decay, epochs, patience and model sizes are the authors'
  defaults (``main.py``): AdamW lr 1e-3 with weight decay 1e-3, emb_dim 64, hidden_dim 64,
  time_dim 32, heads 2, dropout 0.5, one layer, time-decay attention and gating on. Early
  stopping is on validation AUC (the authors use validation macro-F1), patience 5, epochs 100.
* Per-dataset hyperparameters: the README table (``--neighbors``, ``--walks``, ``--walk_len``,
  ``--time_decay``). ``reddit-body`` is not in the table, so it uses the ``main.py`` defaults.
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from lsp.ext.common import require_checkout, run_cli

NAME = "IDP-DSN"
CHECKOUT = "idp_dsn"

# README table (BitcoinAlpha, BitcoinOTC, Wiki-RfA, Epinions) and the main.py defaults for the rest.
DATASET_HP = {
    "bitcoin-alpha": {"neighbors": 128, "walks": 8, "walk_len": 2, "time_decay": 1e-7},
    "bitcoin-otc": {"neighbors": 32, "walks": 32, "walk_len": 2, "time_decay": 1e-8},
    "wiki-rfa": {"neighbors": 32, "walks": 16, "walk_len": 2, "time_decay": 1e-6},
    "reddit-body": {"neighbors": 128, "walks": 8, "walk_len": 2, "time_decay": 1e-7},  # defaults
}
AUTHOR_DEFAULTS = {"emb_dim": 64, "hidden_dim": 64, "time_dim": 32, "heads": 2, "dropout": 0.5,
                   "num_layers": 1, "orth_lambda": 0.1, "lr": 1e-3, "weight_decay": 1e-3,
                   "sample_strategy": "weighted"}


@lru_cache(maxsize=1)
def _authors():
    """Import the authors' classes (cached). Raises SystemExit if the checkout is missing."""
    root = str(require_checkout(CHECKOUT, "dypolar/model.py"))
    if root not in sys.path:
        sys.path.insert(0, root)
    from dypolar.data import TemporalNeighborFinder
    from dypolar.model import IDP_DSN
    return TemporalNeighborFinder, IDP_DSN


@lru_cache(maxsize=1)
def _finder_class():
    TemporalNeighborFinder, _ = _authors()

    class _StreamNeighborFinder(TemporalNeighborFinder):
        """The authors' finder with the strict-before-time rule.

        Every candidate has time < cutoff_time (the query time, or the hop time in a walk).
        Passing ``cutoff_idx=None`` makes the base class use the key (time, -inf), so the
        authors' (time, idx) key, which admits same-timestamp events, is not used.
        """

        def get_candidates(self, nid, cutoff_time, cutoff_idx):
            return super().get_candidates(nid, float(cutoff_time), None)

        def get_random_walk_context(self, *args, **kwargs):
            """The authors' walks, with relative times clamped at zero.

            ``sample_walks`` stores hop times in float32 (data.py), whose spacing is 8-16 s at
            the stream-relative times here. A hop event a few seconds before the query can then
            round to a time after it, giving a small negative relative time, and the time
            encoder's log1p turns -1 into -inf and anything below into NaN. The true relative
            time is positive (every candidate is strictly earlier), so zero is the closest
            representable value.
            """
            out = super().get_random_walk_context(*args, **kwargs)
            if out[1] is None:
                return out
            return (out[0], out[1].clamp(min=0.0), *out[2:])

    return _StreamNeighborFinder


class IDPAdapter:
    """Glue between ``lsp.ext.common`` and ``dypolar.model.IDP_DSN``."""

    lr = AUTHOR_DEFAULTS["lr"]
    aux_weight = AUTHOR_DEFAULTS["orth_lambda"]
    loss_name = "authors' 3-way CE with sampled null edges + orth"

    def __init__(self, g: dict, n_nodes: int, device: str, args, dataset: str, seed: int):
        _, IDP_DSN = _authors()
        hp = dict(DATASET_HP[dataset])
        self.hyper = {"neighbors": hp["neighbors"], "walks": hp["walks"],
                      "walk_len": hp["walk_len"], "time_decay": hp["time_decay"],
                      **{k: v for k, v in AUTHOR_DEFAULTS.items() if k not in ("lr",)},
                      "optimizer": "AdamW", "lr_authors": AUTHOR_DEFAULTS["lr"],
                      "node_ids": "1-based", "time_origin": "stream start"}
        self.device = device
        self.eval_seed = 1000 + seed
        self._neg_rng = np.random.default_rng(seed)
        self._neg_pool = None
        self.finder = _finder_class()(
            g["src"], g["dst"], g["times"], g["sign"], g["weight"], g["edge_ids"], n_nodes,
            seed=seed, sample_strategy=AUTHOR_DEFAULTS["sample_strategy"],
            time_decay_factor=hp["time_decay"])
        self.module = IDP_DSN(
            num_nodes=n_nodes, emb_dim=AUTHOR_DEFAULTS["emb_dim"], time_dim=AUTHOR_DEFAULTS["time_dim"],
            hidden_dim=AUTHOR_DEFAULTS["hidden_dim"], heads=AUTHOR_DEFAULTS["heads"],
            dropout=AUTHOR_DEFAULTS["dropout"], num_neighbors=hp["neighbors"], num_walks=hp["walks"],
            walk_len=hp["walk_len"], num_layers=AUTHOR_DEFAULTS["num_layers"],
            use_time_decay_attn=True, use_gate=True).to(device)

    # --- optimiser and modes -------------------------------------------------------------
    def optimizer(self):
        return torch.optim.AdamW(self.module.parameters(), lr=self.lr,
                                 weight_decay=AUTHOR_DEFAULTS["weight_decay"])

    def train(self):
        self.module.train()

    def eval(self):
        self.module.eval()

    def begin_eval(self):
        self.finder.rng = np.random.default_rng(self.eval_seed)

    # --- batch interface -------------------------------------------------------------------
    def logits(self, g: dict, a: int, b: int):
        """Sign logit logit_pos - logit_neg for rows [a, b), and the orthogonality loss."""
        dev = self.device
        src = torch.as_tensor(np.array(g["src"][a:b]), device=dev)
        dst = torch.as_tensor(np.array(g["dst"][a:b]), device=dev)
        ts = torch.as_tensor(np.array(g["times"][a:b]), dtype=torch.float64, device=dev)
        eidx = torch.as_tensor(np.array(g["edge_ids"][a:b]), device=dev)
        sign = torch.as_tensor(np.array(g["sign"][a:b]), device=dev)
        weight = torch.ones(b - a, dtype=torch.float32, device=dev)  # presence, not a rating
        out, orth = self.module(src, dst, ts, sign, weight, eidx, self.finder)
        return out[:, 1] - out[:, 0], orth

    def train_loss(self, g: dict, a: int, b: int, lo: int, hi: int):
        """The authors' objective (trainer.py, train_epoch): three-class cross-entropy over the
        real edges of the batch (class 0 negative, 1 positive) and as many sampled non-edges
        (class 2), with their class weights sqrt(total / count) normalised to mean 1, plus
        orth_lambda times the orthogonality loss. Non-edges pair a source and a destination
        drawn uniformly from those of the training rows [lo, hi) (their NegativeEdgeSampler)
        and reuse the batch's times. Labels are used only as targets, never as inputs.
        """
        dev = self.device
        if self._neg_pool is None or self._neg_pool[0] != (lo, hi):
            self._neg_pool = ((lo, hi), np.unique(g["src"][lo:hi]), np.unique(g["dst"][lo:hi]))
        _, src_uni, dst_uni = self._neg_pool
        k = b - a
        neg_src = src_uni[self._neg_rng.integers(0, len(src_uni), k)]
        neg_dst = dst_uni[self._neg_rng.integers(0, len(dst_uni), k)]
        src = np.concatenate([np.asarray(g["src"][a:b]), neg_src])
        dst = np.concatenate([np.asarray(g["dst"][a:b]), neg_dst])
        ts = np.concatenate([np.asarray(g["times"][a:b])] * 2)
        eidx = np.concatenate([np.asarray(g["edge_ids"][a:b])] * 2)
        cls = np.concatenate([np.asarray(g["y"][a:b]), np.full(k, 2)])
        t = lambda x, dt=None: torch.as_tensor(x, dtype=dt, device=dev)
        zeros = torch.zeros(2 * k, dtype=torch.float32, device=dev)  # sign/weight inputs unused
        out, orth = self.module(t(src), t(dst), t(ts, torch.float64), zeros.long(), zeros,
                                t(eidx), self.finder)
        cls_t = t(cls, torch.long)
        counts = torch.bincount(cls_t, minlength=3).float()
        w = torch.sqrt(counts.sum() / (counts + 1e-6))
        w = w / w.mean()
        return F.cross_entropy(out, cls_t, weight=w) + self.aux_weight * orth

    def observe(self, g: dict, a: int, b: int) -> None:
        """Memory update with the true signs of [a, b). Call only after the batch is scored."""
        dev = self.device
        src = torch.as_tensor(np.array(g["src"][a:b]), device=dev)
        dst = torch.as_tensor(np.array(g["dst"][a:b]), device=dev)
        ts = torch.as_tensor(np.array(g["times"][a:b]), dtype=torch.float64, device=dev)
        sign = torch.as_tensor(np.array(g["sign"][a:b]), device=dev)
        weight = torch.ones(b - a, dtype=torch.float32, device=dev)
        self.module.update_memory(src, dst, ts, sign, weight)

    def end_batch(self) -> None:
        pass

    # --- node memory (the only state besides the weights) ----------------------------------
    _MEM = ("memory_pos", "memory_neg", "last_update")

    def reset_state(self) -> None:
        self.module.reset_memory()

    def snapshot_state(self):
        return {k: getattr(self.module, k).detach().clone() for k in self._MEM}

    def restore_state(self, snap) -> None:
        if snap is None:
            return
        with torch.no_grad():
            for k, v in snap.items():
                getattr(self.module, k).copy_(v)


def make_adapter(g, n_nodes, device, args, dataset, seed):
    return IDPAdapter(g, n_nodes, device, args, dataset, seed)


def main(argv=None) -> int:
    return run_cli(NAME, make_adapter, argv, description=(
        "IDP-DSN (authors' code and objective, sign logit) on the link-sign streaming protocol."))


if __name__ == "__main__":
    sys.exit(main())
