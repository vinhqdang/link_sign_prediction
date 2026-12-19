"""PolarDSN (Kim, Lee, Kim; CIKM'24) on the link-sign streaming protocol of ``lsp.dyg_sign``.

    python -m lsp.ext.polardsn --dataset bitcoin-alpha --seeds 0 --device cuda \
        --out results/stream_ext --save-preds [--epochs N] [--max-train-batches K]

The authors' code is public (https://github.com/kmj0792/PolarDSN, commit 2507ce8, code in its
``PolarDSN/`` directory). It is imported from ``third_party_ext/polardsn/PolarDSN`` (run
``scripts/fetch_ext.sh``); nothing of it is copied here. Model classes used as they are: the
random-walk and position encoders, the sampling and the attention of ``module.POLAR``, and the
temporal walk structure of ``graph.NeighborFinder``.

What this adapter changes, and why:

* Data. The authors' loader (``main.py``: ``ml_*.csv`` with their own mask, train, val and test
  flags) is replaced by the protocol's stream and split (``lsp.ext.common``). Node ids are
  1-based, as the authors' README requires.
* Edge features. The authors' edge features are ``[weight, direction]`` (plus the sign used in
  the walk features). Here ``weight`` is the constant 1.0 (presence), so the model sees the sign
  and the direction only. The rating magnitude never reaches the model.
* Neighbourhood cut (protocol). The authors take neighbours with ``find_before``: the walk
  position of the query edge with a tie correction, which misses the last same-timestamp group
  of each node's list (see the findings). ``_StreamNeighborFinder`` replaces that with the strict
  rule ``time < query or hop time`` for every lookup, so same-timestamp events are never visible.
  The co-occurrence features (``generate_edge_embedding``, ``module.py``) already use the strict
  rule ``ts < query time`` and are used unchanged. Earlier events of the same batch with time <
  query time are visible, as the protocol allows.
* Loss. The authors train a 3-way classifier (negative, positive, null) with cross-entropy on
  random null pairs, and also score random pairs. The protocol is sign prediction, so only the
  sign head is used: the logit is ``logit_pos - logit_neg`` and the loss is BCE with
  ``pos_weight`` as in ``lsp.dyg_sign``. Random null pairs are not sampled; the model is called
  on the real pairs only (the authors' ``contrast_for_multiclass`` also needs a second pair set,
  which is passed as the real pairs and whose output is ignored).
* The sign of an edge is not passed to the model as a query input: ``contrast_for_multiclass``
  takes the labels, but the model's ``find_k_hop`` ignores them (``graph.py``), and a constant
  array is passed.
* Batch size 200 (the protocol's batching) instead of the authors' 64 (validation and test
  batches of 30/32 in the authors' eval).
* Optimiser, learning rate (1e-3), epochs (100), early-stopping patience (5) and model sizes
  (``pos_dim = time_dim = 64``, ``edge_embedding = concat``, ``neigh_agg = rnn``,
  ``path_agg = mean``, ``walk_type = before``, ``direction = add``, ``co_occ = learn_add``,
  ``pos_sample = binary``) are the authors' defaults. Early stopping is on validation AUC (the
  authors use validation accuracy and F1), patience 5.
* Per-dataset hyperparameters from the README (``--n_degree``, ``--n_layer``, ``--bias``,
  ``--train_time_encoding``). ``reddit-body`` is not in the README and uses the ``get_args``
  defaults.
* Memory. The model has no node memory; the streaming behaviour comes from the neighbour cut.
  Validation and test events are used after they are scored, and validation events do not
  affect training, which only sees training events (a query's time bounds its neighbours).
"""

from __future__ import annotations

import random
import sys
import types
from functools import lru_cache

import numpy as np
import torch

from lsp.ext.common import require_checkout, run_cli

NAME = "PolarDSN"
CHECKOUT = "polardsn"

# README (BitcoinAlpha, BitcoinOTC, Wiki-RfA) and get_args defaults for reddit-body.
DATASET_HP = {
    "bitcoin-alpha": {"n_degree": 64, "n_layer": 3, "bias": 1e-6, "time_enc": "learn"},
    "bitcoin-otc": {"n_degree": 128, "n_layer": 5, "bias": 1e-6, "time_enc": "nonlearn"},
    "wiki-rfa": {"n_degree": 64, "n_layer": 2, "bias": 1e-7, "time_enc": "nonlearn"},
    "reddit-body": {"n_degree": 32, "n_layer": 3, "bias": 1e-6, "time_enc": "learn"},
}
DEFAULTS = {"pos_dim": 64, "time_dim": 64, "lr": 1e-3, "edge_embedding": "concat",
            "neigh_agg": "rnn", "path_agg": "mean", "walk_type": "before", "direction": "add",
            "co_occurrence": "learn_add", "pos_sample": "binary"}
EDGE_FEATURE_DIM = 3  # weight (1) + direction indicator (2), as the authors' main.py for direct=add


@lru_cache(maxsize=1)
def _authors():
    """Import the authors' finder and model (cached). Raises SystemExit if the checkout is missing."""
    src_dir = str(require_checkout(CHECKOUT, "PolarDSN/module.py") / "PolarDSN")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    # module.py imports torch_geometric only for negative_sampling, which the protocol never calls.
    # The installed torch_geometric is not importable in every environment, so a stub is used.
    if "torch_geometric.utils" not in sys.modules:
        tg = types.ModuleType("torch_geometric")
        tgu = types.ModuleType("torch_geometric.utils")

        def _unused(*args, **kwargs):
            raise RuntimeError("torch_geometric.negative_sampling is not used by lsp.ext.polardsn")

        tgu.negative_sampling = _unused
        tg.utils = tgu
        sys.modules["torch_geometric"] = tg
        sys.modules["torch_geometric.utils"] = tgu
    from graph import NeighborFinder
    from module import POLAR
    return NeighborFinder, POLAR


@lru_cache(maxsize=1)
def _numba_seed():
    """numba keeps its own random state for the binary sampler; seed it through a jitted call."""
    import numba

    @numba.njit
    def _seed(s):
        np.random.seed(s)

    return _seed


@lru_cache(maxsize=1)
def _classes():
    NeighborFinder, POLAR = _authors()

    class _StreamNeighborFinder(NeighborFinder):
        """The authors' finder with the strict-before-time rule.

        Every neighbour returned has time < cut_time (the query or hop time). The base class is
        called with ``e_idx=None``, which selects its strictly-before-time branch (bisect on
        time), not the edge-position branch with the tie correction.
        """

        def find_before(self, src_idx, cut_time, e_idx=None, return_binary_prob=False):
            return super().find_before(src_idx, float(cut_time), e_idx=None,
                                       return_binary_prob=return_binary_prob)

    return _StreamNeighborFinder, POLAR


class PolarAdapter:
    """Glue between ``lsp.ext.common`` and the authors' ``POLAR`` (link_sign task, sign head)."""

    lr = DEFAULTS["lr"]
    aux_weight = 0.0

    def __init__(self, g: dict, n_nodes: int, device: str, args, dataset: str, seed: int):
        hp = DATASET_HP[dataset]
        self.device = device
        self.eval_seed = 1000 + seed
        StreamNeighborFinder, StreamPOLAR = _classes()
        # Directed adjacency as the authors' main.py builds it (direct = add): for each event,
        # (neighbour, edge id, time, sign, weight, direction) at the source (+1) and the target (-1).
        adj = [[] for _ in range(n_nodes + 1)]
        for s, d, e, t, sg in zip(g["src"].tolist(), g["dst"].tolist(), g["edge_ids"].tolist(),
                                  g["times"].tolist(), g["sign"].tolist()):
            adj[s].append((d, e, t, sg, 1.0, 1))
            adj[d].append((s, e, t, sg, 1.0, -1))
        self.adj = adj
        self.finder = StreamNeighborFinder(adj, walk_type=DEFAULTS["walk_type"], bias=hp["bias"],
                                           sample_method=DEFAULTS["pos_sample"])
        self.module = StreamPOLAR(
            task="link_sign", num_layers=hp["n_layer"], time_dim=DEFAULTS["time_dim"],
            pos_dim=DEFAULTS["pos_dim"], edge_feature_dim=EDGE_FEATURE_DIM,
            num_neighbors=hp["n_degree"], get_checkpoint_path=lambda epoch: "",
            time_encoder_type=hp["time_enc"], edge_embedding_type=DEFAULTS["edge_embedding"],
            neigh_agg=DEFAULTS["neigh_agg"], path_agg=DEFAULTS["path_agg"],
            co_occurence=DEFAULTS["co_occurrence"], node_num=n_nodes).to(device)
        self.module.update_ngh_finder(self.finder)
        self.hyper = {"n_degree": hp["n_degree"], "n_layer": hp["n_layer"], "bias": hp["bias"],
                      "time_encoding": hp["time_enc"], **DEFAULTS, "optimizer": "Adam",
                      "authors_batch_size": 64, "node_ids": "1-based",
                      "time_origin": "stream start", "loss_head": "sign (3-way head, null unused)"}

    # --- optimiser and modes -------------------------------------------------------------
    def optimizer(self):
        return torch.optim.Adam(self.module.parameters(), lr=self.lr)

    def train(self):
        self.module.train()

    def eval(self):
        self.module.eval()

    def seed_rngs(self, seed: int):
        """Seed numba's own generator, used by the authors' jitted binary sampler in training."""
        _numba_seed()(int(seed))

    def begin_eval(self):
        """A fixed sampler state for each evaluation pass (the authors' samplers are stochastic)."""
        np.random.seed(self.eval_seed)
        random.seed(self.eval_seed)
        _numba_seed()(int(self.eval_seed))

    # --- batch interface -------------------------------------------------------------------
    def logits(self, g: dict, a: int, b: int):
        """Sign logit logit_pos - logit_neg for rows [a, b), and a zero auxiliary loss."""
        src = np.array(g["src"][a:b])
        dst = np.array(g["dst"][a:b])
        ts = np.array(g["times"][a:b])
        eidx = np.array(g["edge_ids"][a:b])
        const_label = np.ones(b - a, dtype=np.int64)  # not read by the model; see the docstring
        emb, _ = self.module.contrast_for_multiclass(self.adj, src, dst, src, dst, ts, const_label,
                                                     eidx, test=not self.module.training)
        logit = emb[:, 1] - emb[:, 0]
        return logit, torch.zeros((), device=self.device)

    def observe(self, g: dict, a: int, b: int) -> None:
        """No state to update: neighbours come from the stream, cut per query."""

    def end_batch(self) -> None:
        # bookkeeping lists of the authors' code grow with every call; they are not used here
        self.finder.ngh_lengths = []
        self.finder.ngh_time_lengths = []
        self.module.common_node_percentages = {"pos": [], "neg": []}

    # --- state -----------------------------------------------------------------------------
    def reset_state(self) -> None:
        pass

    def snapshot_state(self):
        return None

    def restore_state(self, snap) -> None:
        pass


def make_adapter(g, n_nodes, device, args, dataset, seed):
    return PolarAdapter(g, n_nodes, device, args, dataset, seed)


def main(argv=None) -> int:
    return run_cli(NAME, make_adapter, argv, description=(
        "PolarDSN (authors' code, sign head only) on the link-sign streaming protocol."))


if __name__ == "__main__":
    sys.exit(main())
