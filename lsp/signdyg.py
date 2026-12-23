"""Re-implementation of SignDyG from the description in Wu, Wang and Guo, Neurocomputing 712 (2027) 135594. The authors did not release their code; details the paper leaves open are marked DEVIATION/ASSUMPTION below.

    python -m lsp.signdyg --dataset bitcoin-alpha --seeds 0 1 2 --device cuda \
        --out results/dyg_signdyg/ --save-preds [--history 32] [--epochs 100] [--patience 20] \
        [--no-evidence] [--no-bte] [--max-train-batches K] \
        [--eval-delays 0 1 7 30 90 frozen] [--train-delays] [--val-embargo DAYS]

``--eval-delays`` evaluates the kept checkpoint under each observation-delay regime of
``lsp.lag`` (rows named delay<D> / delayfrozen, history limits from ``lsp.lag.regime_limits``).
``--train-delays`` trains on the mixture of the six regimes (``lsp.lag.MIX_P``, drawn per training
row and epoch) and selects the checkpoint on the mean validation AUC and AP over the six regimes;
the model is named ``...-delay``. Each run writes ``ckpt_<ds>_<model>_s<seed>.pt`` after every
epoch and resumes from it when its settings match.

Scope. This module implements the sign prediction task (Section 3.5.1) of the paper: a binary
classifier of the sign of an existing event, trained with BCE and pos_weight. The cascade
(edge-existence plus three-class link and sign) of Section 3.5.2 is not implemented.

Data, split, subsets, threshold, output files and the reference check are those of
``lsp.dyg_sign`` and ``lsp.run_stream``, imported rather than copied: ``dg.build_graph`` gives the
DyGLib-indexed arrays, ``dg.make_ctx`` gives the ``_Ctx``, ``dg.chunks`` gives the evaluation
batches, ``score_rows`` / ``save_predictions`` / ``write_results`` / ``write_summary`` write the
results, and ``dg.check_reference`` compares the test rows with ``results/stream/preds``.

Sequences (Section 3.2). For a query (u, v, t) at row i of the time-sorted stream, every history
event has time STRICTLY less than t, in both directions (undirected adjacency). Four sequences
are built, in the order A_u, A_v, B_u, B_v:

* Branch A (link prediction): the endpoint itself at position 0, then the N-1 most recent
  events of that endpoint. This is DyGLib's DyGFormer input window.
* Branch B (evidence): the anchors A*(t) = C*(t) union R*(t) of Eqs. 1-4, over the FULL history
  (not the sampled window), with the endpoints excluded from C. The anchors are merged,
  de-duplicated, sorted by time and truncated to the N most recent (PadTop, Eq. 5).

Event ids are DyGLib edge ids (row + 1; 0 = none). Node ids are DyGLib ids (1-based; 0 = pad).

Precomputation (Section 5 of the design). Everything that does not depend on the parameters is
computed once per dataset with numpy and cached to ``data/cache``: the event ids, neighbour ids,
time gaps, the balance theory counts (BTE, Eqs. 7-10) and the co-occurrence counts (CNE, Eq. 6),
for each of the four sequences. Training then only gathers tensors.

ASSUMPTION (streaming protocol, as in dyg_sign's stream state): a val or test query's history
includes the EARLIER val and test events with their true labels; only the query's own event and
events at or after its time are excluded.

DEVIATION: the sequence length is fixed at N for every query (DyGLib pads to the batch maximum).
ASSUMPTION: no attention mask is used and the pooled means include the padded positions, both as
in DyGLib's encoder. Without positional encodings the order of positions does not affect the
output, so the choice of left or right padding is immaterial.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import WeightedRandomSampler

from . import dyg_sign as dg
from .data import load_dataset
from .run_stream import (resolve_datasets, save_predictions, score_rows, stream_split,
                         subset_masks, write_results, write_summary)
from .third_party.dyglib.models.DyGFormer import NeighborCooccurrenceEncoder, TransformerEncoder
from .third_party.dyglib.models.modules import MergeLayer, TimeEncoder
from .third_party.dyglib.utils.utils import set_random_seed

LOG = logging.getLogger("lsp.signdyg")

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
CACHE_VERSION = "signdyg-precompute-1"
MODEL_BASE = "SignDyG-reimpl"
STATE = dg.DEFAULT_STATE
BATCH_SIZE = dg.BATCH_SIZE  # 200, as in the paper (Section 4.1)
LR = 1e-3  # paper Section 4.1 (DyGLib's 1e-4 is not used here)
CHANNEL_DIM = 50  # d: DyGLib's channel_embedding_dim, the paper's common channel width
NUM_LAYERS = 2  # DyGFormer's setting, which the paper follows
NUM_HEADS = 2
DROPOUT = 0.1
HISTORY = 32  # ASSUMPTION: the paper tunes N per dataset over {5,...,100} without stating the values; 32 matches our DyGFormer baseline
MAX_EPOCHS = 100
PATIENCE = 20  # Section 4.1: stop after 20 epochs without a Pareto checkpoint
NODE_DIM = dg.NODE_DIM  # 172, DyGLib's node dimension; also the output width of the shared projection
TIME_DIM = dg.TIME_DIM  # 100, DyGLib's TimeEncoder
CHUNK = 2048  # rows per vectorised precompute chunk
LOG_EVERY = 25_000


def model_name(use_evidence: bool, use_bte: bool) -> str:
    name = MODEL_BASE
    if not use_evidence:
        name += "-noEB"
    if not use_bte:
        name += "-noBTE"
    return name


# ---------------------------------------------------------------------------
# Precomputation: sequences, BTE counts and CNE counts (parameter-free)
# ---------------------------------------------------------------------------

def _recent_into(eid_s, nid_s, dt_s, i, node1, rows, nbs, t, times, k_max):
    """Branch A: endpoint at position 0, then the k_max most recent history events, oldest first."""
    nid_s[i, 0] = node1  # position 0 is the endpoint itself: edge id 0, time gap 0 (DyGLib)
    k = min(len(rows), k_max)
    if k:
        r = rows[len(rows) - k:]
        eid_s[i, 1:1 + k] = r + 1
        nid_s[i, 1:1 + k] = nbs[len(nbs) - k:] + 1
        dt_s[i, 1:1 + k] = t - times[r]


def _padtop_into(eid_s, nid_s, dt_s, i, rows, nbs, t, times, n):
    """Branch B: the n most recent anchors, right-aligned, zero-padded on the top (PadTop, Eq. 5)."""
    k = min(len(rows), n)
    if k:
        r = rows[len(rows) - k:]
        eid_s[i, n - k:] = r + 1
        nid_s[i, n - k:] = nbs[len(nbs) - k:] + 1
        dt_s[i, n - k:] = t - times[r]


def _anchors(rows, nbs, other_nbs, mark, self_node, other_node):
    """A*(t) for one endpoint (Eqs. 1-4), as history rows in time order.

    rows / nbs: the endpoint's strictly-earlier events and their other endpoints.
    other_nbs: the other endpoint's strictly-earlier neighbours (defines N_v(t) for C_u).
    C: events whose neighbour w is also a neighbour of the other endpoint (Eq. 1/2), w not an
    endpoint. R: the events with the other endpoint itself (Eq. 3/4).
    """
    if len(rows) == 0:
        return rows, nbs
    mark[other_nbs] = True
    keep = mark[nbs] & (nbs != self_node) & (nbs != other_node)
    mark[other_nbs] = False
    keep |= nbs == other_node
    return rows[keep], nbs[keep]


def precompute_sequences(src0: np.ndarray, dst0: np.ndarray, sign: np.ndarray, times: np.ndarray,
                         n_nodes: int, history: int, limit: np.ndarray | None = None
                         ) -> tuple[dict, float]:
    """Sequences, BTE and CNE counts for every event of the stream.

    src0, dst0: 0-based endpoints (time-sorted); sign: +1/-1; times: time relative to the stream
    start (float64, non-decreasing). Returns the arrays of shape (4, m, N) for eid, nid, dt and
    (4, m, N, 2) for bte and cne, in the sequence order A_u, A_v, B_u, B_v, and the seconds spent.

    limit: per row i, the history is the events with row index < limit[i]. The default is the
    strict-before cut ``lo`` (the stream protocol). A delay regime passes a smaller limit, with
    the same time gaps dt = t_i - t_event. Every limit must satisfy 0 <= limit <= lo.
    """
    t_begin = time.perf_counter()
    if history < 2:
        raise ValueError("history must be at least 2 (endpoint plus one event)")
    if history > 180:
        raise ValueError("history above 180 would overflow the int16 BTE counts ((N-1)^2)")
    m = len(times)
    if m and np.any(np.diff(times) < 0):
        raise ValueError("stream must be sorted by time")
    n = history
    rows_all = np.arange(m, dtype=np.int64)

    # per-node adjacency in row order: each event appears under both of its endpoints
    nodes = np.concatenate([src0, dst0])
    other = np.concatenate([dst0, src0])
    rr = np.concatenate([rows_all, rows_all])
    order = np.lexsort((rr, nodes))
    adj_row = rr[order]
    adj_nb = other[order]
    ptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(nodes, minlength=n_nodes), out=ptr[1:])
    # first row whose time equals row i's time: rows below it are strictly earlier than t_i
    lo = np.searchsorted(times, times, side="left")
    if limit is None:
        limit = lo
    else:
        limit = np.asarray(limit, dtype=np.int64)
        if limit.shape != (m,):
            raise ValueError("limit must have one entry per row")
        if m and (limit.min() < 0 or np.any(limit > lo)):
            raise ValueError("limit must lie in [0, lo]: a history cannot reach an event at or "
                             "after the query time")

    eid = np.zeros((4, m, n), dtype=np.int32)
    nid = np.zeros((4, m, n), dtype=np.int32)
    dt = np.zeros((4, m, n), dtype=np.float32)
    mark = np.zeros(n_nodes, dtype=bool)
    k_max = n - 1

    for i in range(m):
        u = int(src0[i])
        v = int(dst0[i])
        t = times[i]
        cut = limit[i]
        su, eu = ptr[u], ptr[u + 1]
        pu = su + np.searchsorted(adj_row[su:eu], cut)
        sv, ev = ptr[v], ptr[v + 1]
        pv = sv + np.searchsorted(adj_row[sv:ev], cut)
        ru, nu = adj_row[su:pu], adj_nb[su:pu]
        rv, nv = adj_row[sv:pv], adj_nb[sv:pv]

        _recent_into(eid[0], nid[0], dt[0], i, u + 1, ru, nu, t, times, k_max)
        _recent_into(eid[1], nid[1], dt[1], i, v + 1, rv, nv, t, times, k_max)

        bu_rows, bu_nb = _anchors(ru, nu, nv, mark, u, v)
        bv_rows, bv_nb = _anchors(rv, nv, nu, mark, v, u)
        _padtop_into(eid[2], nid[2], dt[2], i, bu_rows, bu_nb, t, times, n)
        _padtop_into(eid[3], nid[3], dt[3], i, bv_rows, bv_nb, t, times, n)

        if (i + 1) % LOG_EVERY == 0:
            LOG.info("precompute sequences: %d / %d events (%.1fs)", i + 1, m,
                     time.perf_counter() - t_begin)

    # ---- counts, vectorised over chunks of rows ----
    sign8 = np.where(sign > 0, 1, -1).astype(np.int8)
    srcp = src0.astype(np.int64) + 1
    dstp = dst0.astype(np.int64) + 1
    cne = np.zeros((4, m, n, 2), dtype=np.uint8)
    bte = np.zeros((4, m, n, 2), dtype=np.int16)
    for a_slot, b_slot in ((0, 1), (2, 3)):
        for c0 in range(0, m, CHUNK):
            c1 = min(m, c0 + CHUNK)
            ia = nid[a_slot, c0:c1].astype(np.int64)
            ib = nid[b_slot, c0:c1].astype(np.int64)
            ga = _signs(eid[a_slot, c0:c1], sign8)
            gb = _signs(eid[b_slot, c0:c1], sign8)
            U = srcp[c0:c1, None]
            V = dstp[c0:c1, None]
            cne[a_slot, c0:c1] = _cne_side(ia, ib)
            cne[b_slot, c0:c1] = _cne_side(ib, ia)
            bte[a_slot, c0:c1] = _bte_side(ia, ga, ib, gb, V, U, V)  # counterpart of u is v
            bte[b_slot, c0:c1] = _bte_side(ib, gb, ia, ga, U, U, V)  # counterpart of v is u
    secs = time.perf_counter() - t_begin
    LOG.info("precomputed sequences for %d events, N=%d, in %.1fs", m, n, secs)
    return {"eid": eid, "nid": nid, "dt": dt, "bte": bte, "cne": cne}, secs


def _signs(e: np.ndarray, sign8: np.ndarray) -> np.ndarray:
    """Event sign per position (0 at padding and at the endpoint position of branch A)."""
    return np.where(e > 0, sign8[np.maximum(e - 1, 0)], 0).astype(np.int8)


def _cne_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """CNE counts (C, N, 2) for sequence a against b: [count in a, count in b] per position.

    Same definition as DyGLib's NeighborCooccurrenceEncoder.count_nodes_appearances (padding
    positions are zero), which the tests check directly.
    """
    own = (a[:, :, None] == a[:, None, :]).sum(2)
    other_cnt = (a[:, :, None] == b[:, None, :]).sum(2)
    return (np.stack([own, other_cnt], -1) * (a > 0)[..., None]).astype(np.uint8)


def _bte_side(a, sa, b, sb, cp, U, V) -> np.ndarray:
    """BTE counts (C, N, 2) for one endpoint's sequence a, given the other endpoint's sequence b.

    a, b: neighbour ids (C, N), 0 = padding. sa, sb: event signs (C, N), 0 where no event.
    cp: the counterpart id of this side (v for u's sequence, u for v's sequence).
    U, V: the endpoint ids (C, 1). Endpoints are excluded from the common set CS (Eq. 7).

    Indirect evidence (Eq. 8): for a neighbour x in CS, the multiset of products over all pairs
    (x in a, x in b) has pos = pos_a*pos_b + neg_a*neg_b and neg = pos_a*neg_b + neg_a*pos_b,
    where pos_a counts the positive events of x in a (all positions). This is the closed form of
    the Cartesian product; the tests check it against an explicit enumeration.
    Direct evidence (Eq. 9): a position whose neighbour is the counterpart adds [1,0] for a
    positive event and [0,1] for a negative one.
    """
    va = a > 0
    same_a = a[:, :, None] == a[:, None, :]
    pos_a = (same_a & (sa[:, None, :] > 0)).sum(2)
    neg_a = (same_a & (sa[:, None, :] < 0)).sum(2)
    same_ab = a[:, :, None] == b[:, None, :]
    pos_b = (same_ab & (sb[:, None, :] > 0)).sum(2)
    neg_b = (same_ab & (sb[:, None, :] < 0)).sum(2)
    in_cs = same_ab.any(2) & va & (a != U) & (a != V)
    ind = np.stack([pos_a * pos_b + neg_a * neg_b, pos_a * neg_b + neg_a * pos_b], -1)
    direct = va & (a == cp)
    dir_ = np.stack([direct & (sa > 0), direct & (sa < 0)], -1)
    return (ind * in_cs[..., None] + dir_).astype(np.int16)


SEQ_FIELDS = ("eid", "nid", "dt", "bte", "cne")


def _fingerprint(src0, dst0, sign, times, n_nodes: int, history: int, regime: str = "delay0",
                 limit: np.ndarray | None = None) -> str:
    h = hashlib.sha256()
    for arr in (src0, dst0, sign, times):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(f"{n_nodes}|{history}|{CACHE_VERSION}".encode())
    if regime != "delay0":  # delay0 keeps the fingerprint of the stream-only cache files
        h.update(f"|{regime}".encode())
        h.update(np.ascontiguousarray(limit, dtype=np.int64).tobytes())
    return h.hexdigest()


def regime_history_limit(df, c1: int, regime: str) -> np.ndarray | None:
    """Visibility limits of a regime (``lsp.lag.regime_limits``); None for delay0, whose limit
    is the strict-before cut ``lo`` that ``precompute_sequences`` uses by default."""
    if regime == "delay0":
        return None
    from .lag import regime_limits  # lazy: lsp.lag imports lightgbm and numba
    return regime_limits(df["time"].to_numpy(np.int64), c1, regime)


def load_or_precompute(ds: str, df, g: dict, n_nodes: int, history: int,
                       cache_dir: Path, regime: str = "delay0", c1: int | None = None
                       ) -> tuple[dict, float]:
    """Cached sequences for a dataset (``data/cache``), rebuilt when the stream or N changes.

    ``regime`` selects the visibility limits (see ``regime_history_limit``); delay0 uses the
    file ``signdyg_<ds>_N<N>.npz``, other regimes ``signdyg_<ds>_N<N>_<regime>.npz``.
    """
    src0 = df["src"].to_numpy(np.int64)
    dst0 = df["dst"].to_numpy(np.int64)
    sign = df["sign"].to_numpy(np.int64)
    times = g["times"]
    limit = regime_history_limit(df, c1, regime) if regime != "delay0" else None
    fp = _fingerprint(src0, dst0, sign, times, n_nodes, history, regime, limit)
    tag = "" if regime == "delay0" else f"_{regime}"
    path = Path(cache_dir) / f"signdyg_{ds}_N{history}{tag}.npz"
    if path.exists():
        with np.load(path) as z:
            if str(z["fingerprint"]) == fp:
                arrays = {k: z[k] for k in SEQ_FIELDS}
                secs = float(z["precompute_s"])
                LOG.info("%s %s: sequences loaded from %s (first built in %.1fs)", ds, regime,
                         path, secs)
                return arrays, secs
        LOG.info("%s %s: cache %s does not match the stream; rebuilding", ds, regime, path)
    arrays, secs = precompute_sequences(src0, dst0, sign, times, n_nodes, history, limit=limit)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, fingerprint=np.array(fp), precompute_s=np.array(secs), **arrays)
    LOG.info("%s %s: cached sequences to %s", ds, regime, path)
    return arrays, secs


class _Store:
    """Precomputed per-event tensors on the training device, gathered by (regime, event row).

    Each field is one tensor of shape (4, R, *array shape), R = number of regimes in ``names``
    (regime axis second, so that ``t[:, reg, idx]`` gives (4, B, ...) for per-row regimes).
    ``arrays`` may be one dict (one regime, named delay0) or a list with one dict per name.
    """

    def __init__(self, arrays, y: np.ndarray, device: str, names=None):
        if isinstance(arrays, dict):
            arrays = [arrays]
        names = ("delay0",) if names is None else tuple(names)
        if len(arrays) != len(names):
            raise ValueError("one set of arrays per regime name")
        self._alloc(y, device, names, arrays[0])
        for r, a in enumerate(arrays):
            self.fill(r, a)

    @classmethod
    def from_loader(cls, names, loader, y: np.ndarray, device: str) -> "_Store":
        """Fill the store one regime at a time: ``loader(name)`` returns that regime's arrays,
        which are released after they are copied, so host memory holds one regime at once."""
        store = cls.__new__(cls)
        for r, name in enumerate(names):
            a = loader(name)
            if r == 0:
                store._alloc(y, device, tuple(names), a)
            store.fill(r, a)
            del a
        return store

    def _alloc(self, y, device, names, first: dict) -> None:
        self.names = tuple(names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.device = device
        self.y = torch.from_numpy(y.astype(np.float32)).to(device)
        self.t = {}
        for k in SEQ_FIELDS:
            a = np.asarray(first[k])
            shape = (a.shape[0], len(self.names)) + a.shape[1:]
            dtype = torch.from_numpy(np.empty(0, dtype=a.dtype)).dtype
            self.t[k] = torch.empty(shape, dtype=dtype, device=device)

    def fill(self, r: int, arrays: dict) -> None:
        for k in SEQ_FIELDS:
            self.t[k][:, r].copy_(torch.from_numpy(np.ascontiguousarray(arrays[k])))

    def gather(self, idx: torch.Tensor, reg: torch.Tensor | None = None) -> dict:
        """Batch of event rows ``idx``; ``reg`` gives each row's regime index (vectorised
        advanced indexing, no loop). None means regime 0, which is the only one in a
        single-regime store."""
        if reg is None:
            if len(self.names) != 1:
                raise ValueError("a store with several regimes needs the regime index")
            reg = torch.zeros_like(idx)
        t = self.t
        return {"eid": t["eid"][:, reg, idx].long(), "nid": t["nid"][:, reg, idx].long(),
                "dt": t["dt"][:, reg, idx], "bte": t["bte"][:, reg, idx].float(),
                "cne": t["cne"][:, reg, idx].float()}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SignDyG(nn.Module):
    """Two-branch sign model on the DyGFormer backbone (Sections 3.3-3.5.1)."""

    def __init__(self, node_raw: np.ndarray, edge_raw: np.ndarray, history: int = HISTORY,
                 d: int = CHANNEL_DIM, use_evidence: bool = True, use_bte: bool = True,
                 device: str = "cpu"):
        super().__init__()
        self.history = history
        self.d = d
        self.use_evidence = use_evidence
        self.use_bte = use_bte
        # the raw features are plain attributes, not buffers, so checkpoints stay small (as DyGFormer)
        self.node_raw = torch.from_numpy(node_raw.astype(np.float32)).to(device)
        self.edge_raw = torch.from_numpy(edge_raw.astype(np.float32)).to(device)
        # DyGLib modules reused: TimeEncoder (cos(dt * w)) and the co-occurrence MLP f(.)
        self.time_encoder = TimeEncoder(time_dim=TIME_DIM)
        self.cne_encoder = NeighborCooccurrenceEncoder(neighbor_co_occurrence_feat_dim=d,
                                                       device=device)
        # BTE (Eq. 12): phi is a two-layer MLP whose first layer is Linear(2 -> d) with ReLU
        # ASSUMPTION: the second layer is Linear(d -> d); the paper does not give its width.
        self.phi = nn.Sequential(nn.Linear(2, d), nn.ReLU(), nn.Linear(d, d))
        # ASSUMPTION: W_T is a separate Linear(time_dim -> d); the TimeEncoder is shared with the
        # time stream.
        self.w_t = nn.Linear(TIME_DIM, d)
        # per-channel projections, P = 1 (one position per patch), as DyGFormer
        self.proj = nn.ModuleDict({
            "node": nn.Linear(NODE_DIM, d),
            "edge": nn.Linear(2, d),
            "time": nn.Linear(TIME_DIM, d),
            "cne": nn.Linear(d, d),
        })
        # ASSUMPTION: the BTE stream is already of width d (Eq. 12), so no extra projection
        self.num_channels = 5
        width = self.num_channels * d
        self.seg_a = nn.Parameter(torch.zeros(width))
        self.seg_b = nn.Parameter(torch.zeros(width))
        # DyGLib's TransformerEncoder is already pre-layer-norm with GELU, as Section 3.4 states,
        # so it is used as is (no DEVIATION).
        self.transformers = nn.ModuleList([
            TransformerEncoder(attention_dim=width, num_heads=NUM_HEADS, dropout=DROPOUT)
            for _ in range(NUM_LAYERS)])
        self.g = nn.Parameter(torch.zeros(1))  # sigma(g) = 0.5 at start (Eq. 13)
        # ASSUMPTION: the shared output projection maps to NODE_DIM (DyGFormer's node_feat_dim)
        self.output_layer = nn.Linear(width, NODE_DIM)
        # sign head: two-layer MLP with ReLU on [z_u, z_v]. ASSUMPTION: hidden width NODE_DIM.
        self.head = MergeLayer(input_dim1=NODE_DIM, input_dim2=NODE_DIM, hidden_dim=NODE_DIM,
                               output_dim=1)

    def forward(self, b: dict) -> torch.Tensor:
        n = b["nid"].shape[-1]
        seqs = (0, 1, 2, 3) if self.use_evidence else (0, 1)
        parts = []
        for s in seqs:
            nid, eid, dt = b["nid"][s], b["eid"][s], b["dt"][s]
            valid = (nid > 0).unsqueeze(-1).float()
            node_f = self.node_raw[nid]
            edge_f = self.edge_raw[eid]
            # zero the time features of padding, as DyGFormer's get_features does
            te = self.time_encoder(dt) * valid
            cne = self.cne_encoder.neighbor_co_occurrence_encode_layer(
                b["cne"][s].unsqueeze(-1)).sum(dim=2)
            if self.use_bte:
                # ASSUMPTION: the BTE stream is zeroed at padding positions
                bte = (self.phi(b["bte"][s]) + self.w_t(te)) * valid
            else:
                bte = torch.zeros_like(cne)
            x = torch.cat([self.proj["node"](node_f), self.proj["edge"](edge_f),
                           self.proj["time"](te), self.proj["cne"](cne), bte], dim=-1)
            x = x + (self.seg_a if s < 2 else self.seg_b)  # segment embeddings (Section 3.4)
            parts.append(x)
        h = torch.cat(parts, dim=1)  # sequence axis: [A_u, A_v, B_u, B_v]
        for layer in self.transformers:
            h = layer(h)
        pooled = [p.mean(dim=1) for p in h.split(n, dim=1)]  # mean per part, as DyGFormer
        if self.use_evidence:
            gate = torch.sigmoid(self.g)
            h_u = pooled[0] + gate * pooled[2]
            h_v = pooled[1] + gate * pooled[3]
        else:
            h_u, h_v = pooled[0], pooled[1]
        z_u = self.output_layer(h_u)
        z_v = self.output_layer(h_v)
        return self.head(z_u, z_v).squeeze(-1)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def mix_draws(seed: int, epoch: int, n_train: int) -> torch.Tensor:
    """Regime index (lag.REGIMES order) of each sampled training row for one epoch: drawn with
    lag.MIX_P from a numpy generator seeded by (seed, epoch), so it does not use torch's RNG."""
    from .lag import MIX_P  # lazy: lsp.lag imports lightgbm and numba
    rng = np.random.default_rng([seed, epoch])
    return torch.from_numpy(rng.choice(len(MIX_P), size=n_train, p=MIX_P)).long()


def train_epoch(model, opt, crit, store: _Store, y_tr: np.ndarray, n_train: int, device: str,
                max_batches: int, reg_draw: torch.Tensor | None = None) -> float:
    """One epoch: a balanced sample of n_train training rows in random order, in batches of 200.

    reg_draw (--train-delays): the regime index of each sampled position; None for one regime.
    """
    model.train()
    counts = np.bincount(y_tr, minlength=2).astype(np.float64)
    weights = torch.from_numpy(1.0 / counts[y_tr])
    sampler = WeightedRandomSampler(weights, num_samples=n_train, replacement=True)
    idx = torch.tensor(list(sampler), dtype=torch.long)
    losses = []
    for k, a in enumerate(range(0, n_train, BATCH_SIZE)):
        if max_batches and k >= max_batches:
            break
        bi = idx[a:a + BATCH_SIZE].to(device)
        ri = None if reg_draw is None else reg_draw[a:a + BATCH_SIZE].to(device)
        logit = model(store.gather(bi, ri))
        loss = crit(logit, store.y[bi])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model, store: _Store, times: np.ndarray, lo: int, hi: int, device: str,
            reg: int = 0) -> np.ndarray:
    """P(sign = +) for rows [lo, hi) under regime index ``reg`` of the store. History comes from
    the precomputed sequences of that regime (strictly-before sequences for delay0)."""
    model.eval()
    out = np.empty(hi - lo, dtype=np.float64)
    for a, b in dg.chunks(times, lo, hi):
        idx = torch.arange(a, b, device=device)
        r = torch.full_like(idx, reg)
        out[a - lo:b - lo] = torch.sigmoid(model(store.gather(idx, r))).cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# One model, one seed
# ---------------------------------------------------------------------------

def _regime_kind_seconds(regime: str) -> tuple[str, float]:
    """(kind, seconds) of a regime, as dyg_sign labels them: frozen has 0 seconds."""
    from .lag import DAY, REGIME_DAYS, UNSEEN_DAYS  # lazy: lsp.lag imports lightgbm and numba
    if regime == "delayfrozen":
        return "frozen", 0.0
    return "delay", float({**REGIME_DAYS, **UNSEEN_DAYS}[regime]) * DAY


def save_val_predictions(out: Path, ds: str, state: str, model: str, seed: int, p_va, y_va) -> None:
    """Validation probabilities and labels to ``<out>/preds_val/<ds>_<state>_<model>_s<seed>.npz``."""
    d = out / "preds_val"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{ds}_{state}_{model}_s{seed}.npz",
                        p=np.asarray(p_va, dtype=np.float32), y=np.asarray(y_va).astype(np.int8))


def embargo_mask(times, c1: int, c2: int, days: float) -> np.ndarray:
    """Validation rows i in [c1, c2) with ``times[i] < times[c2] - days * DAY``, i.e. the rows at
    least ``days`` before the first test row c2 (strictly before the cutoff). ``times`` are the
    seconds of ``g["times"]``, so the mask is over the validation rows only."""
    from .lag import DAY  # lazy: lsp.lag imports lightgbm and numba
    times = np.asarray(times, dtype=np.float64)
    return times[c1:c2] < times[c2] - float(days) * DAY


def _new_selection() -> dict:
    """State of one checkpoint selection: the Pareto rule of Section 4.1 run on its own."""
    return {"best": {"epoch": 0, "state": None}, "best_auc": -np.inf, "best_ap": -np.inf,
            "bad": 0, "fit_s": 0.0, "epochs_run": 0, "stopped": False}


def _pareto_step(sel: dict, epoch: int, auc: float, ap: float, model, fit_s: float,
                 patience: int) -> bool:
    """One epoch of the Pareto rule (Section 4.1) for one selection. A stopped selection is not
    updated. ``fit_s`` and ``epochs_run`` freeze at the epoch where the selection stops.
    Returns whether the checkpoint was kept."""
    if sel["stopped"]:
        return False
    # ASSUMPTION: "best values observed so far" are the metrics of the last kept checkpoint
    # (the looser of the two readings, which favours the model); "no worse" is >=.
    keep = auc >= sel["best_auc"] and ap >= sel["best_ap"]
    if keep:
        sel["best"] = {"epoch": epoch, "auc": auc, "ap": ap,
                       "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        sel["bad"] = 0
        sel["best_auc"], sel["best_ap"] = auc, ap
    else:
        sel["bad"] += 1
    sel["epochs_run"] = epoch
    sel["fit_s"] = fit_s
    sel["stopped"] = sel["bad"] >= patience
    return keep


def _score_selection(model, store: _Store, g: dict, ctx, split: dict, seed: int, args, device: str,
                     out: Path, precompute_s: float, load_regime, *, ds: str, name: str, sel: dict,
                     pos_weight: float, val_names: list[str], embargo=None) -> list[dict]:
    """Restore one selection's kept checkpoint and score it under the stream protocol and every
    regime of ``args.eval_names``.

    ``embargo`` is None for the standard selection. For the embargoed one it is
    ``(days, mask)``: its rows, predictions and logs are named ``<name>-emb<int(days)>``, its
    validation check uses the masked rows and its hyper dict records the embargo.
    """
    c1, c2, n = split["c1"], split["c2"], split["n"]
    mixed = bool(getattr(args, "train_delays", False))
    eval_names = list(getattr(args, "eval_names", None) or [])
    y_va = g["y"][c1:c2]
    vm = slice(None) if embargo is None else embargo[1]
    nm = name if embargo is None else f"{name}-emb{int(embargo[0])}"
    model.load_state_dict(sel["best"]["state"])
    preds = [predict(model, store, g["times"], c1, c2, device, reg=store.index[r])
             for r in val_names]
    val_auc = float(np.mean([dg._auc(y_va[vm], p[vm]) for p in preds]))
    if abs(val_auc - sel["best"]["auc"]) > 1e-4:
        LOG.warning("%s %s seed=%d: restored val AUC %.6f differs from kept %.6f", ds, nm,
                    seed, val_auc, sel["best"]["auc"])
    p_va = predict(model, store, g["times"], c1, c2, device, reg=store.index["delay0"])
    p_te = predict(model, store, g["times"], c2, n, device, reg=store.index["delay0"])

    hyper = {"backbone": nm, "state": STATE, "history": args.history, "channel_dim": CHANNEL_DIM,
             "num_layers": NUM_LAYERS, "num_heads": NUM_HEADS, "dropout": DROPOUT,
             "lr": LR, "batch_size": BATCH_SIZE, "max_epochs": args.epochs,
             "patience": args.patience, "best_epoch": sel["best"]["epoch"],
             "epochs_run": sel["epochs_run"],
             "pos_weight": round(float(pos_weight), 6), "sampler": "WeightedRandomSampler",
             "max_train_batches": args.max_train_batches, "use_evidence": not args.no_evidence,
             "use_bte": not args.no_bte, "node_feat_dim": NODE_DIM, "time_feat_dim": TIME_DIM,
             "edge_feat": "[sign, 1.0]", "precompute_s": round(precompute_s, 3),
             "device": device}
    if mixed:
        from .lag import MIX_P, REGIMES  # lazy
        hyper["train_delays"] = list(REGIMES)
        hyper["mix_p"] = [float(p) for p in MIX_P]
    if eval_names:
        hyper["eval_delays"] = eval_names
    if embargo is not None:
        hyper["val_embargo_days"] = float(embargo[0])
        hyper["val_embargo_rows"] = int(np.sum(embargo[1]))
    masks = subset_masks(ctx)
    rows = score_rows(ctx, p_va, p_te, masks, ds, nm, hyper, sel["fit_s"])
    if args.save_preds:
        save_predictions(out, ds, STATE, nm, seed, p_te, ctx.y01[ctx.te], masks)
        save_val_predictions(out, ds, STATE, nm, seed, p_va, ctx.y01[ctx.va])
    r = rows[0]
    LOG.info("RESULT %s %-22s seed=%d auc=%.4f macro_f1=%.4f f1_neg=%.4f brier=%.4f "
             "best_epoch=%d fit=%.1fs", ds, nm, seed, r["auc"], r["macro_f1"], r["f1_neg"],
             r["brier"], sel["best"]["epoch"], sel["fit_s"])

    # observation-delay regimes: the kept checkpoint under each regime's sequences
    for regime in eval_names:
        if regime == "delay0":
            p_va_r, p_te_r = p_va, p_te  # delay0 is the stream protocol
        else:
            if regime in store.index:
                s, k = store, store.index[regime]
            else:
                s, k = load_regime(regime), 0
            p_va_r = predict(model, s, g["times"], c1, c2, device, reg=k)
            p_te_r = predict(model, s, g["times"], c2, n, device, reg=k)
            if s is not store:
                del s
        kind, secs = _regime_kind_seconds(regime)
        ctx_r = copy.copy(ctx)
        ctx_r.state = regime
        hyper_r = {**hyper, "state": regime, "regime": regime, "regime_kind": kind,
                   "delay_s": secs}
        rows_r = score_rows(ctx_r, p_va_r, p_te_r, masks, ds, nm, hyper_r, sel["fit_s"])
        rows += rows_r
        if args.save_preds:
            save_predictions(out, ds, regime, nm, seed, p_te_r, ctx.y01[ctx.te], masks)
            save_val_predictions(out, ds, regime, nm, seed, p_va_r, ctx.y01[ctx.va])
        LOG.info("RESULT %s %-22s state=%s seed=%d auc=%.4f macro_f1=%.4f brier=%.4f",
                 ds, nm, regime, seed, rows_r[0]["auc"], rows_r[0]["macro_f1"],
                 rows_r[0]["brier"])
    return rows


def run_model(ds: str, store: _Store, g: dict, ctx, split: dict, seed: int, args, device: str,
              out: Path, precompute_s: float, load_regime=None) -> list[dict]:
    """Train one model for one seed and score it under the stream protocol and every regime of
    ``args.eval_names``.

    store: the training store (delay0 only, or the six REGIMES with --train-delays). A regime the
    store does not hold is loaded with ``load_regime(name) -> _Store`` and released after use.
    With --train-delays each training row draws its regime (lag.MIX_P) every epoch, and the
    checkpoint rule uses the mean over the six regimes of validation AUC and of validation AP.

    With ``args.val_embargo`` (days) the same training trajectory keeps a second selection: the
    Pareto rule on the validation rows at least that many days before the first test row. Both
    selections are scored; the second one's rows are named ``<model>-emb<days>``.
    """
    set_random_seed(seed)
    c1, c2, n = split["c1"], split["c2"], split["n"]
    y = g["y"]
    mixed = bool(getattr(args, "train_delays", False))
    eval_names = list(getattr(args, "eval_names", None) or [])
    embargo_days = getattr(args, "val_embargo", None)
    name = (model_name(not args.no_evidence, not args.no_bte)
            + ("-noPW" if args.no_pos_weight else "") + ("-delay" if mixed else ""))
    model = SignDyG(g["node_raw"], g["edge_raw"], history=args.history,
                    use_evidence=not args.no_evidence, use_bte=not args.no_bte,
                    device=device).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n_pos = int(y[:c1].sum())
    n_neg = c1 - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("training rows contain a single sign")
    emb_mask = None
    if embargo_days is not None:
        if embargo_days < 0:
            raise ValueError("--val-embargo must be a non-negative number of days")
        emb_mask = embargo_mask(g["times"], c1, c2, embargo_days)
        y_emb = y[c1:c2][emb_mask]
        if len(y_emb) == 0 or len(np.unique(y_emb)) < 2:
            raise ValueError(f"validation rows at least {embargo_days:g} days before the test "
                             "start are empty or hold one sign")
    # Paper (Section 3.5.1 and 4.1): pos_weight = N_neg/N_pos together with a weighted sampler.
    # --no-pos-weight keeps only the sampler, as a sensitivity run.
    pos_weight = 1.0 if args.no_pos_weight else n_neg / n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    y_tr = y[:c1]
    y_va = y[c1:c2]
    # regimes the validation metrics are taken over: delay0 alone, or the six of the mixture
    val_names = list(store.names) if mixed else ["delay0"]
    if mixed and len(val_names) != 6:
        raise ValueError("--train-delays needs the six regimes in the training store")

    config = {"dataset": ds, "model": name, "seed": seed, "history": args.history,
              "epochs": args.epochs, "patience": args.patience,
              "max_train_batches": args.max_train_batches, "n_train": c1, "c2": c2, "n": n,
              "pos_weight": round(float(pos_weight), 12), "store": list(store.names),
              "eval": eval_names, "lr": LR, "batch_size": BATCH_SIZE,
              "use_evidence": not args.no_evidence, "use_bte": not args.no_bte,
              "data": g.get("fingerprint")}
    if embargo_days is not None:  # only when on, so that old resume files still match
        config["val_embargo"] = float(embargo_days)
    ck_path = out / f"ckpt_{ds}_{name}_s{seed}.pt"
    sel_a = _new_selection()  # the standard selection: all validation rows [c1, c2)
    sel_b = _new_selection() if emb_mask is not None else None  # the embargoed selection
    fit_s = 0.0
    start = 1
    ck = dg._load_resume(ck_path, config)
    if ck is not None:  # the model and optimiser are built above, so the loads replace their state
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sel_a.update(best=ck["best"], bad=ck["bad"], best_auc=ck["best_auc"],
                     best_ap=ck["best_ap"], fit_s=ck["fit_s"], epochs_run=ck["epoch"],
                     stopped=ck["stopped"])
        if sel_b is not None:
            sel_a.update(ck["std_snap"])  # its fit_s, epochs_run and stopped at its own stop
            sel_b = ck["emb"]
        fit_s = ck["fit_s"]
        start = args.epochs + 1 if ck["stopped"] else ck["epoch"] + 1
        dg._set_rng_state(ck["rng"])  # after every draw made while building the model
        LOG.info("%s %s seed=%d: resumed from %s after epoch %d%s", ds, name, seed, ck_path,
                 ck["epoch"], " (stopped)" if ck["stopped"] else "")

    for epoch in range(start, args.epochs + 1):
        t0 = time.perf_counter()
        draw = mix_draws(seed, epoch, c1) if mixed else None
        train_loss = train_epoch(model, opt, crit, store, y_tr, c1, device, args.max_train_batches,
                                 draw)
        train_s = time.perf_counter() - t0
        fit_s += train_s
        preds = [predict(model, store, g["times"], c1, c2, device, reg=store.index[r])
                 for r in val_names]
        aucs = [dg._auc(y_va, p) for p in preds]
        aps = [float(average_precision_score(y_va, p)) if len(np.unique(y_va)) > 1 else 0.0
               for p in preds]
        auc, ap = float(np.mean(aucs)), float(np.mean(aps))
        keep = _pareto_step(sel_a, epoch, auc, ap, model, fit_s, args.patience)
        extra = ""
        if emb_mask is not None:
            ye = y_va[emb_mask]
            auc_e = float(np.mean([dg._auc(ye, p[emb_mask]) for p in preds]))
            ap_e = float(np.mean([float(average_precision_score(ye, p[emb_mask])) for p in preds]))
            keep_e = _pareto_step(sel_b, epoch, auc_e, ap_e, model, fit_s, args.patience)
            extra = f", embargoed val AUC {auc_e:.4f}, AP {ap_e:.4f}, kept_emb={keep_e}"
        LOG.info("%s %s seed=%d epoch %d: train loss %.4f, val AUC %.4f, val AP %.4f, kept=%s, "
                 "train %.1fs%s%s", ds, name, seed, epoch, train_loss, auc, ap, keep, train_s,
                 f" (mean of {len(val_names)} regimes)" if mixed else "", extra)
        done = sel_a["stopped"] and (sel_b is None or sel_b["stopped"])
        # resume file after every epoch: model, optimiser, selection states, counters and RNGs
        payload = {
            "version": dg.RESUME_VERSION, "config": config, "epoch": epoch, "stopped": done,
            "model": dg._to_cpu(model.state_dict()), "optimizer": dg._to_cpu(opt.state_dict()),
            "best": dg._to_cpu(sel_a["best"]), "bad": sel_a["bad"],
            "best_auc": sel_a["best_auc"], "best_ap": sel_a["best_ap"],
            "fit_s": fit_s, "rng": dg._rng_state()}
        if sel_b is not None:
            payload["std_snap"] = {"fit_s": sel_a["fit_s"], "epochs_run": sel_a["epochs_run"],
                                   "stopped": sel_a["stopped"]}
            payload["emb"] = dg._to_cpu(sel_b)
        dg._save_resume(ck_path, payload)
        if sel_a["stopped"] and sel_a["epochs_run"] == epoch:
            LOG.info("%s %s seed=%d: early stop after epoch %d%s", ds, name, seed, epoch,
                     " (standard selection)" if sel_b is not None else "")
        if sel_b is not None and sel_b["stopped"] and sel_b["epochs_run"] == epoch:
            LOG.info("%s %s seed=%d: early stop after epoch %d (embargoed selection)", ds, name,
                     seed, epoch)
        if done:
            break

    rows = _score_selection(model, store, g, ctx, split, seed, args, device, out, precompute_s,
                            load_regime, ds=ds, name=name, sel=sel_a, pos_weight=pos_weight,
                            val_names=val_names)
    if sel_b is not None:
        rows += _score_selection(model, store, g, ctx, split, seed, args, device, out,
                                 precompute_s, load_regime, ds=ds, name=name, sel=sel_b,
                                 pos_weight=pos_weight, val_names=val_names,
                                 embargo=(embargo_days, emb_mask))
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SignDyG re-implementation for link-sign prediction "
                                "(streaming protocol of lsp.run_stream).")
    p.add_argument("--dataset", default="bitcoin-alpha",
                   help="temporal dataset(s), comma-separated, or 'all'")
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="seeds for torch, numpy and random, e.g. --seeds 0 1 2")
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    p.add_argument("--out", default="results/dyg_signdyg", help="output directory")
    p.add_argument("--save-preds", action="store_true",
                   help="save test probabilities and masks to <out>/preds/, and validation "
                        "probabilities to <out>/preds_val/ (as run_stream does)")
    p.add_argument("--history", type=int, default=HISTORY,
                   help="N: events per sequence (ASSUMPTION: 32, see module docstring)")
    p.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="maximum epochs")
    p.add_argument("--patience", type=int, default=PATIENCE,
                   help="epochs without a Pareto checkpoint before stopping")
    p.add_argument("--no-evidence", action="store_true",
                   help="ablation: drop branch B (SignDyG-reimpl-noEB)")
    p.add_argument("--no-bte", action="store_true",
                   help="ablation: zero the BTE stream (SignDyG-reimpl-noBTE)")
    p.add_argument("--no-pos-weight", action="store_true",
                   help="drop pos_weight and keep only the balanced sampler (sensitivity run)")
    p.add_argument("--max-train-batches", type=int, default=0,
                   help="smoke tests only: train on at most K batches per epoch (0 = all)")
    p.add_argument("--cache-dir", default=str(CACHE_DIR), help="precomputed sequences")
    p.add_argument("--eval-delays", nargs="+", default=None, metavar="D",
                   help="after training, evaluate the kept checkpoint under these regimes: days "
                        "or 'frozen' (e.g. 0 1 7 30 90 frozen); rows are named delay<D> / "
                        "delayfrozen, in addition to the stream row")
    p.add_argument("--val-embargo", type=float, default=None, metavar="DAYS",
                   help="also keep a second checkpoint, chosen by the same Pareto rule on the "
                        "validation rows at least DAYS days before the first test row; its rows, "
                        "predictions and logs are named ...-emb<DAYS>. The standard checkpoint is "
                        "unchanged")
    p.add_argument("--train-delays", action="store_true",
                   help="train on the mixture of the six regimes (lag.MIX_P, drawn per training "
                        "row and epoch); model name gets the suffix -delay")
    return p.parse_args(argv)


def _eval_names(tokens) -> list[str]:
    """Regime names for --eval-delays tokens, in order, without duplicates."""
    from .lag import ALL_REGIMES  # lazy: lsp.lag imports lightgbm and numba
    names = []
    for tok in tokens or []:
        t = str(tok).strip().lower()
        if t == "frozen":
            name = "delayfrozen"
        else:
            try:
                days = int(t)
            except ValueError:
                raise SystemExit(f"bad delay {tok!r}: whole days or 'frozen'") from None
            name = f"delay{days}"
        if name not in ALL_REGIMES:
            raise SystemExit(f"unknown delay {tok!r}; choose from {', '.join(ALL_REGIMES)}")
        if name in names:
            raise SystemExit(f"duplicate delay {tok!r}")
        names.append(name)
    return names


def _stream_fingerprint(df, n_nodes: int, history: int, times: np.ndarray) -> str:
    return _fingerprint(df["src"].to_numpy(np.int64), df["dst"].to_numpy(np.int64),
                        df["sign"].to_numpy(np.int64), times, n_nodes, history)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    device = dg.resolve_device(args.device)
    datasets = resolve_datasets(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eval_names = _eval_names(args.eval_delays)
    if args.train_delays:
        from .lag import REGIMES  # lazy
        train_names = list(REGIMES)
        if not eval_names:  # the mixture model is meant for the six regimes
            eval_names = list(REGIMES)
            LOG.info("--train-delays without --eval-delays: evaluating all six regimes")
    else:
        train_names = ["delay0"]
    args.eval_names = eval_names
    cache_dir = Path(args.cache_dir)

    rows: list[dict] = []
    for ds in datasets:
        df, n_nodes = load_dataset(ds)
        split = stream_split(df)
        t0 = time.perf_counter()
        g = dg.build_graph(df, n_nodes, split)
        graph_s = time.perf_counter() - t0
        LOG.info("%s: %d events, %d nodes, cuts=(%d, %d), graph built in %.2fs", ds, split["n"],
                 n_nodes, split["c1"], split["c2"], graph_s)
        g["fingerprint"] = _stream_fingerprint(df, n_nodes, args.history, g["times"])
        secs_by_regime: dict[str, float] = {}

        def loader(regime: str) -> dict:
            arrays, secs = load_or_precompute(ds, df, g, n_nodes, args.history, cache_dir,
                                              regime=regime, c1=split["c1"])
            secs_by_regime[regime] = secs
            return arrays

        def load_regime(regime: str) -> _Store:
            return _Store.from_loader([regime], loader, g["y"], device)

        store = _Store.from_loader(train_names, loader, g["y"], device)
        precompute_s = secs_by_regime["delay0"]
        LOG.info("%s: store on %s holds %s", ds, device, ", ".join(store.names))
        for seed in args.seeds:
            ctx = dg.make_ctx(df, n_nodes, split, seed, graph_s)
            dg.check_reference(ds, ctx.y01[ctx.te], subset_masks(ctx))
            rows += run_model(ds, store, g, ctx, split, seed, args, device, out, precompute_s,
                              load_regime)
        del store

    if not rows:
        LOG.error("no results produced")
        return 1
    combined = write_results(out, rows)
    summary = write_summary(out, combined)
    LOG.info("wrote %s and %s", out / "results.csv", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
