"""Re-implementation of SignDyG from the description in Wu, Wang and Guo, Neurocomputing 712 (2027) 135594. The authors did not release their code; details the paper leaves open are marked DEVIATION/ASSUMPTION below.

    python -m lsp.signdyg --dataset bitcoin-alpha --seeds 0 1 2 --device cuda \
        --out results/dyg_signdyg/ --save-preds [--history 32] [--epochs 100] [--patience 20] \
        [--no-evidence] [--no-bte] [--max-train-batches K]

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
                         n_nodes: int, history: int) -> tuple[dict, float]:
    """Sequences, BTE and CNE counts for every event of the stream.

    src0, dst0: 0-based endpoints (time-sorted); sign: +1/-1; times: time relative to the stream
    start (float64, non-decreasing). Returns the arrays of shape (4, m, N) for eid, nid, dt and
    (4, m, N, 2) for bte and cne, in the sequence order A_u, A_v, B_u, B_v, and the seconds spent.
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

    eid = np.zeros((4, m, n), dtype=np.int32)
    nid = np.zeros((4, m, n), dtype=np.int32)
    dt = np.zeros((4, m, n), dtype=np.float32)
    mark = np.zeros(n_nodes, dtype=bool)
    k_max = n - 1

    for i in range(m):
        u = int(src0[i])
        v = int(dst0[i])
        t = times[i]
        cut = lo[i]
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


def _fingerprint(src0, dst0, sign, times, n_nodes: int, history: int) -> str:
    h = hashlib.sha256()
    for arr in (src0, dst0, sign, times):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(f"{n_nodes}|{history}|{CACHE_VERSION}".encode())
    return h.hexdigest()


def load_or_precompute(ds: str, df, g: dict, n_nodes: int, history: int,
                       cache_dir: Path) -> tuple[dict, float]:
    """Cached sequences for a dataset (``data/cache``), rebuilt when the stream or N changes."""
    src0 = df["src"].to_numpy(np.int64)
    dst0 = df["dst"].to_numpy(np.int64)
    sign = df["sign"].to_numpy(np.int64)
    times = g["times"]
    fp = _fingerprint(src0, dst0, sign, times, n_nodes, history)
    path = Path(cache_dir) / f"signdyg_{ds}_N{history}.npz"
    if path.exists():
        with np.load(path) as z:
            if str(z["fingerprint"]) == fp:
                arrays = {k: z[k] for k in ("eid", "nid", "dt", "bte", "cne")}
                secs = float(z["precompute_s"])
                LOG.info("%s: sequences loaded from %s (first built in %.1fs)", ds, path, secs)
                return arrays, secs
        LOG.info("%s: cache %s does not match the stream; rebuilding", ds, path)
    arrays, secs = precompute_sequences(src0, dst0, sign, times, n_nodes, history)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, fingerprint=np.array(fp), precompute_s=np.array(secs), **arrays)
    LOG.info("%s: cached sequences to %s", ds, path)
    return arrays, secs


class _Store:
    """Precomputed per-event tensors on the training device, gathered by event row."""

    def __init__(self, arrays: dict, y: np.ndarray, device: str):
        self.eid = torch.from_numpy(arrays["eid"]).to(device)
        self.nid = torch.from_numpy(arrays["nid"]).to(device)
        self.dt = torch.from_numpy(arrays["dt"]).to(device)
        self.bte = torch.from_numpy(arrays["bte"]).to(device)
        self.cne = torch.from_numpy(arrays["cne"]).to(device)
        self.y = torch.from_numpy(y.astype(np.float32)).to(device)

    def gather(self, idx: torch.Tensor) -> dict:
        return {"eid": self.eid[:, idx].long(), "nid": self.nid[:, idx].long(),
                "dt": self.dt[:, idx], "bte": self.bte[:, idx].float(),
                "cne": self.cne[:, idx].float()}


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

def train_epoch(model, opt, crit, store: _Store, y_tr: np.ndarray, n_train: int, device: str,
                max_batches: int) -> float:
    """One epoch: a balanced sample of n_train training rows in random order, in batches of 200."""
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
        logit = model(store.gather(bi))
        loss = crit(logit, store.y[bi])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model, store: _Store, times: np.ndarray, lo: int, hi: int, device: str) -> np.ndarray:
    """P(sign = +) for rows [lo, hi). History comes from the precomputed strictly-before sequences."""
    model.eval()
    out = np.empty(hi - lo, dtype=np.float64)
    for a, b in dg.chunks(times, lo, hi):
        idx = torch.arange(a, b, device=device)
        out[a - lo:b - lo] = torch.sigmoid(model(store.gather(idx))).cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# One model, one seed
# ---------------------------------------------------------------------------

def run_model(ds: str, store: _Store, g: dict, ctx, split: dict, seed: int, args,
              device: str, out: Path, precompute_s: float) -> list[dict]:
    set_random_seed(seed)
    c1, c2, n = split["c1"], split["c2"], split["n"]
    y = g["y"]
    name = model_name(not args.no_evidence, not args.no_bte) + ("-noPW" if args.no_pos_weight else "")
    model = SignDyG(g["node_raw"], g["edge_raw"], history=args.history,
                    use_evidence=not args.no_evidence, use_bte=not args.no_bte,
                    device=device).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n_pos = int(y[:c1].sum())
    n_neg = c1 - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("training rows contain a single sign")
    # Paper (Section 3.5.1 and 4.1): pos_weight = N_neg/N_pos together with a weighted sampler.
    # --no-pos-weight keeps only the sampler, as a sensitivity run.
    pos_weight = 1.0 if args.no_pos_weight else n_neg / n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    y_tr = y[:c1]
    y_va = y[c1:c2]

    best = {"epoch": 0, "state": None}
    best_auc, best_ap = -np.inf, -np.inf
    bad = 0
    fit_s = 0.0
    epochs_run = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_epoch(model, opt, crit, store, y_tr, c1, device, args.max_train_batches)
        train_s = time.perf_counter() - t0
        fit_s += train_s
        p_va = predict(model, store, g["times"], c1, c2, device)
        auc = dg._auc(y_va, p_va)
        ap = float(average_precision_score(y_va, p_va)) if len(np.unique(y_va)) > 1 else 0.0
        # Pareto checkpointing (Section 4.1): keep only if both metrics are no worse than the
        # best values seen in earlier epochs. The best values are then updated.
        # ASSUMPTION: "best values observed so far" are the metrics of the last kept checkpoint
        # (the looser of the two readings, which favours the model); "no worse" is >=.
        keep = auc >= best_auc and ap >= best_ap
        if keep:
            best = {"epoch": epoch, "auc": auc, "ap": ap,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
        if keep:
            best_auc, best_ap = auc, ap
        epochs_run = epoch
        LOG.info("%s %s seed=%d epoch %d: train loss %.4f, val AUC %.4f, val AP %.4f, kept=%s, "
                 "train %.1fs", ds, name, seed, epoch, train_loss, auc, ap, keep, train_s)
        if bad >= args.patience:
            LOG.info("%s %s seed=%d: early stop after epoch %d", ds, name, seed, epoch)
            break

    model.load_state_dict(best["state"])
    p_va = predict(model, store, g["times"], c1, c2, device)
    p_te = predict(model, store, g["times"], c2, n, device)
    val_auc = dg._auc(y_va, p_va)
    if abs(val_auc - best["auc"]) > 1e-4:
        LOG.warning("%s %s seed=%d: restored val AUC %.6f differs from kept %.6f", ds, name,
                    seed, val_auc, best["auc"])

    hyper = {"backbone": name, "state": STATE, "history": args.history, "channel_dim": CHANNEL_DIM,
             "num_layers": NUM_LAYERS, "num_heads": NUM_HEADS, "dropout": DROPOUT,
             "lr": LR, "batch_size": BATCH_SIZE, "max_epochs": args.epochs,
             "patience": args.patience, "best_epoch": best["epoch"], "epochs_run": epochs_run,
             "pos_weight": round(float(pos_weight), 6), "sampler": "WeightedRandomSampler",
             "max_train_batches": args.max_train_batches, "use_evidence": not args.no_evidence,
             "use_bte": not args.no_bte, "node_feat_dim": NODE_DIM, "time_feat_dim": TIME_DIM,
             "edge_feat": "[sign, 1.0]", "precompute_s": round(precompute_s, 3),
             "device": device}
    masks = subset_masks(ctx)
    rows = score_rows(ctx, p_va, p_te, masks, ds, name, hyper, fit_s)
    if args.save_preds:
        save_predictions(out, ds, STATE, name, seed, p_te, ctx.y01[ctx.te], masks)
    r = rows[0]
    LOG.info("RESULT %s %-22s seed=%d auc=%.4f macro_f1=%.4f f1_neg=%.4f brier=%.4f "
             "best_epoch=%d fit=%.1fs", ds, name, seed, r["auc"], r["macro_f1"], r["f1_neg"],
             r["brier"], best["epoch"], fit_s)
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
                   help="save test probabilities and masks to <out>/preds/ (as run_stream does)")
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
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    device = dg.resolve_device(args.device)
    datasets = resolve_datasets(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for ds in datasets:
        df, n_nodes = load_dataset(ds)
        split = stream_split(df)
        t0 = time.perf_counter()
        g = dg.build_graph(df, n_nodes, split)
        graph_s = time.perf_counter() - t0
        LOG.info("%s: %d events, %d nodes, cuts=(%d, %d), graph built in %.2fs", ds, split["n"],
                 n_nodes, split["c1"], split["c2"], graph_s)
        arrays, precompute_s = load_or_precompute(ds, df, g, n_nodes, args.history,
                                                  Path(args.cache_dir))
        store = _Store(arrays, g["y"], device)
        for seed in args.seeds:
            ctx = dg.make_ctx(df, n_nodes, split, seed, graph_s)
            dg.check_reference(ds, ctx.y01[ctx.te], subset_masks(ctx))
            rows += run_model(ds, store, g, ctx, split, seed, args, device, out, precompute_s)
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
