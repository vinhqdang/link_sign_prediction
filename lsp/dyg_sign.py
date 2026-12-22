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
* ``--state stream`` (default) is the protocol above: validation and test events are absorbed
  into the history and into TGN's memory after they are scored.
* ``--state frozen``: the causal state is built from training events only (rows [0, c1)).
  The neighbour sampler holds training rows only (edge ids stay aligned with ``edge_raw``),
  the edge features of rows >= c1 are zero, and validation and test rows are queried at their
  own times with no state update. TGN scores them with ``edges_are_positive=False``, so
  neither memory nor raw messages change; pending training messages are applied to the
  memory read-out in the same way for every evaluation batch. Model selection uses the frozen
  validation AUC.

* ``--eval-delays D ...`` (days or ``frozen``, state stream): after normal training and
  selection, val and test are re-scored with the same weights under observation delay d. An event
  at time s is visible to a query at t only if s + d < t (and s < t). The history cut is
  min(t, t - d) per query; the model's time encodings still use t. ``frozen`` is the training
  history [0, c1). TGN rebuilds memory from empty, absorbing visible events chunk by chunk
  before each batch. delay0 reuses the stream arrays.
* TGN under ``--eval-delays`` also gets ``TGN-timely`` rows for every delay regime (not frozen).
  Its query batches are ``chunks_span`` batches spanning at most max(3600 s, 0.02 x delay), so
  memory is fresher than in the present evaluation, which is unchanged. Absorption batches are
  the same as before, and no event at or after t - delay is absorbed.
* ``--train-delays D ...`` (DyGFormer only): each training row draws one regime per epoch; the
  model is named ``DyGFormer-delay`` and checkpoints are chosen on the mean val AUC over
  ``--eval-delays``.

* ``--resume`` (off by default): after every epoch the full training state is written atomically
  to ``<out>/<dataset>_<label>_s<seed>.resume.pt``. A later run with ``--resume`` continues from
  the next epoch if the file's configuration (backbone, state, max epochs, patience, lr, batch
  size, batch cap, delay regimes, split sizes) matches; otherwise it starts fresh with a warning.
  A run that had already stopped early stays stopped. The file is kept after the run.

Outputs in ``--out``: ``results.csv`` (merged by dataset, model, seed, subset and state, as in
``run_stream``), ``summary.md``, and with ``--save-preds`` the ``preds/`` directory.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from .data import load_dataset
from .run_stream import (STATES, _Ctx, resolve_datasets, save_predictions, score_rows,
                         stream_split, subset_masks, write_results, write_summary)
from .splits import group_boundary
from .stem import CORE_FEATURES
from .third_party.dyglib.models.DyGFormer import DyGFormer
from .third_party.dyglib.models.MemoryModel import MemoryModel
from .third_party.dyglib.models.modules import MergeLayer
from .third_party.dyglib.utils.DataLoader import Data
from .third_party.dyglib.utils.utils import NeighborSampler, get_neighbor_sampler, set_random_seed

LOG = logging.getLogger("lsp.dyg_sign")

MODEL_NAMES = ("DyGFormer", "TGN")
DEFAULT_STATE = "stream"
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

def _history_sampler(src, dst, edge_ids, times, n_slots: int) -> NeighborSampler:
    """'recent' sampler over the given events; node slots 0..n_slots-1 exist even if empty.

    Built like ``get_neighbor_sampler`` but with an explicit node range, so query nodes that
    do not occur in the given events still get an (empty) history.
    """
    adj_list = [[] for _ in range(n_slots)]
    for s, d, e, t in zip(src, dst, edge_ids, times):
        adj_list[s].append((d, e, t))
        adj_list[d].append((s, e, t))
    return NeighborSampler(adj_list=adj_list, sample_neighbor_strategy="recent",
                           time_scaling_factor=0.0, seed=None)


def build_graph(df, n_nodes: int, split: dict, state: str = DEFAULT_STATE) -> dict:
    """DyGLib-indexed arrays for the stream and a strict-before neighbour sampler.

    ``stream``: the sampler and edge features cover the full stream. ``frozen``: they cover
    training rows [0, c1) only; the edge features of later rows are zero, so no validation or
    test sign enters any input. Labels ``y`` and times are kept for the evaluation code.
    """
    if state not in STATES:
        raise ValueError(f"unknown state mode {state!r}")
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
    if state == "stream":
        data = Data(src_node_ids=src, dst_node_ids=dst, node_interact_times=times,
                    edge_ids=edge_ids, labels=sign)
        sampler = get_neighbor_sampler(data=data, sample_neighbor_strategy="recent",
                                       time_scaling_factor=0.0, seed=None)
    else:
        c1 = split["c1"]
        edge_raw[c1 + 1:] = 0.0  # edge row r+1 holds event r; rows >= c1 are val/test
        n_slots = int(max(src.max(), dst.max())) + 1
        sampler = _history_sampler(src[:c1], dst[:c1], edge_ids[:c1], times[:c1], n_slots)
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


def chunks_span(times: np.ndarray, lo: int, hi: int, size: int = BATCH_SIZE,
                max_span_s: float | None = None):
    """Like ``chunks``, but a batch also ends before the first row whose time exceeds
    ``times[a] + max_span_s``, so every row of a batch lies within ``max_span_s`` of its first
    row. Cuts never split a run of equal timestamps and every batch is non-empty.

    ``times`` must be sorted. Each cut is found with ``searchsorted``. ``max_span_s=None`` gives
    ``chunks``. The span end is itself a group boundary, so the group cut can only be lowered to
    it, never past it.
    """
    if max_span_s is None:
        yield from chunks(times, lo, hi, size)
        return
    span = float(max_span_s)
    if not np.isfinite(span) or span < 0:
        raise ValueError(f"max_span_s must be a finite number >= 0, got {max_span_s!r}")
    if size < 1:
        raise ValueError("size must be at least 1")
    times = np.asarray(times, dtype=np.float64)
    a = lo
    while a < hi:
        # first row with time > times[a] + span; always > a since span >= 0
        span_end = int(np.searchsorted(times, times[a] + span, side="right"))
        cut = min(a + size, hi)
        if cut < hi and times[cut] == times[cut - 1]:  # move to the end of the timestamp group
            cut = int(np.searchsorted(times, times[cut - 1], side="right"))
        b = min(cut, span_end, hi)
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


def batch_logits(name: str, bb: nn.Module, head: nn.Module, g: dict, a: int, b: int,
                 update_memory: bool = True):
    """Logits for rows [a, b). For TGN the memory is updated with these rows after scoring
    unless ``update_memory`` is False (frozen evaluation: nothing is stored)."""
    src, dst, times = g["src"][a:b], g["dst"][a:b], g["times"][a:b]
    if name == "DyGFormer":
        h_src, h_dst = bb.compute_src_dst_node_temporal_embeddings(src, dst, times)
    else:
        h_src, h_dst = bb.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src, dst_node_ids=dst, node_interact_times=times,
            edge_ids=g["edge_ids"][a:b], edges_are_positive=update_memory,
            num_neighbors=HYPER["TGN"]["num_neighbors"])
    return head(h_src, h_dst).squeeze(-1)


class Regime(NamedTuple):
    """A observation-delay regime. ``delay``: history is events with time < t - seconds (strict,
    which also implies time < t). ``frozen``: history is the training rows [0, c1)."""
    name: str
    kind: str
    seconds: float = 0.0


def parse_regime(token: str) -> Regime:
    """'frozen' or a delay in days (e.g. 0, 1, 7.5) -> Regime named delay<days> / delayfrozen."""
    t = str(token).strip().lower()
    if t == "frozen":
        return Regime("delayfrozen", "frozen", 0.0)
    try:
        days = float(t)
    except ValueError:
        raise ValueError(f"bad delay {token!r}: a number of days or 'frozen'") from None
    if not np.isfinite(days) or days < 0:
        raise ValueError(f"bad delay {token!r}: must be a finite number of days >= 0")
    label = str(int(days)) if days.is_integer() else f"{days:g}"
    return Regime(f"delay{label}", "delay", days * 86400.0)


def parse_regimes(tokens, repeats: bool = False) -> list[Regime]:
    """Regimes in order. ``repeats`` allows duplicates, which weight the training mixture."""
    regimes = [parse_regime(t) for t in (tokens or [])]
    names = [r.name for r in regimes]
    if not repeats and len(set(names)) != len(names):
        raise ValueError(f"duplicate delay regimes: {names}")
    return regimes


class CutSampler:
    """Wraps a NeighborSampler so that each history lookup uses its own cut time.

    The sampler returns events strictly before the cut. The cut is always <= the query time,
    which is checked on every call. The model keeps passing the true query times, so its time
    encodings are unchanged. Two ways to set the cut:

    * ``cut_fn``: a function of the query times (evaluation). None means the cut is the query
      time itself, which is the stock sampler's behaviour.
    * ``queue``: explicit ``(node_ids, cuts)`` pairs for the next calls, in call order. The
      node ids must match the call (DyGFormer calls src, then dst). Used for training.
    """

    def __init__(self, base: NeighborSampler):
        self.base = base
        self.cut_fn = None
        self.queue: list = []

    def __getattr__(self, item):
        if item == "base":
            raise AttributeError(item)
        return getattr(self.base, item)

    def _cut(self, node_ids, times):
        times = np.asarray(times, dtype=np.float64)
        if self.queue:
            want_ids, cut = self.queue.pop(0)
            if not np.array_equal(np.asarray(node_ids), np.asarray(want_ids)):
                raise AssertionError("sampler call order differs from the queued cut plan")
        elif self.cut_fn is None:
            return times
        else:
            cut = self.cut_fn(times)
        cut = np.asarray(cut, dtype=np.float64)
        if cut.shape != times.shape or np.any(cut > times):
            raise AssertionError("history cut time after the query time")
        return cut

    def get_all_first_hop_neighbors(self, node_ids, node_interact_times):
        return self.base.get_all_first_hop_neighbors(
            node_ids=node_ids, node_interact_times=self._cut(node_ids, node_interact_times))

    def get_historical_neighbors(self, node_ids, node_interact_times, num_neighbors: int = 20):
        return self.base.get_historical_neighbors(
            node_ids=node_ids, node_interact_times=self._cut(node_ids, node_interact_times),
            num_neighbors=num_neighbors)


def install_cut_sampler(name: str, bb: nn.Module) -> CutSampler:
    """Put a CutSampler in place of the model's neighbour sampler (once)."""
    owner = bb if name == "DyGFormer" else bb.embedding_module
    cur = owner.neighbor_sampler
    if isinstance(cur, CutSampler):
        return cur
    wrapper = CutSampler(cur)
    owner.neighbor_sampler = wrapper
    return wrapper


def _set_cut(sampler: CutSampler, regime: Regime, g: dict, c1: int) -> None:
    times = g["times"]
    if regime.kind == "frozen":
        t_cut = times[c1]  # rows before c1 are exactly the rows with time < times[c1]
        sampler.cut_fn = lambda t: np.minimum(t, t_cut)
    else:
        d = regime.seconds
        sampler.cut_fn = lambda t: np.minimum(t, t - d)
    sampler.queue = []


class TrainDelays:
    """Per-epoch training regimes for DyGFormer: each training row draws one entry of the
    regime list uniformly (a repeated entry has more weight).

    'frozen' during training is a snapshot: the visible rows are those before the latest block
    start <= the row. Block starts are row 0 and the linspace(0.2*c1, c1, 5) points moved to
    timestamp-group starts. The cut time of such a row is the time of its block start, so the
    cut is never after the row's own time.
    """

    def __init__(self, regimes, times, c1: int):
        self.regimes = list(regimes)
        self.c1 = c1
        times = np.asarray(times, dtype=np.float64)
        starts = {0}
        for s in np.linspace(0.2 * c1, c1, 5):
            starts.add(group_boundary(times, int(round(s))))
        self.starts = np.array(sorted(starts), dtype=np.int64)
        block = self.starts[np.searchsorted(self.starts, np.arange(c1), side="right") - 1]
        self.block_time = times[block]
        self.times = times[:c1]
        self.cuts = None

    def new_epoch(self, epoch: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng([seed, epoch])
        pick = rng.integers(len(self.regimes), size=self.c1)
        cut = np.empty(self.c1, dtype=np.float64)
        for k, r in enumerate(self.regimes):
            m = pick == k
            cut[m] = self.block_time[m] if r.kind == "frozen" else self.times[m] - r.seconds
        self.cuts = cut
        return pick


def train_epoch(name, bb, head, opt, crit, g, lo, hi, device, max_batches: int,
                plan: TrainDelays | None = None, sampler: CutSampler | None = None) -> float:
    bb.train()
    head.train()
    if name == "TGN":
        bb.memory_bank.__init_memory_bank__()  # DyGLib: memory starts empty every epoch
    losses = []
    for i, (a, b) in enumerate(chunks(g["times"], lo, hi)):
        if max_batches and i >= max_batches:
            break
        if plan is not None:  # per-row cuts; src is queried first, then dst (DyGFormer)
            cut = plan.cuts[a:b]
            sampler.queue = [(g["src"][a:b], cut), (g["dst"][a:b], cut)]
        logit = batch_logits(name, bb, head, g, a, b)
        if plan is not None:
            assert not sampler.queue, "the sampler was not called once per endpoint"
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
def eval_stream(name, bb, head, g, lo, hi, update_memory: bool = True) -> np.ndarray:
    """Probabilities P(sign = +) for rows [lo, hi), scored in chronological batches."""
    bb.eval()
    head.eval()
    out = np.empty(hi - lo, dtype=np.float64)
    for a, b in chunks(g["times"], lo, hi):
        logit = batch_logits(name, bb, head, g, a, b, update_memory=update_memory)
        out[a - lo:b - lo] = torch.sigmoid(logit).cpu().numpy()
    return out


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5


def _to_cpu(obj, device="cpu"):
    """Copy of a nested dict/list/tuple of tensors with every tensor on ``device``."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device)
    if isinstance(obj, dict):
        return {k: _to_cpu(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v, device) for v in obj)
    return obj


RESUME_VERSION = 1


def _resume_path(out: Path, dataset: str, label: str, seed: int) -> Path:
    return out / f"{dataset}_{label}_s{seed}.resume.pt"


def _save_resume(path: Path, payload: dict) -> None:
    """Write the resume file atomically: a temporary file, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_resume(path: Path, config: dict):
    """The saved payload if it exists and its configuration matches, else None (with a warning
    when a file exists but cannot be used)."""
    if not path.exists():
        return None
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # unreadable or truncated file
        LOG.warning("resume file %s cannot be read (%s); starting fresh", path, e)
        return None
    if ck.get("version") != RESUME_VERSION:
        LOG.warning("resume file %s has version %r; starting fresh", path, ck.get("version"))
        return None
    saved = ck.get("config", {})
    diff = sorted(k for k in set(saved) | set(config) if saved.get(k) != config.get(k))
    if diff:
        LOG.warning("resume file %s has a different configuration (%s); starting fresh",
                    path, ", ".join(diff))
        return None
    return ck


def _rng_state() -> dict:
    """Python, NumPy and torch generator states (plus CUDA when it is in use)."""
    st = {"python": random.getstate(), "numpy": np.random.get_state(),
          "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


# ---------------------------------------------------------------------------
# One model, one seed
# ---------------------------------------------------------------------------

def make_ctx(df, n_nodes: int, split: dict, seed: int, graph_s: float,
             state: str = DEFAULT_STATE):
    """The run_stream context (cut points, labels, test masks source) for one seed."""
    # names=CORE_FEATURES only lets _Ctx resolve its feature indices; no features are used.
    ctx = _Ctx(df, n_nodes, {"X": None, "E": None, "names": list(CORE_FEATURES)}, split, seed,
               SimpleNamespace(state=state))
    ctx.featurize_s = graph_s
    return ctx


def check_reference(dataset: str, y_te: np.ndarray, masks: dict,
                    state: str = DEFAULT_STATE) -> bool:
    """Assert that test labels and subset masks match the saved run_stream output, if present."""
    path = REFERENCE_DIR / "preds" / f"{dataset}_{state}_y.npz"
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


@torch.no_grad()
def _tgn_delayed_scores(name, bb, head, g, c1, c2, n, delay_s: float,
                       max_span_s: float | None = None):
    """TGN under a delay: memory absorbs the events visible to a batch's first query, then the
    batch is scored from that memory with no update. Visibility is time < t_first - delay, so
    every event in memory is visible to every query of the batch (conservative, as in stream).

    ``max_span_s`` (timely evaluation): query batches are ``chunks_span`` batches, so each spans
    at most ``max_span_s`` seconds and memory is at most that much staler. Absorption batches
    still use ``chunks``. None keeps the query batches of ``chunks`` (the present evaluation)."""
    times = g["times"]
    bb.eval()
    head.eval()
    out = np.empty(n - c1, dtype=np.float64)
    absorbed = 0
    if max_span_s is None:
        query = chunks(times, c1, n)
    else:
        query = chunks_span(times, c1, n, max_span_s=max_span_s)
    for a, b in query:
        visible = int(np.searchsorted(times, times[a] - delay_s, side="left"))
        visible = min(visible, a)  # d >= 0, so this never exceeds the batch's own rows
        if visible > absorbed:
            for x, y in chunks(times, absorbed, visible):  # respects timestamp groups
                batch_logits(name, bb, head, g, x, y, update_memory=True)
            absorbed = visible
        logit = batch_logits(name, bb, head, g, a, b, update_memory=False)
        out[a - c1:b - c1] = torch.sigmoid(logit).cpu().numpy()
    return out[:c2 - c1], out[c2 - c1:]


def score_regime(name, bb, head, g, split, regime: Regime, train_mem, sampler=None,
                 max_span_s: float | None = None):
    """Validation and test probabilities under one regime, with the current (best) weights.

    TGN delay: memory starts empty and absorbs visible events. TGN frozen: training-end memory
    (``train_mem``), nothing absorbed. DyGFormer: only the history cut changes. ``max_span_s``
    applies to TGN delay only (see ``_tgn_delayed_scores``).
    """
    c1, c2, n = split["c1"], split["c2"], split["n"]
    if max_span_s is not None and not (name == "TGN" and regime.kind == "delay"):
        raise ValueError("max_span_s applies to TGN under a delay regime only")
    if sampler is None:
        sampler = install_cut_sampler(name, bb)
    _set_cut(sampler, regime, g, c1)
    if name == "TGN" and regime.kind == "delay":
        bb.memory_bank.__init_memory_bank__()
        return _tgn_delayed_scores(name, bb, head, g, c1, c2, n, regime.seconds,
                                   max_span_s=max_span_s)
    if name == "TGN":
        bb.memory_bank.reload_memory_bank(train_mem)
    p_va = eval_stream(name, bb, head, g, c1, c2, update_memory=False)
    p_te = eval_stream(name, bb, head, g, c2, n, update_memory=False)
    return p_va, p_te


def run_model(name: str, dataset: str, g: dict, ctx, split: dict, seed: int, args, device: str,
              out: Path) -> list[dict]:
    set_random_seed(seed)
    state = getattr(args, "state", DEFAULT_STATE)
    if state not in STATES:
        raise ValueError(f"unknown state mode {state!r}")
    eval_regimes = list(getattr(args, "eval_regimes", None) or [])
    train_regimes = list(getattr(args, "train_regimes", None) or [])
    if (eval_regimes or train_regimes) and state != "stream":
        raise ValueError("observation-delay regimes need --state stream")
    if train_regimes and name != "DyGFormer":
        raise ValueError("--train-delays is implemented for DyGFormer only")
    if train_regimes and not eval_regimes:
        raise ValueError("--train-delays selects checkpoints on --eval-delays; give both")
    # frozen: evaluation never writes to TGN memory or raw messages
    update = state == "stream"
    label = f"{name}-delay" if train_regimes else name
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
    sampler = install_cut_sampler(name, bb) if train_regimes else None
    plan = TrainDelays(train_regimes, g["times"], c1) if train_regimes else None

    best = {"auc": -np.inf, "epoch": 0, "state": None, "head": None, "mem": None}
    bad = 0
    fit_s = 0.0
    epochs_run = 0
    resume = bool(getattr(args, "resume", False))
    resume_cfg = {"version": RESUME_VERSION, "backbone": name, "state": state, "label": label,
                  "max_epochs": args.epochs, "patience": args.patience, "lr": LR,
                  "batch_size": BATCH_SIZE, "max_train_batches": max_batches,
                  "train_regimes": [tuple(r) for r in train_regimes],
                  "eval_regimes": [tuple(r) for r in eval_regimes],
                  "c1": c1, "c2": c2, "n": n}
    resume_path = _resume_path(out, dataset, label, seed)
    start, stopped = 1, False
    if resume:
        ck = _load_resume(resume_path, resume_cfg)
        if ck is not None:
            # the model, head and optimiser are rebuilt above, so the load replaces their state
            bb.load_state_dict(ck["model"])
            head.load_state_dict(ck["head"])
            opt.load_state_dict(ck["optimizer"])
            best, bad, fit_s = _to_cpu(ck["best"], device), ck["bad"], ck["fit_s"]
            epochs_run, stopped = ck["epoch"], ck["stopped"]
            start = ck["epoch"] + 1
            _set_rng_state(ck["rng"])  # after every draw made while building the model
            LOG.info("%s %s seed=%d: resumed from %s after epoch %d%s", dataset, name, seed,
                     resume_path, epochs_run, " (early stop had been reached)" if stopped else "")
        else:
            LOG.info("%s %s seed=%d: no usable resume file; training from epoch 1", dataset,
                     name, seed)
    epochs_iter = () if stopped else range(start, args.epochs + 1)
    for epoch in epochs_iter:
        t0 = time.perf_counter()
        if plan is not None:
            plan.new_epoch(epoch, seed)
        train_loss = train_epoch(name, bb, head, opt, crit, g, 0, c1, device, max_batches,
                                 plan=plan, sampler=sampler)
        train_s = time.perf_counter() - t0
        fit_s += train_s
        train_mem = None
        if plan is None:
            if name == "TGN":
                train_mem = bb.memory_bank.backup_memory_bank()
            p_va = eval_stream(name, bb, head, g, c1, c2, update_memory=update)  # stream: memory absorbs val
            val_auc = _auc(y[c1:c2], p_va)
            if name == "TGN":
                bb.memory_bank.reload_memory_bank(train_mem)  # validation events out of memory
            LOG.info("%s %s seed=%d epoch %d: train loss %.4f, val AUC %.4f, train %.1fs",
                     dataset, name, seed, epoch, train_loss, val_auc, train_s)
        else:  # checkpoint selection: mean validation AUC over the evaluation regimes
            aucs = {}
            for r in eval_regimes:
                _set_cut(sampler, r, g, c1)
                aucs[r.name] = _auc(y[c1:c2], eval_stream(name, bb, head, g, c1, c2,
                                                          update_memory=False))
            val_auc = float(np.mean(list(aucs.values())))
            LOG.info("%s %s seed=%d epoch %d: train loss %.4f, mean val AUC %.4f (%s), train %.1fs",
                     dataset, name, seed, epoch, train_loss, val_auc,
                     ", ".join(f"{k}={v:.4f}" for k, v in aucs.items()), train_s)
        epochs_run = epoch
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
                stopped = True
        if resume:  # all draws of this epoch are done; the state below continues the next one
            _save_resume(resume_path, {
                "version": RESUME_VERSION, "config": resume_cfg, "epoch": epoch,
                "stopped": stopped, "bad": bad, "fit_s": fit_s, "best": _to_cpu(best),
                "model": _to_cpu(bb.state_dict()), "head": _to_cpu(head.state_dict()),
                "optimizer": _to_cpu(opt.state_dict()), "rng": _rng_state()})
        if stopped:
            break

    # restore the best checkpoint; the final passes stream val then test from its training memory
    bb.load_state_dict(best["state"])
    head.load_state_dict(best["head"])
    if name == "TGN":
        bb.memory_bank.reload_memory_bank(best["mem"])
    if sampler is not None:  # the stream passes use the full stream history
        sampler.cut_fn, sampler.queue = None, []
    p_va = eval_stream(name, bb, head, g, c1, c2, update_memory=update)
    p_te = eval_stream(name, bb, head, g, c2, n, update_memory=update)
    val_auc = _auc(y[c1:c2], p_va)
    if abs(val_auc - best["auc"]) > 1e-4 and plan is None:
        LOG.warning("%s %s seed=%d: restored val AUC %.6f differs from best %.6f",
                    dataset, name, seed, val_auc, best["auc"])
    if getattr(args, "save_ckpt", False):
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"state": _to_cpu(best["state"]), "head": _to_cpu(best["head"]),
                    "mem": _to_cpu(best["mem"])}, out / f"{dataset}_{label}_s{seed}.pt")

    hyper = {"backbone": name, "state": state, "batch_size": BATCH_SIZE, "lr": LR,
             "max_epochs": args.epochs, "patience": args.patience, "best_epoch": best["epoch"],
             "epochs_run": epochs_run, "pos_weight": round(float(pos_weight), 6),
             "max_train_batches": max_batches, "time_feat_dim": TIME_DIM,
             "node_feat_dim": NODE_DIM, "edge_feat": "[sign, 1.0]", "device": device,
             **HYPER[name]}
    if eval_regimes:
        hyper["eval_delays"] = [r.name for r in eval_regimes]
    if train_regimes:
        hyper["train_delays"] = [r.name for r in train_regimes]
    masks = subset_masks(ctx)
    rows = score_rows(ctx, p_va, p_te, masks, dataset, label, hyper, fit_s)
    if args.save_preds:
        save_predictions(out, dataset, state, label, seed, p_te, ctx.y01[ctx.te], masks)
    r = rows[0]
    LOG.info("RESULT %s %-9s state=%s seed=%d auc=%.4f macro_f1=%.4f f1_neg=%.4f brier=%.4f "
             "best_epoch=%d fit=%.1fs", dataset, label, state, seed, r["auc"], r["macro_f1"],
             r["f1_neg"], r["brier"], best["epoch"], fit_s)

    for regime in eval_regimes:
        if regime.kind == "delay" and regime.seconds == 0.0:
            p_va_r, p_te_r = p_va, p_te  # delay0 is the stream protocol
        else:
            p_va_r, p_te_r = score_regime(name, bb, head, g, split, regime, best["mem"], sampler)
        ctx_r = copy.copy(ctx)
        ctx_r.state = regime.name
        hyper_r = {**hyper, "state": regime.name, "regime": regime.name,
                   "regime_kind": regime.kind, "delay_s": regime.seconds}
        rows_r = score_rows(ctx_r, p_va_r, p_te_r, masks, dataset, label, hyper_r, fit_s)
        rows += rows_r
        if args.save_preds:
            save_predictions(out, dataset, regime.name, label, seed, p_te_r, ctx.y01[ctx.te], masks)
        LOG.info("RESULT %s %-9s state=%s seed=%d auc=%.4f macro_f1=%.4f brier=%.4f",
                 dataset, label, regime.name, seed, rows_r[0]["auc"], rows_r[0]["macro_f1"],
                 rows_r[0]["brier"])

    # TGN-timely: the same delay regimes, scored with span-limited query batches so that memory
    # is at most max(3600 s, 2% of the delay) staler. The frozen regime is not repeated.
    if name == "TGN" and any(r.kind == "delay" for r in eval_regimes):
        sampler = install_cut_sampler(name, bb)  # returns the installed sampler, never wraps twice
        for regime in eval_regimes:
            if regime.kind != "delay":
                continue
            span = max(3600.0, 0.02 * regime.seconds)
            p_va_t, p_te_t = score_regime(name, bb, head, g, split, regime, best["mem"], sampler,
                                          max_span_s=span)
            ctx_t = copy.copy(ctx)
            ctx_t.state = regime.name
            label_t = f"{name}-timely"
            hyper_t = {**hyper, "state": regime.name, "regime": regime.name,
                       "regime_kind": regime.kind, "delay_s": regime.seconds, "max_span_s": span}
            rows_t = score_rows(ctx_t, p_va_t, p_te_t, masks, dataset, label_t, hyper_t, fit_s)
            rows += rows_t
            if args.save_preds:
                save_predictions(out, dataset, regime.name, label_t, seed, p_te_t,
                                 ctx.y01[ctx.te], masks)
            LOG.info("RESULT %s %-9s state=%s seed=%d auc=%.4f macro_f1=%.4f brier=%.4f",
                     dataset, label_t, regime.name, seed, rows_t[0]["auc"],
                     rows_t[0]["macro_f1"], rows_t[0]["brier"])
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
    p.add_argument("--state", choices=STATES, default=DEFAULT_STATE,
                   help="stream: val/test events enter the history and TGN memory after scoring; "
                   "frozen: history built on training events only, val/test queried without updates")
    p.add_argument("--eval-delays", nargs="+", default=None, metavar="D",
                   help="observation-delay regimes after stream training, days or 'frozen' (e.g. 0 1 7 "
                   "30 90 frozen); rows are named delay<D> / delayfrozen; state stream only")
    p.add_argument("--save-ckpt", action="store_true",
                   help="save the best state, head and TGN memory (CPU) to "
                   "<out>/<dataset>_<model>_s<seed>.pt")
    p.add_argument("--resume", action="store_true",
                   help="write <out>/<dataset>_<label>_s<seed>.resume.pt after every epoch and "
                   "continue from it when its configuration matches (kept after the run)")
    p.add_argument("--train-delays", nargs="+", default=None, metavar="D",
                   help="DyGFormer only: each training row draws one of these regimes per epoch "
                   "(uniformly over the list; repeat a value to give it more weight); "
                   "the model is named DyGFormer-delay and checkpoints are chosen on the mean "
                   "validation AUC over --eval-delays")
    args = p.parse_args(argv)
    try:
        args.eval_regimes = parse_regimes(args.eval_delays)
        args.train_regimes = parse_regimes(args.train_delays, repeats=True)
    except ValueError as e:
        p.error(str(e))
    if (args.eval_regimes or args.train_regimes) and args.state != "stream":
        p.error("--eval-delays and --train-delays need --state stream")
    if args.train_regimes and not args.eval_regimes:
        p.error("--train-delays selects checkpoints on --eval-delays; give both")
    if args.train_regimes and args.model == "TGN":
        p.error("--train-delays is implemented for DyGFormer only")
    return args


def resolve_device(name: str) -> str:
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but CUDA is not available")
    return name


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    device = resolve_device(args.device)
    if args.train_regimes:
        models = ["DyGFormer"]
    else:
        models = list(MODEL_NAMES) if args.model == "all" else [args.model]
    datasets = resolve_datasets(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for ds in datasets:
        df, n_nodes = load_dataset(ds)
        split = stream_split(df)
        t0 = time.perf_counter()
        g = build_graph(df, n_nodes, split, args.state)
        graph_s = time.perf_counter() - t0
        LOG.info("%s: %d events, %d nodes, cuts=(%d, %d), state=%s, graph built in %.2fs", ds,
                 split["n"], n_nodes, split["c1"], split["c2"], args.state, graph_s)
        for seed in args.seeds:
            ctx = make_ctx(df, n_nodes, split, seed, graph_s, args.state)
            check_reference(ds, ctx.y01[ctx.te], subset_masks(ctx), args.state)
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
