"""Streaming protocol for temporal signed link-sign prediction.

    python -m lsp.run_stream --dataset bitcoin-alpha --models all --seeds 1 --out results/stream/ --grid small

Protocol (see docs/paper_plan.md section 3):

* chronological 70/15/15 split by row position; cuts are moved to timestamp-group
  boundaries so that no timestamp is shared by two parts. ``--train-frac``, ``--val-frac``
  and ``--test-frac`` select another cut (``lsp.cuts`` runs the cut sweep); the default
  reproduces the 70/15/15 split and the default file names;
* ``--state stream`` (default): the WHOLE stream is featurised once per hyperparameter
  setting with the causal engine (``lsp.stream``). State keeps updating with the true
  labels through the validation and test events after they have been scored (standard
  streaming protocol, as in TGN and SEMBA). Models see only causal features of their rows;
* ``--state frozen``: the causal state is built on the training events only (rows
  [0, c1)). Validation and test rows are queried from that fixed state at their own times,
  without any update, so no validation or test label enters the features;
* the grid (``--grid small``: tau_frac x eta_s x eta_x, 12 settings) is selected by the
  validation AUC of STEM-const, computed with the same state mode; ``--grid none`` uses
  tau_frac=0.3, eta_s=0.1, eta_x=0.1;
* every model is fitted on training rows only, except the ``*-refit`` baselines, which
  refit lsp.models on all events strictly before each of 20 chunks of val+test (stream
  state) and predict that chunk. In frozen state they use training events only. For each
  model the decision threshold is the validation macro-F1 maximiser over 99 quantiles of
  the validation probabilities, and it is applied unchanged to the test set. STEM-N uses
  the validation set for early stopping, so its ``val_auc`` is optimistic
  (``val_used_for_es`` = True);
* test results are reported for three subsets: ``all``, ``new_pair`` (pair u->v not seen
  before the event; omitted when it equals ``all``) and ``inductive`` (u or v never appears
  in a training event).

Outputs in ``--out``: ``results.csv`` (one row per dataset, model, seed, subset and state),
``summary.md`` (mean and std over seeds) and ``<dataset>_stem_params.json`` (frozen runs:
``<dataset>_frozen_stem_params.json``) with the fitted STEM couplings, temperature knots and
selected hyperparameters.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import DATASETS, load_dataset
from .metrics import brier_score, evaluate, macro_f1_threshold
from .models import MODELS
from .splits import chronological_cuts, group_boundary, inductive_mask
from .stem import (CORE_FEATURES, STEMConst, STEMNeural, STEMTime, embedding_interactions)
from .stream import default_components, feature_index, featurize
from .temporal import HEURISTIC_COLUMNS, ColumnLogistic, build_heuristic

LOG = logging.getLogger("lsp.run_stream")

STREAM_MODELS = ["Majority", "SignedEdgeBank", "SignedEdgeBank+Rev", "Optimism", "Reputation",
                 "OptRep", "DecayedBalance", "DecayedStatus", "STEM-const", "STEM", "STEM-full",
                 "STEM-N", "leskovec-static", "sgcn-static", "leskovec-refit", "status-refit"]
# "*-static": fitted once on training events, frozen at end of training.
STATIC_MODELS = {"leskovec-static": "leskovec", "sgcn-static": "sgcn"}
# "*-refit": refitted on all events strictly before each val/test chunk (stream state).
REFIT_MODELS = {"leskovec-refit": "leskovec", "status-refit": "status"}
REFIT_CHUNKS = 20
STATES = ["stream", "frozen"]
VAL_FOR_ES = {"STEM-N"}  # models whose early stopping uses the validation set
SUBSETS = ["all", "new_pair", "inductive"]
EMBED_DIM = 16
SPRING_DIM = 16

GRIDS = {
    "small": [{"tau_frac": tf, "eta_s": es, "eta_x": ex}
              for tf, es, ex in itertools.product([0.05, 0.3, math.inf], [0.05, 0.2], [0.05, 0.2])],
    "none": [{"tau_frac": 0.3, "eta_s": 0.1, "eta_x": 0.1}],
}

RESULT_COLUMNS = ["dataset", "model", "seed", "subset", "state", "cut", "n", "auc", "macro_f1",
                  "f1_pos", "f1_neg", "accuracy", "brier", "threshold", "val_auc", "val_used_for_es",
                  "fit_s", "featurize_s", "hyperparams"]
_KEY = ["dataset", "model", "seed", "subset", "state", "cut"]


# ---------------------------------------------------------------------------
# Split and featurisation
# ---------------------------------------------------------------------------

DEFAULT_CUT = (0.70, 0.15, None)  # train, val, test (None: all rows after validation)
DEFAULT_CUT_LABEL = "0.70/0.15"


def cut_label(train_frac: float, val_frac: float, test_frac: float | None = None) -> str:
    """Label of a cut as stored in results.csv: ``0.70/0.15``, or ``0.50/0.10/0.10`` when the
    test window is capped."""
    label = f"{train_frac:.2f}/{val_frac:.2f}"
    return label if test_frac is None else f"{label}/{test_frac:.2f}"


def cut_tag(train_frac: float, val_frac: float, test_frac: float | None = None) -> str:
    """File-name tag of a cut: ``""`` for the default cut (file names unchanged), otherwise
    e.g. ``cut50`` for train 0.50, val 0.10, test 0.10 (no underscores, so names parse)."""
    if (round(train_frac, 6), round(val_frac, 6), test_frac) == DEFAULT_CUT:
        return ""
    tag = f"cut{round(train_frac * 100)}"
    if (round(val_frac, 6), None if test_frac is None else round(test_frac, 6)) != (0.10, 0.10):
        tag += f"v{round(val_frac * 100)}"
        tag += "tr" if test_frac is None else f"t{round(test_frac * 100)}"
    return tag


def stream_split(df: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.15,
                 test_frac: float | None = None) -> dict:
    """Cut points and time scale for one dataset (df must be sorted by time).

    Train = rows [0, c1), validation = [c1, c2), test = [c2, n). With ``test_frac`` the test
    window ends at the group boundary nearest ``train_frac + val_frac + test_frac`` of the
    stream, and ``n`` is that end (rows after it are not used; the caller truncates df to
    ``n``). The time scale is the span of the training rows of this cut.
    """
    times = df["time"].to_numpy()
    n_full = len(df)
    c1, c2 = chronological_cuts(times, train_frac, val_frac)
    n = n_full
    if test_frac is not None:
        if not (0 < test_frac and train_frac + val_frac + test_frac <= 1):
            raise ValueError("test_frac must be > 0 and train + val + test must be <= 1")
        n = min(n_full, group_boundary(times, round(n_full * (train_frac + val_frac + test_frac))))
    label = cut_label(train_frac, val_frac, test_frac)
    if c1 < 2 or c2 >= n:
        raise ValueError(f"stream too short for a {label} split")
    t_start = float(times[0])
    t_train_end = float(times[c1 - 1])
    scale = t_train_end - t_start
    if scale <= 0:
        raise ValueError("training span is empty")
    return {"c1": c1, "c2": c2, "n": n, "n_full": n_full, "t_start": t_start,
            "t_train_end": t_train_end, "time_scale": scale, "cut": label,
            "tag": cut_tag(train_frac, val_frac, test_frac)}


def _cut_args(args) -> tuple[float, float, float | None]:
    """Cut fractions from parsed arguments (defaults reproduce the standard 70/15/15 split)."""
    return (getattr(args, "train_frac", 0.7), getattr(args, "val_frac", 0.15),
            getattr(args, "test_frac", None))


def featurize_frozen(df: pd.DataFrame, n_nodes: int, comps: list, split: dict):
    """Frozen-state featurisation (``--state frozen``).

    The causal components are run over the training rows [0, c1) only. Every validation
    and test row is then queried at its own time from that fixed state (``features`` and
    ``embed`` do not change the state), so no val or test sign enters any feature. Rows
    are queried in blocks of equal timestamp; the result has the same layout as
    ``featurize(..., return_embed=True)``.
    """
    c1 = split["c1"]
    t_start, scale = split["t_start"], split["time_scale"]
    X_tr, names, E_tr = featurize(df.iloc[:c1], n_nodes, comps, t_start, scale, return_embed=True)
    rest = df.iloc[c1:]
    us = rest["src"].to_numpy(np.int64)
    vs = rest["dst"].to_numpy(np.int64)
    times = rest["time"].to_numpy(np.int64)
    m = len(rest)
    embedders = [c for c in comps if hasattr(c, "embed")]
    X_rest = np.empty((m, len(names)), dtype=np.float64)
    E_rest = np.zeros((m, E_tr.shape[1]), dtype=np.float64)
    if m:
        change = np.flatnonzero(np.diff(times)) + 1
        starts = np.concatenate([[0], change]).tolist()
        ends = np.concatenate([change, [m]]).tolist()
        for s, e in zip(starts, ends):
            t = float(times[s])
            col = 0
            for c in comps:
                X_rest[s:e, col:col + c.n_features] = c.features(us[s:e], vs[s:e], t)
                col += c.n_features
            ecol = 0
            for c in embedders:
                w = 2 * c.dim
                E_rest[s:e, ecol:ecol + w] = c.embed(us[s:e], vs[s:e], t)
                ecol += w
    return np.vstack([X_tr, X_rest]), names, np.vstack([E_tr, E_rest])


def featurise_setting(df: pd.DataFrame, n_nodes: int, hp: dict, seed: int, split: dict,
                      state: str = "stream"):
    if state not in STATES:
        raise ValueError(f"unknown state mode {state!r}")
    comps = default_components(hp["tau_frac"], hp["eta_s"], hp["eta_x"], dim=SPRING_DIM, seed=seed)
    t0 = time.perf_counter()
    if state == "stream":
        X, names, E = featurize(df, n_nodes, comps, split["t_start"], split["time_scale"],
                                return_embed=True)
    else:
        X, names, E = featurize_frozen(df, n_nodes, comps, split)
    return X, names, E, time.perf_counter() - t0


def select_setting(df, n_nodes, grid, seed, split, y01, state: str = "stream"):
    """Pick the setting with the best validation AUC of STEM-const (ties: first in grid)."""
    c1, c2 = split["c1"], split["c2"]
    best = None
    for hp in grid:
        X, names, E, ft = featurise_setting(df, n_nodes, hp, seed, split, state)
        core = feature_index(names, CORE_FEATURES)
        sc = STEMConst(seed=seed).fit(X[:c1][:, core], y01[:c1])
        val_auc = roc_auc_score(y01[c1:c2], sc.predict_proba(X[c1:c2][:, core]))
        LOG.info("  grid %s [%s] -> val AUC(STEM-const) %.4f (featurise %.1fs)",
                 json.dumps(hp), state, val_auc, ft)
        if best is None or val_auc > best["val_auc"] + 1e-12:
            best = {"hp": hp, "val_auc": float(val_auc), "X": X, "names": names, "E": E,
                    "featurize_s": ft}
    return best


# ---------------------------------------------------------------------------
# Models: each returns (p_val, p_test, fit_seconds, extra)
# ---------------------------------------------------------------------------

class _Ctx:
    """Everything a model needs: matrices, labels, cut points, seed, args."""

    def __init__(self, df, n_nodes, sel, split, seed, args):
        self.df = df
        self.n_nodes = n_nodes
        self.X = sel["X"]
        self.E = sel["E"]
        self.names = sel["names"]
        self.split = split
        self.seed = seed
        self.args = args
        c1, c2 = split["c1"], split["c2"]
        self.tr = slice(0, c1)
        self.va = slice(c1, c2)
        self.te = slice(c2, split["n"])
        self.y01 = (df["sign"].to_numpy() > 0).astype(np.int64)
        self.core = feature_index(self.names, CORE_FEATURES)
        self.tau_norm = (df["time"].to_numpy(np.float64) - split["t_start"]) / split["time_scale"]
        self.stem_const = None
        self.state = getattr(args, "state", "stream")
        self.cut = split.get("cut", DEFAULT_CUT_LABEL)
        self.tag = split.get("tag", "")

    def stem_const_model(self):
        if self.stem_const is None:
            Phi = self.X[:, self.core]
            self.stem_const = STEMConst(seed=self.seed).fit(Phi[self.tr], self.y01[self.tr])
        return self.stem_const


def _fit_heuristic(name, ctx):
    model = build_heuristic(name, ctx.names, seed=ctx.seed)
    t0 = time.perf_counter()
    model.fit(ctx.X[ctx.tr], ctx.y01[ctx.tr])
    fit_s = time.perf_counter() - t0
    return model.predict_proba(ctx.X[ctx.va]), model.predict_proba(ctx.X[ctx.te]), fit_s


def _fit_stem_const(ctx):
    t0 = time.perf_counter()
    sc = ctx.stem_const_model()
    fit_s = time.perf_counter() - t0
    Phi = ctx.X[:, ctx.core]
    return sc.predict_proba(Phi[ctx.va]), sc.predict_proba(Phi[ctx.te]), fit_s


def _fit_stem_time(ctx, store):
    sc = ctx.stem_const_model()
    Z = sc.scaler.transform(ctx.X[ctx.tr][:, ctx.core])
    t0 = time.perf_counter()
    st = STEMTime(K=8, l2=1e-4, seed=ctx.seed).fit(
        Z, ctx.tau_norm[ctx.tr], ctx.y01[ctx.tr], sc.J_std, sc.h0_std)
    fit_s = time.perf_counter() - t0
    Zall = sc.scaler.transform(ctx.X[:, ctx.core])
    p_va = st.predict_proba(Zall[ctx.va], ctx.tau_norm[ctx.va])
    p_te = st.predict_proba(Zall[ctx.te], ctx.tau_norm[ctx.te])
    knot_times = ctx.split["t_start"] + np.linspace(0, 1, 8) * ctx.split["time_scale"]
    store["stem"] = st.params(knot_times)
    return p_va, p_te, fit_s


def _fit_stem_full(ctx):
    model = ColumnLogistic(list(range(ctx.X.shape[1])), seed=ctx.seed)
    t0 = time.perf_counter()
    model.fit(ctx.X[ctx.tr], ctx.y01[ctx.tr])
    fit_s = time.perf_counter() - t0
    return model.predict_proba(ctx.X[ctx.va]), model.predict_proba(ctx.X[ctx.te]), fit_s


def _stem_n_inputs(ctx):
    inter = embedding_interactions(ctx.E, EMBED_DIM)
    return np.hstack([ctx.X, inter])


def _fit_stem_n(ctx):
    sc = ctx.stem_const_model()
    offset = sc.logit_std(ctx.X[:, ctx.core])
    Xin = _stem_n_inputs(ctx)
    net = STEMNeural(seed=ctx.seed)
    t0 = time.perf_counter()
    net.fit(Xin[ctx.tr], offset[ctx.tr], ctx.y01[ctx.tr], Xin[ctx.va], offset[ctx.va],
            ctx.y01[ctx.va])
    fit_s = time.perf_counter() - t0
    p_va = net.predict_proba(Xin[ctx.va], offset[ctx.va])
    p_te = net.predict_proba(Xin[ctx.te], offset[ctx.te])
    return p_va, p_te, fit_s


def _fit_train_only(base: str, ctx):
    """lsp.models predictor fitted once on the training events (frozen at end of training)."""
    cls = MODELS[base]
    kwargs = {"seed": ctx.seed}
    if base == "sgcn":
        kwargs["epochs"] = ctx.args.sgcn_epochs
    train_df = ctx.df.iloc[ctx.tr]
    model = cls(**kwargs)
    t0 = time.perf_counter()
    model.fit(train_df, ctx.n_nodes)
    fit_s = time.perf_counter() - t0
    pv = ctx.df.iloc[ctx.va][["src", "dst"]].to_numpy(np.int64)
    pt = ctx.df.iloc[ctx.te][["src", "dst"]].to_numpy(np.int64)
    return model.predict_proba(pv), model.predict_proba(pt), fit_s


def refit_chunk_edges(times: np.ndarray, c1: int, n: int, k: int = REFIT_CHUNKS) -> list[int]:
    """Row edges of ``k`` equal-count chunks over rows [c1, n), moved to timestamp boundaries."""
    return sorted({group_boundary(times, c1 + round((n - c1) * j / k)) for j in range(k + 1)})


def _fit_refit(name: str, ctx):
    """Refit baseline: before each val/test chunk, refit on all events strictly before it.

    The first chunk starts at c1, so its model is the training-only fit. In frozen state the
    baseline uses training events only, which is the same fit as the static model.
    """
    base = REFIT_MODELS[name]
    if ctx.state == "frozen":
        return _fit_train_only(base, ctx)
    cls = MODELS[base]
    df, n = ctx.df, ctx.n_nodes
    c1, c2, n_rows = ctx.split["c1"], ctx.split["c2"], ctx.split["n"]
    edges = refit_chunk_edges(df["time"].to_numpy(), c1, n_rows)
    pairs = df[["src", "dst"]].to_numpy(np.int64)
    P = np.empty(n_rows - c1, dtype=np.float64)
    fit_s = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        t0 = time.perf_counter()
        model = cls(seed=ctx.seed).fit(df.iloc[:a], n)
        fit_s += time.perf_counter() - t0
        P[a - c1:b - c1] = model.predict_proba(pairs[a:b])
    k = c2 - c1
    return P[:k], P[k:], fit_s


def run_model(name: str, ctx: _Ctx, store: dict):
    if name in HEURISTIC_COLUMNS:
        return _fit_heuristic(name, ctx)
    if name == "STEM-const":
        return _fit_stem_const(ctx)
    if name == "STEM":
        return _fit_stem_time(ctx, store)
    if name == "STEM-full":
        return _fit_stem_full(ctx)
    if name == "STEM-N":
        return _fit_stem_n(ctx)
    if name in STATIC_MODELS:
        return _fit_train_only(STATIC_MODELS[name], ctx)
    if name in REFIT_MODELS:
        return _fit_refit(name, ctx)
    raise KeyError(name)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def subset_masks(ctx: _Ctx) -> dict[str, np.ndarray]:
    """Boolean masks over the test rows for the reported subsets.

    ``new_pair`` is computed from the raw events (no earlier event with the same ordered
    pair and a strictly earlier time), so it is the same in both state modes. It is left
    out when it equals ``all`` (no repeated pairs in the test set).
    """
    df, te = ctx.df, ctx.te
    src = df["src"].to_numpy(np.int64)[te]
    dst = df["dst"].to_numpy(np.int64)[te]
    tr = ctx.tr
    ind = inductive_mask(src, dst, df["src"].to_numpy(np.int64)[tr],
                         df["dst"].to_numpy(np.int64)[tr], ctx.n_nodes)
    first_t = df.groupby(["src", "dst"])["time"].transform("min").to_numpy()[te]
    new_pair = ~(first_t < df["time"].to_numpy()[te])
    masks = {"all": np.ones(len(src), dtype=bool), "inductive": ind}
    if new_pair.all():
        LOG.info("no repeated pairs in the test set: new_pair equals all, subset omitted")
    else:
        masks["new_pair"] = new_pair
    return masks


def save_predictions(out: Path, dataset: str, state: str, model: str, seed: int, p_te, y_te,
                     masks: dict[str, np.ndarray], tag: str = "") -> None:
    """Write test-set probabilities for one model and seed to ``<out>/preds``.

    ``<dataset>_<state>_<model>_s<seed>.npz`` holds ``p`` (float32 probabilities), ``y``
    (int8 0/1 labels) and one boolean mask ``m_<subset>`` per reported subset. The labels
    and masks are also written once per dataset and state in ``<dataset>_<state>_y.npz``.
    A non-default cut inserts its tag after the state: ``<dataset>_<state>_<tag>_<model>_s<seed>.npz``
    and ``<dataset>_<state>_<tag>_y.npz``.
    """
    d = out / "preds"
    d.mkdir(parents=True, exist_ok=True)
    infix = f"_{tag}" if tag else ""
    y8 = np.asarray(y_te).astype(np.int8)
    arrays = {"p": np.asarray(p_te, dtype=np.float32), "y": y8}
    for sub, m in masks.items():
        arrays[f"m_{sub}"] = np.asarray(m, dtype=bool)
    np.savez_compressed(d / f"{dataset}_{state}{infix}_{model}_s{seed}.npz", **arrays)
    shared = {"y": y8}
    shared.update({f"m_{sub}": np.asarray(m, dtype=bool) for sub, m in masks.items()})
    np.savez_compressed(d / f"{dataset}_{state}{infix}_y.npz", **shared)


def score_rows(ctx: _Ctx, p_va, p_te, masks, dataset, model, hyper, fit_s, val_auc_extra=None):
    y_va = ctx.y01[ctx.va]
    y_te = ctx.y01[ctx.te]
    thr = macro_f1_threshold(y_va, p_va)
    val_auc = float(roc_auc_score(y_va, p_va)) if len(np.unique(y_va)) > 1 else float("nan")
    rows = []
    for sub in SUBSETS:
        if sub not in masks:
            continue
        m = masks[sub]
        y = y_te[m]
        p = p_te[m]
        ev = evaluate(np.where(y > 0, 1, -1), p, threshold=thr)
        rows.append({
            "dataset": dataset, "model": model, "seed": ctx.seed, "subset": sub,
            "state": ctx.state, "cut": ctx.cut, "n": int(m.sum()), "auc": ev["auc"],
            "macro_f1": ev["macro_f1"],
            "f1_pos": ev["f1_pos"], "f1_neg": ev["f1_neg"], "accuracy": ev["accuracy"],
            "brier": brier_score(y, p), "threshold": thr, "val_auc": val_auc,
            "val_used_for_es": model in VAL_FOR_ES,
            "fit_s": round(fit_s, 3), "featurize_s": round(ctx.featurize_s, 3),
            "hyperparams": json.dumps(hyper, sort_keys=True),
        })
    return rows


# ---------------------------------------------------------------------------
# Dataset x seed driver
# ---------------------------------------------------------------------------

def run_dataset_seed(dataset, df, n_nodes, seed, model_names, args, out: Path) -> list[dict]:
    split = stream_split(df, *_cut_args(args))
    df = df.iloc[:split["n"]].reset_index(drop=True)  # a capped test window ends the stream
    y01 = (df["sign"].to_numpy() > 0).astype(np.int64)
    grid = GRIDS[args.grid]
    state = getattr(args, "state", "stream")
    LOG.info("%s seed=%d state=%s cut=%s: n=%d cuts=(%d, %d) time_scale=%.3g; selecting over %d "
             "settings", dataset, seed, state, split["cut"], split["n"], split["c1"], split["c2"],
             split["time_scale"], len(grid))
    sel = select_setting(df, n_nodes, grid, seed, split, y01, state)
    LOG.info("%s seed=%d state=%s: selected %s (val AUC %.4f)", dataset, seed, state,
             json.dumps(sel["hp"]), sel["val_auc"])
    ctx = _Ctx(df, n_nodes, sel, split, seed, args)
    ctx.featurize_s = sel["featurize_s"]
    masks = subset_masks(ctx)
    hyper_stream = dict(sel["hp"], selected_by="val_auc(STEM-const)", grid=args.grid,
                        state=state)

    rows: list[dict] = []
    store: dict = {}
    for name in model_names:
        try:
            p_va, p_te, fit_s = run_model(name, ctx, store)
        except Exception as exc:
            LOG.error("%s seed=%d model=%s FAILED: %r", dataset, seed, name, exc)
            LOG.debug("%s", traceback.format_exc())
            continue
        hyper = hyper_stream
        if name in STATIC_MODELS or name in REFIT_MODELS:
            hyper = {"static": name in STATIC_MODELS, "refit": name in REFIT_MODELS,
                     "state": state, "chunks": REFIT_CHUNKS if name in REFIT_MODELS else None}
            if STATIC_MODELS.get(name) == "sgcn":
                hyper["epochs"] = args.sgcn_epochs
        new = score_rows(ctx, p_va, p_te, masks, dataset, name, hyper, fit_s)
        if getattr(args, "save_preds", False):
            save_predictions(out, dataset, state, name, seed, p_te, ctx.y01[ctx.te], masks,
                             tag=ctx.tag)
        rows += new
        r = new[0]
        LOG.info("RESULT %-16s %-18s seed=%d auc=%.4f macro_f1=%.4f f1_neg=%.4f brier=%.4f "
                 "n=%d fit=%.2fs", dataset, name, seed, r["auc"], r["macro_f1"], r["f1_neg"],
                 r["brier"], r["n"], fit_s)

    if "stem" in store or "STEM-const" in model_names or "STEM-N" in model_names:
        sc = ctx.stem_const_model()
        params = {
            "dataset": dataset, "seed": seed, "state": state, "cut": split["cut"],
            "hyperparams": sel["hp"],
            "selection_val_auc": sel["val_auc"], "grid": args.grid,
            "core_features": CORE_FEATURES, "n_events": split["n"],
            "n_train": split["c1"], "n_val": split["c2"] - split["c1"],
            "n_test": split["n"] - split["c2"], "t_start": split["t_start"],
            "t_train_end": split["t_train_end"], "time_scale": split["time_scale"],
            "featurize_s": round(sel["featurize_s"], 3),
            "stem_const": sc.params(),
        }
        if "stem" in store:
            params["stem"] = store["stem"]
        out.mkdir(parents=True, exist_ok=True)
        stem_name = "stem_params" if state == "stream" else "frozen_stem_params"
        infix = f"_{ctx.tag}" if ctx.tag else ""
        path = out / f"{dataset}{infix}_{stem_name}.json"
        path.write_text(json.dumps(params, indent=2), encoding="utf-8")
        LOG.info("wrote %s", path)
    return rows


# ---------------------------------------------------------------------------
# CLI, results and summary
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Streaming protocol for temporal signed link-sign prediction.")
    p.add_argument("--dataset", default="bitcoin-alpha",
                   help="temporal dataset(s), comma-separated, or 'all' (temporal ones only)")
    p.add_argument("--models", default="all", help="comma-separated model names or 'all': "
                   + ", ".join(STREAM_MODELS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=None, help="run seeds 0..k-1 (overrides --seed)")
    p.add_argument("--grid", choices=sorted(GRIDS), default="small")
    p.add_argument("--state", choices=STATES, default="stream",
                   help="stream: causal state updated with val/test labels after scoring; "
                   "frozen: state built on training events only, val/test queried without updates")
    p.add_argument("--train-frac", type=float, default=0.7,
                   help="fraction of the stream in the training part (cut point c1)")
    p.add_argument("--val-frac", type=float, default=0.15,
                   help="fraction of the stream in the validation part (c2 = c1 + val)")
    p.add_argument("--test-frac", type=float, default=None,
                   help="cap the test window at this fraction of the stream after the "
                   "validation part (default: all remaining rows)")
    p.add_argument("--out", default="results/stream", help="output directory")
    p.add_argument("--sgcn-epochs", type=int, default=200)
    p.add_argument("--save-preds", action="store_true",
                   help="save test-set probabilities, labels and subset masks to <out>/preds/ "
                   "(input for lsp.stats)")
    return p.parse_args(argv)


def resolve_datasets(arg: str) -> list[str]:
    temporal = [k for k, v in DATASETS.items() if v.temporal]
    if arg == "all":
        return temporal
    names = [s.strip() for s in arg.split(",") if s.strip()]
    for n in names:
        if n not in DATASETS:
            raise SystemExit(f"unknown dataset {n!r}; known: {list(DATASETS)}")
        if not DATASETS[n].temporal:
            raise SystemExit(f"{n!r} is static (no timestamps); lsp.run_stream needs a temporal dataset: "
                             f"{temporal}")
    return names


def resolve_models(arg: str) -> list[str]:
    if arg == "all":
        return list(STREAM_MODELS)
    names = [s.strip() for s in arg.split(",") if s.strip()]
    unknown = [n for n in names if n not in STREAM_MODELS]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}; known: {STREAM_MODELS}")
    return names


def _migrate_results(old: pd.DataFrame) -> pd.DataFrame:
    """Add the columns introduced later to a results file written by an older version.

    Rows without a ``cut`` column were produced by the standard 70/15/15 split (0.70/0.15).
    """
    if "state" not in old.columns:
        old["state"] = "stream"
    if "val_used_for_es" not in old.columns:
        old["val_used_for_es"] = old["model"].isin(VAL_FOR_ES)
    if "cut" not in old.columns:
        old["cut"] = DEFAULT_CUT_LABEL
    old["cut"] = old["cut"].fillna(DEFAULT_CUT_LABEL)
    return old


def write_results(out: Path, rows: list[dict]) -> pd.DataFrame:
    """Merge rows into results.csv; a re-run replaces rows with the same key.

    The key is dataset, model, seed, subset, state and cut. Where a run found no repeated pairs
    (no ``new_pair`` rows for a dataset, seed, state and cut), old ``new_pair`` rows of that
    block are dropped, because that subset is omitted when it equals ``all``.
    """
    path = out / "results.csv"
    new = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    old = None
    if path.exists():
        old = _migrate_results(pd.read_csv(path))
        if not set(RESULT_COLUMNS) <= set(old.columns):
            LOG.warning("%s has a different column layout; it is overwritten", path)
            old = None
    if old is not None:
        subsets_by_block: dict = {}
        for r in rows:
            subsets_by_block.setdefault((r["dataset"], r["seed"], r["state"], r["cut"]),
                                        set()).add(r["subset"])
        for (ds, seed, st, cut), subs in subsets_by_block.items():
            if "new_pair" not in subs:
                stale = ((old["dataset"] == ds) & (old["seed"] == seed) & (old["state"] == st)
                         & (old["cut"] == cut) & (old["subset"] == "new_pair"))
                if stale.any():
                    LOG.info("%s seed=%d state=%s cut=%s: dropping %d stale new_pair rows "
                             "(no repeated pairs)", ds, seed, st, cut, int(stale.sum()))
                old = old[~stale]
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


SUMMARY_NOTES = [
    "Threshold chosen on validation (macro-F1). Subsets: all, new_pair (u→v unseen before the "
    "event; omitted when it equals all), inductive (u or v unseen in training).",
    "State: `stream` = causal state updated with val/test labels after scoring; `frozen` = "
    "state built on training events only, val/test queried without updates (`--state frozen`).",
    "leskovec-static and sgcn-static: frozen at end of training (fitted once on training "
    "events).",
    "leskovec-refit and status-refit: refitted before each of 20 val+test chunks on all events "
    "strictly before the chunk (stream state); in frozen state they use training events only, "
    "which equals the static fit.",
    "val ES = the model uses the validation set for early stopping, so its validation AUC is "
    "optimistic (STEM-N).",
]


def write_summary(out: Path, results: pd.DataFrame) -> Path:
    order = {m: i for i, m in enumerate(STREAM_MODELS)}
    lines = ["# Streaming protocol results (mean ± std over seeds)", ""]
    lines += [f"- {note}" for note in SUMMARY_NOTES]
    lines += ["",
              "| dataset | cut | state | subset | model | seeds | n | AUC | macro-F1 | F1 (neg) | Brier "
              "| val ES | fit s |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    if len(results):
        table = results.groupby(["dataset", "cut", "state", "subset", "model"]).agg(
            seeds=("seed", "nunique"), n=("n", "first"),
            auc_m=("auc", "mean"), auc_s=("auc", "std"),
            f1_m=("macro_f1", "mean"), f1_s=("macro_f1", "std"),
            neg_m=("f1_neg", "mean"), neg_s=("f1_neg", "std"),
            br_m=("brier", "mean"), br_s=("brier", "std"),
            val_es=("val_used_for_es", "first"), fit_m=("fit_s", "mean")).reset_index()
        table["_o"] = table["model"].map(order).fillna(len(order))
        table["_s"] = table["subset"].map({s: i for i, s in enumerate(SUBSETS)})
        table["_t"] = table["state"].map({s: i for i, s in enumerate(STATES)}).fillna(len(STATES))
        table = table.sort_values(["dataset", "cut", "_t", "_s", "_o"])
        for _, r in table.iterrows():
            k = int(r["seeds"])
            lines.append(
                f"| {r['dataset']} | {r['cut']} | {r['state']} | {r['subset']} | {r['model']} | {k} | "
                f"{int(r['n'])} | {_fmt(r['auc_m'], r['auc_s'], k)} | "
                f"{_fmt(r['f1_m'], r['f1_s'], k)} | {_fmt(r['neg_m'], r['neg_s'], k)} | "
                f"{_fmt(r['br_m'], r['br_s'], k)} | {'yes' if bool(r['val_es']) else ''} | "
                f"{r['fit_m']:.2f} |")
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
        LOG.info("loading dataset %s", ds)
        df, n_nodes = load_dataset(ds)
        LOG.info("%s: %d events, %d nodes, pos_rate=%.3f", ds, len(df), n_nodes,
                 float((df["sign"] > 0).mean()))
        for seed in seeds:
            all_rows += run_dataset_seed(ds, df, n_nodes, seed, model_names, args, out)

    if not all_rows:
        LOG.error("no results produced")
        return 1
    combined = write_results(out, all_rows)
    summary = write_summary(out, combined)
    LOG.info("wrote %s and %s", out / "results.csv", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
