"""Tests for lsp.ext.semba: causality of the clean variant and the leak of the orig variant.

Skipped when third_party_ext/semba is not fetched (scripts/fetch_ext_semba.sh), and when
SEMBA's imports fail in this environment.
"""

from pathlib import Path

import numpy as np
import pytest

from lsp import dyg_sign as dg
from lsp.data import load_dataset
from lsp.ext import semba as sm
from lsp.run_stream import stream_split, subset_masks

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "third_party_ext" / "semba" / "model_wrapper.py").is_file(),
                                reason="third_party_ext/semba missing; run scripts/fetch_ext_semba.sh")


@pytest.fixture(scope="module")
def stgnn():
    try:
        return sm.load_semba()
    except ImportError as exc:
        pytest.skip(f"SEMBA imports failed in this environment: {exc}")


def _scores(stgnn, variant, df, weights, n_nodes):
    return sm.stream_scores(stgnn, variant, sm.Stream(df, weights, "cpu"), n_nodes, "cpu", seed=0)


def _sign_weights(sign):
    return np.where(sign > 0, 1.0, -1.0)


def test_clean_score_ignores_signs_at_or_after_query_time(stgnn, small_synthetic):
    df, n = small_synthetic
    sign = df["sign"].to_numpy()
    t = df["time"].to_numpy()
    p0 = _scores(stgnn, "clean", df, _sign_weights(sign), n)
    for i in range(7, len(df), 600):
        sign2 = np.where(t >= t[i], -sign, sign)  # flip every event at time >= t_i
        p1 = _scores(stgnn, "clean", df.assign(sign=sign2), _sign_weights(sign2), n)
        assert p1[i] == p0[i], f"query {i} score changed when later signs were flipped"


def test_clean_scores_do_not_depend_on_rating_magnitude(stgnn, small_synthetic):
    df, n = small_synthetic  # n is the node count here
    rng = np.random.default_rng(1)
    r1 = rng.integers(1, 11, len(df)).astype(float)
    r2 = rng.integers(1, 11, len(df)).astype(float)
    w1 = sm.edge_weights("clean", "bitcoin-alpha", df, abs_rating=r1)
    w2 = sm.edge_weights("clean", "bitcoin-alpha", df, abs_rating=r2)
    assert np.array_equal(w1, w2)
    assert set(np.unique(w1)) <= {-1.0, 1.0}
    assert np.array_equal(_scores(stgnn, "clean", df, w1, n), _scores(stgnn, "clean", df, w2, n))
    # the orig weights do follow the magnitude: the same two inputs give different weights
    o1 = sm.edge_weights("orig", "bitcoin-alpha", df, abs_rating=r1)
    o2 = sm.edge_weights("orig", "bitcoin-alpha", df, abs_rating=r2)
    assert np.array_equal(o1, r1) and not np.array_equal(o1, o2)


def test_orig_batch_is_scored_with_its_own_edges(stgnn, small_synthetic):
    df, n = small_synthetic  # n is the node count here
    rng = np.random.default_rng(2)
    rating = rng.integers(1, 11, len(df)).astype(float)
    a, b = list(dg.chunks(df["time"].to_numpy(), 0, len(df)))[3]
    p1 = _scores(stgnn, "orig", df, rating, n)
    changed = rating.copy()
    changed[a:b] *= 3.0  # change only the |rating| of this batch's own edges
    p2 = _scores(stgnn, "orig", df, changed, n)
    assert np.max(np.abs(p1[a:b] - p2[a:b])) > 1e-6, "the batch's own edges do not reach its scores"
    assert np.array_equal(p1[:a], p2[:a]), "earlier batches changed"


def test_test_labels_follow_run_stream_order(small_synthetic):
    df, n = small_synthetic
    split = stream_split(df)
    ctx = dg.make_ctx(df, n, split, 0, 0.0)
    expected = (df["sign"].to_numpy()[split["c2"]:] > 0).astype(np.int64)
    assert np.array_equal(ctx.y01[ctx.te], expected)
    assert set(subset_masks(ctx)) >= {"all"}


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "bitcoin-alpha.csv.gz").exists()
                    or not (ROOT / "results" / "stream" / "preds" / "bitcoin-alpha_stream_y.npz").exists(),
                    reason="bitcoin-alpha cache or run_stream reference labels missing")
def test_bitcoin_alpha_order_matches_reference():
    df, n = load_dataset("bitcoin-alpha")
    split = stream_split(df)
    ctx = dg.make_ctx(df, n, split, 0, 0.0)
    assert dg.check_reference("bitcoin-alpha", ctx.y01[ctx.te], subset_masks(ctx)) is True


def test_bitcoin_abs_rating_is_row_aligned_with_load_dataset():
    if not (ROOT / "data" / "raw" / "bitcoin-alpha.csv.gz").exists():
        pytest.skip("bitcoin-alpha cache missing")
    df, _ = load_dataset("bitcoin-alpha")
    absr = sm.bitcoin_abs_rating("bitcoin-alpha", df)
    assert len(absr) == len(df) and np.all(absr >= 1) and np.all(absr <= 10)
