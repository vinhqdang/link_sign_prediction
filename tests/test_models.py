import numpy as np
import pytest

from lsp.metrics import evaluate
from lsp.models import MODELS
from lsp.models.base import sigmoid
from lsp.splits import finalize_split, random_split
from tests.conftest import make_synthetic


def _split(df, seed=0):
    tr, te = random_split(df, 0.2, seed=seed)
    tr, te, _ = finalize_split(tr, te)
    return tr, te


def _fit(name, tr, n, seed=0, epochs=50):
    cls = MODELS[name]
    model = cls(seed=seed, epochs=epochs) if name == "sgcn" else cls(seed=seed)
    return model.fit(tr, n)


def _fit_fast(name, tr, n, seed=0):
    """Shape and range checks do not need converged models."""
    cls = MODELS[name]
    model = cls(seed=seed, epochs=3) if name == "sgcn" else cls(seed=seed)
    return model.fit(tr, n)


@pytest.mark.parametrize("name", list(MODELS))
def test_model_shape_and_probability_range(name, small_synthetic):
    df, n = small_synthetic
    tr, te = _split(df)
    model = _fit_fast(name, tr, n)
    pairs = te[["src", "dst"]].to_numpy()
    p = model.predict_proba(pairs)
    assert p.shape == (len(pairs),)
    assert np.all(np.isfinite(p))
    assert np.all((p >= 0) & (p <= 1))
    # cold start: nodes never seen in training must still be scoreable
    cold = np.array([[n - 1, 0], [0, n - 1]])
    pc = model.predict_proba(cold)
    assert pc.shape == (2,) and np.all((pc >= 0) & (pc <= 1))
    assert model.predict_proba(np.zeros((0, 2), dtype=np.int64)).shape == (0,)


@pytest.mark.parametrize("name", ["balance", "leskovec", "sgcn"])
def test_balanced_synthetic_auc(name):
    df, n = make_synthetic(n=300, n_edges=8000, noise=0.05, seed=0)
    tr, te = _split(df)
    model = _fit(name, tr, n, epochs=50)
    p = model.predict_proba(te[["src", "dst"]].to_numpy())
    auc = evaluate(te["sign"].to_numpy(), p)["auc"]
    assert auc > 0.8, f"{name} AUC {auc:.3f}"


def test_majority_returns_training_rate(small_synthetic):
    df, n = small_synthetic
    tr, te = _split(df)
    p = _fit("majority", tr, n).predict_proba(te[["src", "dst"]].to_numpy())
    assert np.allclose(p, (tr["sign"] > 0).mean())


def test_trust_propagation_K_arg(small_synthetic):
    df, n = small_synthetic
    tr, te = _split(df)
    pairs = te[["src", "dst"]].to_numpy()
    p2 = MODELS["trust"](seed=0, K=2).fit(tr, n).predict_proba(pairs)
    p3 = MODELS["trust"](seed=0, K=3).fit(tr, n).predict_proba(pairs)
    assert p2.shape == p3.shape == (len(pairs),)
    assert not np.allclose(p2, p3)


def test_sigmoid_stable_for_extreme_values():
    x = np.array([-1000.0, 0.0, 1000.0])
    s = sigmoid(x)
    assert np.allclose(s, [0.0, 0.5, 1.0])
    assert np.all(np.isfinite(s))


def test_sgcn_concat_head_is_additive_and_fails_on_factions():
    # documents why the default predictor head uses the product term
    df, n = make_synthetic(n=300, n_edges=4000, noise=0.05, seed=0)
    tr, te = _split(df)
    model = MODELS["sgcn"](seed=0, epochs=30, head="concat").fit(tr, n)
    auc = evaluate(te["sign"].to_numpy(), model.predict_proba(te[["src", "dst"]].to_numpy()))["auc"]
    assert auc < 0.7


def test_sgcn_is_deterministic_given_seed(small_synthetic):
    df, n = small_synthetic
    tr, te = _split(df)
    pairs = te[["src", "dst"]].to_numpy()
    a = MODELS["sgcn"](seed=1, epochs=2).fit(tr, n).predict_proba(pairs)
    b = MODELS["sgcn"](seed=1, epochs=2).fit(tr, n).predict_proba(pairs)
    assert np.allclose(a, b)
