import math

import numpy as np

from lsp.metrics import evaluate


def test_perfect_predictions():
    y = np.array([1, 1, -1, -1])
    p = np.array([0.9, 0.8, 0.1, 0.2])
    m = evaluate(y, p)
    assert m["auc"] == 1.0
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["f1_pos"] == 1.0 and m["f1_neg"] == 1.0


def test_threshold_and_mixed_predictions():
    y = np.array([1, 1, -1, -1])
    p = np.array([0.9, 0.4, 0.6, 0.1])  # threshold 0.5: predictions 1,0,1,0
    m = evaluate(y, p)
    assert math.isclose(m["accuracy"], 0.5)
    assert math.isclose(m["auc"], 0.75)


def test_single_class_gives_nan_auc():
    m = evaluate(np.array([1, 1, 1]), np.array([0.2, 0.7, 0.9]))
    assert math.isnan(m["auc"])
    assert 0 <= m["accuracy"] <= 1


def test_accepts_zero_one_labels():
    m = evaluate(np.array([1, 0]), np.array([0.9, 0.1]))
    assert m["auc"] == 1.0
