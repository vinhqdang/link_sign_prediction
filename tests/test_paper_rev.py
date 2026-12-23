"""Recalibration used in the paper tables."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paper_rev import platt  # noqa: E402


def test_platt_converges_on_confident_wrong_probabilities():
    """Full Newton steps overshoot on such data; the gradient must vanish at the result."""
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.8).astype(float)
    x = np.where(rng.random(4000) < 0.7, 1, -1) * rng.uniform(3, 9, 4000) * np.where(y > 0, 1, -1) - 3
    p = 1 / (1 + np.exp(-x))
    a, b = platt(p, y)
    c = np.clip(p, 1e-7, 1 - 1e-7)
    z = np.log(c / (1 - c))
    r = y - 1 / (1 + np.exp(-(a * z + b)))
    assert abs(r.mean()) < 1e-6 and abs((r * z).mean()) < 1e-5
