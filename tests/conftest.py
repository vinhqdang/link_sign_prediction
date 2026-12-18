"""Shared fixtures: a small two-faction signed graph with known structure."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_synthetic(n: int = 300, n_edges: int = 8000, noise: float = 0.05, seed: int = 0):
    """Two balanced factions. Edges inside a faction are positive, across are negative.

    ``noise`` flips a fraction of the signs. Times are random integers; the
    returned frame is sorted by time. Returns (edges_df, n_nodes).
    """
    rng = np.random.default_rng(seed)
    faction = rng.integers(0, 2, size=n)
    src = rng.integers(0, n, size=n_edges)
    dst = rng.integers(0, n, size=n_edges)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    sign = np.where(faction[src] == faction[dst], 1, -1)
    flip = rng.random(len(sign)) < noise
    sign = np.where(flip, -sign, sign)
    time = rng.integers(0, 1_000_000, size=len(src))
    df = pd.DataFrame({"src": src.astype(np.int64), "dst": dst.astype(np.int64),
                       "sign": sign.astype(np.int64), "time": time.astype(np.int64)})
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    return df, n


@pytest.fixture(scope="session")
def synthetic():
    return make_synthetic()


@pytest.fixture(scope="session")
def small_synthetic():
    return make_synthetic(n=120, n_edges=2000, noise=0.05, seed=3)
