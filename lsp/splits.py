"""Train/test splitting for signed link prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def temporal_split(df: pd.DataFrame, test_frac: float = 0.2, val_frac: float = 0.0
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by time: earliest rows train, latest rows test.

    Rows are stably sorted by ``time`` and cut by row position, so every
    training edge is no later than every test edge. Returns (train, val, test);
    ``val`` is empty when ``val_frac == 0``.
    """
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be in (0, 1)")
    if not 0 <= val_frac < 1 - test_frac:
        raise ValueError("val_frac must be >= 0 and leave room for train")
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    n = len(df)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    cut_test = n - n_test
    cut_val = cut_test - n_val
    train = df.iloc[:cut_val].reset_index(drop=True)
    val = df.iloc[cut_val:cut_test].reset_index(drop=True)
    test = df.iloc[cut_test:].reset_index(drop=True)
    return train, val, test


def random_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 0
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random split stratified by sign. Returns (train, test)."""
    train, test = train_test_split(
        df, test_size=test_frac, stratify=df["sign"].to_numpy(), random_state=seed, shuffle=True,
    )
    train = train.sort_values("time", kind="stable").reset_index(drop=True)
    test = test.sort_values("time", kind="stable").reset_index(drop=True)
    return train, test


def _pair_keys(df: pd.DataFrame, n_nodes: int) -> np.ndarray:
    return df["src"].to_numpy(np.int64) * np.int64(n_nodes) + df["dst"].to_numpy(np.int64)


def finalize_split(train: pd.DataFrame, test: pd.DataFrame, exclude_seen: bool = True
                   ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Clean a split for evaluation.

    * test: duplicate (src, dst) pairs are collapsed keeping the LAST occurrence;
    * if ``exclude_seen``: test pairs that also occur in train are dropped;
    * train is returned unchanged (the adjacency builder resolves duplicates, last wins).

    Returns (train, test, stats).
    """
    n_nodes = int(max(train[["src", "dst"]].to_numpy().max(initial=0),
                      test[["src", "dst"]].to_numpy().max(initial=0))) + 1
    test = test.drop_duplicates(subset=["src", "dst"], keep="last").reset_index(drop=True)

    n_dropped = 0
    if exclude_seen and len(train) and len(test):
        seen = np.isin(_pair_keys(test, n_nodes), _pair_keys(train, n_nodes))
        n_dropped = int(seen.sum())
        test = test.loc[~seen].reset_index(drop=True)

    stats = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "pos_rate_train": float((train["sign"] > 0).mean()) if len(train) else float("nan"),
        "pos_rate_test": float((test["sign"] > 0).mean()) if len(test) else float("nan"),
        "n_test_dropped_seen": n_dropped,
    }
    return train, test, stats


# ---------------------------------------------------------------------------
# Stream protocol helpers (chronological cuts that respect timestamp batches)
# ---------------------------------------------------------------------------

def group_boundary(times: np.ndarray, cut: int) -> int:
    """Move ``cut`` forward until it no longer splits a run of equal timestamps.

    Rows ``[0, cut)`` and ``[cut, n)`` then never share a timestamp.
    """
    times = np.asarray(times)
    n = len(times)
    cut = min(max(int(cut), 0), n)
    while 0 < cut < n and times[cut] == times[cut - 1]:
        cut += 1
    return cut


def chronological_cuts(times: np.ndarray, train_frac: float = 0.7, val_frac: float = 0.15
                       ) -> tuple[int, int]:
    """Row cut points (c1, c2): train = [0, c1), val = [c1, c2), test = [c2, n).

    Cut points are taken by row position and moved to timestamp-group boundaries.
    """
    if not (0 < train_frac and 0 <= val_frac and train_frac + val_frac < 1):
        raise ValueError("need 0 < train_frac, 0 <= val_frac and train_frac + val_frac < 1")
    n = len(times)
    c1 = group_boundary(times, round(n * train_frac))
    c2 = group_boundary(times, round(n * (train_frac + val_frac)))
    return c1, max(c1, c2)


def inductive_mask(src: np.ndarray, dst: np.ndarray, train_src: np.ndarray,
                   train_dst: np.ndarray, n_nodes: int) -> np.ndarray:
    """True for events whose source OR target never appears in a training event."""
    seen = np.zeros(int(n_nodes), dtype=bool)
    seen[np.asarray(train_src, dtype=np.int64)] = True
    seen[np.asarray(train_dst, dtype=np.int64)] = True
    return ~(seen[np.asarray(src, dtype=np.int64)] & seen[np.asarray(dst, dtype=np.int64)])
