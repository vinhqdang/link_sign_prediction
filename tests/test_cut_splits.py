"""Chronological cuts of the streaming protocol: boundaries, defaults and order."""

import numpy as np
import pandas as pd
import pytest

from lsp.run_stream import cut_label, cut_tag, stream_split, _migrate_results
from lsp.splits import chronological_cuts, group_boundary


def _stream(n=997, seed=3):
    """Time-sorted stream with long runs of equal timestamps (batches of 1 to 9 events)."""
    rng = np.random.default_rng(seed)
    batch = rng.integers(1, 10, size=n)
    times = np.repeat(np.arange(len(batch)) * 60, batch)[:n]
    return pd.DataFrame({"time": times.astype(np.int64)})


def _old_default_split(times):
    """The split exactly as lsp.run_stream computed it before the cut arguments existed."""
    c1, c2 = chronological_cuts(times, 0.7, 0.15)
    t_start = float(times[0])
    t_train_end = float(times[c1 - 1])
    return {"c1": c1, "c2": c2, "n": len(times), "t_start": t_start,
            "t_train_end": t_train_end, "time_scale": t_train_end - t_start}


CUTS = [(0.70, 0.15, None), (0.50, 0.10, 0.10), (0.60, 0.10, 0.10), (0.70, 0.10, 0.10),
        (0.80, 0.10, 0.10), (0.30, 0.20, 0.25), (0.90, 0.05, 0.05)]


@pytest.mark.parametrize("train_frac,val_frac,test_frac", CUTS)
def test_cut_boundaries_respect_timestamp_groups(train_frac, val_frac, test_frac):
    df = _stream()
    times = df["time"].to_numpy()
    sp = stream_split(df, train_frac, val_frac, test_frac)
    c1, c2, n = sp["c1"], sp["c2"], sp["n"]
    assert 0 < c1 <= c2 < n <= len(df)
    # every cut point falls between two different timestamps
    for c in (c1, c2):
        assert times[c - 1] != times[c]
    # the capped test window also ends on a group boundary (or at the end of the stream)
    if n < len(df):
        assert times[n - 1] != times[n]
    # the helpers agree with the split
    assert group_boundary(times, c1) == c1
    assert group_boundary(times, c2) == c2


@pytest.mark.parametrize("train_frac,val_frac,test_frac", CUTS)
def test_no_train_row_is_later_than_any_val_row(train_frac, val_frac, test_frac):
    df = _stream()
    times = df["time"].to_numpy()
    sp = stream_split(df, train_frac, val_frac, test_frac)
    c1, c2, n = sp["c1"], sp["c2"], sp["n"]
    train, val, test = times[:c1], times[c1:c2], times[c2:n]
    assert train.max() <= val.min()
    assert val.max() <= test.min()
    assert train.max() <= test.min()
    # the time scale is the span of this cut's training rows, not of the whole stream
    assert sp["time_scale"] == float(times[c1 - 1] - times[0])
    assert sp["t_train_end"] == float(times[c1 - 1])


def test_default_reproduces_the_old_split_exactly():
    df = _stream()
    times = df["time"].to_numpy()
    old = _old_default_split(times)
    for args in [(), (0.7, 0.15), (0.7, 0.15, None)]:
        new = stream_split(df, *args)
        for key, value in old.items():
            assert new[key] == value, (args, key)
        assert new["n_full"] == len(df)
        assert new["cut"] == "0.70/0.15"
        assert new["tag"] == ""


def test_default_reproduces_old_split_on_a_tie_heavy_stream():
    # every timestamp shared by many rows, so the cut points move to group boundaries
    times = np.repeat(np.arange(40, dtype=np.int64), 25)
    df = pd.DataFrame({"time": times})
    new = stream_split(df)
    old = _old_default_split(times)
    assert {k: new[k] for k in old} == old


def test_capped_test_window_has_the_requested_size():
    df = _stream(n=2000, seed=1)
    sp = stream_split(df, 0.5, 0.10, 0.10)
    assert sp["n_full"] == 2000
    assert abs(sp["n"] - 0.70 * 2000) <= 15  # up to one timestamp group of rounding
    assert sp["n"] < sp["n_full"]


def test_cut_labels_and_file_tags():
    assert cut_label(0.7, 0.15) == "0.70/0.15"
    assert cut_label(0.5, 0.10, 0.10) == "0.50/0.10/0.10"
    assert cut_tag(0.7, 0.15, None) == ""
    assert cut_tag(0.5, 0.10, 0.10) == "cut50"
    assert cut_tag(0.8, 0.10, 0.10) == "cut80"
    assert cut_tag(0.7, 0.15, 0.15) == "cut70v15t15"
    assert "_" not in cut_tag(0.6, 0.2, 0.1)  # tags must not break the file-name pattern


def test_invalid_cut_fractions_are_rejected():
    df = _stream()
    with pytest.raises(ValueError):
        stream_split(df, 0.8, 0.15, 0.10)  # train + val + test > 1
    with pytest.raises(ValueError):
        stream_split(df, 0.5, 0.10, 0.0)


def test_results_without_a_cut_column_are_the_default_cut():
    old = pd.DataFrame({"dataset": ["bitcoin-alpha"], "model": ["STEM-const"], "seed": [0],
                        "subset": ["all"], "state": ["stream"], "auc": [0.8]})
    migrated = _migrate_results(old)
    assert migrated["cut"].tolist() == ["0.70/0.15"]
