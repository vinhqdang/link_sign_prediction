import numpy as np
import pandas as pd

from lsp.data import load_dataset, parse_wiki_rfa_lines, standardize
from lsp.splits import finalize_split, random_split, temporal_split
from tests.conftest import make_synthetic


WIKI_SAMPLE = """SRC:Alice
TGT:Bob
VOT:1
RES:1
YEA:2013
DAT:23:13, 19 April 2013
TXT:'''Support''' as co-nom.

SRC:Carol
TGT:Bob
VOT:-1
RES:1
YEA:2013
DAT:01:04, 20 April 2013
TXT:Oppose, long
continued line

SRC:Dave
TGT:Bob
VOT:0
RES:1
YEA:2013
DAT:01:04, 20 April 2013

SRC:
TGT:Bob
VOT:1
DAT:01:04, 20 April 2013

SRC:Eve
TGT:Alice
VOT:1
DAT:not a date at all

SRC:Frank
TGT:Alice
VOT:1
DAT:12:00, 1 January 2014

SRC:Gina
TGT:Alice
VOT:-1
DAT:10:00, 5 Jun 2013
"""


def test_wiki_rfa_parser_inline_sample():
    lines = WIKI_SAMPLE.splitlines(keepends=True)
    df = parse_wiki_rfa_lines(lines)
    # kept: Alice->Bob (+1), Carol->Bob (-1), Frank->Alice (+1)
    assert list(df["src"]) == ["Alice", "Carol", "Frank", "Gina"]
    assert list(df["dst"]) == ["Bob", "Bob", "Alice", "Alice"]
    assert list(df["sign"]) == [1, -1, 1, -1]
    # 19 April 2013 23:13, 20 April 2013 01:04, 1 January 2014 12:00, 5 June 2013 10:00 (UTC)
    expected = [int(pd.Timestamp(t).value // 10**9) for t in
                ["2013-04-19 23:13", "2013-04-20 01:04", "2014-01-01 12:00", "2013-06-05 10:00"]]
    assert df["time"].tolist() == expected
    assert df["time"].dtype == np.int64


def test_standardize_maps_ids_and_drops_self_loops():
    raw = pd.DataFrame({"src": ["a", "b", "a", "c"], "dst": ["b", "b", "c", "a"],
                        "sign": [1, -1, -1, 1], "time": [5, 3, 1, 2]})
    df, n = standardize(raw)
    assert n == 3
    assert len(df) == 3  # b->b removed
    assert (df["src"] != df["dst"]).all()
    assert df["time"].is_monotonic_increasing
    assert set(df[["src", "dst"]].to_numpy().ravel()) <= set(range(n))


def test_temporal_split_invariants():
    df, _ = make_synthetic(n=100, n_edges=1000)
    train, val, test = temporal_split(df, test_frac=0.2)
    assert len(val) == 0
    assert len(train) + len(test) == len(df)
    assert train["time"].max() <= test["time"].min()
    assert len(test) == int(round(len(df) * 0.2))


def test_random_split_is_stratified_and_seeded():
    df, _ = make_synthetic(n=100, n_edges=1000)
    tr1, te1 = random_split(df, 0.25, seed=7)
    tr2, te2 = random_split(df, 0.25, seed=7)
    assert te1.equals(te2)
    assert abs((te1["sign"] > 0).mean() - (df["sign"] > 0).mean()) < 0.03


def test_finalize_split_excludes_seen_and_collapses_duplicates():
    train = pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 0], "sign": [1, -1, 1], "time": [1, 2, 3]})
    test = pd.DataFrame({"src": [0, 0, 3, 3], "dst": [1, 1, 4, 4],
                         "sign": [-1, 1, 1, -1], "time": [4, 5, 6, 7]})
    tr, te, stats = finalize_split(train, test, exclude_seen=True)
    assert stats["n_test_dropped_seen"] == 1  # (0,1) is seen in train
    assert len(te) == 1
    assert (te["src"].iloc[0], te["dst"].iloc[0]) == (3, 4)
    assert te["sign"].iloc[0] == -1  # last occurrence kept
    assert stats["n_train"] == 3 and stats["n_test"] == 1
    tr, te2, stats2 = finalize_split(train, test, exclude_seen=False)
    assert stats2["n_test_dropped_seen"] == 0
    assert len(te2) == 2


def test_static_dataset_time_is_row_order():
    df, n = load_dataset("epinions")
    assert n > 0 and len(df) > 0
    assert df["time"].is_monotonic_increasing
    assert set(np.unique(df["sign"])) <= {-1, 1}
