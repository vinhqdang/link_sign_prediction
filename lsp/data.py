"""Dataset registry and loaders for signed link prediction.

Every loader returns a pandas DataFrame with the columns ``src``, ``dst``,
``sign`` (+1/-1) and ``time`` (int64; for static datasets the row order).
``load_dataset`` maps node ids to a contiguous range 0..n-1, removes
self-loops and sorts the edges by time (stable).
"""


from __future__ import annotations

import gzip
import logging
import os
import tarfile
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

_EPOCH = pd.Timestamp("1970-01-01")
_DOWNLOAD_TIMEOUT = 120


def _to_unix_seconds(ts: pd.Series) -> pd.Series:
    """Naive timestamps -> integer seconds since epoch (NaT -> <NA>)."""
    delta = ts - _EPOCH
    return (delta // pd.Timedelta(seconds=1)).astype("Int64")


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` (skipped if it already exists)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    os.replace(tmp, dest)
    return dest


# ---------------------------------------------------------------------------
# Parsers / raw readers
# ---------------------------------------------------------------------------

def read_bitcoin(path: Path) -> pd.DataFrame:
    """SNAP soc-sign-bitcoin{otc,alpha}.csv.gz: SOURCE,TARGET,RATING,TIME (no header)."""
    raw = pd.read_csv(path, header=None, names=["src", "dst", "rating", "time"])
    raw = raw[raw["rating"] != 0]
    out = pd.DataFrame({
        "src": raw["src"].to_numpy(),
        "dst": raw["dst"].to_numpy(),
        "sign": np.where(raw["rating"].to_numpy() > 0, 1, -1),
        "time": raw["time"].to_numpy().astype(np.int64),
    })
    return out


_RFA_KEYS = {"SRC", "TGT", "VOT", "DAT"}


def parse_wiki_rfa_lines(lines: Iterable[str]) -> pd.DataFrame:
    """Parse the SNAP wiki-RfA text format.

    Records are blocks of ``KEY:value`` lines separated by blank lines.
    Only votes with VOT in {1, -1} are kept (VOT=0 is neutral and dropped).
    Records with an empty SRC/TGT or an unparseable DAT are dropped.
    Returns columns src (str), dst (str), sign (int), time (int64).
    """
    records: list[dict] = []
    cur: dict = {}

    def flush() -> None:
        if cur:
            records.append(cur)

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep or key not in _RFA_KEYS:
            # continuation of a TXT/RES/... field; nothing we need
            continue
        if key == "SRC":
            flush()
            cur = {}
        cur.setdefault(key, value.strip())
    flush()

    rows = []
    for rec in records:
        src = rec.get("SRC", "")
        dst = rec.get("TGT", "")
        vot = rec.get("VOT", "")
        if not src or not dst:
            continue
        try:
            sign = int(vot)
        except ValueError:
            continue
        if sign not in (1, -1):
            continue
        rows.append((src, dst, sign, rec.get("DAT", "")))

    df = pd.DataFrame(rows, columns=["src", "dst", "sign", "dat"])
    if df.empty:
        return pd.DataFrame({"src": pd.Series([], dtype=str), "dst": pd.Series([], dtype=str),
                             "sign": pd.Series([], dtype=np.int64),
                             "time": pd.Series([], dtype=np.int64)})
    # full month names ("19 April 2013") first, then abbreviated ones ("19 Apr 2013")
    parsed = pd.to_datetime(df["dat"], format="%H:%M, %d %B %Y", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed[missing] = pd.to_datetime(df.loc[missing, "dat"], format="%H:%M, %d %b %Y",
                                         errors="coerce")
    keep = parsed.notna().to_numpy()
    n_drop = int((~keep).sum())
    if n_drop:
        logging.getLogger(__name__).info("wiki-rfa: dropped %d votes without a parseable date", n_drop)
    time = _to_unix_seconds(parsed[keep]).astype(np.int64).to_numpy()
    return pd.DataFrame({
        "src": df["src"].to_numpy()[keep],
        "dst": df["dst"].to_numpy()[keep],
        "sign": df["sign"].to_numpy()[keep].astype(np.int64),
        "time": time,
    })


def read_wiki_rfa(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt", encoding="latin-1", errors="replace") as fh:
        return parse_wiki_rfa_lines(fh)


def read_reddit(path: Path) -> pd.DataFrame:
    """SNAP soc-redditHyperlinks-body.tsv (header; only the first five columns but POST_ID)."""
    raw = pd.read_csv(
        path, sep="\t",
        usecols=["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "TIMESTAMP", "LINK_SENTIMENT"],
    )
    ts = pd.to_datetime(raw["TIMESTAMP"], errors="coerce")
    keep = ts.notna().to_numpy()
    raw = raw[keep]
    time = _to_unix_seconds(ts[keep]).astype(np.int64).to_numpy()
    sign = raw["LINK_SENTIMENT"].to_numpy().astype(np.int64)
    sign = np.where(sign > 0, 1, -1)
    return pd.DataFrame({
        "src": raw["SOURCE_SUBREDDIT"].astype(str).to_numpy(),
        "dst": raw["TARGET_SUBREDDIT"].astype(str).to_numpy(),
        "sign": sign,
        "time": time,
    })


def read_konect_dated(path: Path) -> pd.DataFrame:
    """KONECT signed network (tar.bz2 with one ``out.*`` file: src dst weight unix-time).

    The first timestamp marks ratings imported on the first day whose real dates are unknown
    (69% of the Epinions file). They carry no order, so they are removed.
    """
    with tarfile.open(path, "r:bz2") as tar:
        member = next(m for m in tar.getmembers() if Path(m.name).name.startswith("out."))
        raw = pd.read_csv(tar.extractfile(member), sep=r"\s+", comment="%", header=None,
                          names=["src", "dst", "sign", "time"])
    raw = raw[(raw["sign"] != 0) & (raw["time"] > raw["time"].min())]
    return pd.DataFrame({"src": raw["src"].astype(str).to_numpy(),
                         "dst": raw["dst"].astype(str).to_numpy(),
                         "sign": np.sign(raw["sign"].to_numpy()).astype(np.int64),
                         "time": raw["time"].to_numpy().astype(np.int64)})


def read_synthetic() -> pd.DataFrame:
    """Default synthetic signed temporal network (lsp.synthetic.generate, seed 0); time = event index."""
    from .synthetic import generate  # lazy: keeps the data module light

    df, _truth = generate()
    return df


def read_local_csv(path: Path, *, with_year: bool = False) -> pd.DataFrame:
    """Local Epinions / Slashdot / Wikipedia CSVs (unnamed index column, then Trustor,Trustee,Sign[,RES,YEA])."""
    raw = pd.read_csv(path, index_col=0)
    raw = raw[raw["Sign"] != 0]
    if with_year:
        time = raw["YEA"].to_numpy().astype(np.int64) * 1_000_000 + raw.index.to_numpy().astype(np.int64)
    else:
        time = np.arange(len(raw), dtype=np.int64)
    return pd.DataFrame({
        "src": raw["Trustor"].to_numpy(),
        "dst": raw["Trustee"].to_numpy(),
        "sign": np.sign(raw["Sign"].to_numpy()).astype(np.int64),
        "time": time,
    })


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Dataset:
    name: str
    temporal: bool
    description: str
    read: Callable[[], pd.DataFrame]
    url: str | None = None
    raw_file: str | None = None  # file name under data/raw for remote datasets

    def raw_path(self) -> Path:
        assert self.raw_file is not None
        return RAW_DIR / self.raw_file

    def cache_path(self) -> Path:
        return RAW_DIR / f"{self.name}.csv.gz"


def _remote(name: str, url: str, raw_file: str, temporal: bool, description: str,
            reader: Callable[[Path], pd.DataFrame]) -> Dataset:
    def read() -> pd.DataFrame:
        return reader(_download(url, RAW_DIR / raw_file))
    return Dataset(name=name, temporal=temporal, description=description, read=read,
                   url=url, raw_file=raw_file)


def _local(name: str, file: str, temporal: bool, description: str, **kwargs) -> Dataset:
    def read() -> pd.DataFrame:
        return read_local_csv(DATA_DIR / file, **kwargs)
    return Dataset(name=name, temporal=temporal, description=description, read=read)


DATASETS: dict[str, Dataset] = {d.name: d for d in [
    _remote("bitcoin-otc", "https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz",
            "soc-sign-bitcoinotc.csv.gz", True,
            "Bitcoin OTC web of trust, ratings in [-10,10], time in unix seconds",
            read_bitcoin),
    _remote("bitcoin-alpha", "https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz",
            "soc-sign-bitcoinalpha.csv.gz", True,
            "Bitcoin Alpha web of trust, ratings in [-10,10], time in unix seconds",
            read_bitcoin),
    _remote("wiki-rfa", "https://snap.stanford.edu/data/wiki-RfA.txt.gz",
            "wiki-RfA.txt.gz", True,
            "Wikipedia adminship votes (+1 support / -1 oppose), voter -> candidate, time from DAT",
            read_wiki_rfa),
    _remote("reddit-body", "https://snap.stanford.edu/data/soc-redditHyperlinks-body.tsv",
            "soc-redditHyperlinks-body.tsv", True,
            "Subreddit hyperlinks (LINK_SENTIMENT = sign), source -> target subreddit, time from TIMESTAMP",
            read_reddit),
    _remote("reddit-title", "https://snap.stanford.edu/data/soc-redditHyperlinks-title.tsv",
            "soc-redditHyperlinks-title.tsv", True,
            "Subreddit hyperlinks in post titles, same format as reddit-body",
            read_reddit),
    _remote("epinions-dated", "http://konect.cc/files/download.tsv.epinions.tar.bz2",
            "konect-epinions.tar.bz2", True,
            "Epinions trust/distrust with dates (KONECT); ratings of the import day removed",
            read_konect_dated),
    Dataset(name="synthetic", temporal=True,
            description="Synthetic signed temporal network with known beta(t), J_b, J_s (lsp.synthetic)",
            read=read_synthetic),
    _local("epinions", "epinions.csv", False,
           "Epinions trust/distrust (local copy); static, time = row order"),
    _local("slashdot", "slashdot.csv", False,
           "Slashdot friend/foe (local copy); static, time = row order"),
    _local("wikipedia-legacy", "wikipedia.csv", True,
           "Wikipedia RfA votes with YEA (local copy, neutral votes dropped); time = YEA*1e6 + row",
           with_year=True),
]}


def _read_cache(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"src": str, "dst": str}, compression="gzip",
                       keep_default_na=False, na_values=[])


def load_raw(name: str) -> pd.DataFrame:
    """Return the raw (un-factorized) edge table, using the processed cache for remote datasets."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    spec = DATASETS[name]
    if spec.raw_file is None:
        return spec.read()
    cache = spec.cache_path()
    if cache.exists():
        return _read_cache(cache)
    df = spec.read()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".part")
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, cache)
    return df


def standardize(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Map node ids to 0..n-1 (one factorize over src+dst), drop self-loops, sort by time.

    Returns (df with int64 columns src,dst,sign,time ; n_nodes).
    """
    df = raw[["src", "dst", "sign", "time"]].dropna(subset=["src", "dst", "sign", "time"])
    df = df[df["src"].astype(str) != df["dst"].astype(str)]
    codes, uniques = pd.factorize(pd.concat([df["src"], df["dst"]], ignore_index=True).astype(str))
    m = len(df)
    out = pd.DataFrame({
        "src": codes[:m].astype(np.int64),
        "dst": codes[m:].astype(np.int64),
        "sign": df["sign"].to_numpy().astype(np.int64),
        "time": df["time"].to_numpy().astype(np.int64),
    })
    out = out[out["src"] != out["dst"]]  # redundant after factorize, kept as a guard
    out = out.sort_values("time", kind="stable").reset_index(drop=True)
    n_nodes = int(len(uniques))
    return out, n_nodes


def load_dataset(name: str) -> tuple[pd.DataFrame, int]:
    """Load a registered dataset as (edges DataFrame[src,dst,sign,time], n_nodes)."""
    return standardize(load_raw(name))
