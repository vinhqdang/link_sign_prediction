"""Uncertainty of the delay losses, sensitivity to the resampling unit, non-inferiority.

usage: paper_stats.py RUN_DIR...   (directories with a preds/ folder written by the runners)

Writes results/lag/drop_ci.csv, resampling.csv, noninferiority.csv. All comparisons use
predictions averaged over seeds and paired bootstrap weights (2000 replicates, two-way 1000):
  two-way     source and target nodes resampled independently (the main analysis), with the
              draws of the tests in tests.csv and confirmation_tests.csv, so that a comparison
              has the same interval wherever it is reported
  either-role nodes resampled once; an event gets the product of the counts of its endpoints
  target      target nodes resampled (for Wiki-RfA: the candidate, that is, the elections)
  time-7d     blocks of seven days resampled
"""
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lsp.data import load_dataset  # noqa: E402
from lsp.lag import stream_split  # noqa: E402
from lsp.paper import BOOT_SEED, N_BOOT, _auc_rows, _prepare  # noqa: E402

STATES = ["delay0", "delay1", "delay7", "delay30", "delay90", "delayfrozen"]
SCHEMES = ["two-way", "either-role", "target", "time-7d"]
RIVALS = ["TGN", "TGN-timely", "DyGFormer", "SignDyG-reimpl", "SignDyG-reimpl-noPW"]
B, CHUNK, MARGIN = 2000, 100, 0.005
CONFIRM = ("epinions-dated", "reddit-title")


def counts(rng, c, k):
    idx = rng.integers(0, k, size=(c, k)) + np.arange(c)[:, None] * k
    return np.bincount(idx.ravel(), minlength=c * k).reshape(c, k).astype(np.float64)


def weights(scheme, rng, c, te):
    s, t, e_s, e_t, w = te["s"], te["t"], te["e_s"], te["e_t"], te["w"]
    if scheme == "two-way":
        s, t = te["s2"], te["t2"]
        return counts(rng, c, s.max() + 1)[:, s] * counts(rng, c, t.max() + 1)[:, t]
    if scheme == "either-role":
        m = counts(rng, c, max(e_s.max(), e_t.max()) + 1)
        return m[:, e_s] * m[:, e_t]
    if scheme == "target":
        return counts(rng, c, t.max() + 1)[:, t]
    return counts(rng, c, w.max() + 1)[:, w]


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def one(job):
    ds, files = job
    df, _ = load_dataset(ds)
    te = df.iloc[stream_split(df)["c2"]:]
    y = (te["sign"].to_numpy() > 0).astype(float)
    either = pd.factorize(np.r_[te["src"], te["dst"]])[0]
    day = (te["time"].to_numpy(np.int64) - te["time"].iloc[0]) // (7 * 86400)
    codes = dict(s=pd.factorize(te["src"])[0], t=pd.factorize(te["dst"])[0], e_s=either[:len(y)],
                 e_t=either[len(y):], w=pd.factorize(day)[0])
    # node codes as in the scripts that write the tests: sorted ids, or order of appearance
    code = (lambda x: pd.factorize(x)[0]) if ds in CONFIRM else (lambda x: np.unique(x, return_inverse=True)[1])
    codes |= dict(s2=code(te["src"].to_numpy()), t2=code(te["dst"].to_numpy()))
    avg = {k: np.mean([np.load(f)["p"].astype(float) for f in v], axis=0) for k, v in files.items()}
    assert all(len(p) == len(y) for p in avg.values())
    prep = {k: _prepare(y, p) for k, p in avg.items()}
    ll = {k: logloss(y, p) for k, p in avg.items() if k[1] in ("LagBoost", "FreshBoost")}
    unit = np.ones((1, len(y)))
    point = {k: _auc_rows(unit, v)[0] for k, v in prep.items()}
    drop, sens, noni = [], [], []
    for scheme in SCHEMES:
        rng = np.random.default_rng(BOOT_SEED if scheme == "two-way" else 20260101)
        A = {k: [] for k in prep}
        L = {k: [] for k in ll}
        for a in range(0, N_BOOT if scheme == "two-way" else B, CHUNK):
            W = weights(scheme, rng, CHUNK, codes)
            tot = W.sum(1)
            for k, v in prep.items():
                A[k].append(_auc_rows(W, v))
            for k, v in ll.items():
                L[k].append(W @ v / tot)
        A = {k: np.concatenate(v) for k, v in A.items()}
        L = {k: np.concatenate(v) for k, v in L.items()}

        def row(kind, a, b, D, val):
            d = D[a] - D[b]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            return dict(dataset=ds, scheme=scheme, quantity=kind, state=a[0], diff=val, ci_lo=lo,
                        ci_hi=hi, se=np.nanstd(d, ddof=1))

        f0 = ("delay0", "FreshBoost")
        for st in STATES:
            f, g = (st, "FreshBoost"), (st, "LagBoost")
            if st != "delay0":
                drop.append(row("auc_drop", f0, f, A, point[f0] - point[f]) | {"state": st})
                sens.append(row("drop", f0, f, A, point[f0] - point[f]) | {"state": st})
                drop.append(row("ll_drop", f, f0, L, ll[f].mean() - ll[f0].mean()))
            drop.append(row("ll_recovered", f, g, L, ll[f].mean() - ll[g].mean()))
            sens.append(row("lag-fresh", g, f, A, point[g] - point[f]))
        for m in RIVALS:
            if ("delay0", m) in A:
                g = ("delay0", "LagBoost")
                sens.append(row(f"lag-{m}", g, ("delay0", m), A, point[g] - point["delay0", m]))
        d = A["delay0", "LagBoost"] - A[f0]
        lo = np.nanpercentile(d, 2.5)
        noni.append(dict(dataset=ds, scheme=scheme, diff=point["delay0", "LagBoost"] - point[f0],
                         lower_2_5=lo, margin=MARGIN, non_inferior=bool(lo > -MARGIN)))
    return drop, sens, noni


def main(dirs):
    files = defaultdict(lambda: defaultdict(list))
    for d in dirs:
        here = defaultdict(list)
        for f in sorted((Path(d) / "preds").glob("*_s*.npz")):
            m = re.match(r"(.+?)_(delay[^_]+|stream)_(.+)_s(\d+)\.npz", f.name)
            if not m:
                continue
            st, mod = m[2].replace("stream", "delay0"), m[3]
            if (st in STATES and mod in ("LagBoost", "FreshBoost")) or (st == "delay0" and mod in RIVALS):
                if all(g.name.replace("_stream_", "_delay0_") != f.name.replace("_stream_", "_delay0_")
                       for g in here[m[1], st, mod]):
                    here[m[1], st, mod].append(f)
        for (ds, st, mod), fs in here.items():
            if mod in RIVALS:  # as in lsp.paper.choose: one source, the one with the most seeds
                if len(fs) > len(files[ds][st, mod]):
                    files[ds][st, mod] = fs
            else:  # the tree runs are spread over directories, one or more seeds each
                have = {g.name for g in files[ds][st, mod]}
                files[ds][st, mod] += [f for f in fs if f.name not in have]
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(one, [(k, dict(v)) for k, v in files.items()
                                if ("delay0", "LagBoost") in v]))
    for i, name in enumerate(["drop_ci", "resampling", "noninferiority"]):
        pd.DataFrame([r for o in out for r in o[i]]).to_csv(ROOT / f"results/lag/{name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
