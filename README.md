# Link sign prediction in signed directed networks

Given a directed edge `u -> v` in a signed network, predict whether its sign is `+1`
(trust, support, positive) or `-1` (distrust, oppose, negative). The benchmark covers
seven models, from majority-class and social-theory heuristics to a signed graph
neural network, on seven datasets.

The repository started in 2017 as Python 2 / Keras 1 code that combined random walks,
Doc2Vec and an LSTM (see [`legacy/`](legacy/README.md)). This version is a Python 3
rewrite with tests, a dataset registry and a single command-line runner.

## Install

```
pip install -r requirements.txt
```

Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.10, torch 2.16 (CPU) and gensim 4.4.
Datasets are downloaded on first use into `data/raw/` (git-ignored).

## Datasets

| name | source | temporal | notes |
|---|---|---|---|
| `bitcoin-otc` | [SNAP soc-sign-bitcoinotc](https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz) | yes | Bitcoin OTC trust ratings in [-10, 10], nonzero ratings; sign = sign(rating); 35,592 edges, 5,881 nodes |
| `bitcoin-alpha` | [SNAP soc-sign-bitcoinalpha](https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz) | yes | same format as bitcoin-otc; 24,186 edges, 3,783 nodes |
| `wiki-rfa` | [SNAP wiki-RfA](https://snap.stanford.edu/data/wiki-RfA.txt.gz) | yes | Wikipedia adminship votes, voter -> candidate, sign = vote (+1 / -1), neutral votes dropped; time from the `DAT` field; 177,256 votes, 10,595 users |
| `reddit-body` | [SNAP soc-redditHyperlinks-body](https://snap.stanford.edu/data/soc-redditHyperlinks-body.tsv) | yes | subreddit hyperlinks, sign = `LINK_SENTIMENT`, time = `TIMESTAMP`; 286,561 edges, 35,776 subreddits |
| `epinions` | local `data/epinions.csv` | no | trust / distrust; static, time = row order; 840,799 edges, 131,580 nodes |
| `slashdot` | local `data/slashdot.csv` | no | friend / foe; static, time = row order; 549,202 edges, 82,140 nodes |
| `wikipedia-legacy` | local `data/wikipedia.csv` | yes | Wikipedia RfA with the `YEA` column (neutral votes dropped); time = `YEA * 1e6 + row` |

Self-loops are removed. Node ids are mapped to `0..n-1`. Duplicate ordered pairs keep the
last sign when the adjacency is built.

## Models

| name | model | reference |
|---|---|---|
| `majority` | training positive rate | — |
| `status` | status score `status(v) - status(u)` | Leskovec, Huttenlocher, Kleinberg, WWW 2010 |
| `balance` | structural balance: sum of sign products over common neighbours of the undirected signed graph | Harary (1953); Leskovec et al., WWW 2010 |
| `trust` | propagation of trust and distrust (one-step distrust variant, K = 3, gamma = 0.9) | Guha, Kumar, Raghavan, Tomkins, WWW 2004 |
| `leskovec` | 23 signed-triad and degree features, logistic regression | Leskovec, Huttenlocher, Kleinberg, WWW 2010 |
| `random-walk` | DeepWalk-style skip-gram embeddings of random walks + logistic regression | Perozzi, Al-Rfou, Skiena, KDD 2014; inspired by the 2017 pipeline |
| `sgcn` | Signed Graph Convolutional Network (balanced / unbalanced embeddings, two layers) | Derr, Ma, Tang, ICDM 2018 |

All models implement `fit(train_df, n_nodes)` and `predict_proba(pairs)` (see `lsp/models/base.py`).
The `trust` and `sgcn` models have documented approximations and deviations; see the module
docstrings in `lsp/models/heuristics.py` and `lsp/models/sgcn.py`.

## Evaluation protocol

* **Temporal split** (default for temporal datasets): edges are sorted by time; the last 20 % of edges form the test set.
* **Random split** (default for static datasets): 80/20, stratified by sign, seeded.
* Test pairs that also occur in the training edges are dropped (`--include-seen` keeps them).
  Duplicate test pairs keep their last occurrence.
* Test nodes that never appear in training are allowed (cold start). Models return the
  training positive rate or zero embeddings for them.
* Metrics: AUC, macro-F1, F1 of the positive and negative class, accuracy. The decision
  threshold is 0.5.
* Reported numbers are mean ± standard deviation over seeds.

## Running

```
python -m lsp.run --dataset bitcoin-otc --split auto --models all --seed 0 --out results/
python -m lsp.run --dataset all --models all --seeds 5 --out results/
python -m lsp.run --dataset epinions --models sgcn,leskovec --sgcn-epochs 100
```

Options: `--split {temporal,random,auto}`, `--test-frac 0.2`, `--include-seen`, `--seed`,
`--seeds k` (seeds 0..k-1), `--out` (writes `results.csv` and `summary.md`).

Tests:

```
python -m pytest -q
```

Legacy LSTM on the 2017 per-node series:

```
python legacy/lstm_time_series.py --max-nodes 200 --epochs 50
```

## Layout

```
lsp/data.py          dataset registry, downloaders, parsers
lsp/splits.py        temporal and random splits, test-set cleaning
lsp/graph.py         sparse signed adjacency helpers
lsp/metrics.py       evaluation metrics
lsp/models/          model implementations and registry
lsp/run.py           command-line benchmark runner
legacy/              2017 LSTM ported to PyTorch
tests/               pytest suite (synthetic graphs, no network)
```

## Results

Static protocol, seed 0, test AUC (`results/summary.md` has macro-F1 and F1 on the negative class). Epinions and Slashdot have no timestamps and use a stratified random 80/20 split; the other datasets use a chronological 80/20 split, with test pairs already seen in training removed.

| model | epinions | slashdot | bitcoin-alpha | bitcoin-otc | wiki-rfa | reddit-body | wikipedia-legacy |
|---|---|---|---|---|---|---|---|
| majority | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| status | 0.827 | 0.750 | 0.682 | 0.659 | 0.552 | 0.427 | 0.515 |
| balance | 0.844 | 0.696 | 0.482 | 0.557 | 0.519 | 0.463 | 0.513 |
| trust | 0.657 | 0.601 | 0.536 | 0.554 | 0.503 | 0.511 | 0.503 |
| leskovec | 0.968 | 0.926 | 0.578 | 0.733 | 0.602 | 0.706 | 0.600 |
| random-walk | 0.960 | 0.920 | 0.604 | 0.669 | 0.552 | 0.717 | 0.595 |
| sgcn | 0.955 | 0.881 | 0.574 | 0.710 | 0.541 | 0.576 | 0.529 |

Notes:

- Under the chronological split most test pairs have no common neighbour in the training graph (71% on Bitcoin-Alpha), so triad-based scores often fall back to the prior. Scores are far lower than under a random split (Leskovec on Bitcoin-Alpha: 0.913 random vs 0.578 chronological).
- Decision threshold is fixed at 0.5, which hurts macro-F1 when the positive rate drifts between train and test (e.g. Wiki-RfA).
- SGCN aggregates over the training edges it is trained on (as in the original paper), so each training edge sees its own sign; Leskovec features exclude the own edge. Random-walk embeddings are learnt on the training graph, so training pairs are adjacent while test pairs are not.
- `trust` uses a top-100 sparsified propagation (`topk=None` gives the exact version; Bitcoin-OTC AUC 0.593 exact vs 0.554 sparsified).

## Author

Quang-Vinh Dang
