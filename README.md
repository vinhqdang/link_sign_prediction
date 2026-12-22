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
| `wiki-rfa` | [SNAP wiki-RfA](https://snap.stanford.edu/data/wiki-RfA.txt.gz) | yes | Wikipedia adminship votes, voter -> candidate, sign = vote (+1 / -1), neutral votes dropped; time from the `DAT` field; 177,179 votes, 11,016 users |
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

## Streaming protocol and STEM

The streaming protocol (`lsp/run_stream.py`) is the dynamic counterpart of the static benchmark above. It uses a causal event-stream engine (`lsp/stream.py`), temporal signed heuristics (`lsp/temporal.py`) and the STEM family (`lsp/stem.py`). See `docs/paper_plan.md` for the model.

```
python -m lsp.run_stream --dataset bitcoin-alpha --models all --seeds 1 --out results/stream/ --grid small
python -m lsp.run_stream --dataset bitcoin-otc --models all --grid small
python -m lsp.run_stream --dataset bitcoin-alpha --models all --grid small --state frozen
python -m lsp.run_stream --dataset bitcoin-otc --models all --grid small --state frozen
python -m lsp.run_stream --dataset wiki-rfa --models all --seeds 10 --grid small --save-preds --out results/stream/
python -m lsp.stats --dir results/stream --out results/stream/stats.md
python -m lsp.diagnostics --dataset bitcoin-otc --windows 20 --out results/stream/
python -m lsp.synthetic_check --out results/stream/
python -m lsp.synthetic_check --control --out results/stream/
```

Only temporal datasets are accepted (`bitcoin-otc`, `bitcoin-alpha`, `wiki-rfa`, `reddit-body`, plus the `synthetic` generator). Outputs are written to `--out`: `results.csv` (one row per dataset, model, seed, test subset and `state`), `summary.md` (mean ± std over seeds, grouped by state), and `<dataset>_stem_params.json` (fitted J, temperature knots and selected hyperparameters; frozen runs write `<dataset>_frozen_stem_params.json`). `results.csv` also has `val_used_for_es`: True for STEM-N, whose early stopping uses the validation set, so its `val_auc` is optimistic.

**Causal engine.** Events with the same timestamp form a batch. Features for every event in a batch are computed from the state built before that batch, and the state is then updated with the whole batch. The test `tests/test_stream.py::test_causality_*` flips the signs of all later and same-timestamp events and checks that earlier features do not change. The engine has five components: decayed node counters (optimism and reputation), pair memory (last sign and decayed count of the pair and its reverse), decayed signed triad counts over four direction patterns with balance channels, a signed SpringRank status, and a signed spring embedding in 16 dimensions. One bitcoin-otc pass takes about 2 s; reddit-body (287k events) takes about 22 s.

**Protocol.**

* Chronological 70/15/15 split by row position, with cut points moved to timestamp-group boundaries.
* `--state stream` (default). The whole stream is featurised once per hyperparameter setting. State keeps updating with the true labels during validation and test, after those events are scored (the streaming protocol used by TGN and SEMBA).
* `--state frozen`. The causal state is built on the training rows only. Validation and test rows are queried at their own times from that fixed state, with no updates (`featurize_frozen` in `lsp/run_stream.py`; the STEM-N embeddings are queried the same way). The grid is selected under the same state mode. No validation or test label enters any feature in this mode.
* `--grid small` tries tau_frac in {0.05, 0.3, inf} x eta_s in {0.05, 0.2} x eta_x in {0.05, 0.2} and selects by validation AUC of STEM-const. `--grid none` uses tau_frac = 0.3, eta_s = 0.1, eta_x = 0.1.
* Each model is fitted on training rows, except the refit baselines (below). The threshold maximises validation macro-F1 over 99 quantiles and is applied unchanged to test.
* Test subsets: `all`, `inductive` (u or v never appears in training), and `new_pair` (u→v not seen before the event). `new_pair` is omitted when it equals `all`, which is the case for both bitcoin datasets, where ordered pairs never repeat. Wiki-rfa keeps it.
* Static baselines `leskovec-static` and `sgcn-static` are frozen at end of training: fitted once on the training events and never refitted.
* Refit baselines `leskovec-refit` and `status-refit` refit the lsp.models predictor on all events strictly before each of 20 equal-count chunks of val+test (chunk boundaries moved to timestamp-group boundaries) and predict that chunk. This is the fair counterpart of a model that is updated over time. In frozen state they use training events only, so they equal the static fit.

**Models.** `Majority`, `SignedEdgeBank`, `SignedEdgeBank+Rev`, `Optimism`, `Reputation`, `OptRep`, `DecayedBalance` and `DecayedStatus` are logistic regressions on small feature subsets. `STEM-const` is a logistic regression on the standardised core energy features (balance, status gap, spring term, reciprocity, optimism, reputation). `STEM` adds a time-varying inverse temperature beta(t) = softplus(sum_k b_k(t) w_k) with 8 hat functions over the training span, fitted with L-BFGS. `STEM-full` is a logistic regression on all causal features. `STEM-N` is a residual MLP (2 x 64, ReLU, dropout 0.1) on causal features and spring embeddings, with the STEM-const logit as a fixed offset.

**Test AUC (`all` subset, seed 0, small grid; `results/stream/summary.md` has all metrics):**

| model | bitcoin-alpha stream | bitcoin-alpha frozen | bitcoin-otc stream | bitcoin-otc frozen |
|---|---|---|---|---|
| Majority / SignedEdgeBank | 0.500 | 0.500 | 0.500 | 0.500 |
| SignedEdgeBank+Rev | 0.502 | 0.518 | 0.678 | 0.491 |
| Optimism | 0.387 | 0.376 | 0.698 | 0.399 |
| Reputation | 0.676 | 0.474 | 0.808 | 0.618 |
| OptRep | 0.684 | 0.434 | 0.840 | 0.527 |
| DecayedBalance | 0.612 | 0.445 | 0.760 | 0.512 |
| DecayedStatus | 0.692 | 0.476 | 0.624 | 0.629 |
| STEM-const | 0.839 | 0.537 | 0.910 | 0.667 |
| STEM | 0.842 | 0.531 | 0.908 | 0.672 |
| STEM-full | 0.864 | 0.487 | 0.919 | 0.615 |
| STEM-N | 0.860 | 0.464 | 0.916 | 0.633 |
| leskovec-static (frozen at end of training) | 0.472 | 0.472 | 0.644 | 0.644 |
| sgcn-static (frozen at end of training) | 0.462 | 0.462 | 0.646 | 0.646 |
| leskovec-refit | 0.799 | 0.472 | 0.824 | 0.644 |
| status-refit | 0.698 | 0.653 | 0.693 | 0.650 |

Caveats for these numbers:

* Bitcoin ordered pairs never repeat in the stream. SignedEdgeBank is a constant predictor. Reverse-pair memory (`+Rev`) is the only pair channel with signal on bitcoin-alpha.
* The table above is seed 0 (`--grid small`). The 10-seed results (seeds 0–9), with standard deviations, bootstrap CIs and paired tests, are in `results/stream/stats.md`.
* The frozen-static numbers are a weak baseline. Refitting the same leskovec predictor over time (`leskovec-refit`) recovers most of the gap on bitcoin-alpha (0.472 → 0.799), and STEM-const is still ahead of it on both bitcoin datasets. The STEM family depends on the continuously updated state: in frozen state its AUC falls to 0.46–0.67.

**Deep temporal baselines.** `lsp/dyg_sign.py` runs DyGFormer and TGN, with backbones vendored from DyGLib (MIT) and a sign head, under the same streaming protocol. Neighbours are strictly before the query time, the edge feature is the past sign only, and training uses DyGLib defaults (lr 1e-4, batch 200, 100 epochs, patience 20 on val AUC). GPU runs use `scripts/colab_dyg.sh`.

`lsp/signdyg.py` is a re-implementation of SignDyG (Wu, Wang and Guo, Neurocomputing 712 (2027) 135594) built from the paper's description, because the authors did not release their code. It has:

* a two-branch DyGFormer backbone, with a recent-history branch and an evidence branch of common-neighbour and repeat anchors;
* balance-theory encoding by sign-product counts;
* segment embeddings and fusion through σ(g);
* the paper's training setup: lr 1e-3, pos_weight N_neg/N_pos plus a balanced sampler, and a Pareto checkpoint rule on val AUC and AP.

Choices the paper leaves open are marked ASSUMPTION in the module:

* history length N = 32;
* the looser reading of the Pareto rule;
* branch B carries no endpoint token;
* the layer widths.

`SignDyG-reimpl-noPW` drops pos_weight and keeps only the sampler; it is a sensitivity run.

**External baselines (authors' code).** `lsp/ext/` runs the authors' own code of SEMBA, IDP-DSN and PolarDSN under the same protocol. None of the three repositories has a licence, so nothing is copied here: `scripts/fetch_ext.sh` and `scripts/fetch_ext_semba.sh` clone them at pinned commits into the gitignored `third_party_ext/`, and the adapters import from there. The adapters keep the authors' models, hyperparameters, patience and (for IDP-DSN) training objective. They change only what the protocol requires:

* every query sees events strictly before its time;
* memory is updated after a batch is scored;
* the edge input is the past sign only, never the rating;
* batches have 200 rows.

Issues found in the authors' code while wrapping it:

* SEMBA (`train.py`, `model_wrapper.py`) updates the model's state with a batch's own edges before scoring that batch (`to_update=True`), and on Bitcoin it uses |rating| as an edge weight. `SEMBA-orig` is the authors' pipeline with both. `SEMBA-orig-noleak` keeps their weights but scores before the update. `SEMBA` scores before the update and uses ±1 weights only.
* IDP-DSN (`dypolar/data.py`) orders neighbours by (time, index), so events with the query's timestamp are visible. It also stores walk-hop times in float32: at stream-relative times of about 1e8 s a hop a few seconds before the query rounds to after it, and log1p of the negative gap gives NaN (all three Bitcoin-OTC seeds crashed). The adapter uses a strict time cut and clamps relative walk times at zero. A binary sign loss left IDP-DSN at the constant predictor for several epochs, so the adapter trains with the authors' 3-way objective (positive, negative, sampled null edge).
* PolarDSN (`graph.py`) does not apply its tie correction to the last same-timestamp group of a node, and its training sampler draws from numba's RNG, which the authors do not seed. The adapter uses a strict time cut and seeds numba.

Test AUC (`all`), mean ± std over seeds (seed count in brackets where it is below 10):

| model | bitcoin-alpha | bitcoin-otc | wiki-rfa | reddit-body |
|---|---|---|---|---|
| TGN | 0.815 ± 0.004 | 0.909 ± 0.003 | 0.892 ± 0.000 (3) | 0.770 (1) |
| DyGFormer | 0.821 ± 0.006 (3) | 0.907 ± 0.003 (3) | 0.887 ± 0.000 (3) | 0.769 (1) |
| SignDyG-reimpl | 0.822 ± 0.010 (3) | 0.906 ± 0.002 (3) | 0.887 ± 0.001 (3) | 0.777 (1) |
| SignDyG-reimpl-noPW | 0.834 (1) | – | – | – |
| SEMBA | 0.679 ± 0.018 (3) | 0.783 ± 0.010 (3) | 0.757 (1) | 0.732 (1) |
| SEMBA-orig (leaky) | 0.693 ± 0.027 (3) | 0.781 ± 0.046 (3) | – | – |
| SEMBA-orig-noleak | 0.621 ± 0.024 (3) | 0.734 ± 0.031 (3) | – | – |
| IDP-DSN | 0.532 ± 0.058 (3) | 0.718 (1) | – | – |
| PolarDSN | 0.642 ± 0.032 (3) | 0.845 ± 0.008 (3) | – | – |
| leskovec-refit | 0.799 ± 0.000 | 0.824 ± 0.000 | 0.682 ± 0.000 | 0.764 ± 0.000 |
| STEM-const | 0.846 ± 0.004 | 0.910 ± 0.000 | 0.898 ± 0.000 | 0.739 ± 0.002 |
| STEM-full | 0.865 ± 0.001 | 0.919 ± 0.000 | 0.902 ± 0.000 | 0.780 ± 0.000 |
| STEM-N | 0.860 ± 0.004 | 0.918 ± 0.003 | 0.906 ± 0.001 | 0.785 ± 0.001 |

Notes on these runs:

* Seed counts are reduced where a run is slow, and some cells are empty for the same reason. The Colab account allowed one GPU session at a time, shared by all jobs. DyGFormer took about 1 h per seed on Bitcoin and 2 h or more on Wiki-RfA. PolarDSN took 1–2 h per seed on Bitcoin-Alpha and 12–23 h of training per seed on Bitcoin-OTC (T4), and IDP-DSN about 5 h on Bitcoin-OTC, so neither was run on Wiki-RfA or Reddit.
* PolarDSN seed 1 on Bitcoin-OTC was interrupted several times when the Colab runtime was reclaimed, and resumed from end-of-epoch checkpoints (`--ckpt-dir`). Weights, optimiser and early-stopping state were restored exactly; the random streams were re-seeded at each resume, so this run is not bit-reproducible. Seeds 0 and 2 ran without interruption.
* Some runs were stopped after their last needed seed, so they did not write a results file: DyGFormer on Bitcoin, and TGN seed 0 on Wiki-RfA. Their rows were rebuilt from the saved test predictions and the logged metrics. The val-chosen threshold was recovered as the test split that reproduces the logged macro-F1 and F1(neg). AUC does not depend on it.
* SEMBA's leak is worth 0.07 AUC on Bitcoin-Alpha and 0.05 on Bitcoin-OTC (`SEMBA-orig` against `SEMBA-orig-noleak`).
* IDP-DSN and PolarDSN reach a val AUC of about 0.78 on Bitcoin-Alpha but lose 0.14–0.25 on the later test period. On Bitcoin-OTC, PolarDSN goes from a val AUC of 0.916–0.935 to 0.838–0.853 on test. The val period directly follows training, and both models lean on per-node state that ages over the test period. On the Bitcoin-Alpha test rows, the past negative rate of the source node alone has AUC 0.77, and the IDP-DSN scores barely use it.
* SignDyG reports Wiki-RfA on its last 20k interactions only. The Wiki-RfA numbers above use the full stream and our 70/15/15 split, so they are not comparable with the paper's table.

**Several chronological cuts.** `lsp/cuts.py` reruns the CPU models at train fractions 0.50, 0.60, 0.70 and 0.80 (val and test 0.10 each), seed 0, on all four datasets; `lsp/cuts_stats.py` writes `results/cuts/cuts_stats.md`. Over the 16 cuts, the Friedman test rejects equal ranks (χ² = 195.9, p < 0.001; Nemenyi CD = 5.77). Average ranks: STEM-N 1.56, STEM-full 1.81, STEM-const 3.50, STEM 3.94, leskovec-refit 5.62, OptRep 6.12. STEM-full beats STEM-const in 15 of 16 cuts (mean +0.019 AUC). It also beats the best non-STEM model of each cut, with Holm-corrected DeLong significance, in 14 of 16 cuts; the exceptions are Bitcoin-Alpha at 0.50 and 0.80. STEM with a time-varying β beats STEM-const in only 5 of 16 cuts.

Paired tests are in `results/stream/stats.md`.

**Diagnostics.** `lsp.diagnostics` cuts the stream into equal-count windows and reports, per window, the STEM core couplings, |J|, positive rate, balanced fraction of closed triangles, and the AUC of the global STEM-const. It writes a CSV and a PNG.

**Synthetic recovery.** `lsp.synthetic` generates a signed temporal network with known rank, balance and beta(t). `lsp.synthetic_check` runs STEM on it and compares the learned knots with the truth. The main run (beta rising 0.5 → 3.0) gives Spearman(learned, true beta) = 0.762, below the 0.8 threshold, with positive J_b and J_s. The control run (beta constant at 1.5) gives Spearman(learned beta, knot index) = −0.833, so the learned temperature drifts over time even when the truth is constant, and the control check does not pass (threshold |ρ| < 0.5). The learned beta trend therefore cannot be read as recovery of the true beta(t) on this generator. Both runs are stored in `results/stream/synthetic_stem_check.json` under `main` and `control`.

## Observation delay and LagBoost

`lsp/lag.py` evaluates sign prediction when events become visible only after a delay `d`: a query at time `t` sees events with `t_i + d < t`. In the frozen regime the history stops at the end of training. LagBoost is a LightGBM ensemble on causal signed features at three time scales. Every training event draws one delay at random. FreshBoost is the same model trained without delay.

```
python -m lsp.lag --dataset bitcoin-otc --models LagBoost,FreshBoost --seeds 0 1 2 --save-preds --out results/lag_runs
python -m lsp.dyg_sign --dataset bitcoin-otc --model TGN --seeds 0 --eval-delays 0 1 7 30 90 frozen --out results/tgn_delay
```

Settings and the order of the experiments are in [`docs/lag_protocol.md`](docs/lag_protocol.md). Per-seed results are in `results/lag/`. The manuscript is in `paper/`; its tables are written by `lsp/paper.py` and the scripts `scripts/paper_*.py`.

## Layout

```
lsp/data.py          dataset registry, downloaders, parsers
lsp/splits.py        temporal and random splits, test-set cleaning
lsp/graph.py         sparse signed adjacency helpers
lsp/metrics.py       evaluation metrics
lsp/models/          model implementations and registry
lsp/run.py           command-line benchmark runner
lsp/stream.py        causal event-stream engine (components, featurize)
lsp/temporal.py      temporal signed heuristics (logistic regressions on feature subsets)
lsp/stem.py          STEM family: STEM-const, STEM (time-varying beta), STEM-N
lsp/run_stream.py    streaming protocol runner
lsp/dyg_sign.py      DyGFormer and TGN (vendored DyGLib) under the streaming protocol
lsp/signdyg.py       SignDyG re-implementation (authors' code not released)
lsp/ext/             adapters for the authors' SEMBA, IDP-DSN and PolarDSN code (fetched, not vendored)
lsp/cuts.py          reruns at several chronological cuts; lsp/cuts_stats.py summarises them
lsp/stats.py          statistics for the streaming protocol (DeLong, paired bootstrap, Holm, Friedman)
lsp/diagnostics.py   per-window STEM diagnostics
lsp/synthetic.py     synthetic signed temporal generator
lsp/synthetic_check.py  STEM parameter-recovery check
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
