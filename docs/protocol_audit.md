# Protocol audit: SEMBA (CIKM'23), PolarDSN (CIKM'24), IDP-DSN (SIGIR'26)

**Hypothesis tested:** the large reported gains of dynamic signed models over static signed baselines (SGCN, SiGAT, SDGNN, …) come partly from asymmetric information. The dynamic model reads val/test events and their signs as a stream (memory updates or a causal neighbour finder), while static baselines are trained once on the training prefix and then frozen, or are evaluated under a different split.

**Sources used (primary only):**
- SEMBA: arXiv 2207.03408 PDF (https://arxiv.org/abs/2207.03408) and the official code https://github.com/claws-lab/semba, shallow-cloned at HEAD into a local checkout.
- PolarDSN: project site https://sites.google.com/view/polardsn-cikm2024 (Main and Implementation Details pages) and the anonymous code repo it links, https://anonymous.4open.science/r/PolarDSN-CIKM2024-6BF2. I downloaded the code through the 4open API into a local checkout. **I could not get the paper full text.** The ACM DL returned HTTP 403 and a Cloudflare challenge, OpenAlex lists it as `closed` with no OA copy, and I found no arXiv version. The EQ1 result tables on the project site are images.
- IDP-DSN: arXiv 2604.18213 PDF (https://arxiv.org/abs/2604.18213) and the code https://github.com/codewhisperer-rs/IDP-DSN, cloned to a local checkout. The repo has **no baseline code** and no `DynamicData/` folder (no fixed splits or negatives).
- SNAP Bitcoin CSVs, used only for two small sanity computations, marked [computed].

I did not run any of the models: torch_geometric would not import here. Every code-behaviour claim comes from reading the code. Inferences are labelled **[inference]**.

---

## 1. SEMBA — Sharma, Raghavendra, Lee, Kumar M, Kumar (CIKM 2023)

### a) Task, data, split
- Four tasks (§3, "Problem 1–4"): link existence (binary), link sign (binary), 3-class "signed existence" {+, −, none}, and signed-weight regression. The headline numbers are in Tables 4–8.
- Datasets: BTC-OTC, BTC-Alpha, WikiRfA, Epinions (Table 3).
- Split (§5.1.4): *"we order all the links according to their timestamps and then spilt them into training (70%), validation (15%), and test (15%) sets."* In the code this is `TemporalData.train_val_test_split(val_ratio=0.15, test_ratio=0.15)` (`utils.py:208-221`; defaults in `parser.py:12-13`). It is chronological.
- Transductive/inductive (§5.3, Table 8): a test edge counts as transductive if both endpoints appear in train, and inductive if neither does (`train.py:182-195`).

### b) Proposed model at val/test time
- Paper §5.1.4: *"the evaluation is also done in sequential batches, i.e., to predict a link at time t, all events (including those in the test set) before T_B−1(t) are included in the model's context for prediction. In other words, while the parameters remain fixed during the test phase, embeddings are updated in an online manner to incorporate past events to predict the future."*
- Code: `test()` (`train.py:99-170`) calls `model(x, pos_ei_batch, neg_ei_batch, …, to_update=True)` for every test batch (`train.py:141-142`). The batch is already split by its true sign (`train.py:112-118`). `STGNN.update_memory` (`model_wrapper.py:252-273`) sends positive and negative edges to the separate memories through `mem_model.update_state(pos…, neg…)`. So **yes: memory is updated with test events and their true signs.** The update is prequential: memory `z` is read before `update_state` (`model_wrapper.py:218-221`).
- **Same-batch issue (code, not in paper).** For `semba` and `tgn`, the forward pass runs in this order (`model_wrapper.py:216-222`):
  ```python
  z, last_update = self.mem_model(n_id, n_id)          # memory before batch
  if to_update:
      self.update_memory(pos_edge_index, neg_edge_index, ...)   # appends CURRENT batch to self.seen_ei
  z = self.mem2emb(x, z, last_update, self.seen_ei, self.seen_times, self.seen_weights)
  ```
  The graph-attention embedding step therefore runs over a graph that already contains the **edges being predicted**, with their `|weight|` as edge attribute (`msg = |rating|`, `bitcoin_dataset.py:75`). The current batch's signs are not edge attributes, but the target edge's existence, time and |weight| enter `z`. This contradicts §4.3: *"the node embeddings are first updated using events until the previous temporal batch."*
  - [computed] On SNAP data, |rating| alone predicts sign with AUC 0.852 (OTC) and 0.773 (Alpha). SEMBA's reported sign AUROC in Table 5 is 0.83 (OTC) and 0.76 (Alpha). **[inference]** The closeness is suggestive, not proof.
- No neighbour sampler is used. TransformerConv runs on **all** seen edges (`self.seen_ei`), which grow across train → val → test without reset. `reset_memory()` is called only at the start of each epoch (`train.py:243`).
- **Re-pass issue (code, Table 8).** `train.py:255-257` evaluates `test_data`, then `test_trans_data`, then `test_ind_data` with **no memory or graph reset in between**. The transductive and inductive subsets are therefore scored after every test edge, including the target edges and their signs, has already been put into memories and into `seen_pos_ei/seen_neg_ei`. This hits every wrapper model, static ones included, so Table 8 has a symmetric label leak.

### c) Static signed baselines (GCN, SGCN, SiGAT; SDGNN not reported)
- Paper §5.1.4: *"For static models, i.e., GCN, SGCN, and SiGAT, we thus pass the graph formed by all the interactions until the current batch, i.e., G(t) for prediction."* The paper also describes them as a *"time-then-graph model that aggregates all the temporal interactions in a single graph and pass[es] the aggregated graph to a static signed GNN (as is done for SGCN and SiGAT baselines)"* (§5.2).
- Code: `model_wrapper.py:181-187`. `z = self.model(x, self.seen_pos_ei, self.seen_neg_ei)` is computed on the **signed graph of all earlier events, including earlier test events with their signs**, and then the batch is appended. **Static baselines get the same streaming history, and the same chronological split, as SEMBA.** Parameters stay fixed for every model, and no model is retrained.
- Remaining asymmetries [code, inference about their effect]:
  1. Static models do not see the current batch (correctly causal), while TGN and SEMBA do, as described above.
  2. Static models get no edge weights. `SignedGCN`/`SiGAT` take only `pos/neg edge_index`.
  3. Node features are a **zero vector of dim 8**. Paper §5.1.1: *"we use a zeroed vector of dimension 8 as the features"*; code: `--feat_type zeros` (`run.sh`, `train.py:218-219`). **[inference]** With all-zero inputs, SGCN/SiGAT embeddings reduce to bias terms plus neighbour-existence patterns, so the static GNNs are close to degenerate. That is a weak-baseline problem, not a freezing problem.
  4. `sdgnn` is imported (`model_wrapper.py:7,106-107`) but has no branch in `forward()`. It is not in the paper's tables.

### d) Dynamic unsigned baseline (TGN)
- TGN gets `weights = |rating|` (`model_wrapper.py:263-267`) and **no sign**: one memory, with positive and negative edges concatenated. It gets the same streaming updates and the same in-batch graph inclusion as SEMBA. It nearly matches SEMBA on link existence and on 3-class for BTC (Table 6: F1mac .76 vs .76 and .72 vs .73).

### e) Heuristics and ablations
- No heuristic baselines (positive ratio, reputation, last sign).
- Ablation Table 9 has "−BA", "−emb" and "−mem". There is **no "no test-time update" ablation.**

### f) Headline gains
- Abstract: *"outperforms the baselines by up to 80% on the tasks of predicting signs of future links."*
- §5.2.3, 3-class: temporal methods beat SGCN and SiGAT *"by a margin of at least 15.5% in F1wt, at least 28.1% in F1mac."*
- On BTC-OTC 3-class (Table 6): SEMBA F1mac 0.76 vs SiGAT 0.55 / SGCN 0.53, and TGN 0.76.

### Verdict: **NOT SUPPORTED** for the hypothesis as stated
The paper says explicitly that static baselines are fed G(t), the up-to-date signed graph including earlier test events, and the code confirms it. They use the same chronological split and are not frozen on the training prefix. The code does show **other** protocol asymmetries that favour TGN and SEMBA:
- the current test batch, with |weight|, is in their attention graph;
- static GNNs run on zero features and without weights;
- Table 8 is computed after a full test pass, a leak that hits all models.

These could inflate the gap. I inferred this from code and did not measure it.

---

## 2. PolarDSN — Kim, Lee & Kim (CIKM 2024)

### a) Task, data, split
- From the code (`main.py:204-243`): `--task link` (binary existence) or `link_sign` (3-class: neg = 0, pos = 1, non-edge = 2; `eval.py:74-79`).
- Datasets: BTC-Alpha, BTC-OTC, Wiki-RfA, Epinions (project site).
- Split (`main.py:63, 77, 93-94`): `val_time, test_time = np.quantile(ts, [0.70, 0.85])`. This is chronological 70/15/15 by time quantile. It also masks 10% of nodes that appear after `val_time` and removes their training edges (`main.py:70-77`), in the TGAT/CAWN style.
- Settings: transductive (both endpoints seen in train), inductive (at least one endpoint not in the train node set; `main.py:96-100`), and hybrid (the full test set). Site: *"The hybrid setting uses a combination of the test-seen and test-unseen sets."*

### b) Proposed model at test time
- PolarDSN is a CAWN-style temporal-walk model. It has no memory and no parameter updates.
- At test the model switches to `full_ngh_finder` (`main.py:214`), built from **all** edges (train+val+test) **with sign and weight** (`main.py:160-167`). Walks are cut strictly before the query edge. True edges use `nodeedge2idx`, with ties set back to the first edge of the tie group (`graph.py:77-100, 122-126`). Non-edge queries use `bisect_left` on `ts < t` (`sample.py:36-45`). Neighbour signs enter the walk encoder (`module.py:563-575`).
- The co-occurrence edge embedding uses the full adjacency with `ts < t` (`module.py:465-499`).
- **So the model uses earlier test events and their true signs as context.** This is streaming, without parameter updates. `label_l_cut`, the target sign, is passed to `find_k_hop` but not used there (`graph.py:181-218`).
- Trans/ind evaluation re-queries the same causal finder, so it has no reprocessing leak.

### c) Static signed baselines
- Implementation Details page: *"To adapt SNE methods to a dynamic setting, we arranged the learning sequence according to the order in which edges occur, following [42]."* I could not resolve what [42] is without the paper. **[inference]** It is possibly SEMBA.
- The repo has **no baseline code**, and I could not read the paper. Whether SGCN, SiGAT, SDGNN etc. get the test-time graph G(t) or are frozen after training is **not stated in any source I could reach.**

### d) Dynamic unsigned baselines
- Site: *"for DNE methods, we incorporated edge sign as attributes to enable a signed setting."* They get the sign as an edge feature.

### e) Heuristics and ablations
- No heuristics are mentioned on the site. The ablations (EQ2–EQ4) are component ablations. I could not inspect them because the result tables are images.

### f) Headline gains
- Site abstract: *"outperforms 12 state-of-the-art methods, achieving up to 31.6% and 21.1% improvement in macro-F1 for transductive and inductive settings."* Which baseline these are measured against is not visible without the paper.

### Verdict: **CANNOT DETERMINE**
The proposed model is confirmed in code to read test-time history, including signs. Whether the static baselines were refreshed at test time cannot be verified from any reachable primary source. The only statement, "arranged the learning sequence according to the order in which edges occur", is about training order and says nothing about evaluation-time graph updates. For indirect evidence that the frozen variant was used in this protocol family, see the IDP-DSN section.

---

## 3. IDP-DSN — Hou, Huang, Ran, Jia (SIGIR 2026)

### a) Task, data, split
- 3-class {Pos, Neg, NonEdge} (§3). History protocol: *"when predicting at time t, the model may only use interactions observed before t."*
- Datasets: BitcoinAlpha, BitcoinOTC, Wiki-RfA, Epinions, using *"the preprocessed event data released by PolarDSN"* (§5.1.1).
- Split (§5.1.2): *"split by timestamp into training (70%), validation (15%), and testing (15%)"*, plus PolarDSN-style masking of 10% of nodes. Code: `polar_style_split` (`dypolar/data.py:310-353`), which is identical in logic to PolarDSN `main.py`.
- Evaluation negatives are pre-generated at 1:1, *"reuse them across all methods and runs"* (§5.1.2). Hybrid results are in Table 2, Trans/Induc in Table 3.
- Code/paper mismatch: in code, "inductive" means an endpoint is outside the train node set (`data.py:342-348`), not only masked nodes as §5.1.2 says. PolarDSN's code does the same.

### b) Proposed model at test time
- Paper §4: *"For an observed event, prediction is made before memory update, so the current sign is never used as a forward input."*
- Code `eval_epoch` (`dypolar/trainer.py:198-211`): `logits = model(...)`, then `model.update_memory(src[real_mask], dst[real_mask], ts, label[real_mask], weight)`. **Memory is updated with the true sign of each test event after prediction (prequential).** `update_memory` routes by sign into `memory_pos` or `memory_neg` (`model.py:247-282`). The forward pass does not read the target's `sign` or `weight` (`model.py:231-245`).
- The neighbour finder at test is `neighbor_full`, built on train+val+test **with sign and weight** (`main.py:106-118`). Each neighbour feature includes `s_k` and `w_k` (Eq. 7; `model.py:147-149`). The cutoff is causal on the `(t, idx)` key (`data.py:43-56`).
- Memory after val is kept for test. `best_state`, which includes the memory buffers, is loaded, and memory is snapshotted and restored before each of the test, trans and induc passes (`main.py:283-321`), so subsets have no reprocessing leak.
- **Possible tie-handling asymmetry [code + computed; inference about its effect].**
  - In the fixed-negative path, NonEdge queries get `idx = -1` (`main.py:34-39, 60-63`). Their cutoff key `(t, −1)` excludes every event at the same timestamp, while true-edge queries `(t, idx)` include earlier same-timestamp events.
  - [computed] On SNAP BTC-Alpha, which has the same 1,647 unique timestamps as Table 1, **50.0%** of test-window edges have an earlier same-timestamp event at an endpoint. For BTC-OTC the figure is 0.4%. Epinions has 939 timestamps for 841K edges.
  - This gives a possible "Δt = 0 neighbour ⇒ real edge" shortcut for the NonEdge class on Alpha and Epinions.
  - The paper says the pre-generated negatives were used. They are not in the repo, so I cannot confirm that this path produced the tables.

### c) Static signed baselines (SGCN, SiGAT, SDGNN, SigMaNet)
- §5.1.4 says SNE methods *"learn signed representations on static snapshots"* and *"We train SNE baselines by ordering the learning sequence according to the chronological order of edge occurrences ... following PolarDSN [28]."* §5.2: *"SNE methods perform worst because they ignore temporal order and recency."*
- **No statement says whether SNE baselines are refreshed with val/test edges at inference**, and the repo has no baseline code.
- Indirect numeric evidence, Table 3 Macro-F1 Trans / Induc [inference]:
  - SGCN: 0.576/0.263 (Alpha), 0.576/0.313 (OTC), 0.464/0.258 (Wiki).
  - SiGAT: 0.568/0.275, 0.651/0.356, 0.501/0.259.
  - SDGNN: 0.579/0.375, 0.581/0.366, 0.491/0.278.
  - Inductive scores for static methods sit near the floor of a 3-class Macro-F1. Inductive nodes have no training edges, so frozen node-ID embeddings for them would be untrained, which fits these numbers.
  - By contrast, in SEMBA's harness, where SGCN is fed G(t), SGCN reached inductive F1mac 0.57 (WikiRfA) and 0.76 (Epinions) and beat SEMBA on Epinions.
  - This pattern is **consistent with** frozen, train-only static baselines. It does not prove it.

### d) Dynamic unsigned baselines
- §5.1.4: DNE (TGAT, TGN, CAW, PINT, GraphMixer, DyFormer, TIGER) are *"adapted to signed graphs by treating edge polarity/weight as edge attributes."* They get the sign. **[inference]** If they run in standard TGL style, they are streaming too. No code to confirm.

### e) Heuristics and ablations
- No heuristic baselines among the 13 methods (Table 2).
- Ablation Table 4 / Fig. 3 has "w/o Dynamic" (static only). It drops inductive Macro-F1 by 41.7–66.7% and lands near SNE levels, e.g. Wiki Induc 0.3002. That variant still uses the causal neighbour context? The text says it "keeps the static representation only". **I found no ablation that keeps the dynamic architecture but turns off test-time memory and neighbour updates**, and the code has no flag for ablations.

### f) Headline gains
- Abstract: *"relative Macro-F1 gains of 16.8/23.4%, 16.9/24%, 30.1/25.5%, and 18.7/28.9% in the transductive/inductive settings."*
- §5.2: Hybrid *"IDP-DSN improves Macro-F1 over PolarDSN by +22.4% to +27.3%."* Example: Alpha 0.8475 vs 0.6922.
- Gains over SNE are much larger: Alpha Hybrid M-F1 0.8475 vs SDGNN 0.4081 (Table 2).

### Verdict: **PARTLY SUPPORTED (indirect) / CANNOT DETERMINE (direct)**
- The proposed model is confirmed prequential: it updates memory with true test signs and reads signed test history through `neighbor_full`.
- Nothing in the paper says SNE baselines receive test-time edges. The text only calls them "static snapshot" methods trained in chronological order. Their collapse on inductive edges matches a frozen, train-only protocol.
- The **headline gains are measured against PolarDSN**, which is itself streaming, as its code shows. So the asymmetry hypothesis does **not** explain the reported +16–30% headline numbers. It may explain the much larger gap to SGCN, SiGAT, SDGNN and SigMaNet.
- A separate, code-level concern: same-timestamp handling for fixed NonEdge negatives may give true edges a recency cue on BTC-Alpha and Epinions. Not verified by execution.

---

## Cross-paper summary

| | Proposed model reads test history with signs? | Static baselines get the test-time graph? | Same split? | Headline gain measured against | Verdict |
|---|---|---|---|---|---|
| SEMBA | Yes (memory `update_state` in `test()`) | **Yes**: paper §5.1.4 and code `model_wrapper.py:183` (G(t)) | Yes (chronological 70/15/15) | SGCN/SiGAT (static, streaming) and TGN | NOT SUPPORTED as stated. Other asymmetries: in-batch target edges with \|w\| in the TGN/SEMBA graph; zero node features; Table 8 re-pass leak |
| PolarDSN | Yes (full causal neighbour finder with signs) | Unknown (paper unreachable; no baseline code) | Same chronological split for PolarDSN; unknown for baselines | "12 methods", up to 31.6% / 21.1% | CANNOT DETERMINE |
| IDP-DSN | Yes (prequential memory and `neighbor_full`) | Not stated; inductive SNE numbers look frozen | Same split and negatives claimed for all | PolarDSN (+22–27%), which is streaming | PARTLY SUPPORTED for the SNE gap only; headline gain not explained by the hypothesis |

**Main takeaway.**
- SEMBA, the source of the "dynamic-signed vs static-signed" framing, explicitly feeds static baselines the up-to-date graph. So "frozen static baselines" is not the explanation there.
- The SEMBA code's own inconsistencies (in-batch target edges for memory models, zero features) are a more likely source of its gaps. This is inferred from code and should be checked by running it.
- PolarDSN and IDP-DSN followed with "static snapshot" SNE baselines whose test-time treatment is undocumented, and IDP-DSN's inductive SNE scores fit a frozen protocol.
- None of the three papers has a simple streaming heuristic baseline, or an ablation with test-time updates turned off.
- For our paper, two strong points are well supported:
  - a fair comparison needs static baselines refit or re-propagated on the up-to-date history;
  - streaming heuristics belong in the comparison.

  SEMBA's sign AUROC (0.83 OTC / 0.76 Alpha) is at or below our simple streaming model (0.84–0.91), and about the same as |rating| alone (0.85 / 0.77).


---

## Addendum (December 2026): full texts of PolarDSN and SignDyG

### SignDyG
Wu, L., Wang, Y., Guo, K. *SignDyG: Balance-theoretic evidence encoding for continuous-time dynamic signed graph prediction*. Neurocomputing 712 (2027) 135594. DOI 10.1016/j.neucom.2026.135594. Read in full text.

- **Protocol (Section 4.1, "Reproducibility").** "Data is partitioned chronologically by timestamp into 70%/15%/15% (train/validation/test)". "Static baselines (GCN, SGCN, SiGAT) operate on the aggregated signed graph". The paper does not say whether this aggregated graph includes earlier test events. "SEMBA uses its published implementation". Three seeds; baselines at released default parameters; SignDyG tuned by grid search.
- **Datasets.** The Bitcoin graphs are evaluated on their full streams, with 3,618 (Alpha) and 5,339 (OTC) test edges (Table 3). These are exactly the test sizes of our 70/15/15 split, so **sign-prediction AUC on Bitcoin is directly comparable** with `results/stream/summary.md`. WikiRfA and Reddit use only the last 20,000 interactions, so those are not comparable.
- **Sign AUC (Table 4a), Alpha / OTC:**

| Model | Alpha | OTC |
|---|---|---|
| SGCN | 0.565 | 0.692 |
| SiGAT | 0.522 | 0.714 |
| TGN | 0.560 | 0.698 |
| SEMBA | 0.512 | 0.706 |
| DyGFormer | 0.792 | 0.878 |
| FreeDyG | 0.757 | 0.875 |
| TiDFormer | 0.795 | 0.881 |
| SignDyG | 0.811 | 0.896 |

  - Our numbers on the same split, seed 0, streaming state:
    - STEM-const 0.839 / 0.910, STEM-full 0.864 / 0.919;
    - leskovec-refit 0.799 / 0.824;
    - OptRep heuristic 0.684 / 0.840.
  - A six-feature logistic model with physically interpretable features matches or exceeds every model in that table on both Bitcoin datasets.
  - Caveats: our results are one seed so far; we batch same-timestamp events, which is conservative for us; AUC does not depend on the threshold.
- **SEMBA re-run by a third party.** SEMBA's sign AUC in SignDyG (0.512 / 0.706) is far below the numbers SEMBA reports for itself (about 0.76 / 0.83). SignDyG says it used the published implementation. The cause is not stated. The same-batch |rating| path in SEMBA's code (see above) is one candidate. This is not verified.
- No heuristic baselines and no ablation without test-time history. The null-model analysis (Table 1) is about balance rates, not about prediction.

### PolarDSN
Kim, Lee & Kim, CIKM 2024, DOI 10.1145/3627673.3679654. Read in full text.

- **Section 5.1:** "We split the edges ... into training (70%), validation (15%), and test (15%) sets based on the timestamp order". "For each set, we randomly sample an equal number of non-existent edges". Transductive, inductive and hybrid settings. Five seeds.
- **Static baselines (SGCN, SIGAT, SDGNN, SigMaNet):** "To adapt SNE methods to a dynamic setting, we arranged the learning sequence according to the order in which edges occur." Dynamic unsigned baselines get "edge sign as attributes". Details are deferred to an online appendix, which only repeats this sentence. The full text therefore **still does not say whether static baselines see earlier test edges at inference**. Verdict stays CANNOT DETERMINE.
- **PolarDSN features.** Its temporal-walk features include the weights of historical edges, which are signed ratings on Bitcoin (Section 4, weight feature). This is causal as long as only past edges are walked, which the code audit above confirms.
- No heuristic baselines and no ablation without test-time history.
