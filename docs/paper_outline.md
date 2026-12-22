# Paper outline

Status: draft for the author's approval (22 December 2026). It supersedes sections 1 and 4 of `docs/paper_plan.md`. All numbers come from `results/stream/` and `results/cuts/`; values are test AUC on the `all` subset unless stated otherwise.

## Tóm tắt

- **Luận điểm chính:** trong dự đoán dấu liên kết động, phần lớn khoảng cách "mô hình động hơn mô hình tĩnh" đến từ việc trạng thái có được cập nhật trong lúc test hay không. Khi mọi mô hình cùng được cập nhật đúng cách, một mô hình logistic trên các đặc trưng cân bằng, địa vị và lò xo (STEM-full) ngang hoặc hơn các mạng sâu.
- **Đóng góp chính:** soi lại cách đánh giá. STEM là mô hình đi kèm.
- **Bỏ khỏi bài:** câu chuyện "nhiệt độ" và "mạng nguội dần". Thí nghiệm kiểm chứng trên dữ liệu tổng hợp không đạt.
- **Ngoại lệ phải nói thẳng:** trên Reddit, mô hình tĩnh gần như không tụt (0,737 so với 0,764 khi refit). Trên OTC, STEM-full không hơn TGN một cách có ý nghĩa.
- **Thí nghiệm còn thiếu quan trọng nhất:** chạy TGN và DyGFormer ở chế độ đóng băng trạng thái (mục 7, E1).

## 1. Configuration (assumed, to be confirmed)

| Item | Value |
|---|---|
| Type | Empirical paper: evaluation study plus a compact model (IMRaD variant) |
| Target | Journal, first choice ACM TKDD; alternatives Knowledge-Based Systems and Information Sciences. Venue requirements have not been checked. |
| Language, length | English, about 9,000 words without references |
| Author | Quang-Vinh Dang, British University Vietnam |

**Title options**

1. *Fresh State or Better Models? Re-evaluating Link-Sign Prediction in Dynamic Signed Directed Networks* (recommended)
2. *How Much Do Dynamic Signed Graph Networks Gain? A Streaming Evaluation with Simple and Interpretable Baselines*

The earlier title ("Balance, Status and Springs: A Physics-Grounded Energy Model and a Predictability Audit...") puts the model first and suggests physics claims that the results do not support.

## 2. Research questions and claims

| RQ | Question | Claim the data support | Evidence |
|---|---|---|---|
| RQ1 | How much performance comes from keeping the state up to date during the test period? | On three of four datasets, most of it. Reddit is an exception. | Table 3 |
| RQ2 | How close do streaming heuristics and a refitted classical model come to deep models? | Close in some cases, far in others. They exceed the published dynamic signed models we ran on several datasets, but not TGN or DyGFormer everywhere. | Table 4 |
| RQ3 | Do published results hold when the authors' code runs under one causal protocol? | SEMBA, PolarDSN and IDP-DSN fall well below a correctly streamed TGN. SignDyG's advantage over DyGFormer does not reproduce in our re-implementation. | Tables 4, 5 |
| RQ4 | Is a compact, interpretable model enough? | STEM-full matches or exceeds every deep model tested. The margin is small, and not significant everywhere. | Tables 4, 6; Fig. 3 |

**Contributions, as they would appear in the introduction**

1. A causal streaming protocol for sign prediction that separates the effect of fresh state from the effect of the model, by evaluating the same models with streaming and frozen state and by refitting static baselines.
2. A code and paper audit of SEMBA, PolarDSN, IDP-DSN and SignDyG, with the effect of SEMBA's same-batch leak measured.
3. A comparison of heuristics, classical models, two general temporal GNNs and four dynamic signed models on four datasets, with paired tests and several chronological cuts.
4. STEM, a compact model whose features come from balance, status and signed spring dynamics, with open code.

## 3. Section-by-section outline

### Abstract (about 200 words)
Problem; the confound between model and state freshness; protocol and scope; three numeric findings (freshness, published models, STEM); the implication for future evaluations.

### 1. Introduction (about 1,000 words)
- 1.1 Signed directed networks and why the sign of a new edge matters (trust, votes, hostility).
- 1.2 The confound: a streaming model sees the test history, while a static baseline may not. The reported gain then mixes two effects.
- 1.3 Opening example: the same Leskovec-style classifier on Bitcoin-Alpha scores 0.472 when frozen after training and 0.799 when refitted over time.
- 1.4 Research questions and contributions.
- **Sources:** Leskovec et al. 2010a, 2010b; Kumar et al. 2016; Dang & Ignat 2018; SEMBA; PolarDSN; IDP-DSN; SignDyG.
- **Leads to section 2:** what earlier work compared, and under which conditions.

### 2. Related work (about 1,300 words)
- 2.1 Balance and status theory for sign prediction.
- 2.2 Static signed embeddings and signed GNNs (SGCN, SiGAT, SDGNN).
- 2.3 Dynamic models: unsigned (TGN, DyGFormer) and signed (Dang & Ignat 2018, SEMBA, PolarDSN, IDP-DSN, SignDyG).
- 2.4 Evaluation studies for unsigned temporal graphs (Poursafaei et al. 2022, TGB, Lampert et al. 2026, Qarkaxhija & Scholtes 2026). To our knowledge no comparable study exists for signed prediction. The search behind this statement is described in `docs/literature_review_2026.md`; repeat it in Scopus or Web of Science before submission.
- **Leads to section 3:** the gap is one of protocol, so the protocol comes before the models.

### 3. Problem and evaluation protocol (about 1,300 words)
- 3.1 Task: the sign of an edge u→v known to appear at time t (two classes).
- 3.2 Causality rules: only strictly earlier events, same-timestamp events processed together, state updated after scoring, past sign as the only edge input.
- 3.3 State regimes: *streaming*, *frozen* and *refit* (20 chunks over validation and test).
- 3.4 Chronological 70/15/15 split; `all` and `inductive` subsets; additional cuts at 0.5, 0.6, 0.7 and 0.8.
- 3.5 Datasets (Table 1), including the shift in the share of negative edges.
- 3.6 Metrics (AUC as primary; macro-F1, F1 of the negative class, Brier score) and tests (paired bootstrap, DeLong with Holm correction, Friedman).
- **Leads to section 4:** the protocol is then used to read the published ones.

### 4. Audit of published protocols (about 1,200 words)
- 4.1 What each paper and its code let the models see (Table 2).
- 4.2 SEMBA: the current batch, with |rating| as weight, enters the attention graph before that batch is scored. |rating| alone predicts the sign with AUC 0.852 on OTC and 0.773 on Alpha.
- 4.3 PolarDSN and IDP-DSN: tie handling, numerical and seeding issues; the treatment of static baselines at test time is not documented.
- 4.4 SignDyG: code not released; what we re-implemented and assumed.
- 4.5 What the audit does **not** show. SEMBA does stream its static baselines, so frozen baselines do not explain its gains. IDP-DSN's headline gain is over PolarDSN, which also streams.
- **Tone:** report issues as facts with file and line, credit the authors for releasing code, and contact them before submission.
- **Leads to section 5:** a fair comparison also needs strong simple models.

### 5. Models (about 1,300 words)
- 5.1 Streaming heuristics (OptRep, decayed balance and status, signed EdgeBank) and refitted classical models.
- 5.2 STEM: node state (spring position, status potential, decayed counters), online updates, logit as a sum of terms. STEM-const (6 terms), STEM-full (all causal features), STEM-N (residual MLP).
- 5.3 Deep baselines: TGN, DyGFormer, SignDyG re-implementation, and the authors' code of SEMBA, PolarDSN and IDP-DSN, with every adapter change listed.
- 5.4 Training, model selection, seeds and hardware.
- **Leads to section 6:** results follow the order of the RQs.

### 6. Results (about 1,700 words)
- 6.1 **RQ1, freshness.** Leskovec static → refit: Alpha 0.472 → 0.799, OTC 0.644 → 0.824, Wiki-RfA 0.549 → 0.682, Reddit 0.737 → 0.764. STEM-const streaming → frozen: 0.846 → 0.538, 0.910 → 0.666, 0.898 → 0.539; Reddit not run frozen.
- 6.2 **RQ2, simple baselines.** OptRep reaches 0.840 on OTC and 0.879 on Wiki-RfA (TGN 0.909 and 0.892), but only 0.684 on Alpha and 0.685 on Reddit. Leskovec-refit reaches 0.799 on Alpha and 0.764 on Reddit (TGN 0.815 and 0.770).
- 6.3 **RQ3, published models.**
  - PolarDSN 0.642 / 0.845, SEMBA 0.679 / 0.783, IDP-DSN 0.532 / 0.718 on Alpha / OTC, against TGN 0.815 / 0.909.
  - SEMBA leak: for weights trained with the original pipeline, scoring before the update costs 0.07 on Alpha and 0.05 on OTC. A clean retraining (0.679 / 0.783) recovers most or all of the original score (0.693 / 0.781), so the leak does not explain SEMBA's rank.
  - SignDyG re-implementation 0.822 / 0.906, against DyGFormer 0.821 / 0.907.
- 6.4 **RQ4, STEM.** STEM-full 0.865 / 0.919 / 0.902 / 0.780 (Alpha / OTC / Wiki-RfA / Reddit).
  - It is significantly better than all three of TGN, DyGFormer and the SignDyG re-implementation on Alpha and Wiki-RfA, than TGN and DyGFormer on Reddit, and than none of the three on OTC.
  - Across 16 cuts it beats the best non-STEM CPU model in 14.
- 6.5 **Robustness.** Inductive subset, calibration (Brier score), several cuts, and compute time.
- **Leads to section 7:** why simple state goes this far, and what follows for evaluation.

### 7. Discussion (about 1,000 words)
- 7.1 Why fresh node state matters: many test edges involve nodes unseen in training, and the share of negative edges shifts (Alpha 4.3% in train, 15.3% in test).
- 7.2 Why Reddit differs: the negative share is stable (7.4% and 6.8%), and the static model already does well. This is an interpretation, not a tested cause.
- 7.3 What the STEM terms say about each network, without causal claims.
- 7.4 Recommendations: report streaming and frozen results; refit static baselines; include OptRep and a refitted classical model; state what is visible at test time; use several cuts; report inductive results.
- 7.5 Limitations (section 6 of this file).

### 8. Conclusion (about 200 words)
Answer the four RQs in order. No new results.

### Back matter
Data and code availability, ethics, author contributions (CRediT), conflicts of interest, funding, and any declaration that the venue requires.

## 4. Tables and figures

| Item | Content | Source | State |
|---|---|---|---|
| Table 1 | Dataset statistics: events, nodes, negative share in train / val / test | `lsp/data.py` | numbers below |
| Table 2 | Protocol audit of four papers | `docs/protocol_audit.md` | ready to condense |
| Table 3 | Streaming, frozen and refit AUC | `results/stream/summary.md` | Reddit frozen and deep frozen missing |
| Table 4 | Main comparison on four datasets | `results/stream/summary.md` | ready |
| Table 5 | SEMBA with and without the leak | `results/stream/summary.md` | ready |
| Table 6 | Paired tests against STEM-full | `results/stream/stats.md` | ready |
| Fig. 1 | What each regime sees at test time (timeline diagram) | new | to draw |
| Fig. 2 | Static, refit and streaming AUC per dataset | Table 3 | to draw |
| Fig. 3 | Critical-difference diagram over 16 cuts | `results/cuts/cd_cuts.png` | ready, restyle |
| Fig. 4 | AUC against training time | logs | to build; mixed hardware must be stated |

Table 1 values (negative share computed by row position at 70 / 15 / 15):

| Dataset | Events | Nodes | Negative share, all | Train / val / test |
|---|---|---|---|---|
| Bitcoin-Alpha | 24,186 | 3,783 | 6.4% | 4.3 / 6.8 / 15.3% |
| Bitcoin-OTC | 35,592 | 5,881 | 10.0% | 6.4 / 22.8 / 14.1% |
| Wiki-RfA | 177,179 | 11,016 | 22.2% | 21.2 / 26.1 / 22.8% |
| Reddit (body) | 286,561 | 35,776 | 7.4% | 7.4 / 7.9 / 6.8% |

## 5. Claims to avoid

| Do not write | Reason |
|---|---|
| "STEM is state of the art" or "best on every dataset" | On OTC it ties with TGN, DyGFormer and SignDyG-reimpl. On Reddit the difference from SignDyG-reimpl is not significant (p = 0.10, 1 seed). |
| "Networks cool toward balance", or any reading of T(t) | The synthetic control with constant β also shows a trend (Spearman −0.83). Time-varying β wins in only 5 of 16 cuts. |
| "Frozen baselines explain the published gains" | SEMBA streams its static baselines. For PolarDSN and IDP-DSN it is unknown. |
| "The leak explains SEMBA's results" | Clean retraining scores about the same as the original pipeline. |
| "Static models always collapse" | They do not on Reddit. |
| "SignDyG does not work" | We tested our re-implementation, not the authors' code. |
| "Deep models also depend on fresh state" | Not tested yet (E1). |

## 6. Limitations to state in the paper

- Two-class task only. PolarDSN and IDP-DSN were designed for three classes (positive, negative, no edge), so our setting may put them at a disadvantage.
- Seeds are uneven: 10 for CPU models and for TGN on Bitcoin, 1 to 3 for the other deep and external runs, 1 for all deep models on Reddit.
- The several-cuts analysis covers CPU models only, with one seed.
- PolarDSN and IDP-DSN were not run on Wiki-RfA or Reddit because of cost.
- PolarDSN seed 1 on OTC was resumed from checkpoints. The authors' patience of 5 may stop some seeds early.
- External models use their authors' hyperparameters, without tuning for this task.
- Four datasets; no timestamped Epinions, because the origin of its timestamps could not be confirmed.

## 7. Missing work, by priority

| # | Work | Why it matters | Needed before submission? |
|---|---|---|---|
| E1 | TGN and DyGFormer with frozen state on Alpha, OTC and Wiki-RfA | RQ1 currently rests on STEM and classical models only. A reviewer will ask whether deep models depend on freshness too. | Yes |
| E2 | STEM and heuristics with frozen state on Reddit | Fills the hole in Table 3 on the one dataset that behaves differently | Yes |
| E3 | Feature-group ablation of STEM-full (balance, status, spring, node fields) | A model section without an ablation will be questioned | Yes |
| E4 | Two more seeds for TGN, DyGFormer and SignDyG-reimpl on Reddit | One seed cannot support a comparison | Strongly advised |
| E5 | Three-class task on Bitcoin | Answers the objection that PolarDSN and IDP-DSN are run outside their task | Advised |
| E6 | TGN on the additional cuts for Bitcoin | Extends the 14 of 16 result to a deep model | Optional |
| E7 | DySDGNN baseline | Needs the paper's full text | Optional |

## 8. Evidence map

| Section | Sources | Evidence |
|---|---|---|
| 1 | Leskovec 2010a/b, Kumar 2016, Dang & Ignat 2018 | Motivation, starting point |
| 2 | `docs/literature_review_2026.md` sections 2 to 5 | Prior work and gap |
| 3 | Poursafaei 2022, Lampert 2026, `lsp/run_stream.py`, `tests/test_stream.py` | Protocol design, causality tests |
| 4 | `docs/protocol_audit.md` | Paper text and code lines |
| 5 | Antal 2005, Marvel 2011, De Bacco 2018, `lsp/stem.py`, `lsp/ext/` | Model basis, adapters |
| 6 | `results/stream/`, `results/cuts/` | All results |
| 7 | Sections 4 and 6 | Interpretation |

References must be checked by DOI before drafting. De Bacco et al. 2018 is not yet in the review's verified list.

## 9. Word budget

| Section | Words |
|---|---|
| 1 Introduction | 1,000 |
| 2 Related work | 1,300 |
| 3 Protocol | 1,300 |
| 4 Audit | 1,200 |
| 5 Models | 1,300 |
| 6 Results | 1,700 |
| 7 Discussion | 1,000 |
| 8 Conclusion | 200 |
| **Total** | **9,000** |

Review criteria: `criteria_binding_unavailable`. No venue has been confirmed, so this outline does not claim to meet any venue's criteria.
