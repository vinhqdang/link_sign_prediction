# Paper plan: signed temporal energy model for link-sign prediction

Outline: `docs/paper_outline.md` (December 2026), which supersedes sections 1 and 4 below.

Working title: **"Balance, Status and Springs: A Physics-Grounded Energy Model and a Predictability Audit for Link-Sign Prediction in Dynamic Signed Directed Networks"**

Author: Quang-Vinh Dang (British University Vietnam)

## Tóm tắt

- Paper này kết hợp cả 3 hướng từ `literature_review_2026.md`. C2 là khung đánh giá và đo mức độ dự đoán được. C1 cùng C3 hợp lại thành **một** mô hình năng lượng duy nhất, gọi là STEM.
- STEM cho mỗi node hai trạng thái thay đổi theo thời gian: một **vị trí lò xo** x_i(t), kế thừa ý tưởng "khoảng cách embedding có dấu" của bài 2018, và một **thế địa vị** s_i(t) theo kiểu SpringRank. Cả hai được cập nhật trực tuyến khi có sự kiện mới, mỗi cạnh tốn O(d).
- Xác suất dấu tính theo phân phối Boltzmann. Năng lượng gồm các số hạng cân bằng (tam giác có dấu, có suy giảm theo thời gian), địa vị, khoảng cách lò xo, tương hỗ và trường của node. Mô hình có thêm **nhiệt độ hiệu dụng T(t)** thay đổi theo thời gian. Các hệ số coupling J cho biết ở mỗi giai đoạn, balance hay status chi phối mạng.
- Các câu hỏi nghiên cứu:
  - Mạng có "nguội dần" về trạng thái cân bằng không?
  - Các heuristic đơn giản giải thích được bao nhiêu phần kết quả mà các GNN động báo cáo?
  - Mức độ dự đoán được của dấu cạnh có tương quan với mức cân bằng của mạng không?
- Paper không bắt buộc nhắm Physica A. Các venue phù hợp gồm IEEE TCSS, Knowledge-Based Systems, Information Sciences, ACM TKDD (tạp chí) và CIKM, WSDM, ASONAM (hội nghị). Physica A vẫn là lựa chọn tốt nếu nhấn mạnh phần vật lý.

## 0. Findings so far (December 2026)

Detailed numbers: `results/stream/summary.md`. Audit of published protocols: `docs/protocol_audit.md`.

1. **Freshness explains most of the streaming gain.** Under the streaming (prequential) protocol, STEM-const reaches test AUC 0.839 / 0.910 / 0.898 on Bitcoin-Alpha / Bitcoin-OTC / Wiki-RfA. Static baselines frozen at the end of training drop to 0.46-0.65 under temporal drift. When the causal state stops being updated during test, STEM itself falls to 0.54 / 0.67. A Leskovec model refit before each of 20 test chunks reaches 0.799 / 0.824 / 0.682.
2. **What is left as STEM's own advantage over a fairly updated baseline:** about +0.04 on Alpha, +0.09 on OTC, +0.22 on Wiki-RfA. Simple streaming heuristics come close: OptRep (optimism of u + reputation of v) gets 0.84 on OTC and 0.88 on Wiki-RfA, and DecayedStatus gets 0.87 on Wiki-RfA.
3. **Published protocols.**
   - SEMBA (CIKM'23) does stream its static baselines on G(t).
   - In SEMBA's code, the TGN and SEMBA models add the current batch's edges, with |rating| as edge feature, to the attention graph before scoring that batch (`model_wrapper.py`, `update_memory` before `mem2emb`). On the SNAP Bitcoin data, -|rating| alone predicts the sign with AUC 0.852 (OTC) and 0.773 (Alpha), close to SEMBA's reported sign AUROC (0.83 / 0.76). This was checked in the code and the data; its effect on the trained model has not been measured.
   - PolarDSN: the paper text was unreachable, so its protocol cannot be determined.
   - IDP-DSN (SIGIR'26): the static baselines collapse on inductive edges, which is consistent with frozen embeddings (inference). Its headline gain is over PolarDSN, which itself streams.
   - None of the three papers has simple heuristic baselines or an ablation without test-time updates.
   - **SignDyG (Neurocomputing 2027)** uses the same 70/15/15 chronological split on the full Bitcoin streams, with the same test sizes (3,618 / 5,339), so its sign AUC is directly comparable with ours. Its reported sign AUC is SignDyG 0.811 / 0.896 and TiDFormer 0.795 / 0.881 (Alpha / OTC). Our STEM-const gets 0.839 / 0.910 and STEM-full 0.864 / 0.919 (seed 0; 10-seed means 0.846 / 0.910 and 0.865 / 0.919). SignDyG's re-run of SEMBA gives only 0.512 / 0.706, against SEMBA's self-reported ~0.76 / 0.83.
   - PolarDSN's full text does not specify whether static baselines see test-time edges.
4. **Temperature claim not supported yet.** On the synthetic generator, learned beta(t) correlates with the true rising beta (Spearman 0.76), but a constant-beta control also shows a monotone trend (Spearman -0.83). So the learned temperature conflates temperature with how reliable the feature estimates are as the graph densifies. Before any "cooling" claim, beta(t) needs a redesign: for example, feature-reliability normalisation, or an estimate of temperature from the residual dispersion with features fitted per window.

5. **10 seeds (seeds 0-9, `results/stream/stats.md`).**
   - Streaming test AUC, mean ± std:
     - STEM-const 0.846±0.004 / 0.910±0.000 / 0.898±0.000 / 0.739±0.002 (Alpha / OTC / Wiki-RfA / Reddit-body).
     - STEM-full 0.865 / 0.919 / 0.902 / 0.780.
     - STEM-N 0.860 / 0.918 / 0.906 / 0.785.
   - Against STEM-const, STEM-N and STEM-full are significantly better on OTC, Wiki-RfA and Reddit (paired bootstrap, DeLong with Holm correction, p ≤ 0.002). On Alpha only STEM-N is significant (p = 0.003); STEM-full has p = 0.119.
   - STEM (time-varying beta) ties with STEM-const (|Δ| ≤ 0.002).
   - STEM-const beats every baseline on every dataset (p < 0.001), except leskovec-refit on Reddit, which is +0.011 ahead.
   - Friedman over 4 datasets: p < 0.001. The Nemenyi CD of 11.5 ranks is too wide to separate models.
   - Caveat: the chronological split is fixed, so seeds only vary the stochastic parts (embeddings, MLP, SGCN). The heuristic and Leskovec baselines are deterministic. Real variance needs several chronological cuts (`lsp.splits.chronological_cuts`).
   - In frozen state the STEM family drops to 0.54 / 0.67 / 0.54, and status-refit leads on Alpha (0.653).

6. **DyGFormer and TGN re-run under our protocol (`lsp/dyg_sign.py`, Colab L4).**
   - Setup:
     - same split and test events;
     - neighbours strictly before query time;
     - edge feature = past sign only;
     - DyGLib defaults (lr 1e-4, batch 200, 100 epochs, patience 20 on val AUC).
   - Seeds: TGN 10, DyGFormer 3, because DyGFormer is still improving near epoch 100 and takes about 1 h per seed.
   - Test AUC (all), Alpha / OTC:
     - TGN 0.815±0.004 / 0.909±0.003;
     - DyGFormer 0.821±0.006 / 0.907±0.003;
     - STEM-const 0.846 / 0.910;
     - STEM-full 0.865 / 0.919.
   - On Alpha both deep models are significantly below STEM-const and STEM-full (ΔAUC −0.027 to −0.044, Holm DeLong p ≤ 0.0005).
   - On OTC all four are within 0.01: no DeLong difference is significant, and every bootstrap CI covers 0, except DyGFormer vs STEM-full (−0.009, CI upper bound about 0).
   - Our DyGFormer is above both SignDyG's reported DyGFormer (0.792 / 0.878) and SignDyG itself (0.811 / 0.896).
   - Reading: a correctly streamed DyGFormer/TGN is a strong baseline, and the published gaps over it are smaller than reported. STEM matches it on OTC and beats it on Alpha, with far less compute. SignDyG itself could not be re-run because its code is not public.

7. **SignDyG re-implemented and Wiki-RfA deep baselines.**
   - SignDyG's authors did not release code. `lsp/signdyg.py` re-implements it from the paper, with the open choices marked as assumptions.
   - The re-implementation reproduces the paper's own Bitcoin numbers or slightly exceeds them: 0.822 / 0.906 (3 seeds), against the reported 0.811 / 0.896.
   - It does not beat a correctly run DyGFormer (0.821 / 0.907) or TGN (0.815 / 0.909).
   - Wiki-RfA, full stream, 1 seed each: TGN 0.892, DyGFormer 0.887, SignDyG-reimpl 0.886. STEM-const 0.898, STEM-full 0.902, STEM-N 0.906.
   - All three deep models are significantly below STEM-const on Wiki-RfA (ΔAUC −0.006 to −0.012, Holm DeLong p < 0.001).
   - Summary across the three datasets:
     - STEM-full and STEM-N are best on Alpha and Wiki-RfA.
     - On OTC all models are within 0.01 of each other, with no significant difference.
   - The pos_weight plus balanced-sampler setup in the paper double-corrects class imbalance. Its Brier score is about 0.7, against 0.26 without pos_weight, and dropping pos_weight raises Alpha AUC to 0.834 (1 seed).

8. **Authors' code of SEMBA, IDP-DSN and PolarDSN, more seeds, Reddit, and several cuts (`lsp/ext/`, `lsp/cuts.py`).**
   - Wiki-RfA, 3 seeds each: TGN 0.892, DyGFormer 0.887, SignDyG-reimpl 0.887. All are below STEM-full by 0.008 to 0.014 (Holm DeLong p < 0.001).
   - Reddit, 1 seed each: SignDyG-reimpl 0.777, TGN 0.770, DyGFormer 0.769, SEMBA 0.732. STEM-N 0.785 and STEM-full 0.780. TGN and DyGFormer are significantly below STEM-full; SignDyG-reimpl is not (p = 0.10).
   - SEMBA, authors' code. The leaky original pipeline gets 0.693 / 0.781 on Alpha / OTC. The same pipeline scored before its update gets 0.621 / 0.734, so the leak is worth +0.07 / +0.05 AUC. The clean adapter (±1 weights, no leak) gets 0.679 / 0.783 / 0.757 / 0.732 on Alpha / OTC / Wiki / Reddit. That is 0.12 to 0.17 below STEM-full on Bitcoin and Wiki, and 0.05 below it on Reddit.
   - IDP-DSN, authors' code and objective: 0.532 on Alpha (3 seeds) and 0.718 on OTC (1 seed). Its code also had a float32 walk-time bug that gave NaN on OTC, fixed by clamping.
   - PolarDSN, authors' code: 0.642 on Alpha and 0.845 on OTC (3 seeds each). On OTC it is the best external baseline, but 0.074 below STEM-full (Holm DeLong p < 0.001) and 0.064 below TGN.
     - Per seed on OTC (best val / test / best epoch): 0.922 / 0.845 / 27, 0.935 / 0.853 / 49, 0.916 / 0.838 / 23. Seed 1 trained about twice as long and gained 0.008 to 0.015 on test, so the authors' patience of 5 may stop some seeds early. The gap to STEM-full is much larger than this effect.
   - Both reach a val AUC of about 0.78 on Alpha and lose 0.14 to 0.25 on test. PolarDSN on OTC loses 0.08. The gains reported in their papers may depend on their splits; under a chronological split, per-node state ages over the test period. This is a point for the audit (C2).
   - Friedman over the four datasets (20 models present everywhere): STEM-full and STEM-N tie at rank 1.5, then STEM-const 4.25, then TGN, SignDyG-reimpl and DyGFormer at 5.0 to 5.75. With N = 4 blocks the Nemenyi CD is 14.8, so only the gap to the weak baselines is significant.
   - Several cuts: train fractions 0.5 / 0.6 / 0.7 / 0.8, CPU models, seed 0, 16 blocks. Friedman χ² = 195.9 with CD 5.77. STEM-N ranks 1.56 and STEM-full 1.81. STEM-full beats STEM-const in 15 of 16 cuts and the best non-STEM model in 14 of 16 (Holm DeLong). The time-varying β adds nothing (5 of 16).
   - Compute limits:
     - Seed counts are 1 to 3 for the deep and external baselines.
     - PolarDSN and IDP-DSN were not run on Wiki-RfA or Reddit: about 1 to 23 h per seed even on Bitcoin, on one shared Colab GPU.
     - PolarDSN seed 1 on OTC was resumed from end-of-epoch checkpoints after lost runtimes, with re-seeded random streams.

**Consequence for the paper:** lead with the evaluation audit (C2): freshness, heuristics, refit baselines and protocol leaks. Present STEM as a compact, interpretable model with a modest, honestly measured advantage. Next steps: more seeds for Reddit and the external baselines if GPU time allows.

## 1. Contributions

1. **STEM (Signed Temporal Energy Model).** A continuous-time model for directed signed networks that predicts the sign of a new edge u→v at time t from a Boltzmann distribution over σ ∈ {+1, −1}. It unifies:
   - *balance* (time-decayed signed triad evidence; Heider; Antal et al. 2005; Marvel et al. 2011);
   - *status* (signed SpringRank potentials; De Bacco et al. 2018; Leskovec et al. 2010);
   - *signed spring embedding dynamics*, the continuous-time successor of the 2018 per-node distance series (Dang & Ignat 2018);
   - *reciprocity and node fields* (optimism of u, reputation of v);
   - a learnable *effective temperature* T(t).
2. **A predictability audit (C2).**
   - A unified protocol for sign prediction with two tasks: 2-class and 3-class (+/−/no-edge).
   - A family of parameter-light temporal signed heuristics, for example a signed EdgeBank.
   - Evidence of how much of the gains reported for SOTA dynamic signed GNNs these heuristics explain.
3. **Physics diagnostics.** Time series of the fitted couplings J_b(t) and J_s(t), the temperature T(t), the frustration index and the balance degree under null models, together with per-window prediction error. These tell whether and when networks cool toward balance, and when status dominates.
4. **Open, reproducible benchmark code.** This repository: causal feature engine, split indices, and dataset preprocessing notes, including the provenance of the timestamps.

## 2. The model (STEM)

### 2.1 State

The model reads a stream of events (u, v, σ, t). Each node i keeps:
- a spring position x_i(t) ∈ R^d (d ≈ 16–64);
- a status potential s_i(t) ∈ R;
- decayed counters: out+/out− (optimism) and in+/in− (reputation), each with a decay time τ.

Each pair keeps the last sign and time of v→u, for reciprocity. A sparse, decayed signed adjacency W(t) holds entries σ·exp(−(t−t_e)/τ) and is used for balance evidence.

### 2.2 Energy of a candidate sign

For a query edge u→v at time t⁻ (strictly before the event, using only past events):

```
E(σ) = −σ · [ J_b·B_uv + J_s·(s_v − s_u) + J_x·φ(‖x_u − x_v‖) + J_r·R_uv + h_out(u) + h_in(v) + h_0 ]
P(σ=+1) = 1 / (1 + exp(−2·Δ/T(t))),   where Δ is the bracket above
```

The terms:

| Term | Meaning |
|---|---|
| B_uv = Σ_w f(W_uw, W_wv) | Decayed signed triad evidence over the 4 direction combinations. The weak and strong balance variants are separate channels (16 Leskovec triad types become 4 directional channels × sign product). |
| s_v − s_u | Status gap: a positive link points up the hierarchy. |
| φ(r) = r₀ − r | Spring term: in the positive regime nodes are close; in the negative regime they are beyond rest length r₀. |
| R_uv | Decayed last sign of v→u (reciprocity). |
| h_out(u), h_in(v) | Optimism and reputation fields. |
| T(t) | Piecewise-linear in time with K knots, or global. In practice this is a logistic model with inverse temperature β(t) = 2/T(t). The overall scale is fixed by normalising ‖J‖ = 1, so that β(t) is identifiable. |

### 2.3 Dynamics (online, O(d + deg) per event)

When the event (u, v, σ, t) is observed:

- **Spring update** (signed force with rest lengths). Positive edges pull nodes to length ≤ r₀ and negative edges push them to length ≥ r₁:
  `x_u += η_x·F,  x_v −= η_x·F`, with `F = −∂/∂x_u ½ k_σ (‖x_u−x_v‖ − ℓ_σ)²`, clipped.
  Between events, positions relax with `x_i ← x_i·exp(−Δt/τ_x)` toward the origin or the neighbour centroid. This continuous-time relaxation is solved in closed form, so no ODE solver is needed. The neural-ODE variant is an ablation.
- **Signed SpringRank update** for status. Following Leskovec's status theory, a positive u→v means v is ranked above u and a negative u→v means v is ranked below u:
  `s_v += η_s·(s_u + σ − s_v)`, `s_u −= η_s·(s_u + σ − s_v)`. This is a stochastic-gradient step of the SpringRank energy ½(s_v − s_u − σ)².
- **Counters and W:** decayed increments.

### 2.4 Learning

- **Fixed-form dynamics** with hyperparameters (η_x, η_s, τ, τ_x, d) chosen on the validation period.
- The couplings J and β(t) are fit by maximum likelihood on causally computed features over the training stream. The result is a convex logistic regression, so it is fast and interpretable.
- **STEM-N (neural variant).** Adds a residual MLP on [x_u, x_v, s_u, s_v, memory] fused with the energy logit, trained end to end with truncated BPTT. This tests whether the physics prior plus neural capacity beats SEMBA, PolarDSN and IDP-DSN.
- **Ablations:**
  - drop each energy term;
  - constant T versus T(t);
  - spring versus static SVD embedding;
  - closed-form relaxation versus neural ODE;
  - balance-only (≈ SEMBA's inductive bias) versus status-only.

### 2.5 Synthetic validation (known answer)

Two generators, each run at a controlled temperature T and with drift in T(t):
1. Antal–Krapivsky–Redner constrained triad dynamics.
2. A status generator in which nodes have latent ranks and the sign is drawn from a Boltzmann distribution over the rank gap.

Check that STEM recovers the generating J_b and J_s and the T(t) trajectory.

## 3. Experimental protocol (from the literature review, §9d)

- **Datasets:** Bitcoin-OTC, Bitcoin-Alpha, Wiki-RfA, Reddit hyperlinks (body), and timestamped Epinions if its provenance is confirmed. The legacy static Epinions and Slashdot are used only for the static sanity check.
- **Split:** chronological 70/15/15. Report transductive and inductive subsets separately. Events with the same timestamp are processed as one batch, so there is no leakage within a timestamp.
- **Tasks:**
  - T1: 2-class sign prediction for observed edges.
  - T2: 3-class +/−/no-edge with 1:1 negatives sampled at the same timestamp: random and historical, following Poursafaei et al. 2022.
- **Metrics:** AUC, macro-F1 (primary), F1 on the negative class, Brier score. 10 seeds; mean ± 95% CI; paired Wilcoxon tests; critical-difference diagram.
- **Baselines:**

| Group | Methods | Note |
|---|---|---|
| Heuristic (implemented in `lsp/`) | majority, status, balance, Guha propagation, Leskovec LR, random walk + LR (2017-style) | Static |
| Temporal heuristics (to add) | signed EdgeBank (last sign of pair), reverse-pair sign, decayed optimism/reputation, decayed balance/status counts, fairness–goodness with decay (Kumar et al. 2016) | |
| Static signed GNN | SGCN (implemented), SDGNN, SiGAT | |
| Dynamic unsigned with a sign head | TGN, TGAT, JODIE, GraphMixer, DyGFormer, FreeDyG | Through DyGLib, on a GPU (Colab) |
| Dynamic signed | SEMBA (official code), PolarDSN, IDP-DSN, DynamiSE, SignDyG | Wherever code is available. A baseline that can't be reproduced is reported as such. |
| 2018 method | Dang & Ignat 2018, rebuilt on the timestamped data | |

## 4. Research questions

- **RQ1 (audit):** How close do parameter-light temporal heuristics come to SOTA dynamic signed GNNs under the unified protocol?
- **RQ2 (accuracy):** Does STEM / STEM-N match or beat SOTA in the transductive and inductive settings, at a fraction of the cost?
- **RQ3 (mechanism):** How do J_b(t), J_s(t) and T(t) evolve? Do networks cool toward balance? When does status dominate (Wiki-RfA versus Bitcoin)?
- **RQ4 (predictability):** Does per-window prediction error track the balance degree and frustration index measured against null models?

## 5. Implementation roadmap in this repo

| Step | Content | Status |
|---|---|---|
| 0 | Modernised codebase, static baselines, SGCN, legacy port | in progress |
| 1 | Causal event-stream engine (`lsp/stream.py`); chronological 70/15/15 split with group-boundary cuts and transductive/inductive/new-pair masks (`lsp/run_stream.py`); T1 done; T2 3-class negative sampling | partial (T1 done; T2 todo) |
| 2 | Temporal signed heuristics: signed EdgeBank (+Rev), decayed optimism/reputation, decayed balance/status (`lsp/temporal.py`); fairness–goodness with decay | partial (fairness–goodness todo; EdgeBank degenerate on Bitcoin, where no ordered pair repeats) |
| 3 | STEM (numpy/torch, causal features; `lsp/stem.py`): STEM-const, STEM with time-varying beta, STEM-full, STEM-N; single seed | done for 1 seed (multi-seed and CIs todo) |
| 4 | Synthetic generator (`lsp/synthetic.py`) and parameter-recovery check (`lsp/synthetic_check.py`) | partial (generator done; recovery bar Spearman > 0.8 not met on the default run) |
| 5 | Neural baselines (DyGLib, SEMBA) on Colab GPU | todo |
| 6 | Diagnostics: per-window STEM couplings, balance degree (`lsp/diagnostics.py`); frustration index and null models todo | partial |
| 7 | Writing | todo |

## 6. Key references (verified in `literature_review_2026.md` unless noted)

- Dang, Q.-V., Ignat, C.-L. (2018). Link-sign prediction in dynamic signed directed networks. IEEE CIC 2018, 36–45.
- Leskovec, J., Huttenlocher, D., Kleinberg, J. (2010). Predicting positive and negative links in online social networks. WWW; Signed networks in social media. CHI.
- Antal, T., Krapivsky, P. L., Redner, S. (2005). Dynamics of social balance on networks. Phys. Rev. E 72, 036121.
- Marvel, S. A., Kleinberg, J., Kleinberg, R. D., Strogatz, S. H. (2011). Continuous-time model of structural balance. PNAS 108(5).
- Facchetti, G., Iacono, G., Altafini, C. (2011). Computing global structural balance in large-scale signed social networks. PNAS 108(52).
- De Bacco, C., Larremore, D. B., Moore, C. (2018). A physical model for efficiently ranking networks. Science Advances 4(7). *(to be added to the review's verified list)*
- Kumar, S., Spezzano, F., Subrahmanian, V. S., Faloutsos, C. (2016). Edge weight prediction in weighted signed networks. ICDM.
- Sharma, K. et al. (2023). SEMBA. CIKM. Kim et al. (2024). PolarDSN. CIKM. Hou et al. (2026). IDP-DSN. SIGIR.
- Poursafaei, F. et al. (2022). Towards better evaluation for dynamic link prediction. NeurIPS Datasets & Benchmarks.
