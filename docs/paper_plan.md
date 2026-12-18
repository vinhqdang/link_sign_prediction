# Paper plan: signed temporal energy model for link-sign prediction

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
| 1 | Causal event-stream engine; chronological 70/15/15 split with transductive/inductive masks; T2 negative sampling | todo |
| 2 | Temporal signed heuristics (signed EdgeBank, decayed counts, fairness–goodness) | todo |
| 3 | STEM (numpy, online), then STEM-N (PyTorch) | todo |
| 4 | Synthetic generators and parameter-recovery experiments | todo |
| 5 | Neural baselines (DyGLib, SEMBA) on Colab GPU | todo |
| 6 | Diagnostics (balance degree, frustration index, structural consistency per window) | todo |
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
