# Link-Sign Prediction in Dynamic Signed Directed Networks: Literature Review 2018–2026

*Prepared for a follow-up to Dang & Ignat (IEEE CIC 2018). Literature status as of December 2026.*

---

## Tóm tắt (Vietnamese executive summary)

- **Bài gốc đã được xác minh:** Q.-V. Dang & C.-L. Ignat, "Link-Sign Prediction in Dynamic Signed Directed Networks", IEEE CIC 2018, Philadelphia, pp. 36–45, DOI 10.1109/CIC.2018.00-42, HAL hal-01881035. Các bài 2023–2026 về mạng dấu động (SEMBA, DynamiSE, IDP-DSN, bài arXiv 2602.12663) vẫn trích dẫn bài này như một trong những công trình đầu tiên về link-sign prediction có yếu tố thời gian.
- **Special issue Physica A:** Tìm được "Link Prediction on Complex Networks: Theory, Algorithms, and Applications" (VSI: LINK PREDICTION), guest editors Linyuan Lü, Tao Zhou, Yamir Moreno. **Hạn nộp được công bố là 31/12/2025, nghĩa là đã qua.** Trang special issue vẫn được cập nhật năm 2026 (danh sách bài accepted), nhưng tôi không tìm thấy thông báo gia hạn và không mở được trang ScienceDirect (lỗi 403). Cần kiểm tra trực tiếp hoặc email guest editors trước khi nhắm vào issue này; nếu không, vẫn có thể nộp Physica A dạng regular paper.
- **Khoảng trống chính vẫn còn:** Mảng mạng dấu *động* rất nhỏ so với mạng dấu tĩnh và mạng động không dấu. Chỉ có khoảng 8–10 phương pháp chuyên biệt (SEMBA 2023, DynamiSE 2024, PolarDSN 2024, IDP-DSN SIGIR 2026, SignDyG 2026, HCIM 2026, Dual-Channel 2026, DySDGNN). Hầu hết bỏ qua **status theory / chiều có hướng**, và không có bài nào đưa **động lực học cân bằng cấu trúc kiểu vật lý** (Hamiltonian, frustration, mô hình liên tục Marvel et al.) vào mô hình học sâu thời gian.
- **Vấn đề đánh giá:** Mỗi bài dùng một giao thức khác nhau (snapshot vs. continuous-time, 2 lớp vs. 3 lớp có non-edge, AUC vs. macro-F1). Phía mạng động không dấu đã chỉ ra rằng baseline đơn giản (EdgeBank, Base3, mô hình đếm) thường cạnh tranh được với GNN. Phía mạng dấu động chưa có nghiên cứu tương tự. Đây là cơ hội tốt cho một bài kiểu Physica A.
- **Dataset chuẩn có timestamp:** Bitcoin-OTC, Bitcoin-Alpha, Wiki-RfA, Reddit Hyperlinks, và Epinions (bản có thời gian dùng trong SEMBA/IDP-DSN). Lưu ý: file `epinions.csv`/`slashdot.csv` trong repo cũ **không có timestamp**; `wikipedia.csv` chỉ có năm (YEA).
- **3 hướng đóng góp đề xuất:** (1) mô hình *temporal signed memory* có thêm "năng lượng frustration" theo kiểu Ising/Hamiltonian cho cả balance và status (có hướng); (2) nghiên cứu *predictability* và các baseline nhẹ dựa trên cơ chế vật lý (decayed balance/status counts, signed EdgeBank, structural consistency cho mạng dấu thời gian), kèm giao thức đánh giá thống nhất; (3) mở rộng ý tưởng 2018 (chuỗi thời gian khoảng cách embedding theo node) thành *signed spring/ODE dynamics* liên hệ với mô hình cân bằng liên tục.
- **Baseline bắt buộc:** SEMBA, PolarDSN, IDP-DSN (nếu có code), DynamiSE; TGN, TGAT, GraphMixer, DyGFormer, FreeDyG (qua DyGLib/TGM); SGCN, SDGNN, SE-SGformer; heuristic balance/status (Leskovec 2010), và EvolveGCN (đã làm edge classification trên Bitcoin/Reddit).
- **Giao thức khuyến nghị:** chia theo thời gian 70/15/15, tính đặc trưng chỉ từ quá khứ, báo cáo AUC + macro-F1 + F1 lớp âm, transductive/inductive tách riêng, ≥10 seed, kiểm định thống kê.

---

## 1. Scope, assumptions and method

**Review form.** Narrative/integrative literature review (the "lit-review" mode). It is not a PRISMA systematic review: there was no pre-registered protocol and screening was done by one reviewer.

**Assumptions made in the absence of interactive scoping:**

1. *Core question:* What has been published (2018–2026) on predicting the sign of links in signed, directed networks that evolve over time? Which gaps can a network-science-oriented paper targeting *Physica A* fill?
2. *In scope:* signed-network theory, static signed embeddings/GNNs (as baselines), temporal/dynamic graph learning (as baselines and for evaluation practice), dynamic signed methods (core), physics and network-science approaches to link and sign prediction, and benchmark datasets.
3. *Out of scope:* signed community detection, opinion dynamics without a prediction task, knowledge graphs, recommendation-only signed bipartite work (mentioned only briefly).

**Search strategy.** Web search (standard mode, plus extended mode for 2025–2026 items and the special issue), followed by fetching arXiv abstract pages, ACM/AAAI/IJCAI/NeurIPS proceedings pages, SNAP dataset pages and RePEc/IDEAS records for *Physica A*. Example query strings: `dynamic signed network link sign prediction`, `temporal signed graph neural network`, `continuous-time dynamic signed`, `Physica A sign prediction signed networks`, `VSI: Link Prediction Physica A`, and each named method.

**Verification rule.** Each entry below was checked against at least one primary or bibliographic record (arXiv abstract page, proceedings page, DOI/Crossref/DBLP/RePEc record, or the dataset page). Labels used:

- **[V]** verified: title, authors and venue/year seen on a primary or bibliographic record.
- **[P]** partially verified: title and record seen, but some metadata (authors, venue or volume) could not be seen. The missing part is stated.
- **[UNVERIFIED]** mentioned only in secondary text. Do not cite without checking.

ScienceDirect pages returned HTTP 403 throughout, so *Physica A* and *Neurocomputing* metadata come from RePEc/IDEAS records, DOIs and search snippets.

---

## 2. Foundations

### 2.1 Social theories

| Work | Contribution | Status |
|---|---|---|
| Guha, Kumar, Raghavan & Tomkins (2004). *Propagation of trust and distrust*. WWW 2004, pp. 403–412. DOI [10.1145/988672.988727](https://doi.org/10.1145/988672.988727) | First work to put distrust into computational trust propagation. Implemented as a baseline in this repo (`baselines/trust_propagation.py`). | [V] |
| Leskovec, Huttenlocher & Kleinberg (2010a). *Predicting positive and negative links in online social networks*. WWW 2010, pp. 641–650. DOI [10.1145/1772690.1772756](https://doi.org/10.1145/1772690.1772756), arXiv [1003.2429](https://arxiv.org/abs/1003.2429) | Defined the sign-prediction task. Uses degree features and 16 triad-type features with logistic regression on Epinions, Slashdot and Wikipedia. Compares balance and status theory. | [V] |
| Leskovec, Huttenlocher & Kleinberg (2010b). *Signed networks in social media*. CHI 2010, pp. 1361–1370. arXiv [1003.2424](https://arxiv.org/abs/1003.2424) | Introduced **status theory** for directed signed links. Shows that status explains directed data better than balance in some settings, and that all-negative triangles are over-represented in 2 of 3 datasets, which contradicts Heider's strong balance. | [V] |
| Tang, Chang, Aggarwal & Liu (2016). *A survey of signed network mining in social media*. ACM Computing Surveys 49(3). DOI [10.1145/2956185](https://doi.org/10.1145/2956185), arXiv [1511.07569](https://arxiv.org/abs/1511.07569) | Standard survey of signed network mining before the GNN era. | [V] |
| Chiang, Hsieh, Natarajan, Dhillon & Tewari (2014). *Prediction and clustering in signed networks: a local to global perspective*. JMLR 15, 1177–1213 | Low-rank (global) view of balance and longer cycles for sign prediction. | [V] (seen in IDP-DSN reference list; JMLR record not opened) |
| Kunegis, Preusse & Schwagereit (2013). *What is the added value of negative links in online social networks?* WWW 2013, pp. 727–736 | Shows that negative links add predictive value. | [V] (seen in IDP-DSN reference list) |
| Kumar, Spezzano, Subrahmanian & Faloutsos (2016). *Edge weight prediction in weighted signed networks*. ICDM 2016, pp. 221–230. DOI 10.1109/ICDM.2016.0033. [Project page](https://cs.stanford.edu/~srijan/wsn/) | Fairness/goodness iterative scores. Source of the Bitcoin-OTC/Alpha weighted signed networks. A strong non-neural baseline. | [V] |

### 2.2 The 2018 starting point

**Dang, Q.-V. & Ignat, C.-L. (2018). *Link-sign prediction in dynamic signed directed networks*. 4th IEEE Int. Conf. on Collaboration and Internet Computing (CIC 2018), Philadelphia, pp. 36–45. DOI 10.1109/CIC.2018.00-42. Preprint HAL hal-01881035 ([CORE PDF](https://core.ac.uk/download/163003711.pdf)).** [V]

Method, as implemented in this repository: random walks feed Doc2Vec node embeddings. For each node, a time series of signed embedding distances is built (`node_distances/`) and forecast with a stateful LSTM using five lagged values (`lstm_time_series.py`). The abstract says the approach uses only local information and can be trained incrementally. It is cited as an early dynamic signed method by SEMBA's successors: IDP-DSN (arXiv 2604.18213) and Zhang et al. (arXiv 2602.12663, ref. [21]).

*Observation from the repo:* `data/epinions.csv` and `data/slashdot.csv` contain only `Trustor, Trustee, Sign`, with no timestamps. `data/wikipedia.csv` has `RES` and `YEA` (year), so it has year-level time only. The new paper should switch to datasets with fine-grained timestamps (Section 7).

---

## 3. Static signed network embedding and signed GNNs

These are the baselines that any dynamic method must beat once time is removed. They also supply the architectural components that dynamic methods reuse.

### 3.1 Shallow embeddings and factorisation (2017–2022)

| Method | Reference | Idea | Status |
|---|---|---|---|
| SiNE | Wang, Tang, Aggarwal, Chang & Liu. *Signed network embedding in social media*. SDM 2017, pp. 327–335 | Deep network with an extended-balance objective on triplets | [V] (seen in reference lists of IDP-DSN and arXiv 2605.26290) |
| SIDE | Kim, Park, Lee & Kang. *SIDE: Representation learning in signed directed networks*. WWW 2018, pp. 509–518. DOI 10.1145/3178876.3186117 | Signed and directed random walks with balance; linear scalability | [V] |
| SIGNet | Islam, Prakash & Ramakrishnan. *SIGNet: Scalable embeddings for signed networks*. PAKDD 2018 (Springer) | Targeted node sampling for balance | [P] (seen in reference list only; exact venue not checked) |
| SLF | Xu, Hu, Wu & Du. *Link prediction with signed latent factors in signed social networks*. KDD 2019, pp. 1046–1054. DOI 10.1145/3292500.3330850 | Four relation types: positive, negative, neutral, none | [V] |
| POLE | Huang, Silva & Singh. *POLE: Polarized embedding for signed networks*. WSDM 2022, pp. 390–400. DOI 10.1145/3488560.3498454. arXiv [2110.09899](https://arxiv.org/abs/2110.09899) | Signed random-walk autocovariance and a polarization measure. Large gains on negative links. | [V] |
| CSNE | *CSNE: Conditional signed network embedding*. arXiv [2005.10701](https://arxiv.org/abs/2005.10701) | Conditional (prior-based) embedding | [P] (title seen; authors and venue not checked) |
| SPMF | Xu, Hu, Wu, Liu, Yang & Yu. *Signed network representation by preserving multi-order signed proximity*. IEEE TKDE 35(3), 2023 | Multi-order proximity factorisation | [V] (reference list of arXiv 2602.12663) |

### 3.2 Signed GNNs (2018–2026)

| Method | Reference | Idea | Status |
|---|---|---|---|
| SGCN | Derr, Ma & Tang. *Signed graph convolutional networks*. ICDM 2018, pp. 929–934. arXiv [1808.06354](https://arxiv.org/abs/1808.06354) | Balanced/unbalanced path aggregation | [V] |
| SiGAT | Huang, Shen, Hou & Cheng. *Signed graph attention networks*. ICANN 2019, pp. 566–577 | Attention over 38 motif types (balance and status) | [V] (reference list) |
| SNEA | Li, Tian, Zhang & Chang. *Learning signed network embedding via graph attention*. AAAI 2020, 34(04): 4772–4779. DOI 10.1609/aaai.v34i04.5911 | Masked self-attention over positive and negative neighbours | [V] |
| SGDNet | *Signed graph diffusion network*. arXiv [2012.14191](https://arxiv.org/abs/2012.14191) | Signed random-walk diffusion | [P] (arXiv seen; authors and venue not checked) |
| SDGNN | Huang, Shen, Hou & Cheng. *SDGNN: Learning node representation for signed directed networks*. AAAI 2021, 35: 196–203. arXiv [2101.02390](https://arxiv.org/abs/2101.02390) | Reconstructs signs, directions and signed directed triangles. **Uses balance and status together.** | [V] |
| SGCL | Shu et al. *SGCL: Contrastive representation learning for signed graphs*. CIKM 2021. DOI 10.1145/3459637.3482478 | First contrastive learning on signed graphs | [V] |
| 2S-SDGCN | He, Zeng, Li, Liu, Liu & Xiao. *Two-stream signed directed graph convolutional network for link prediction*. **Physica A** 605 (2022) 128036. DOI [10.1016/j.physa.2022.128036](https://doi.org/10.1016/j.physa.2022.128036). Code: github.com/jiayuan97/2S-SDGCN. Random 80/20 split, static | Two streams: latent-factor/transfer patterns and directed positive/negative features | [V] |
| Liu, Xiao & Xu | *Improving sign prediction of network embedding by adding motif features*. **Physica A** 593 (2022) 126966. DOI [10.1016/j.physa.2022.126966](https://doi.org/10.1016/j.physa.2022.126966) | Adding 3- and 4-node motif features to embeddings improves sign prediction by up to 79.1% | [V] |
| SigMaNet | Fiorini, Coniglio, Ciavotta & Messina. *SigMaNet: One Laplacian to rule them all*. AAAI 2023, 37: 7568–7576. arXiv [2205.13459](https://arxiv.org/abs/2205.13459) | Sign-magnetic Laplacian for signed directed graphs | [V] |
| MSGNN | He, Perlmutter, Reinert & Cucuringu. *MSGNN: A spectral GNN based on a novel magnetic signed Laplacian*. LoG 2022, PMLR 198. arXiv [2209.00546](https://arxiv.org/abs/2209.00546) | Magnetic signed Laplacian. Signed Directed SBM. | [V] |
| Spectral SGNN | Singh & Chen. *Signed graph neural networks: A frequency perspective*. TMLR 2023. arXiv [2208.07323](https://arxiv.org/abs/2208.07323) | Low- and high-pass signed spectral filters | [V] |
| PyGSD | *PyTorch Geometric Signed Directed*. arXiv [2202.10793](https://arxiv.org/abs/2202.10793) | Software library with SGCN, SDGNN, SiGAT, SNEA, MSGNN and others | [P] (arXiv seen; authors not checked) |
| RSGNN | Zhang et al. *RSGNN: A model-agnostic approach for enhancing the robustness of signed GNNs*. WWW 2023, pp. 60–70 | Denoising by structure learning (sparsity, smoothness, balance) | [V] (venue from RePEc/BIT records) |
| Adversarial robustness / BA-SGCL | Zhou et al. *Adversarial robustness of link sign prediction in signed graphs*. arXiv [2401.10590](https://arxiv.org/abs/2401.10590) (v3, Sep 2025) | Balance-attack lowers balance degree. Defence through balance-augmented contrastive learning. | [V] (preprint) |
| Learn2ReWeightSB | Minici, Cinus, Bonchi & Manco. *Link polarity prediction from sparse and noisy labels via multiscale social balance*. arXiv [2407.15643](https://arxiv.org/abs/2407.15643); DOI 10.1145/3627673.3679786 | Semi-supervised reweighting with multiscale balance | [V] (CIKM 2024 inferred from the DOI prefix) |
| SE-SGformer | Li, Liu, Ji, Wang & Zhang. *Self-explainable graph transformer for link sign prediction*. AAAI 2025, 39(11): 12084–12092. DOI 10.1609/aaai.v39i11.33316. arXiv [2408.08754](https://arxiv.org/abs/2408.08754) | Signed random-walk positional encoding with a transformer; self-explainable predictions | [V] |
| SignGT | Chen, Li, Hopcroft & He. *SignGT: Signed attention-based graph transformer*. arXiv [2310.11025](https://arxiv.org/abs/2310.11025) | Signed self-attention. Note: about node and graph classification, not link signs. | [V] (preprint) |
| Graph Spring Neural ODE | Rehmann & Bovet. *Graph spring neural ODEs for link sign prediction*. arXiv [2412.12916](https://arxiv.org/abs/2412.12916); Springer *Machine Learning* DOI 10.1007/s10994-025-06794-1 | **Physics-inspired**: attractive and repulsive spring forces integrated by an ODE. Up to 28,000× faster node generation. | [V] (journal DOI seen in search results only) |
| SGPT | Zhai, Qing, Wang & Zhang. *SGPT: Few-shot prompt tuning for signed graphs*. CIKM 2025. arXiv [2412.12155](https://arxiv.org/abs/2412.12155) | Balance-based graph template that adapts pre-trained unsigned GNNs | [V] |
| STLSP (LLM) | Ma, Fu, Cao, Jin, Lin & Li. *STLSP: Integrating structure and text with large language models for link sign prediction of networks*. IJCAI 2025, pp. 3180–3188. [Proceedings](https://www.ijcai.org/proceedings/2025/354) | Balance-based embeddings are verbalised and fused with edge text inside an LLM | [V] |
| CopulaGNN-LSP | Sung, Jee & Lee. *A scalable inter-edge correlation modeling in CopulaGNN for link sign prediction*. ICLR 2026. arXiv [2601.19175](https://arxiv.org/abs/2601.19175) | Gaussian copula over edges; Gramian correlation | [V] |
| PASC | Gao, Song & Liu. *Polarity-asymmetric structural calibration for link sign prediction*. ICDM 2026. arXiv [2609.05896](https://arxiv.org/abs/2609.05896) | Conflict between the structural prior and local context. Best macro-F1 on 5 datasets. | [V] |
| TopoSIGN | Mei, Pan, Chen & He. *Signed graph pre-training and prompt learning*. LoG 2026. arXiv [2609.25722](https://arxiv.org/abs/2609.25722) | Magnetic signed Laplacian plus persistent homology; pre-training and prompting | [V] |
| RobSign | Wu, Li, Hou & Xu. *Information principle guided structure refinement for robust signed graph learning*. AAAI 2027. arXiv [2612.07320](https://arxiv.org/abs/2612.07320) | Structural-entropy-guided denoising | [V] |
| BSRL | Huang, Hou, Ran & Jia. *BSRL: Balance-guided structure refinement learning for robust link polarity prediction*. **Physica A** 694 (2026) 131591. DOI [10.1016/j.physa.2026.131591](https://doi.org/10.1016/j.physa.2026.131591). Code: github.com/eze-root/BSR | Balance-based link completion with soft pruning, on SGCN/SDGNN backbones; robustness to 10-20% label noise. Random 90/5/5 edge splits (20 repeats), static | [V] (full text read) |
| FGMNB | Ran, Liu, Huang, Jia & Xu. *A generalized motif-based Naïve Bayes model for sign prediction in complex networks*. **Physica A** 681 (2026) 131096. DOI [10.1016/j.physa.2025.131096](https://doi.org/10.1016/j.physa.2025.131096); arXiv [2512.22765](https://arxiv.org/abs/2512.22765) | Motif-based Naïve Bayes with heterogeneous neighbour influence. The authors list *temporal* motifs as future work. | [V] (arXiv; the Physica A journal version is inferred from the DOI) |

**Surveys:** Zhang et al. *Signed graph representation learning: A survey*, arXiv [2402.15980](https://arxiv.org/abs/2402.15980) (2024) [V]. Diaz-Diaz, Candellone, Gonzalez-Casado, Fraxanet, Vendeville, Ferri & Teixeira, *Signed networks: theory, methods, and applications*, arXiv [2511.17247](https://arxiv.org/abs/2511.17247) (physics.soc-ph, 2025, v4 Aug 2026) [V]: covers balance and frustration, null models, sign prediction, dynamics and dataset pitfalls ("a negative tie is not simply a missing positive one"). Vaccario, Górski, Andres, Mariani & Hołyst, *Structural balance in complex networks: from measurement to dynamics, emergence and implications*, arXiv [2611.21963](https://arxiv.org/abs/2611.21963) (submitted to *Physics Reports*, Nov 2026) [V]: concludes that evidence is strongest for **local triadic stability** and weakest for global balance.

**LLM and foundation models.** Only STLSP (IJCAI 2025) uses an LLM directly for link sign prediction, and it relies on edge *text*. SGPT and TopoSIGN are pre-train/prompt approaches. Related but not predictive: Cisneros-Velarde, *Large language models can achieve social balance*, arXiv [2410.04054](https://arxiv.org/abs/2410.04054) [V], and a 2026 preprint on zero-shot LLM annotation of tie signs, arXiv 2606.06425 [P] (title from search results only). I found **no LLM-based method for temporal sign prediction**.

---

## 4. Temporal and dynamic graph learning (unsigned)

### 4.1 Models

| Model | Reference | Time model | Status |
|---|---|---|---|
| DyRep | Trivedi, Farajtabar, Biswal & Zha. *DyRep: Learning representations over dynamic graphs*. ICLR 2019 | Continuous (temporal point process) | [V] |
| JODIE | Kumar, Zhang & Leskovec. *Predicting dynamic embedding trajectory in temporal interaction networks*. KDD 2019. arXiv [1908.01207](https://arxiv.org/abs/1908.01207) | Continuous (coupled RNN with projection) | [V] |
| EvolveGCN | Pareja et al. *EvolveGCN: Evolving graph convolutional networks for dynamic graphs*. AAAI 2020, 34(04): 5363–5370. arXiv [1902.10191](https://arxiv.org/abs/1902.10191) | Snapshots (RNN over GCN weights). **Its edge-classification task predicts rating polarity on Bitcoin-OTC, Bitcoin-Alpha and Reddit Hyperlinks (micro-F1), which makes it a de facto temporal sign-prediction baseline.** | [V] (checked in the PDF text) |
| DySAT | Sankar, Wu, Gou, Zhang & Yang. *DySAT: Deep neural representation learning on dynamic graphs via self-attention networks*. WSDM 2020, pp. 519–527. arXiv [1812.09430](https://arxiv.org/abs/1812.09430) | Snapshots (structural and temporal attention) | [V] |
| TGAT | Xu et al. *Inductive representation learning on temporal graphs*. ICLR 2020. arXiv [2002.07962](https://arxiv.org/abs/2002.07962) | Continuous (functional time encoding) | [V] |
| TGN | Rossi, Chamberlain, Frasca, Eynard, Monti & Bronstein. *Temporal graph networks for deep learning on dynamic graphs*. arXiv [2006.10637](https://arxiv.org/abs/2006.10637) (2020) | Continuous (memory plus embedding) | [V] |
| CAWN | Wang, Chang, Liu, Leskovec & Li. *Inductive representation learning in temporal networks via causal anonymous walks*. ICLR 2021. arXiv [2101.05974](https://arxiv.org/abs/2101.05974) | Continuous (temporal walks and motifs) | [V] |
| GraphMixer | Cong et al. *Do we really need complicated model architectures for temporal networks?* ICLR 2023. arXiv [2302.11636](https://arxiv.org/abs/2302.11636) | MLP-Mixer with mean pooling | [V] |
| DyGFormer / DyGLib | Yu, Sun, Du & Lv. *Towards better dynamic graph learning: New architecture and unified library*. NeurIPS 2023. arXiv [2303.13047](https://arxiv.org/abs/2303.13047) | Transformer over first-hop histories with neighbour co-occurrence encoding. DyGLib library. | [V] |
| FreeDyG | Tian, Qi & Guo. *FreeDyG: Frequency enhanced continuous-time dynamic graph model for link prediction*. ICLR 2024 | Frequency-domain MLP-Mixer | [V] |
| TGM | Chmura et al. *TGM: a modular and efficient library for machine learning on temporal graphs*. arXiv [2510.07586](https://arxiv.org/abs/2510.07586) (2025) | Library unifying CTDG and DTDG; 7.8× faster than DyGLib | [V] |

Survey: Qin & Yeung, *Temporal link prediction: A unified framework, taxonomy, and review*, ACM Computing Surveys 56(4), 2023, DOI 10.1145/3625820, arXiv [2210.08765](https://arxiv.org/abs/2210.08765) [V].

### 4.2 Benchmarks and evaluation pitfalls

- Poursafaei, Huang, Pelrine & Rabbany. *Towards better evaluation for dynamic link prediction*. NeurIPS 2022 Datasets and Benchmarks. arXiv [2207.10128](https://arxiv.org/abs/2207.10128) [V]. Introduces historical and inductive negative sampling and the **EdgeBank** memorisation baseline, which is surprisingly strong.
- Huang, Poursafaei et al. *Temporal Graph Benchmark for machine learning on temporal graphs* (TGB). NeurIPS 2023 Datasets and Benchmarks. arXiv [2307.01026](https://arxiv.org/abs/2307.01026) [V]. Gastinger et al. *TGB 2.0*, NeurIPS 2024 Datasets and Benchmarks, arXiv [2406.09639](https://arxiv.org/abs/2406.09639) [V]. **Neither includes a signed dataset or sign-prediction task.**
- Yi et al. *TGB-Seq benchmark*. ICLR 2025. arXiv [2502.02975](https://arxiv.org/abs/2502.02975) [V]. Existing benchmarks are dominated by repeated edges, and models degrade sharply when repetition is low.
- Romero, De Bie & Lijffijt. *New perspectives on the evaluation of link prediction algorithms for dynamic graphs*. arXiv [2311.18486](https://arxiv.org/abs/2311.18486) [V]. Results depend on negative sampling, and errors are uneven over time.
- Lampert, Blöcker & Scholtes. *From link prediction to forecasting: addressing challenges in batch-based temporal graph learning*. TMLR 2026. arXiv [2406.04897](https://arxiv.org/abs/2406.04897) [V]. Fixed-size batches leak information and produce inconsistent time windows; the paper proposes *link forecasting* instead.
- Hayes, Schumacher & Strohmaier. *What do temporal graph learning models learn?* arXiv [2510.09416](https://arxiv.org/abs/2510.09416) [V]. Models capture some link-formation mechanisms but miss others.
- Qarkaxhija & Scholtes. *Do temporal link predictors need learned memory? A smoothed-count baseline with a handful of parameters*. arXiv [2609.35364](https://arxiv.org/abs/2609.35364) (2026) [V]. A 9–13-parameter count model beats EdgeBank and Base3 on all 16 TGB and TGB-Seq datasets and is best on 7.
- Base3, arXiv [2506.12764](https://arxiv.org/abs/2506.12764) [P] (title seen; authors not checked).

**Implication:** the unsigned temporal community has shown that heuristics and memorisation explain much of the reported progress. **No comparable audit exists for dynamic *signed* prediction.** This is a concrete gap (Section 8).

---

## 5. Dynamic and temporal signed link (sign) prediction: the core literature

| # | Work | Time model | Directed? | Theory used | Datasets | Task and metrics | Status |
|---|---|---|---|---|---|---|---|
| 1 | Dang & Ignat (2018), CIC 2018 | Per-node time series (edge order) | Yes | None explicit (embedding distances) | Epinions, Slashdot, Wikipedia (repo) | Sign classification | [V] |
| 2 | EvolveGCN (Pareja et al., AAAI 2020) | Snapshots | Partly | None | BC-OTC, BC-Alpha, Reddit | Edge (polarity) classification; precision, recall, F1 | [V] |
| 3 | Karaaslanli & Aviyente. *Dynamic signed graph learning*. ICASSP 2023 ([PAR](https://par.nsf.gov/servlets/purl/10428130)) | Smooth temporal graph learning | No | Signal smoothness | Simulated, financial | Graph *inference* from signals, not sign prediction | [V] |
| 4 | **SEMBA**: Sharma, Raghavendra, Lee, Kumar M & Kumar. *Representation learning in continuous-time dynamic signed networks*. CIKM 2023, pp. 2229–2238. DOI [10.1145/3583780.3615032](https://doi.org/10.1145/3583780.3615032). arXiv [2207.03408](https://arxiv.org/abs/2207.03408). Code: claws-lab/semba | Continuous (TGN-style) | Yes | **Balance** (separate positive and negative memories; balanced aggregation) | 4 real datasets (BC-OTC, BC-Alpha, Wiki-RfA, Epinions per later papers) | Sign prediction (up to 8% AUC and 50% FPR reduction), link existence, signed weight (9% MSE reduction) | [V] |
| 5 | **DynamiSE**: Sun, Tian, Xiong, Zhang, Xiang, Jia & Wang. *DynamiSE: dynamic signed network embedding for link prediction*. Machine Learning 113(7): 4037–4053 (2024). DOI [10.1007/s10994-023-06473-z](https://doi.org/10.1007/s10994-023-06473-z). Short version at DSAA 2023 | Continuous (ODE) | No | Balance and ODE against over-smoothing | incl. bitcoin-otc | Link and weight prediction | [V] |
| 6 | **PolarDSN**: Kim, Lee & Kim. *PolarDSN: An inductive approach to learning the evolution of network polarization in dynamic signed networks*. CIKM 2024, pp. 1099–1109. DOI [10.1145/3627673.3679654](https://doi.org/10.1145/3627673.3679654) | Continuous, inductive | Yes | Community boundary (polarisation), structural isomorphism, temporal transitivity | 4 real DSNs | 3-class (positive, negative, no-edge); up to +31.6% (transductive) and +21.1% (inductive) macro-F1 over 12 methods | [V] |
| 7 | DySDGNN: Liu (first author) et al. *DySDGNN: Representation learning in dynamic signed directed networks*. Springer chapter, DOI [10.1007/978-981-97-5572-1_19](https://doi.org/10.1007/978-981-97-5572-1_19) (2024) | Unknown | Yes | Probably extends SDGNN (inference only) | Unknown | Unknown | [P] (Crossref title and first author only; venue, method and results not seen) |
| 8 | Zhang, Ren, Zhao & Sun. *Dual-channel feature fusion for joint prediction in dynamic signed weighted networks*. arXiv [2602.12663](https://arxiv.org/abs/2602.12663) (Feb 2026) | Snapshots | — | Multi-hop balance features; sign-aware weighted random walks; Transformer | BC-Alpha, BC-OTC, Wiki-RfA, Email-Eu-core | Joint link, sign and weight; baselines DyCATW, SIHG, SPMF, SEMBA, DynamiSE | [V] (preprint, eess.SY) |
| 9 | **IDP-DSN**: Hou, Huang, Ran & Jia. *Inductive dual-polarity modeling via static–dynamic disentanglement for dynamic signed networks*. SIGIR 2026. arXiv [2604.18213](https://arxiv.org/abs/2604.18213) | Continuous, inductive | Yes | Sign-selective memories, history-only neighbourhood inference, orthogonality regulariser | BC-Alpha, BC-OTC, Wiki-RfA, Epinions | 3-class; macro-F1 gains of 16.8–30.1% (transductive) and 23.4–28.9% (inductive); **13 baselines** (Section 9) | [V] |
| 10 | Regier, Polyak, Dadlani & Salmani. *Dynamic link prediction with temporally enhanced signed graph neural networks* (HCIM on SE-SGformer). arXiv [2605.26290](https://arxiv.org/abs/2605.26290) (May 2026) | 6 snapshots; LSTM trajectories, recency weighting, temporal attention | Yes | Balance and status (via SE-SGformer) | BC-OTC, BC-Alpha, Reddit subset, BA/WS synthetic | AUC, binary F1, P@100. Only baseline is its own static backbone. **The arXiv page reports the paper as withdrawn.** | [V] (withdrawn: cite with care) |
| 11 | **SignDyG**: Wu, Wang & Guo. *SignDyG: Balance-theoretic evidence encoding for continuous-time dynamic signed graph prediction*. Neurocomputing 712 (2027) 135594. DOI [10.1016/j.neucom.2026.135594](https://doi.org/10.1016/j.neucom.2026.135594) | Continuous; sign-aware history sampling | ? | Explicit per-neighbour triangle sign products ("balance evidence") | 5 signed datasets; 10 baselines | Sign and joint link-and-sign; best average rank on 4 metrics. The authors note that their datasets are homophilous. | [V] (full text read) |
| 12 | Shang, Zhang & Tang. *Inference for balance in dynamic signed networks*. arXiv [2606.08786](https://arxiv.org/abs/2606.08786) (stat.ME, Jun 2026) | Time-varying graphons; kernel smoothing | No | Balance degree as an inferential target | International relations | Statistical inference, not prediction | [V] |
| 13 | Fritz, Mehrl, Thurner & Kauermann. *Exponential random graph models for dynamic signed networks: an application to international relations*. Political Analysis 33(3): 211–230 (2025). arXiv [2205.13411](https://arxiv.org/abs/2205.13411) | Temporal SERGM | No | Balance as an explanatory statistic | State relations | Inference | [V] |
| 14 | Caimo & Gollini. *Separable models for dynamic signed networks*. arXiv [2505.07669](https://arxiv.org/abs/2505.07669) (2025) | Multi-layer temporal ERGM, Bayesian | No | Balance and alliances | US Senate 1985–89 | Inference | [V] |
| 15 | Liu, Qu, Niu & Wang. *The evolution of structural balance in time-varying signed networks*. Future Generation Computer Systems (2020), pii S0167739X18330036 | Empirical temporal analysis | — | Balanced-triangle ratio over time: high early, then a stable, lower level; unbalanced triangles tend to become balanced | Online signed networks | Descriptive | [P] (authors from a secondary index; journal from the pii prefix) |

**Related work on continuous-time signed dynamics that does not predict signs.** Chen, Wu, Lou & Liu, *Signed graph neural ODE for modeling continuous-time dynamics*, AAAI 2024, 38(8): 8292–8301, arXiv [2312.11198](https://arxiv.org/abs/2312.11198) [V]. It models node-state dynamics on signed graphs (physics, biology and traffic), not link signs.

**Synthesis of the core literature.**

1. *Volume.* There are about 10 dedicated methods (rows 4–11) in 2023–2026, compared with more than 40 static signed GNNs and more than 30 unsigned temporal models. The field is small and growing quickly; 2026 alone has 4–5 papers.
2. *Theory.* Almost every dynamic method encodes **balance** only (SEMBA, DynamiSE, SignDyG, Dual-Channel). **Status theory and edge direction are largely ignored in the dynamic setting**, even though Leskovec et al. (2010b) showed that status matters for directed data and the 2018 paper targeted *directed* networks. PolarDSN and IDP-DSN use polarity and community structure instead of balance or status.
3. *Protocols are incompatible.* The setups include 2-class sign prediction (SEMBA, HCIM), 3-class positive/negative/no-edge (PolarDSN, IDP-DSN), joint link-sign-weight prediction (Dual-Channel, SignDyG), snapshot versus event streams, AUC versus macro-F1, and random versus chronological splits. No shared leaderboard exists, and TGB does not cover signs.
4. *No physics-style mechanism.* No method uses a balance *dynamics* model (Antal et al. 2005; Marvel et al. 2011) or a frustration/energy formulation (Facchetti et al. 2011; Aref & Wilson 2019) as an inductive bias or as an interpretable output. HCIM and the 2018 LSTM approach are purely data-driven.
5. *No heuristic audit.* Unlike unsigned temporal link prediction (EdgeBank, Base3, smoothed counts), nobody has tested how much of the reported dynamic-sign gains come from simple temporal heuristics: the last sign of the pair, reciprocity, a node's recent positive ratio (optimism/reputation), or decayed balance and status counts.

---

## 6. Physics-flavoured link prediction and the *Physica A* tradition

### 6.1 Similarity indices and predictability

- Lü & Zhou. *Link prediction in complex networks: A survey*. **Physica A** 390(6): 1150–1170 (2011). DOI [10.1016/j.physa.2010.11.027](https://doi.org/10.1016/j.physa.2010.11.027) [V]. Covers CN, AA, RA, local path and other indices, plus maximum-likelihood and probabilistic models.
- Lü, Pan, Zhou, Zhang & Stanley. *Toward link predictability of complex networks*. PNAS 112(8): 2325–2330 (2015). DOI 10.1073/pnas.1424644112 [V]. Introduces **structural consistency** and the structural perturbation method (SPM). **No signed or temporal-signed version appears in the literature I could find.**
- Shang, Yan & Small. *Evolving networks—Using past structure to predict the future*. **Physica A** 455: 120–135 (2016). DOI 10.1016/j.physa.2016.02.067 [V]. Common-neighbour-based prediction in evolving networks.
- Recent 2026 *Physica A* link-prediction papers seen in RePEc listings: spectral perturbation (vol. 699), path-penalised collective influence (vol. 701), Euclidean embedding (vol. 702), and a GNN with clustering-based diffusion and dynamic information (vol. 701) [P] (titles and volumes from listings; abstracts not read). They show the journal currently accepts both index-based and GNN-based link prediction.

### 6.2 Signed networks in *Physica A* and statistical physics

- Ciotti, Bianconi, Capocci, Colaiori & Panzarasa. *Degree correlations in signed social networks*. **Physica A** 422: 25–39 (2015). arXiv [1412.1024](https://arxiv.org/abs/1412.1024) [V]. Positive subnetworks are assortative and negative ones disassortative, so signs can be predicted from degree correlations.
- *Random walk on signed networks*. **Physica A** 508: 558–566 (2018) [P] (RePEc handle seen; authors not checked).
- 2S-SDGCN (Physica A 605, 2022), Liu–Xiao–Xu motif features (Physica A 2022), FGMNB (Physica A 681, 2026) and BSRL (Physica A 694, 2026). See Section 3. All four were checked in full text (2S-SDGCN, FGMNB, BSRL) or by record. They evaluate on **random** edge splits of static signed networks: 2S-SDGCN random 80/20; FGMNB 90/10 of negative edges with balanced positives, on undirected motifs; BSRL random 90/5/5 with 20 repeats. None uses timestamps. So Physica A has not yet published a temporal (chronological) evaluation of sign prediction, which is the gap our paper fills. BSRL shares authors with IDP-DSN (Hou, Huang, Ran, Jia).
- Wang, Zhou, Zhao & Qi. *Link predicting for signed hypergraphs under deep learning framework*. **Physica A** 695 (2026) [P] (RePEc listing).
- **Balance dynamics and frustration (physics):** Antal, Krapivsky & Redner, *Dynamics of social balance on networks*, Phys. Rev. E 72, 036121 (2005), arXiv [cond-mat/0506476](https://arxiv.org/abs/cond-mat/0506476) [V]. Marvel, Kleinberg, Kleinberg & Strogatz, *Continuous-time model of structural balance*, PNAS 108(5): 1771–1776 (2011) [V]. Facchetti, Iacono & Altafini, *Computing global structural balance in large-scale signed social networks*, PNAS 108(52): 20953–20958 (2011), DOI 10.1073/pnas.1109521108 [V]; this is a spin-glass ground-state computation. Estrada & Benzi, *Are social networks really balanced?*, arXiv [1406.2132](https://arxiv.org/abs/1406.2132) [V]; it argues that large online networks are far from balanced. Aref & Wilson, *Balance and frustration in signed networks*, J. Complex Networks 7(2): 163–189 (2019), DOI 10.1093/comnet/cny015 [V]. Kirkley, Cantwell & Newman, *Balance in signed networks*, Phys. Rev. E 99, 012320 (2019) [V]; it finds that **weak balance predicts signs better than strong balance**. Gallo, Garlaschelli, Lambiotte, Saracco & Squartini, *Testing structural balance theories in heterogeneous signed networks*, Communications Physics 7, 154 (2024), DOI 10.1038/s42005-024-01640-7 [V]; it shows that whether weak or strong balance appears depends on the null model.

**Take-away for a *Physica A* paper.** The journal's signed-network papers either (i) measure structure (degree correlations, motifs, balance) or (ii) add such structure to a learning model. A temporal paper that links a **measurable physical quantity** (frustration or energy, effective temperature, balance degree under a proper null model) to **predictive performance over time** would match the journal's style and fill a gap.

---

## 7. The *Physica A* special issue on link prediction

| Item | Finding | Confidence |
|---|---|---|
| Title | *Link Prediction on Complex Networks: Theory, Algorithms, and Applications* (article type "VSI: LINK PREDICTION") | Search snippets of the official ScienceDirect special-issue page ([link](https://www.sciencedirect.com/special-issue/321856/link-prediction-on-complex-networks-theory-algorithms-and-applications-vsi-link-prediction)) and the [call-for-papers page](https://www.sciencedirect.com/journal/physica-a-statistical-mechanics-and-its-applications/about/call-for-papers). Pages returned 403 when fetched directly. |
| Guest editors | Linyuan Lü, Tao Zhou, Yamir Moreno | Consistent across snippets. One search summary reported partial listings; I treat the three-editor list as correct. |
| Call published | 28 April 2025 | Snippet |
| Submission deadline | **31 December 2025** | Snippet of the official call. **No extension found.** The special-issue page was updated in 2025–2026 with accepted articles, so the issue is still being compiled. |
| Scope (paraphrased from snippets) | Recent advances in link prediction on complex networks: theoretical foundations and algorithms for predicting missing or future links, with applications in social, biological and information systems. Signed networks are not mentioned explicitly in the snippets. | Medium |
| Submission route | Physica A Editorial Manager, choosing article type "VSI: LINK PREDICTION" | Snippet |

**Recommendation.** Before writing to this issue, check the live page or email a guest editor. The deadline stated in the call has passed, and I could not confirm whether a 2026 extension or a new 2026 call exists. If it is closed, a *Physica A* regular submission is still fitting, since the journal has published several signed link prediction papers. Alternatives include *Chaos, Solitons & Fractals*, *EPJ Data Science*, *Applied Network Science*, and *Journal of Complex Networks*.

---

## 8. Datasets with timestamps and evaluation practice

### 8.1 Datasets

| Dataset | Nodes | Edges | % positive | Time | Directed | Cite | Notes |
|---|---|---|---|---|---|---|---|
| Bitcoin-OTC | 5,881 | 35,592 | ~89–90% | Unix timestamps (~5 years per IDP-DSN) | Yes | Kumar et al. ICDM 2016; Kumar et al. REV2, WSDM 2018 ([SNAP](https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html)) | Weighted −10…+10 |
| Bitcoin-Alpha | 3,783 | 24,186 | ~93.6% | Unix timestamps (~5 years) | Yes | Same | Very imbalanced |
| Wiki-RfA | 10,835 nodes / 159,388 signed edges (SNAP network; 11,381 users and 198,275 votes in the raw file); IDP-DSN uses 10,595 / 170,499 | — | 77.5% (IDP-DSN) | Vote time stamps, 2003–May 2013 | Yes | West, Paskov, Leskovec & Potts, TACL 2 (2014) ([SNAP](https://snap.stanford.edu/data/wiki-RfA.html)) | Contains vote text. The repo's `wikipedia.csv` (198,275 rows) is this raw file with year only. |
| Reddit Hyperlinks | 55,863 | 858,490 | Majority positive or neutral (label −1 means explicitly negative) | Jan 2014–Apr 2017 | Yes | Kumar, Hamilton, Leskovec & Jurafsky, *Community interaction and conflict on the web*, WWW 2018, pp. 933–943 ([SNAP](https://snap.stanford.edu/data/soc-RedditHyperlinks.html)) | Has post text and features. Used by EvolveGCN and HCIM. |
| Epinions (timestamped) | 131,828 | 841,372 | 85.3% | ~2 years (per IDP-DSN) | Yes | Counts match SNAP soc-sign-epinions | **The source of the timestamps is unclear**: SNAP's version and this repo's `epinions.csv` have none. Check SEMBA/IDP-DSN code before use. [UNVERIFIED provenance] |
| Slashdot | 77k–82k | ~516k–549k | ~77% | **No timestamps** (snapshots only) | Yes | Leskovec et al. 2010a; Kunegis et al. (Slashdot Zoo) | Use only for static comparison |
| Synthetic | — | — | tunable | — | — | e.g. BA/WS with sign flips (HCIM); Antal/Marvel balance dynamics | Useful for controlled physics-style experiments |

### 8.2 Evaluation practice in the literature

- **Static sign prediction:** random 80/20 edge split; AUC, binary F1, micro-F1 and macro-F1 (SGCN, SDGNN, SE-SGformer, PASC).
- **Temporal sign prediction:** chronological split, either 70/15/15 by time quantile (IDP-DSN) or snapshot-based with the next snapshot as target (HCIM, Dual-Channel). Transductive and inductive subsets are reported separately (PolarDSN, IDP-DSN).
- **3-class formulation** (positive, negative, non-edge with 1:1 sampled non-edges at the same timestamp): macro-F1 as the primary metric (IDP-DSN).
- **Imbalance:** positives are 77–94% of edges, so accuracy and micro-F1 are misleading. SEMBA reports false-positive rate, EvolveGCN micro-F1, and PolarDSN/IDP-DSN macro-F1.
- **Statistics:** HCIM uses 30 seeds and paired t-tests. Most others report mean ± std over fewer runs.

---

## 9. Synthesis

### (a) Taxonomy

| | **Static, unsigned** | **Static, signed** | **Dynamic, unsigned** | **Dynamic, signed** |
|---|---|---|---|---|
| **Undirected** | CN/AA/RA/LP indices (Lü & Zhou 2011); SPM (Lü et al. 2015) | SiNE; SGCN; SNEA; SGCL; POLE; spectral SGNN; Spring-ODE; CopulaGNN-LSP; FGMNB; Physica A motif features (2022); balance measures (Kirkley et al. 2019; Gallo et al. 2024) | Time-decayed indices; Shang et al. (Physica A 2016); DySAT; EvolveGCN; most TGB models treat edges as undirected interactions | DynamiSE; Dual-Channel (2026); balance inference (Shang–Zhang–Tang 2026); temporal SERGM (Fritz et al. 2025; Caimo & Gollini 2025); balance-evolution studies (Liu et al. 2020) |
| **Directed** | Directed indices; magnetic Laplacian GNNs | Leskovec et al. 2010a/b (balance and status); SIDE; SLF; SiGAT; SDGNN; SigMaNet; MSGNN; 2S-SDGCN (Physica A 2022); SE-SGformer; PASC; STLSP (LLM) | JODIE; DyRep; TGAT; TGN; CAWN; GraphMixer; DyGFormer; FreeDyG | **Dang & Ignat 2018**; SEMBA; PolarDSN; IDP-DSN; SignDyG; HCIM (withdrawn); DySDGNN [P] |

*Time models in the last column:* per-node series (2018); snapshots (HCIM, Dual-Channel, EvolveGCN); continuous-time memory (SEMBA, PolarDSN, IDP-DSN, SignDyG); ODE (DynamiSE).

### (b) Research gaps

1. **G1, status and direction in time.** Dynamic signed models encode balance (or polarity) but not **status**. Directed temporal signed patterns, such as reciprocation delays and status-consistent closures, are unexplored, even though status explains directed sign data well (Leskovec et al. 2010b).
2. **G2, physics of balance dynamics unused as an inductive bias.** Continuous-time balance models (Antal et al. 2005; Marvel et al. 2011), the energy/frustration view (Facchetti et al. 2011; Aref & Wilson 2019) and the finding that local triadic stability is the robust empirical regularity (Vaccario et al. 2026) have not been turned into temporal predictors or interpretable diagnostics.
3. **G3, no heuristic or memorisation audit for dynamic sign prediction.** Unsigned temporal link prediction has EdgeBank, Base3 and smoothed-count baselines. Dynamic signed prediction has none, so reported gains of 16–30% macro-F1 have not been tested against trivial temporal rules.
4. **G4, inconsistent tasks and protocols.** 2-class versus 3-class tasks, snapshot versus event streams, and different splits make SEMBA, PolarDSN, IDP-DSN, SignDyG and HCIM numbers incomparable. There is no signed track in TGB.
5. **G5, predictability over time.** Nobody has measured *how predictable* signs are as a network evolves, for example through structural consistency (Lü et al. 2015) extended to signed temporal graphs, or how this relates to the balance degree under appropriate null models (Gallo et al. 2024; Kirkley et al. 2019).
6. **G6, temporal motifs.** FGMNB's authors list temporal higher-order motifs for sign prediction as open work. CAWN-style temporal walks have not been made sign-aware.
7. **G7, timestamp provenance.** Timestamped Epinions is used without clear documentation, and Slashdot has no timestamps. A data note would help the community.

### (c) Three candidate contributions for a *Physica A* paper

**C1. Frustration-aware temporal signed memory network (balance and status energy).**
*Idea:* Combine a continuous-time memory model (in the style of TGN/SEMBA) with an explicit, incrementally updated **local energy** for each candidate edge. The energy has two parts. The first is an Ising-like balance term over the signed triangles the edge would close (weak and strong variants, following Kirkley et al. 2019). The second is a status-potential term from a time-decayed ranking of nodes (a status "field"). The sign probability is a Boltzmann-like function of this energy with a learnable, *time-varying* effective temperature, fused with the neural memory.
*Physics angle:* estimate the effective temperature and frustration over time. Test whether networks "cool" toward balance, which relates to the empirical observation of Liu et al. (2020) and the dynamics of Marvel et al. (2011). Show when balance or status dominates on each dataset.
*Must compare against:* SEMBA, PolarDSN, IDP-DSN (code permitting), SignDyG, DynamiSE; TGN, TGAT, GraphMixer, DyGFormer, FreeDyG (with sign heads); SGCN, SDGNN, SE-SGformer (static, trained on the past); Leskovec 2010 triad and degree logistic regression; fairness/goodness (Kumar 2016).
*Datasets:* Bitcoin-OTC, Bitcoin-Alpha, Wiki-RfA, Reddit Hyperlinks, and timestamped Epinions if provenance is confirmed. Add synthetic networks generated with Antal-type triad dynamics at controlled temperature, so the method can be checked on cases with a known answer.

**C2. How predictable are link signs over time? A predictability study plus physics-based baselines.**
*Idea:* A *Physica A*-style empirical paper.
1. Define **signed temporal structural consistency** (extending SPM to signed directed snapshots or sliding windows) and the balance degree under weak, strong and heterogeneous null models (Gallo et al. 2024) as functions of time.
2. Propose a family of parameter-light baselines: last sign of the pair or reverse pair (signed EdgeBank), reciprocity, decayed node optimism and reputation, decayed balance and status triad counts, and fairness/goodness with time decay.
3. Run the neural models under one unified protocol (Section 9d) and show how much of their performance is explained by the heuristics, and how predictability correlates with measured balance.

*Contribution:* fills G3, G4 and G5, and gives reusable code and data. This paper is low-risk and fits the journal's methodology tradition.
*Must compare against:* all neural baselines from C1, EdgeBank (unsigned, as a sanity check), and the smoothed-count baseline (Qarkaxhija & Scholtes 2026) adapted to signs.

**C3. Signed spring dynamics: from per-node distance series to continuous-time embedding physics (a direct successor of the 2018 work).**
*Idea:* The 2018 method forecast per-node series of signed embedding distances with an LSTM. Replace it with a **continuous-time signed force model**. Node positions evolve under attractive forces along positive edges and repulsive forces along negative edges, plus a status drift for directed edges. Each new timestamped edge acts as an impulse, and the dynamics are integrated between events with a neural ODE. This brings together Graph Spring Neural ODEs (Rehmann & Bovet), DynamiSE's ODE, and Marvel et al.'s continuous-time balance dynamics. Signs are predicted from inter-node distance and velocity at query time. The fitted force law and its relaxation time can be interpreted physically.
*Must compare against:* the 2018 LSTM pipeline (reproduced from this repo on timestamped data), Graph Spring ODE (static), DynamiSE, SEMBA, JODIE/TGN, HCIM-style LSTM trajectories (if reproducible), and SGCN/SDGNN.
*Datasets:* as in C1. Also report runtime and incremental-update cost, which the 2018 paper emphasised as an advantage.

**Suggested combination:** C2 as the core evaluation framework, with C1 or C3 as the methodological contribution. This gives a paper that is both a method and a careful empirical audit, a combination the journal's reviewers tend to value.

### (d) Recommended baselines and evaluation protocol

**Baselines (minimum set):**

| Group | Methods | Implementation notes |
|---|---|---|
| Heuristic / network science | Pair's last sign (signed EdgeBank); reciprocity; node optimism and reputation; Leskovec 2010a degree and triad logistic regression; fairness/goodness (Kumar 2016); time-decayed balance and status counts; Guha 2004 trust propagation (already in `baselines/`) | Compute all features from past edges only |
| Static signed | SGCN, SDGNN, SiGAT (PyG Signed Directed); SE-SGformer (official code); optionally PASC or CopulaGNN-LSP if code is public | Train on the training period; predict test edges |
| Dynamic unsigned | TGN, TGAT, JODIE, CAWN, GraphMixer, DyGFormer, FreeDyG (DyGLib or TGM), with a 2- or 3-class edge head; EvolveGCN (snapshot) | Signs as edge features. The head predicts the sign. |
| Dynamic signed | SEMBA (code at claws-lab/semba), PolarDSN (project site), IDP-DSN, DynamiSE, SignDyG (if code available); Dang & Ignat 2018 (this repo) | Report any baseline that cannot be reproduced as such, rather than copying numbers |

**Protocol:**

1. **Tasks:** (T1) sign prediction for edges known to appear at time *t* (2-class). (T2) 3-class positive/negative/non-edge with 1:1 non-edges at the same timestamp (as in PolarDSN and IDP-DSN). Optionally (T3) signed-weight regression on the Bitcoin data.
2. **Splits:** chronological 70/15/15 by time quantile. Report transductive (both endpoints seen) and inductive (at least one unseen endpoint) subsets separately, plus a *link-forecasting* variant with fixed time horizons (Lampert et al. 2026) to avoid batch leakage.
3. **No leakage:** every structural feature (triads, status, degrees) is computed only from edges strictly before the query time. For tied timestamps, process edges in batches by timestamp.
4. **Metrics:** AUC; macro-F1 (primary); **F1 on the negative class**; binary F1 and micro-F1 for comparability; FPR at fixed recall (as in SEMBA). For T2, also per-class F1. For heuristics, also calibration (Brier score).
5. **Statistics:** at least 10 seeds (30 if feasible, as in HCIM); mean ± 95% CI; paired Wilcoxon or t-tests against the best baseline; critical-difference diagrams across datasets.
6. **Physics diagnostics:** balance degree (weak and strong) and frustration index per time window against appropriate null models; signed structural consistency per window; correlation between these and per-window prediction error (in the style of Romero et al. 2023).
7. **Reproducibility:** release code, split indices, cached negative samples, and dataset preprocessing (including timestamp provenance for Epinions).

---

## 10. Limitations of this review

- It is narrative, done by a single reviewer, and based on web search. Paywalled ScienceDirect pages could not be opened, so some *Physica A* and *Neurocomputing* 2026 entries are [P].
- Venue and acceptance notes for very recent arXiv items (2026) come from the arXiv comment field and may change. HCIM (arXiv 2605.26290) is reported as withdrawn.
- Dataset statistics differ across papers because of preprocessing (for example, Wiki-RfA counts). Use the counts from one's own pipeline.
- Asian-language and IEEE Access/Elsevier journal papers on dynamic signed prediction may be under-covered. A Scopus or Web of Science query (`"signed network*" AND (dynamic OR temporal) AND (sign OR polarity) AND prediction`, 2018–2026) is recommended before submission.

---

## 11. Items explicitly marked unverified or partial

- DySDGNN (only the Crossref title and first author seen).
- Liu, Qu, Niu & Wang (2020), FGCS: authors from a secondary index only.
- The physics and status details of the Physica A special issue (deadline extension, scope text) were not seen on the live page.
- "Huang (2025), temporal ERGM triad formation and breakage", mentioned in a 2026 survey snippet: **[UNVERIFIED]**. Do not cite.
- A 2026 zero-shot LLM sign-annotation preprint (arXiv 2606.06425): title only [P].
- Provenance of Epinions timestamps: **[UNVERIFIED]**.
