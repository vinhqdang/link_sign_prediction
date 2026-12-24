# Paper outline

The manuscript is in `paper/` (`stale-evidence.tex`, sections, tables, figures). This outline replaces the earlier plan, in which the evaluation audit was the main contribution; `docs/paper_plan.md` keeps that plan for reference.

**Working title:** Predicting Link Signs from Stale Evidence: Observation Delay in Dynamic Signed Networks

**Question.** How much accuracy does link sign prediction lose when the predictor sees events only after a delay, and how much of the loss can training recover?

| Section | Content | Evidence |
|---|---|---|
| 1 Introduction | Delay as a single quantity; findings; contributions | – |
| 2 Related work | Signed networks, dynamic signed models, evaluation of temporal graphs, delay in other settings | `paper/refs.bib` |
| 3 Observation delay | Definition, frozen regime, decomposition of the loss, bound on its avoidable part | – |
| 4 LagBoost | Causal signed features at three time scales, delay-randomised training, the same recipe for DyGFormer | `lsp/lag.py`, `lsp/dyg_sign.py` |
| 5 Setup | Four networks, splits, baselines, tests | `docs/lag_protocol.md` |
| 6 Results | Fresh histories, delay curves, why short delays hurt, recovered loss, unseen delays, other test periods, neural recipe, ablation | `results/lag/` |
| 7 Discussion | Implications, limitations | – |

**Rules used for the experiments.** The configuration of LagBoost was fixed on development folds and committed before any test metric of this model family was computed. Later runs add baselines, variants and test periods; they do not change that configuration.

**Open for the author.** Target venue and its requirements, funding, conflicts of interest, author contributions, and any declaration the venue requires on the tools used in preparing the work.
