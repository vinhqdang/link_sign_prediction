# Fixed plan for the delay experiments

Written before any test metric of the LagBoost family was computed.

- **Development data.** Every design choice was made on the first 85% of each stream, with two rolling folds: train [0, 0.55), evaluate [0.55, 0.70); and train [0, 0.70), evaluate [0.70, 0.85). Fractions are of the full stream. The test part was never loaded during development.
- **Known in advance.** Test results of the earlier models (STEM family, heuristics, TGN, DyGFormer, SignDyG, SEMBA, IDP-DSN, PolarDSN) with fresh and frozen state were known when this method was designed.
- **Chosen configuration.** LagBoost: 8 bagged LightGBM members, 150 trees, learning rate 0.05, 15 leaves. Three time scales (1 day, 5% of the training span, no decay) plus gap features. Training mixture: 50% delay 0 and 10% each for 1, 7, 30, 90 days and frozen snapshots.
- **Tried and dropped on development data.** Random-projection walk sketches, memories that store prediction residuals, last-event sequences, uniform mixture, no gap features, two time scales.
- **Primary comparisons.** (1) LagBoost against every baseline at delay 0. (2) LagBoost against FreshBoost at each delay. (3) The same recipe in DyGFormer. Each is reported whatever its direction.
- **Test runs.** One run per model and seed. The configuration is not changed after seeing test results.

## Added after the first test results

None of these changes the LagBoost configuration.

- **Timely baselines.** An internal review found that TGN memory (updated once per batch of 200) and the refitted degree and triad model (features frozen for each of 20 chunks) saw older histories than the stated delay. Both were rerun with histories that follow the delay: `TGN-timely` and `leskovec-live`.
- **CausalNN (`STEM-N`) under every delay.**
- **`LagBoost-finite`:** trained without frozen snapshots, to test delays that are really absent from training.
- **`LagBoost-D`:** receives the staleness as an input.
- **Three other chronological cuts** (training on 50, 60 and 80% of the events).
- **Tests.** DeLong's test and a bootstrap over sources were replaced by a pigeonhole bootstrap over sources and targets, which is more conservative.

## Confirmation on networks not used in development

Written before any model was run on these networks. The three other cuts of the four main networks overlap the development folds (50% and 60% cuts) or the main test part (80% cut), so they are a sensitivity check and not independent evidence.

- **Selection rule.** Public signed networks with directed edges and timestamps of one day or finer, not used before in this project. Four candidates were inspected (size, time stamps, sign balance only). KONECT *chess* is excluded (monthly timestamps) and KONECT *wikiconflict* is excluded (undirected). Correction (added after the runs): an undated Epinions network had been used earlier in this project for static baselines on a random split; neither network had been used for LagBoost.
- **Networks.** *Epinions* (KONECT, trust and distrust with dates; the ratings stamped with the first day are an undated import and are removed) and *Reddit titles* (SNAP, hyperlinks in post titles; related to the Reddit network in the main study, but different posts).
- **Models.** LagBoost and FreshBoost with the unchanged configuration, CausalLR and CausalNN with their usual selection on the validation part, and the live degree and triad model. Three seeds (one for the last). Split 70/15/15, all six regimes.
- **Questions.** (1) Is LagBoost at least as accurate as the baselines at delay 0? (2) Does LagBoost exceed FreshBoost at delays of 1 to 90 days and in the frozen regime? Results are reported whatever their direction, and nothing is tuned on them.

## Revision experiments

Written after all results above were known and before any result of this section was computed. The LagBoost and FreshBoost configurations stay unchanged. All results are reported whatever their direction. Items 2 to 6 explain or stress the earlier findings; they are not used to select a new model.

1. **LagBoost-D, correction.** The frozen-regime input was the time since the first *hidden* event, which reads a hidden timestamp and breaks the observation model. It becomes the time since the snapshot, `t - T_freeze`, where `T_freeze` is the time of the last event in the snapshot (the stream start if it is empty). Same seeds, all four main networks. The old numbers are replaced.
2. **Clock of the decay.** Under delay, decayed features shrink because the query is later than the last visible event, also for events that remain visible. Variants: *query clock* (current: age = t - t_i), *cutoff clock* (age = (t - d) - t_i, or T_freeze - t_i when frozen; all features, gaps included), *cutoff clock with log(1+d) as input*, and *no decay* (only the features without decay, no gaps). Each except the one with d as input is trained fresh and with the LagBoost mixture. Question: how much of the FreshBoost loss disappears when only the clock changes? That part cannot be missing information. All six networks, 3 seeds.
3. **Feature ladder.** Mixture training on counters; + pair; + gaps; + triads; + status; + spring (= LagBoost). All six regimes, six networks, 3 seeds.
4. **Which hidden information matters.** FreshBoost is applied to delayed features in which one group (counters of the source, counters of the target, pair, triads, status and spring, gaps) is replaced by its delay-0 values. The recovered AUC is attributed to that group. No retraining.
5. **Other arrival processes.** With weights unchanged (nothing retrained): *random delay*, D_i exponential with mean 1, 7, 30, 90 days, independent per event, with out-of-order arrival; *periodic refresh*, history updated every 1, 7, 30, 90 days; *late negatives*, negative events delayed by 1, 7, 30, 90 days and positive events immediate. Six networks, 3 seeds.
6. **A signed temporal model under delay.** SignDyG (our implementation, without the class weight, the better variant on Bitcoin) trained fresh and evaluated in all six regimes, and trained with the LagBoost mixture (SignDyG-delay), with the checkpoint rule applied to the mean validation metrics over the regimes. Bitcoin networks 3 seeds; Wiki-RfA and Reddit as many seeds as the GPU quota allows, at least one.
7. **Statistics.** Intervals for the AUC loss of FreshBoost and for the log-loss terms; sensitivity of the main comparisons to the resampling unit (time blocks of 7 days; target nodes, that is candidates, for Wiki-RfA; nodes in either role); non-inferiority of LagBoost to FreshBoost at delay 0 with a margin of 0.005 AUC. The margin was set after the point estimates were known.
8. **Calibration.** Platt scaling fitted on validation predictions of the same regime, then log loss and Brier score on test, for every model whose validation predictions can be produced.
9. **Cost.** Feature time, training time, inference time and peak memory, with the hardware stated.

Audit made for this revision: for all six networks and all delays up to 90 days, no test query has its visibility cutoff before the end of the training part, so fitted parameters never use a training event that is still hidden at test time. The validation part does overlap: at 90 days, between 11 and 67% of the test queries have a cutoff before the end of validation. Early stopping and threshold selection on validation labels are therefore treated as made offline.

## Second revision: validation availability and arrival realisations

Fixed on 23 December 2026, before any of these runs. No configuration of LagBoost changes. All
of it is a sensitivity analysis, planned after the main results were known.

1. **Validation labels that have arrived (embargo).** For a delay of d = 90 days, model selection
   may use only validation events with T < T[c2] - d, where T[c2] is the time of the first test
   event. This is the strictest rule: every label used is visible to every test query. Bitcoin-Alpha
   keeps 2,603 of its 3,628 validation events; every other network keeps more than 3,000.
   - SignDyG (no class weight) and SignDyG-delay: Bitcoin-OTC seeds 0-2 and Wiki-RfA seed 1. One
     training run keeps two checkpoints, one chosen on the whole validation part and one on the
     embargoed part, each with its own patience of 20. The training steps are the same, so the
     comparison is paired.
   - CausalNN: early stopping on the embargoed part, four main networks, seeds 0-2.
   - All models with stored validation predictions: macro-F1 threshold and Platt scaling
     refitted on the embargoed part, at 90 days.
   - Question: do the AUC at 90 days and the order of LagBoost, SignDyG, SignDyG-delay and
     CausalNN change? Results are reported whatever they are.
2. **Arrival realisations.** Random delays: five independent draws of the exponential vector
   (the draw used so far and four new ones). Periodic refresh: five phases, k/5 of the period.
   FreshBoost and LagBoost see the same realisation. All six networks, model seeds 0-2. Reported:
   mean and standard deviation over realisations of the AUC difference, and a two-way bootstrap
   interval for the difference averaged over realisations.
3. **Resampling units** for the main comparisons (one-day loss, gain at 90 days, leads at delay 0)
   go into one appendix table. In Wiki-RfA an election is a set of votes on one candidate, so
   resampling candidates keeps every election whole.
