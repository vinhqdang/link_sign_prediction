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
