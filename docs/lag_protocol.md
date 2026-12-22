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
