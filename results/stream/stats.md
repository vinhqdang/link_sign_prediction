# Streaming protocol: statistics (lsp.stats)

- Test subsets: all, inductive, new_pair (omitted where equal to all). States: stream, frozen.
- AUC mean ± std: over seeds (results.csv). AUC 95% CI: bootstrap of the test events (1000 resamples, RNG seed 20260101) on seed-averaged probabilities. Seed-averaged AUC can differ slightly from the seed mean.
- ΔAUC = AUC(model) − AUC(reference) on seed-averaged probabilities, with a paired bootstrap 95% CI (same resamples for both). Positive ΔAUC: the model ranks test events better than the reference.
- DeLong p: two-sided, Sun and Xu (2014) fast form, on seed-averaged probabilities. Holm: adjusted across the baselines compared with the same reference in the same dataset × state × subset. n/a for constant predictors with an undefined variance.
- Wilcoxon p (seeds): two-sided signed-rank over paired seeds; n/a unless both models vary across seeds. With 10 seeds the smallest attainable two-sided p is 0.002.
- Seed-averaged probabilities use the seeds that have saved predictions; the last column of the paired table gives the seed counts (metrics / predictions). A mismatch between model and reference is a deviation.

## 1. Descriptive: mean ± std over seeds, and AUC 95% CI

| dataset | state | subset | model | seeds | AUC | AUC 95% CI | macro-F1 | F1 (neg) |
|---|---|---|---|---|---|---|---|---|
| bitcoin-alpha | frozen | all | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.458 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | frozen | all | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.458 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | frozen | all | SignedEdgeBank+Rev | 10 | 0.518 ± 0.000 | [0.509, 0.528] | 0.502 ± 0.000 | 0.091 ± 0.000 |
| bitcoin-alpha | frozen | all | Optimism | 10 | 0.376 ± 0.000 | [0.350, 0.404] | 0.466 ± 0.000 | 0.020 ± 0.000 |
| bitcoin-alpha | frozen | all | Reputation | 10 | 0.474 ± 0.000 | [0.448, 0.497] | 0.493 ± 0.000 | 0.066 ± 0.000 |
| bitcoin-alpha | frozen | all | OptRep | 10 | 0.434 ± 0.000 | [0.409, 0.458] | 0.489 ± 0.000 | 0.062 ± 0.000 |
| bitcoin-alpha | frozen | all | DecayedBalance | 10 | 0.445 ± 0.000 | [0.425, 0.466] | 0.484 ± 0.000 | 0.051 ± 0.000 |
| bitcoin-alpha | frozen | all | DecayedStatus | 10 | 0.476 ± 0.000 | [0.447, 0.506] | 0.458 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | frozen | all | STEM-const | 10 | 0.538 ± 0.001 | [0.510, 0.565] | 0.466 ± 0.002 | 0.015 ± 0.004 |
| bitcoin-alpha | frozen | all | STEM | 10 | 0.534 ± 0.002 | [0.506, 0.562] | 0.470 ± 0.003 | 0.022 ± 0.006 |
| bitcoin-alpha | frozen | all | STEM-full | 10 | 0.489 ± 0.002 | [0.461, 0.517] | 0.509 ± 0.004 | 0.101 ± 0.008 |
| bitcoin-alpha | frozen | all | STEM-N | 10 | 0.504 ± 0.029 | [0.461, 0.515] | 0.492 ± 0.009 | 0.066 ± 0.020 |
| bitcoin-alpha | frozen | all | leskovec-static | 10 | 0.472 ± 0.000 | [0.443, 0.499] | 0.542 ± 0.000 | 0.195 ± 0.000 |
| bitcoin-alpha | frozen | all | sgcn-static | 10 | 0.468 ± 0.014 | [0.446, 0.501] | 0.487 ± 0.003 | 0.084 ± 0.016 |
| bitcoin-alpha | frozen | all | leskovec-refit | 10 | 0.472 ± 0.000 | [0.443, 0.499] | 0.542 ± 0.000 | 0.195 ± 0.000 |
| bitcoin-alpha | frozen | all | status-refit | 10 | 0.653 ± 0.000 | [0.625, 0.681] | 0.662 ± 0.000 | 0.405 ± 0.000 |
| bitcoin-alpha | frozen | inductive | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.468 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | frozen | inductive | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.468 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | frozen | inductive | SignedEdgeBank+Rev | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.468 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | frozen | inductive | Optimism | 10 | 0.439 ± 0.000 | [0.408, 0.469] | 0.470 ± 0.000 | 0.006 ± 0.000 |
| bitcoin-alpha | frozen | inductive | Reputation | 10 | 0.526 ± 0.000 | [0.498, 0.552] | 0.480 ± 0.000 | 0.024 ± 0.000 |
| bitcoin-alpha | frozen | inductive | OptRep | 10 | 0.465 ± 0.000 | [0.429, 0.499] | 0.482 ± 0.000 | 0.029 ± 0.000 |
| bitcoin-alpha | frozen | inductive | DecayedBalance | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.468 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | frozen | inductive | DecayedStatus | 10 | 0.464 ± 0.000 | [0.433, 0.496] | 0.468 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | frozen | inductive | STEM-const | 10 | 0.589 ± 0.002 | [0.554, 0.625] | 0.473 ± 0.002 | 0.010 ± 0.003 |
| bitcoin-alpha | frozen | inductive | STEM | 10 | 0.592 ± 0.002 | [0.557, 0.627] | 0.475 ± 0.001 | 0.013 ± 0.002 |
| bitcoin-alpha | frozen | inductive | STEM-full | 10 | 0.440 ± 0.001 | [0.407, 0.474] | 0.490 ± 0.003 | 0.045 ± 0.007 |
| bitcoin-alpha | frozen | inductive | STEM-N | 10 | 0.525 ± 0.058 | [0.448, 0.515] | 0.480 ± 0.005 | 0.024 ± 0.011 |
| bitcoin-alpha | frozen | inductive | leskovec-static | 10 | 0.474 ± 0.000 | [0.440, 0.509] | 0.520 ± 0.000 | 0.138 ± 0.000 |
| bitcoin-alpha | frozen | inductive | sgcn-static | 10 | 0.545 ± 0.030 | [0.518, 0.582] | 0.495 ± 0.004 | 0.089 ± 0.019 |
| bitcoin-alpha | frozen | inductive | leskovec-refit | 10 | 0.474 ± 0.000 | [0.440, 0.509] | 0.520 ± 0.000 | 0.138 ± 0.000 |
| bitcoin-alpha | frozen | inductive | status-refit | 10 | 0.615 ± 0.000 | [0.580, 0.648] | 0.619 ± 0.000 | 0.304 ± 0.000 |
| bitcoin-alpha | stream | all | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.458 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | stream | all | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.458 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | stream | all | SignedEdgeBank+Rev | 10 | 0.502 ± 0.000 | [0.485, 0.520] | 0.507 ± 0.000 | 0.095 ± 0.000 |
| bitcoin-alpha | stream | all | Optimism | 10 | 0.387 ± 0.000 | [0.364, 0.411] | 0.449 ± 0.000 | 0.018 ± 0.000 |
| bitcoin-alpha | stream | all | Reputation | 10 | 0.676 ± 0.000 | [0.654, 0.699] | 0.523 ± 0.000 | 0.126 ± 0.000 |
| bitcoin-alpha | stream | all | OptRep | 10 | 0.684 ± 0.000 | [0.662, 0.706] | 0.529 ± 0.000 | 0.137 ± 0.000 |
| bitcoin-alpha | stream | all | DecayedBalance | 10 | 0.612 ± 0.000 | [0.587, 0.637] | 0.581 ± 0.000 | 0.240 ± 0.000 |
| bitcoin-alpha | stream | all | DecayedStatus | 10 | 0.692 ± 0.000 | [0.663, 0.719] | 0.678 ± 0.000 | 0.430 ± 0.000 |
| bitcoin-alpha | stream | all | STEM-const | 10 | 0.846 ± 0.004 | [0.836, 0.873] | 0.770 ± 0.004 | 0.604 ± 0.008 |
| bitcoin-alpha | stream | all | STEM | 10 | 0.848 ± 0.004 | [0.838, 0.875] | 0.769 ± 0.004 | 0.604 ± 0.008 |
| bitcoin-alpha | stream | all | STEM-full | 10 | 0.865 ± 0.001 | [0.848, 0.883] | 0.765 ± 0.006 | 0.600 ± 0.007 |
| bitcoin-alpha | stream | all | STEM-N | 10 | 0.860 ± 0.004 | [0.849, 0.886] | 0.769 ± 0.009 | 0.608 ± 0.012 |
| bitcoin-alpha | stream | all | leskovec-static | 10 | 0.472 ± 0.000 | [0.443, 0.499] | 0.542 ± 0.000 | 0.195 ± 0.000 |
| bitcoin-alpha | stream | all | sgcn-static | 10 | 0.468 ± 0.014 | [0.446, 0.501] | 0.487 ± 0.003 | 0.084 ± 0.016 |
| bitcoin-alpha | stream | all | leskovec-refit | 10 | 0.799 ± 0.000 | [0.779, 0.820] | 0.699 ± 0.000 | 0.485 ± 0.000 |
| bitcoin-alpha | stream | all | status-refit | 10 | 0.698 ± 0.000 | [0.671, 0.726] | 0.668 ± 0.000 | 0.440 ± 0.000 |
| bitcoin-alpha | stream | all | TGN | 10 | 0.815 ± 0.004 | [0.801, 0.841] | 0.693 ± 0.015 | 0.468 ± 0.031 |
| bitcoin-alpha | stream | all | DyGFormer | 3 | 0.821 ± 0.006 | [0.808, 0.846] | 0.714 ± 0.015 | 0.503 ± 0.029 |
| bitcoin-alpha | stream | all | SignDyG-reimpl | 3 | 0.822 ± 0.010 | [0.807, 0.845] | 0.718 ± 0.020 | 0.514 ± 0.034 |
| bitcoin-alpha | stream | all | SignDyG-reimpl-noPW | 1 | 0.834 ± – | [0.812, 0.852] | 0.746 ± – | 0.573 ± – |
| bitcoin-alpha | stream | all | SEMBA | 3 | 0.679 ± 0.018 | [0.675, 0.721] | 0.591 ± 0.039 | 0.302 ± 0.077 |
| bitcoin-alpha | stream | all | SEMBA-orig | 3 | 0.693 ± 0.027 | [0.680, 0.729] | 0.637 ± 0.014 | 0.374 ± 0.032 |
| bitcoin-alpha | stream | all | SEMBA-orig-noleak | 3 | 0.621 ± 0.024 | [0.600, 0.651] | 0.570 ± 0.012 | 0.251 ± 0.013 |
| bitcoin-alpha | stream | all | IDP-DSN | 3 | 0.532 ± 0.058 | [0.518, 0.567] | 0.515 ± 0.003 | 0.141 ± 0.006 |
| bitcoin-alpha | stream | all | PolarDSN | 3 | 0.642 ± 0.032 | [0.622, 0.680] | 0.640 ± 0.006 | 0.362 ± 0.011 |
| bitcoin-alpha | stream | inductive | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.468 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | stream | inductive | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.468 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-alpha | stream | inductive | SignedEdgeBank+Rev | 10 | 0.489 ± 0.000 | [0.471, 0.509] | 0.509 ± 0.000 | 0.080 ± 0.000 |
| bitcoin-alpha | stream | inductive | Optimism | 10 | 0.411 ± 0.000 | [0.383, 0.439] | 0.457 ± 0.000 | 0.012 ± 0.000 |
| bitcoin-alpha | stream | inductive | Reputation | 10 | 0.723 ± 0.000 | [0.696, 0.749] | 0.547 ± 0.000 | 0.155 ± 0.000 |
| bitcoin-alpha | stream | inductive | OptRep | 10 | 0.733 ± 0.000 | [0.705, 0.758] | 0.556 ± 0.000 | 0.173 ± 0.000 |
| bitcoin-alpha | stream | inductive | DecayedBalance | 10 | 0.665 ± 0.000 | [0.636, 0.692] | 0.578 ± 0.000 | 0.219 ± 0.000 |
| bitcoin-alpha | stream | inductive | DecayedStatus | 10 | 0.661 ± 0.000 | [0.623, 0.695] | 0.640 ± 0.000 | 0.342 ± 0.000 |
| bitcoin-alpha | stream | inductive | STEM-const | 10 | 0.833 ± 0.006 | [0.818, 0.868] | 0.738 ± 0.005 | 0.535 ± 0.010 |
| bitcoin-alpha | stream | inductive | STEM | 10 | 0.837 ± 0.006 | [0.822, 0.871] | 0.738 ± 0.006 | 0.536 ± 0.010 |
| bitcoin-alpha | stream | inductive | STEM-full | 10 | 0.849 ± 0.001 | [0.826, 0.873] | 0.726 ± 0.007 | 0.516 ± 0.008 |
| bitcoin-alpha | stream | inductive | STEM-N | 10 | 0.841 ± 0.005 | [0.827, 0.874] | 0.734 ± 0.011 | 0.531 ± 0.016 |
| bitcoin-alpha | stream | inductive | leskovec-static | 10 | 0.474 ± 0.000 | [0.440, 0.509] | 0.520 ± 0.000 | 0.138 ± 0.000 |
| bitcoin-alpha | stream | inductive | sgcn-static | 10 | 0.545 ± 0.030 | [0.518, 0.582] | 0.495 ± 0.004 | 0.089 ± 0.019 |
| bitcoin-alpha | stream | inductive | leskovec-refit | 10 | 0.791 ± 0.000 | [0.764, 0.817] | 0.673 ± 0.000 | 0.425 ± 0.000 |
| bitcoin-alpha | stream | inductive | status-refit | 10 | 0.661 ± 0.000 | [0.623, 0.696] | 0.636 ± 0.000 | 0.364 ± 0.000 |
| bitcoin-alpha | stream | inductive | TGN | 10 | 0.802 ± 0.006 | [0.781, 0.835] | 0.671 ± 0.014 | 0.414 ± 0.028 |
| bitcoin-alpha | stream | inductive | DyGFormer | 3 | 0.813 ± 0.005 | [0.794, 0.846] | 0.686 ± 0.008 | 0.436 ± 0.017 |
| bitcoin-alpha | stream | inductive | SignDyG-reimpl | 3 | 0.816 ± 0.004 | [0.799, 0.849] | 0.691 ± 0.013 | 0.449 ± 0.022 |
| bitcoin-alpha | stream | inductive | SignDyG-reimpl-noPW | 1 | 0.828 ± – | [0.802, 0.853] | 0.719 ± – | 0.510 ± – |
| bitcoin-alpha | stream | inductive | SEMBA | 3 | 0.667 ± 0.002 | [0.657, 0.717] | 0.562 ± 0.037 | 0.226 ± 0.079 |
| bitcoin-alpha | stream | inductive | SEMBA-orig | 3 | 0.720 ± 0.013 | [0.701, 0.763] | 0.638 ± 0.012 | 0.360 ± 0.028 |
| bitcoin-alpha | stream | inductive | SEMBA-orig-noleak | 3 | 0.634 ± 0.016 | [0.611, 0.670] | 0.546 ± 0.004 | 0.190 ± 0.030 |
| bitcoin-alpha | stream | inductive | IDP-DSN | 3 | 0.521 ± 0.038 | [0.485, 0.550] | 0.503 ± 0.009 | 0.104 ± 0.014 |
| bitcoin-alpha | stream | inductive | PolarDSN | 3 | 0.578 ± 0.038 | [0.550, 0.623] | 0.621 ± 0.002 | 0.307 ± 0.004 |
| bitcoin-otc | frozen | all | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | frozen | all | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | frozen | all | SignedEdgeBank+Rev | 10 | 0.491 ± 0.000 | [0.484, 0.498] | 0.466 ± 0.000 | 0.008 ± 0.000 |
| bitcoin-otc | frozen | all | Optimism | 10 | 0.399 ± 0.000 | [0.377, 0.417] | 0.470 ± 0.000 | 0.020 ± 0.000 |
| bitcoin-otc | frozen | all | Reputation | 10 | 0.618 ± 0.000 | [0.598, 0.637] | 0.448 ± 0.000 | 0.275 ± 0.000 |
| bitcoin-otc | frozen | all | OptRep | 10 | 0.527 ± 0.000 | [0.506, 0.547] | 0.502 ± 0.000 | 0.082 ± 0.000 |
| bitcoin-otc | frozen | all | DecayedBalance | 10 | 0.512 ± 0.000 | [0.496, 0.527] | 0.491 ± 0.000 | 0.060 ± 0.000 |
| bitcoin-otc | frozen | all | DecayedStatus | 10 | 0.629 ± 0.000 | [0.605, 0.656] | 0.587 ± 0.000 | 0.245 ± 0.000 |
| bitcoin-otc | frozen | all | STEM-const | 10 | 0.666 ± 0.001 | [0.644, 0.688] | 0.578 ± 0.012 | 0.237 ± 0.022 |
| bitcoin-otc | frozen | all | STEM | 10 | 0.673 ± 0.001 | [0.651, 0.694] | 0.609 ± 0.013 | 0.298 ± 0.026 |
| bitcoin-otc | frozen | all | STEM-full | 10 | 0.615 ± 0.001 | [0.593, 0.638] | 0.573 ± 0.002 | 0.235 ± 0.003 |
| bitcoin-otc | frozen | all | STEM-N | 10 | 0.641 ± 0.015 | [0.617, 0.658] | 0.569 ± 0.013 | 0.224 ± 0.028 |
| bitcoin-otc | frozen | all | leskovec-static | 10 | 0.644 ± 0.000 | [0.623, 0.665] | 0.599 ± 0.000 | 0.289 ± 0.000 |
| bitcoin-otc | frozen | all | sgcn-static | 10 | 0.644 ± 0.005 | [0.634, 0.675] | 0.586 ± 0.008 | 0.332 ± 0.016 |
| bitcoin-otc | frozen | all | leskovec-refit | 10 | 0.644 ± 0.000 | [0.623, 0.665] | 0.599 ± 0.000 | 0.289 ± 0.000 |
| bitcoin-otc | frozen | all | status-refit | 10 | 0.650 ± 0.000 | [0.627, 0.675] | 0.600 ± 0.000 | 0.288 ± 0.000 |
| bitcoin-otc | frozen | inductive | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | frozen | inductive | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | frozen | inductive | SignedEdgeBank+Rev | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | frozen | inductive | Optimism | 10 | 0.330 ± 0.000 | [0.304, 0.354] | 0.465 ± 0.000 | 0.008 ± 0.000 |
| bitcoin-otc | frozen | inductive | Reputation | 10 | 0.612 ± 0.000 | [0.594, 0.628] | 0.354 ± 0.000 | 0.282 ± 0.000 |
| bitcoin-otc | frozen | inductive | OptRep | 10 | 0.461 ± 0.000 | [0.434, 0.488] | 0.487 ± 0.000 | 0.053 ± 0.000 |
| bitcoin-otc | frozen | inductive | DecayedBalance | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | frozen | inductive | DecayedStatus | 10 | 0.666 ± 0.000 | [0.635, 0.696] | 0.602 ± 0.000 | 0.272 ± 0.000 |
| bitcoin-otc | frozen | inductive | STEM-const | 10 | 0.692 ± 0.002 | [0.666, 0.719] | 0.572 ± 0.017 | 0.229 ± 0.033 |
| bitcoin-otc | frozen | inductive | STEM | 10 | 0.706 ± 0.002 | [0.680, 0.732] | 0.617 ± 0.019 | 0.317 ± 0.036 |
| bitcoin-otc | frozen | inductive | STEM-full | 10 | 0.534 ± 0.002 | [0.503, 0.564] | 0.533 ± 0.003 | 0.154 ± 0.005 |
| bitcoin-otc | frozen | inductive | STEM-N | 10 | 0.631 ± 0.032 | [0.597, 0.648] | 0.549 ± 0.019 | 0.189 ± 0.042 |
| bitcoin-otc | frozen | inductive | leskovec-static | 10 | 0.603 ± 0.000 | [0.576, 0.630] | 0.587 ± 0.000 | 0.269 ± 0.000 |
| bitcoin-otc | frozen | inductive | sgcn-static | 10 | 0.667 ± 0.008 | [0.645, 0.693] | 0.563 ± 0.010 | 0.346 ± 0.015 |
| bitcoin-otc | frozen | inductive | leskovec-refit | 10 | 0.603 ± 0.000 | [0.576, 0.630] | 0.587 ± 0.000 | 0.269 ± 0.000 |
| bitcoin-otc | frozen | inductive | status-refit | 10 | 0.691 ± 0.000 | [0.664, 0.719] | 0.615 ± 0.000 | 0.310 ± 0.000 |
| bitcoin-otc | stream | all | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | stream | all | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | stream | all | SignedEdgeBank+Rev | 10 | 0.678 ± 0.000 | [0.665, 0.692] | 0.541 ± 0.000 | 0.153 ± 0.000 |
| bitcoin-otc | stream | all | Optimism | 10 | 0.698 ± 0.000 | [0.676, 0.719] | 0.682 ± 0.000 | 0.437 ± 0.000 |
| bitcoin-otc | stream | all | Reputation | 10 | 0.808 ± 0.000 | [0.791, 0.827] | 0.732 ± 0.000 | 0.520 ± 0.000 |
| bitcoin-otc | stream | all | OptRep | 10 | 0.840 ± 0.000 | [0.824, 0.858] | 0.736 ± 0.000 | 0.554 ± 0.000 |
| bitcoin-otc | stream | all | DecayedBalance | 10 | 0.760 ± 0.000 | [0.739, 0.773] | 0.690 ± 0.000 | 0.446 ± 0.000 |
| bitcoin-otc | stream | all | DecayedStatus | 10 | 0.624 ± 0.000 | [0.598, 0.648] | 0.639 ± 0.000 | 0.357 ± 0.000 |
| bitcoin-otc | stream | all | STEM-const | 10 | 0.910 ± 0.000 | [0.900, 0.921] | 0.806 ± 0.001 | 0.664 ± 0.003 |
| bitcoin-otc | stream | all | STEM | 10 | 0.909 ± 0.000 | [0.898, 0.919] | 0.803 ± 0.005 | 0.657 ± 0.009 |
| bitcoin-otc | stream | all | STEM-full | 10 | 0.919 ± 0.000 | [0.908, 0.930] | 0.816 ± 0.005 | 0.678 ± 0.010 |
| bitcoin-otc | stream | all | STEM-N | 10 | 0.918 ± 0.003 | [0.911, 0.931] | 0.814 ± 0.008 | 0.676 ± 0.015 |
| bitcoin-otc | stream | all | leskovec-static | 10 | 0.644 ± 0.000 | [0.623, 0.665] | 0.599 ± 0.000 | 0.289 ± 0.000 |
| bitcoin-otc | stream | all | sgcn-static | 10 | 0.644 ± 0.005 | [0.634, 0.675] | 0.586 ± 0.008 | 0.332 ± 0.016 |
| bitcoin-otc | stream | all | leskovec-refit | 10 | 0.824 ± 0.000 | [0.806, 0.841] | 0.736 ± 0.000 | 0.546 ± 0.000 |
| bitcoin-otc | stream | all | status-refit | 10 | 0.693 ± 0.000 | [0.671, 0.718] | 0.637 ± 0.000 | 0.379 ± 0.000 |
| bitcoin-otc | stream | all | TGN | 10 | 0.909 ± 0.003 | [0.904, 0.926] | 0.809 ± 0.012 | 0.667 ± 0.023 |
| bitcoin-otc | stream | all | DyGFormer | 3 | 0.907 ± 0.003 | [0.899, 0.920] | 0.773 ± 0.001 | 0.606 ± 0.009 |
| bitcoin-otc | stream | all | SignDyG-reimpl | 3 | 0.906 ± 0.002 | [0.905, 0.926] | 0.790 ± 0.007 | 0.632 ± 0.015 |
| bitcoin-otc | stream | all | SEMBA | 3 | 0.783 ± 0.010 | [0.783, 0.816] | 0.662 ± 0.013 | 0.440 ± 0.032 |
| bitcoin-otc | stream | all | SEMBA-orig | 3 | 0.781 ± 0.046 | [0.786, 0.819] | 0.674 ± 0.020 | 0.448 ± 0.038 |
| bitcoin-otc | stream | all | SEMBA-orig-noleak | 3 | 0.734 ± 0.031 | [0.737, 0.771] | 0.622 ± 0.022 | 0.383 ± 0.039 |
| bitcoin-otc | stream | all | IDP-DSN | 1 | 0.718 ± – | [0.697, 0.738] | 0.638 ± – | 0.400 ± – |
| bitcoin-otc | stream | all | PolarDSN | 3 | 0.845 ± 0.008 | [0.839, 0.869] | 0.755 ± 0.009 | 0.566 ± 0.017 |
| bitcoin-otc | stream | inductive | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | stream | inductive | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.462 ± 0.000 | 0.000 ± 0.000 |
| bitcoin-otc | stream | inductive | SignedEdgeBank+Rev | 10 | 0.683 ± 0.000 | [0.668, 0.698] | 0.526 ± 0.000 | 0.123 ± 0.000 |
| bitcoin-otc | stream | inductive | Optimism | 10 | 0.738 ± 0.000 | [0.712, 0.763] | 0.741 ± 0.000 | 0.542 ± 0.000 |
| bitcoin-otc | stream | inductive | Reputation | 10 | 0.796 ± 0.000 | [0.773, 0.816] | 0.709 ± 0.000 | 0.475 ± 0.000 |
| bitcoin-otc | stream | inductive | OptRep | 10 | 0.847 ± 0.000 | [0.826, 0.867] | 0.743 ± 0.000 | 0.568 ± 0.000 |
| bitcoin-otc | stream | inductive | DecayedBalance | 10 | 0.736 ± 0.000 | [0.712, 0.753] | 0.661 ± 0.000 | 0.387 ± 0.000 |
| bitcoin-otc | stream | inductive | DecayedStatus | 10 | 0.679 ± 0.000 | [0.649, 0.706] | 0.687 ± 0.000 | 0.445 ± 0.000 |
| bitcoin-otc | stream | inductive | STEM-const | 10 | 0.926 ± 0.000 | [0.912, 0.938] | 0.839 ± 0.001 | 0.720 ± 0.001 |
| bitcoin-otc | stream | inductive | STEM | 10 | 0.924 ± 0.000 | [0.910, 0.937] | 0.837 ± 0.003 | 0.716 ± 0.006 |
| bitcoin-otc | stream | inductive | STEM-full | 10 | 0.930 ± 0.000 | [0.916, 0.944] | 0.847 ± 0.004 | 0.733 ± 0.007 |
| bitcoin-otc | stream | inductive | STEM-N | 10 | 0.930 ± 0.002 | [0.919, 0.945] | 0.846 ± 0.005 | 0.731 ± 0.009 |
| bitcoin-otc | stream | inductive | leskovec-static | 10 | 0.603 ± 0.000 | [0.576, 0.630] | 0.587 ± 0.000 | 0.269 ± 0.000 |
| bitcoin-otc | stream | inductive | sgcn-static | 10 | 0.667 ± 0.008 | [0.645, 0.693] | 0.563 ± 0.010 | 0.346 ± 0.015 |
| bitcoin-otc | stream | inductive | leskovec-refit | 10 | 0.827 ± 0.000 | [0.803, 0.850] | 0.737 ± 0.000 | 0.551 ± 0.000 |
| bitcoin-otc | stream | inductive | status-refit | 10 | 0.726 ± 0.000 | [0.694, 0.754] | 0.666 ± 0.000 | 0.419 ± 0.000 |
| bitcoin-otc | stream | inductive | TGN | 10 | 0.920 ± 0.003 | [0.911, 0.938] | 0.836 ± 0.012 | 0.714 ± 0.023 |
| bitcoin-otc | stream | inductive | DyGFormer | 3 | 0.925 ± 0.003 | [0.913, 0.941] | 0.814 ± 0.005 | 0.675 ± 0.010 |
| bitcoin-otc | stream | inductive | SignDyG-reimpl | 3 | 0.922 ± 0.003 | [0.914, 0.942] | 0.824 ± 0.009 | 0.691 ± 0.016 |
| bitcoin-otc | stream | inductive | SEMBA | 3 | 0.787 ± 0.013 | [0.783, 0.824] | 0.663 ± 0.026 | 0.431 ± 0.057 |
| bitcoin-otc | stream | inductive | SEMBA-orig | 3 | 0.803 ± 0.043 | [0.798, 0.841] | 0.706 ± 0.010 | 0.493 ± 0.021 |
| bitcoin-otc | stream | inductive | SEMBA-orig-noleak | 3 | 0.723 ± 0.055 | [0.725, 0.768] | 0.623 ± 0.049 | 0.373 ± 0.082 |
| bitcoin-otc | stream | inductive | IDP-DSN | 1 | 0.675 ± – | [0.646, 0.704] | 0.618 ± – | 0.385 ± – |
| bitcoin-otc | stream | inductive | PolarDSN | 3 | 0.818 ± 0.009 | [0.805, 0.847] | 0.750 ± 0.009 | 0.555 ± 0.018 |
| reddit-body | stream | all | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.482 ± 0.000 | 0.000 ± 0.000 |
| reddit-body | stream | all | SignedEdgeBank | 10 | 0.518 ± 0.000 | [0.508, 0.528] | 0.556 ± 0.000 | 0.159 ± 0.000 |
| reddit-body | stream | all | SignedEdgeBank+Rev | 10 | 0.609 ± 0.000 | [0.599, 0.619] | 0.558 ± 0.000 | 0.168 ± 0.000 |
| reddit-body | stream | all | Optimism | 10 | 0.682 ± 0.000 | [0.674, 0.691] | 0.533 ± 0.000 | 0.184 ± 0.000 |
| reddit-body | stream | all | Reputation | 10 | 0.662 ± 0.000 | [0.653, 0.670] | 0.523 ± 0.000 | 0.154 ± 0.000 |
| reddit-body | stream | all | OptRep | 10 | 0.685 ± 0.000 | [0.677, 0.693] | 0.528 ± 0.000 | 0.169 ± 0.000 |
| reddit-body | stream | all | DecayedBalance | 10 | 0.516 ± 0.000 | [0.506, 0.527] | 0.483 ± 0.000 | 0.085 ± 0.000 |
| reddit-body | stream | all | DecayedStatus | 10 | 0.487 ± 0.000 | [0.477, 0.496] | 0.500 ± 0.000 | 0.064 ± 0.000 |
| reddit-body | stream | all | STEM-const | 10 | 0.739 ± 0.002 | [0.744, 0.762] | 0.613 ± 0.001 | 0.284 ± 0.003 |
| reddit-body | stream | all | STEM | 10 | 0.739 ± 0.002 | [0.743, 0.762] | 0.613 ± 0.001 | 0.285 ± 0.003 |
| reddit-body | stream | all | STEM-full | 10 | 0.780 ± 0.000 | [0.772, 0.789] | 0.617 ± 0.001 | 0.298 ± 0.004 |
| reddit-body | stream | all | STEM-N | 10 | 0.785 ± 0.001 | [0.781, 0.798] | 0.622 ± 0.002 | 0.307 ± 0.004 |
| reddit-body | stream | all | leskovec-static | 10 | 0.737 ± 0.000 | [0.728, 0.746] | 0.608 ± 0.000 | 0.276 ± 0.000 |
| reddit-body | stream | all | sgcn-static | 10 | 0.619 ± 0.006 | [0.634, 0.655] | 0.539 ± 0.004 | 0.169 ± 0.009 |
| reddit-body | stream | all | leskovec-refit | 10 | 0.764 ± 0.000 | [0.756, 0.773] | 0.614 ± 0.000 | 0.292 ± 0.000 |
| reddit-body | stream | all | status-refit | 10 | 0.409 ± 0.000 | [0.401, 0.422] | 0.495 ± 0.000 | 0.067 ± 0.000 |
| reddit-body | stream | all | TGN | 1 | 0.770 ± – | [0.761, 0.778] | 0.605 ± – | 0.265 ± – |
| reddit-body | stream | all | DyGFormer | 1 | 0.769 ± – | [0.759, 0.777] | 0.613 ± – | 0.288 ± – |
| reddit-body | stream | all | SignDyG-reimpl | 1 | 0.777 ± – | [0.768, 0.786] | 0.619 ± – | 0.300 ± – |
| reddit-body | stream | all | SEMBA | 1 | 0.732 ± – | [0.722, 0.741] | 0.589 ± – | 0.243 ± – |
| reddit-body | stream | inductive | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.486 ± 0.000 | 0.000 ± 0.000 |
| reddit-body | stream | inductive | SignedEdgeBank | 10 | 0.467 ± 0.000 | [0.449, 0.487] | 0.521 ± 0.000 | 0.076 ± 0.000 |
| reddit-body | stream | inductive | SignedEdgeBank+Rev | 10 | 0.496 ± 0.000 | [0.476, 0.516] | 0.525 ± 0.000 | 0.086 ± 0.000 |
| reddit-body | stream | inductive | Optimism | 10 | 0.555 ± 0.000 | [0.532, 0.577] | 0.417 ± 0.000 | 0.113 ± 0.000 |
| reddit-body | stream | inductive | Reputation | 10 | 0.609 ± 0.000 | [0.588, 0.630] | 0.462 ± 0.000 | 0.127 ± 0.000 |
| reddit-body | stream | inductive | OptRep | 10 | 0.588 ± 0.000 | [0.565, 0.612] | 0.415 ± 0.000 | 0.120 ± 0.000 |
| reddit-body | stream | inductive | DecayedBalance | 10 | 0.495 ± 0.000 | [0.474, 0.519] | 0.488 ± 0.000 | 0.003 ± 0.000 |
| reddit-body | stream | inductive | DecayedStatus | 10 | 0.452 ± 0.000 | [0.427, 0.475] | 0.496 ± 0.000 | 0.040 ± 0.000 |
| reddit-body | stream | inductive | STEM-const | 10 | 0.670 ± 0.006 | [0.669, 0.713] | 0.575 ± 0.004 | 0.189 ± 0.008 |
| reddit-body | stream | inductive | STEM | 10 | 0.670 ± 0.006 | [0.669, 0.713] | 0.575 ± 0.004 | 0.189 ± 0.009 |
| reddit-body | stream | inductive | STEM-full | 10 | 0.720 ± 0.001 | [0.700, 0.743] | 0.570 ± 0.003 | 0.178 ± 0.006 |
| reddit-body | stream | inductive | STEM-N | 10 | 0.725 ± 0.004 | [0.714, 0.754] | 0.580 ± 0.005 | 0.199 ± 0.012 |
| reddit-body | stream | inductive | leskovec-static | 10 | 0.647 ± 0.000 | [0.624, 0.670] | 0.543 ± 0.000 | 0.120 ± 0.000 |
| reddit-body | stream | inductive | sgcn-static | 10 | 0.567 ± 0.014 | [0.558, 0.608] | 0.484 ± 0.015 | 0.123 ± 0.008 |
| reddit-body | stream | inductive | leskovec-refit | 10 | 0.682 ± 0.000 | [0.659, 0.704] | 0.581 ± 0.000 | 0.199 ± 0.000 |
| reddit-body | stream | inductive | status-refit | 10 | 0.489 ± 0.000 | [0.460, 0.512] | 0.508 ± 0.000 | 0.068 ± 0.000 |
| reddit-body | stream | inductive | TGN | 1 | 0.722 ± – | [0.701, 0.744] | 0.578 ± – | 0.190 ± – |
| reddit-body | stream | inductive | DyGFormer | 1 | 0.717 ± – | [0.695, 0.739] | 0.576 ± – | 0.188 ± – |
| reddit-body | stream | inductive | SignDyG-reimpl | 1 | 0.715 ± – | [0.693, 0.737] | 0.576 ± – | 0.189 ± – |
| reddit-body | stream | inductive | SEMBA | 1 | 0.688 ± – | [0.666, 0.709] | 0.536 ± – | 0.106 ± – |
| reddit-body | stream | new_pair | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.482 ± 0.000 | 0.000 ± 0.000 |
| reddit-body | stream | new_pair | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.482 ± 0.000 | 0.000 ± 0.000 |
| reddit-body | stream | new_pair | SignedEdgeBank+Rev | 10 | 0.513 ± 0.000 | [0.506, 0.521] | 0.482 ± 0.000 | 0.000 ± 0.000 |
| reddit-body | stream | new_pair | Optimism | 10 | 0.563 ± 0.000 | [0.549, 0.578] | 0.463 ± 0.000 | 0.138 ± 0.000 |
| reddit-body | stream | new_pair | Reputation | 10 | 0.576 ± 0.000 | [0.561, 0.590] | 0.477 ± 0.000 | 0.137 ± 0.000 |
| reddit-body | stream | new_pair | OptRep | 10 | 0.562 ± 0.000 | [0.547, 0.578] | 0.458 ± 0.000 | 0.136 ± 0.000 |
| reddit-body | stream | new_pair | DecayedBalance | 10 | 0.518 ± 0.000 | [0.501, 0.535] | 0.487 ± 0.000 | 0.017 ± 0.000 |
| reddit-body | stream | new_pair | DecayedStatus | 10 | 0.486 ± 0.000 | [0.469, 0.503] | 0.499 ± 0.000 | 0.056 ± 0.000 |
| reddit-body | stream | new_pair | STEM-const | 10 | 0.671 ± 0.004 | [0.672, 0.706] | 0.582 ± 0.004 | 0.219 ± 0.009 |
| reddit-body | stream | new_pair | STEM | 10 | 0.671 ± 0.004 | [0.672, 0.706] | 0.583 ± 0.004 | 0.219 ± 0.009 |
| reddit-body | stream | new_pair | STEM-full | 10 | 0.722 ± 0.001 | [0.708, 0.739] | 0.593 ± 0.002 | 0.245 ± 0.006 |
| reddit-body | stream | new_pair | STEM-N | 10 | 0.732 ± 0.002 | [0.724, 0.754] | 0.601 ± 0.002 | 0.262 ± 0.005 |
| reddit-body | stream | new_pair | leskovec-static | 10 | 0.671 ± 0.000 | [0.655, 0.689] | 0.585 ± 0.000 | 0.224 ± 0.000 |
| reddit-body | stream | new_pair | sgcn-static | 10 | 0.557 ± 0.007 | [0.574, 0.608] | 0.515 ± 0.006 | 0.145 ± 0.007 |
| reddit-body | stream | new_pair | leskovec-refit | 10 | 0.710 ± 0.000 | [0.694, 0.726] | 0.597 ± 0.000 | 0.253 ± 0.000 |
| reddit-body | stream | new_pair | status-refit | 10 | 0.432 ± 0.000 | [0.413, 0.445] | 0.502 ± 0.000 | 0.075 ± 0.000 |
| reddit-body | stream | new_pair | TGN | 1 | 0.727 ± – | [0.713, 0.742] | 0.585 ± – | 0.221 ± – |
| reddit-body | stream | new_pair | DyGFormer | 1 | 0.720 ± – | [0.705, 0.734] | 0.591 ± – | 0.241 ± – |
| reddit-body | stream | new_pair | SignDyG-reimpl | 1 | 0.725 ± – | [0.709, 0.740] | 0.594 ± – | 0.244 ± – |
| reddit-body | stream | new_pair | SEMBA | 1 | 0.692 ± – | [0.677, 0.707] | 0.554 ± – | 0.159 ± – |
| wiki-rfa | frozen | all | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | frozen | all | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.501] | 0.437 ± 0.000 | 0.002 ± 0.000 |
| wiki-rfa | frozen | all | SignedEdgeBank+Rev | 10 | 0.501 ± 0.000 | [0.500, 0.501] | 0.437 ± 0.000 | 0.002 ± 0.000 |
| wiki-rfa | frozen | all | Optimism | 10 | 0.557 ± 0.000 | [0.550, 0.563] | 0.397 ± 0.000 | 0.376 ± 0.000 |
| wiki-rfa | frozen | all | Reputation | 10 | 0.477 ± 0.000 | [0.472, 0.481] | 0.456 ± 0.000 | 0.051 ± 0.000 |
| wiki-rfa | frozen | all | OptRep | 10 | 0.531 ± 0.000 | [0.524, 0.538] | 0.502 ± 0.000 | 0.142 ± 0.000 |
| wiki-rfa | frozen | all | DecayedBalance | 10 | 0.498 ± 0.000 | [0.496, 0.501] | 0.443 ± 0.000 | 0.017 ± 0.000 |
| wiki-rfa | frozen | all | DecayedStatus | 10 | 0.519 ± 0.000 | [0.512, 0.527] | 0.518 ± 0.000 | 0.203 ± 0.000 |
| wiki-rfa | frozen | all | STEM-const | 10 | 0.539 ± 0.006 | [0.531, 0.548] | 0.520 ± 0.002 | 0.203 ± 0.006 |
| wiki-rfa | frozen | all | STEM | 10 | 0.539 ± 0.006 | [0.531, 0.548] | 0.521 ± 0.002 | 0.206 ± 0.007 |
| wiki-rfa | frozen | all | STEM-full | 10 | 0.537 ± 0.005 | [0.529, 0.546] | 0.520 ± 0.001 | 0.198 ± 0.002 |
| wiki-rfa | frozen | all | STEM-N | 10 | 0.544 ± 0.008 | [0.541, 0.558] | 0.532 ± 0.003 | 0.230 ± 0.011 |
| wiki-rfa | frozen | all | leskovec-static | 10 | 0.549 ± 0.000 | [0.542, 0.557] | 0.529 ± 0.000 | 0.207 ± 0.000 |
| wiki-rfa | frozen | all | sgcn-static | 10 | 0.506 ± 0.007 | [0.502, 0.517] | 0.509 ± 0.008 | 0.209 ± 0.020 |
| wiki-rfa | frozen | all | leskovec-refit | 10 | 0.549 ± 0.000 | [0.542, 0.557] | 0.529 ± 0.000 | 0.207 ± 0.000 |
| wiki-rfa | frozen | all | status-refit | 10 | 0.530 ± 0.000 | [0.523, 0.537] | 0.500 ± 0.000 | 0.178 ± 0.000 |
| wiki-rfa | frozen | inductive | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | frozen | inductive | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | frozen | inductive | SignedEdgeBank+Rev | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | frozen | inductive | Optimism | 10 | 0.552 ± 0.000 | [0.546, 0.558] | 0.375 ± 0.000 | 0.376 ± 0.000 |
| wiki-rfa | frozen | inductive | Reputation | 10 | 0.484 ± 0.000 | [0.480, 0.488] | 0.452 ± 0.000 | 0.037 ± 0.000 |
| wiki-rfa | frozen | inductive | OptRep | 10 | 0.532 ± 0.000 | [0.525, 0.539] | 0.496 ± 0.000 | 0.128 ± 0.000 |
| wiki-rfa | frozen | inductive | DecayedBalance | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | frozen | inductive | DecayedStatus | 10 | 0.521 ± 0.000 | [0.514, 0.529] | 0.515 ± 0.000 | 0.191 ± 0.000 |
| wiki-rfa | frozen | inductive | STEM-const | 10 | 0.540 ± 0.007 | [0.532, 0.550] | 0.516 ± 0.002 | 0.189 ± 0.006 |
| wiki-rfa | frozen | inductive | STEM | 10 | 0.540 ± 0.007 | [0.532, 0.550] | 0.517 ± 0.002 | 0.192 ± 0.007 |
| wiki-rfa | frozen | inductive | STEM-full | 10 | 0.538 ± 0.006 | [0.529, 0.546] | 0.515 ± 0.000 | 0.183 ± 0.002 |
| wiki-rfa | frozen | inductive | STEM-N | 10 | 0.544 ± 0.009 | [0.541, 0.559] | 0.530 ± 0.003 | 0.220 ± 0.012 |
| wiki-rfa | frozen | inductive | leskovec-static | 10 | 0.550 ± 0.000 | [0.543, 0.558] | 0.524 ± 0.000 | 0.194 ± 0.000 |
| wiki-rfa | frozen | inductive | sgcn-static | 10 | 0.506 ± 0.007 | [0.501, 0.517] | 0.507 ± 0.009 | 0.199 ± 0.021 |
| wiki-rfa | frozen | inductive | leskovec-refit | 10 | 0.550 ± 0.000 | [0.543, 0.558] | 0.524 ± 0.000 | 0.194 ± 0.000 |
| wiki-rfa | frozen | inductive | status-refit | 10 | 0.527 ± 0.000 | [0.520, 0.535] | 0.494 ± 0.000 | 0.161 ± 0.000 |
| wiki-rfa | frozen | new_pair | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | frozen | new_pair | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | frozen | new_pair | SignedEdgeBank+Rev | 10 | 0.500 ± 0.000 | [0.500, 0.501] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | frozen | new_pair | Optimism | 10 | 0.557 ± 0.000 | [0.551, 0.563] | 0.396 ± 0.000 | 0.377 ± 0.000 |
| wiki-rfa | frozen | new_pair | Reputation | 10 | 0.478 ± 0.000 | [0.473, 0.482] | 0.455 ± 0.000 | 0.048 ± 0.000 |
| wiki-rfa | frozen | new_pair | OptRep | 10 | 0.532 ± 0.000 | [0.526, 0.539] | 0.500 ± 0.000 | 0.139 ± 0.000 |
| wiki-rfa | frozen | new_pair | DecayedBalance | 10 | 0.499 ± 0.000 | [0.497, 0.502] | 0.443 ± 0.000 | 0.016 ± 0.000 |
| wiki-rfa | frozen | new_pair | DecayedStatus | 10 | 0.519 ± 0.000 | [0.511, 0.527] | 0.517 ± 0.000 | 0.201 ± 0.000 |
| wiki-rfa | frozen | new_pair | STEM-const | 10 | 0.539 ± 0.006 | [0.531, 0.548] | 0.519 ± 0.002 | 0.199 ± 0.006 |
| wiki-rfa | frozen | new_pair | STEM | 10 | 0.539 ± 0.006 | [0.531, 0.548] | 0.519 ± 0.002 | 0.202 ± 0.008 |
| wiki-rfa | frozen | new_pair | STEM-full | 10 | 0.537 ± 0.005 | [0.529, 0.546] | 0.518 ± 0.001 | 0.194 ± 0.002 |
| wiki-rfa | frozen | new_pair | STEM-N | 10 | 0.544 ± 0.009 | [0.542, 0.559] | 0.530 ± 0.003 | 0.226 ± 0.012 |
| wiki-rfa | frozen | new_pair | leskovec-static | 10 | 0.549 ± 0.000 | [0.542, 0.556] | 0.526 ± 0.000 | 0.203 ± 0.000 |
| wiki-rfa | frozen | new_pair | sgcn-static | 10 | 0.505 ± 0.007 | [0.500, 0.516] | 0.507 ± 0.008 | 0.206 ± 0.020 |
| wiki-rfa | frozen | new_pair | leskovec-refit | 10 | 0.549 ± 0.000 | [0.542, 0.556] | 0.526 ± 0.000 | 0.203 ± 0.000 |
| wiki-rfa | frozen | new_pair | status-refit | 10 | 0.528 ± 0.000 | [0.521, 0.535] | 0.499 ± 0.000 | 0.176 ± 0.000 |
| wiki-rfa | stream | all | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | stream | all | SignedEdgeBank | 10 | 0.517 ± 0.000 | [0.515, 0.520] | 0.459 ± 0.000 | 0.047 ± 0.000 |
| wiki-rfa | stream | all | SignedEdgeBank+Rev | 10 | 0.526 ± 0.000 | [0.523, 0.529] | 0.461 ± 0.000 | 0.053 ± 0.000 |
| wiki-rfa | stream | all | Optimism | 10 | 0.699 ± 0.000 | [0.691, 0.705] | 0.608 ± 0.000 | 0.439 ± 0.000 |
| wiki-rfa | stream | all | Reputation | 10 | 0.844 ± 0.000 | [0.838, 0.849] | 0.733 ± 0.000 | 0.576 ± 0.000 |
| wiki-rfa | stream | all | OptRep | 10 | 0.879 ± 0.000 | [0.875, 0.884] | 0.769 ± 0.000 | 0.641 ± 0.000 |
| wiki-rfa | stream | all | DecayedBalance | 10 | 0.695 ± 0.000 | [0.688, 0.703] | 0.611 ± 0.000 | 0.442 ± 0.000 |
| wiki-rfa | stream | all | DecayedStatus | 10 | 0.872 ± 0.000 | [0.867, 0.877] | 0.770 ± 0.000 | 0.650 ± 0.000 |
| wiki-rfa | stream | all | STEM-const | 10 | 0.898 ± 0.000 | [0.894, 0.902] | 0.792 ± 0.000 | 0.678 ± 0.001 |
| wiki-rfa | stream | all | STEM | 10 | 0.898 ± 0.000 | [0.893, 0.902] | 0.792 ± 0.000 | 0.678 ± 0.001 |
| wiki-rfa | stream | all | STEM-full | 10 | 0.902 ± 0.000 | [0.898, 0.906] | 0.794 ± 0.001 | 0.678 ± 0.002 |
| wiki-rfa | stream | all | STEM-N | 10 | 0.906 ± 0.001 | [0.904, 0.912] | 0.797 ± 0.001 | 0.684 ± 0.003 |
| wiki-rfa | stream | all | leskovec-static | 10 | 0.549 ± 0.000 | [0.542, 0.557] | 0.529 ± 0.000 | 0.207 ± 0.000 |
| wiki-rfa | stream | all | sgcn-static | 10 | 0.506 ± 0.007 | [0.502, 0.517] | 0.509 ± 0.008 | 0.209 ± 0.020 |
| wiki-rfa | stream | all | leskovec-refit | 10 | 0.682 ± 0.000 | [0.674, 0.690] | 0.627 ± 0.000 | 0.427 ± 0.000 |
| wiki-rfa | stream | all | status-refit | 10 | 0.577 ± 0.000 | [0.568, 0.584] | 0.533 ± 0.000 | 0.324 ± 0.000 |
| wiki-rfa | stream | all | TGN | 3 | 0.892 ± 0.000 | [0.889, 0.898] | 0.783 ± 0.002 | 0.664 ± 0.006 |
| wiki-rfa | stream | all | DyGFormer | 3 | 0.887 ± 0.000 | [0.883, 0.892] | 0.774 ± 0.001 | 0.649 ± 0.004 |
| wiki-rfa | stream | all | SignDyG-reimpl | 3 | 0.887 ± 0.001 | [0.884, 0.893] | 0.773 ± 0.002 | 0.646 ± 0.006 |
| wiki-rfa | stream | all | SEMBA | 1 | 0.757 ± – | [0.750, 0.764] | 0.668 ± – | 0.493 ± – |
| wiki-rfa | stream | inductive | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | stream | inductive | SignedEdgeBank | 10 | 0.515 ± 0.000 | [0.513, 0.517] | 0.455 ± 0.000 | 0.039 ± 0.000 |
| wiki-rfa | stream | inductive | SignedEdgeBank+Rev | 10 | 0.523 ± 0.000 | [0.520, 0.526] | 0.458 ± 0.000 | 0.046 ± 0.000 |
| wiki-rfa | stream | inductive | Optimism | 10 | 0.695 ± 0.000 | [0.687, 0.703] | 0.605 ± 0.000 | 0.434 ± 0.000 |
| wiki-rfa | stream | inductive | Reputation | 10 | 0.848 ± 0.000 | [0.843, 0.854] | 0.737 ± 0.000 | 0.582 ± 0.000 |
| wiki-rfa | stream | inductive | OptRep | 10 | 0.882 ± 0.000 | [0.877, 0.887] | 0.771 ± 0.000 | 0.644 ± 0.000 |
| wiki-rfa | stream | inductive | DecayedBalance | 10 | 0.696 ± 0.000 | [0.688, 0.704] | 0.610 ± 0.000 | 0.442 ± 0.000 |
| wiki-rfa | stream | inductive | DecayedStatus | 10 | 0.875 ± 0.000 | [0.870, 0.880] | 0.773 ± 0.000 | 0.653 ± 0.000 |
| wiki-rfa | stream | inductive | STEM-const | 10 | 0.900 ± 0.000 | [0.896, 0.905] | 0.795 ± 0.001 | 0.682 ± 0.001 |
| wiki-rfa | stream | inductive | STEM | 10 | 0.900 ± 0.000 | [0.896, 0.905] | 0.795 ± 0.000 | 0.681 ± 0.001 |
| wiki-rfa | stream | inductive | STEM-full | 10 | 0.904 ± 0.000 | [0.900, 0.908] | 0.795 ± 0.001 | 0.679 ± 0.002 |
| wiki-rfa | stream | inductive | STEM-N | 10 | 0.908 ± 0.001 | [0.906, 0.914] | 0.799 ± 0.001 | 0.686 ± 0.003 |
| wiki-rfa | stream | inductive | leskovec-static | 10 | 0.550 ± 0.000 | [0.543, 0.558] | 0.524 ± 0.000 | 0.194 ± 0.000 |
| wiki-rfa | stream | inductive | sgcn-static | 10 | 0.506 ± 0.007 | [0.501, 0.517] | 0.507 ± 0.009 | 0.199 ± 0.021 |
| wiki-rfa | stream | inductive | leskovec-refit | 10 | 0.687 ± 0.000 | [0.679, 0.696] | 0.629 ± 0.000 | 0.428 ± 0.000 |
| wiki-rfa | stream | inductive | status-refit | 10 | 0.577 ± 0.000 | [0.568, 0.585] | 0.532 ± 0.000 | 0.319 ± 0.000 |
| wiki-rfa | stream | inductive | TGN | 3 | 0.895 ± 0.000 | [0.892, 0.901] | 0.786 ± 0.002 | 0.668 ± 0.005 |
| wiki-rfa | stream | inductive | DyGFormer | 3 | 0.890 ± 0.000 | [0.886, 0.895] | 0.775 ± 0.001 | 0.650 ± 0.004 |
| wiki-rfa | stream | inductive | SignDyG-reimpl | 3 | 0.888 ± 0.001 | [0.886, 0.895] | 0.774 ± 0.002 | 0.646 ± 0.005 |
| wiki-rfa | stream | inductive | SEMBA | 1 | 0.760 ± – | [0.753, 0.767] | 0.668 ± – | 0.493 ± – |
| wiki-rfa | stream | new_pair | Majority | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | stream | new_pair | SignedEdgeBank | 10 | 0.500 ± 0.000 | [0.500, 0.500] | 0.436 ± 0.000 | 0.000 ± 0.000 |
| wiki-rfa | stream | new_pair | SignedEdgeBank+Rev | 10 | 0.509 ± 0.000 | [0.507, 0.511] | 0.439 ± 0.000 | 0.008 ± 0.000 |
| wiki-rfa | stream | new_pair | Optimism | 10 | 0.695 ± 0.000 | [0.688, 0.703] | 0.606 ± 0.000 | 0.436 ± 0.000 |
| wiki-rfa | stream | new_pair | Reputation | 10 | 0.847 ± 0.000 | [0.842, 0.853] | 0.735 ± 0.000 | 0.579 ± 0.000 |
| wiki-rfa | stream | new_pair | OptRep | 10 | 0.881 ± 0.000 | [0.877, 0.885] | 0.770 ± 0.000 | 0.642 ± 0.000 |
| wiki-rfa | stream | new_pair | DecayedBalance | 10 | 0.695 ± 0.000 | [0.688, 0.703] | 0.610 ± 0.000 | 0.443 ± 0.000 |
| wiki-rfa | stream | new_pair | DecayedStatus | 10 | 0.873 ± 0.000 | [0.869, 0.878] | 0.771 ± 0.000 | 0.651 ± 0.000 |
| wiki-rfa | stream | new_pair | STEM-const | 10 | 0.899 ± 0.000 | [0.895, 0.903] | 0.793 ± 0.000 | 0.679 ± 0.001 |
| wiki-rfa | stream | new_pair | STEM | 10 | 0.899 ± 0.000 | [0.895, 0.903] | 0.793 ± 0.000 | 0.679 ± 0.001 |
| wiki-rfa | stream | new_pair | STEM-full | 10 | 0.902 ± 0.000 | [0.898, 0.906] | 0.793 ± 0.001 | 0.677 ± 0.002 |
| wiki-rfa | stream | new_pair | STEM-N | 10 | 0.906 ± 0.001 | [0.904, 0.912] | 0.797 ± 0.001 | 0.683 ± 0.003 |
| wiki-rfa | stream | new_pair | leskovec-static | 10 | 0.549 ± 0.000 | [0.542, 0.556] | 0.526 ± 0.000 | 0.203 ± 0.000 |
| wiki-rfa | stream | new_pair | sgcn-static | 10 | 0.505 ± 0.007 | [0.500, 0.516] | 0.507 ± 0.008 | 0.206 ± 0.020 |
| wiki-rfa | stream | new_pair | leskovec-refit | 10 | 0.679 ± 0.000 | [0.671, 0.687] | 0.624 ± 0.000 | 0.423 ± 0.000 |
| wiki-rfa | stream | new_pair | status-refit | 10 | 0.573 ± 0.000 | [0.565, 0.581] | 0.531 ± 0.000 | 0.321 ± 0.000 |
| wiki-rfa | stream | new_pair | TGN | 3 | 0.893 ± 0.000 | [0.890, 0.899] | 0.784 ± 0.002 | 0.665 ± 0.006 |
| wiki-rfa | stream | new_pair | DyGFormer | 3 | 0.887 ± 0.000 | [0.883, 0.892] | 0.773 ± 0.001 | 0.648 ± 0.004 |
| wiki-rfa | stream | new_pair | SignDyG-reimpl | 3 | 0.886 ± 0.001 | [0.884, 0.892] | 0.773 ± 0.002 | 0.645 ± 0.005 |
| wiki-rfa | stream | new_pair | SEMBA | 1 | 0.756 ± – | [0.749, 0.763] | 0.667 ± – | 0.491 ± – |

## 2a. Paired comparison vs STEM-const

ΔAUC = AUC(model) − AUC(STEM-const). DeLong p and Holm on seed-averaged probabilities; Wilcoxon over seeds.

| dataset | state | subset | model | ΔAUC [95% CI] | DeLong p | Holm p | Wilcoxon p (seeds) | Holm (Wilcoxon) | seeds (metrics / preds) |
|---|---|---|---|---|---|---|---|---|---|
| bitcoin-alpha | frozen | all | Majority | -0.038 [-0.065, -0.010] | 0.009 | 0.034 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | SignedEdgeBank | -0.038 [-0.065, -0.010] | 0.009 | 0.034 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | SignedEdgeBank+Rev | -0.020 [-0.050, 0.011] | 0.200 | 0.200 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | Optimism | -0.162 [-0.205, -0.119] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | Reputation | -0.064 [-0.082, -0.048] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | OptRep | -0.105 [-0.132, -0.079] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | DecayedBalance | -0.093 [-0.120, -0.065] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | DecayedStatus | -0.062 [-0.102, -0.023] | 0.001 | 0.009 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | STEM | -0.004 [-0.008, -0.001] | 0.026 | 0.052 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | all | STEM-full | -0.048 [-0.081, -0.015] | 0.003 | 0.013 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | all | STEM-N | -0.051 [-0.075, -0.025] | <0.001 | <0.001 | 0.010 | 0.010 | 10 / 10 |
| bitcoin-alpha | frozen | all | leskovec-static | -0.067 [-0.095, -0.039] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | sgcn-static | -0.064 [-0.084, -0.045] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | all | leskovec-refit | -0.067 [-0.095, -0.039] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | status-refit | 0.115 [0.082, 0.146] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | Majority | -0.089 [-0.125, -0.054] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | SignedEdgeBank | -0.089 [-0.125, -0.054] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | SignedEdgeBank+Rev | -0.089 [-0.125, -0.054] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | Optimism | -0.150 [-0.211, -0.090] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | Reputation | -0.063 [-0.084, -0.041] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | OptRep | -0.124 [-0.168, -0.081] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | DecayedBalance | -0.089 [-0.125, -0.054] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | DecayedStatus | -0.125 [-0.174, -0.080] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | STEM | 0.003 [-0.000, 0.006] | 0.079 | 0.103 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | inductive | STEM-full | -0.149 [-0.187, -0.113] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | inductive | STEM-N | -0.107 [-0.144, -0.071] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | inductive | leskovec-static | -0.115 [-0.156, -0.074] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | sgcn-static | -0.039 [-0.057, -0.022] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | inductive | leskovec-refit | -0.115 [-0.156, -0.074] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | status-refit | 0.026 [-0.001, 0.054] | 0.051 | 0.103 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | Majority | -0.354 [-0.373, -0.336] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | SignedEdgeBank | -0.354 [-0.373, -0.336] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | SignedEdgeBank+Rev | -0.352 [-0.375, -0.327] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | Optimism | -0.467 [-0.499, -0.434] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | Reputation | -0.179 [-0.202, -0.157] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | OptRep | -0.171 [-0.193, -0.150] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | DecayedBalance | -0.242 [-0.274, -0.213] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | DecayedStatus | -0.162 [-0.186, -0.138] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | STEM | 0.001 [-0.000, 0.003] | 0.104 | 0.119 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | all | STEM-full | 0.011 [-0.000, 0.023] | 0.059 | 0.119 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | all | STEM-N | 0.013 [0.005, 0.021] | 0.001 | 0.004 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | all | leskovec-static | -0.383 [-0.416, -0.351] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | sgcn-static | -0.380 [-0.411, -0.350] | <0.001 | <0.001 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | all | leskovec-refit | -0.055 [-0.076, -0.036] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | status-refit | -0.156 [-0.184, -0.128] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | TGN | -0.033 [-0.047, -0.020] | <0.001 | <0.001 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | all | DyGFormer | -0.027 [-0.041, -0.012] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | SignDyG-reimpl | -0.028 [-0.043, -0.014] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | SignDyG-reimpl-noPW | -0.021 [-0.036, -0.006] | 0.005 | 0.016 | n/a | n/a | 1 / 1 |
| bitcoin-alpha | stream | all | SEMBA | -0.156 [-0.180, -0.133] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | SEMBA-orig | -0.149 [-0.177, -0.122] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | SEMBA-orig-noleak | -0.229 [-0.259, -0.202] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | IDP-DSN | -0.312 [-0.341, -0.284] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | PolarDSN | -0.203 [-0.235, -0.170] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | Majority | -0.343 [-0.368, -0.318] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | SignedEdgeBank | -0.343 [-0.368, -0.318] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | SignedEdgeBank+Rev | -0.354 [-0.383, -0.323] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | Optimism | -0.431 [-0.471, -0.392] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | Reputation | -0.120 [-0.150, -0.091] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | OptRep | -0.110 [-0.139, -0.082] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | DecayedBalance | -0.178 [-0.213, -0.144] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | DecayedStatus | -0.182 [-0.214, -0.149] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | STEM | 0.004 [0.001, 0.006] | <0.001 | 0.005 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | inductive | STEM-full | 0.007 [-0.008, 0.022] | 0.359 | 0.359 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | inductive | STEM-N | 0.008 [-0.001, 0.018] | 0.097 | 0.261 | 0.020 | 0.156 | 10 / 10 |
| bitcoin-alpha | stream | inductive | leskovec-static | -0.369 [-0.412, -0.324] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | sgcn-static | -0.293 [-0.325, -0.259] | <0.001 | <0.001 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | inductive | leskovec-refit | -0.051 [-0.074, -0.023] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | status-refit | -0.182 [-0.218, -0.150] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | TGN | -0.034 [-0.053, -0.017] | <0.001 | 0.001 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | inductive | DyGFormer | -0.023 [-0.040, -0.006] | 0.009 | 0.047 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | SignDyG-reimpl | -0.019 [-0.037, -0.001] | 0.044 | 0.176 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | SignDyG-reimpl-noPW | -0.015 [-0.031, 0.002] | 0.087 | 0.261 | n/a | n/a | 1 / 1 |
| bitcoin-alpha | stream | inductive | SEMBA | -0.157 [-0.183, -0.127] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | SEMBA-orig | -0.112 [-0.146, -0.077] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | SEMBA-orig-noleak | -0.203 [-0.236, -0.168] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | IDP-DSN | -0.325 [-0.361, -0.288] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | PolarDSN | -0.257 [-0.298, -0.213] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | frozen | all | Majority | -0.166 [-0.188, -0.144] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | SignedEdgeBank | -0.166 [-0.188, -0.144] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | SignedEdgeBank+Rev | -0.175 [-0.197, -0.153] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | Optimism | -0.268 [-0.296, -0.238] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | Reputation | -0.048 [-0.060, -0.035] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | OptRep | -0.139 [-0.158, -0.121] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | DecayedBalance | -0.155 [-0.176, -0.133] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | DecayedStatus | -0.038 [-0.059, -0.014] | 0.001 | 0.006 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | STEM | 0.007 [0.004, 0.009] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | all | STEM-full | -0.051 [-0.075, -0.026] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | all | STEM-N | -0.028 [-0.035, -0.021] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | all | leskovec-static | -0.022 [-0.038, -0.005] | 0.012 | 0.048 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | sgcn-static | -0.011 [-0.027, 0.006] | 0.197 | 0.319 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | all | leskovec-refit | -0.022 [-0.038, -0.005] | 0.012 | 0.048 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | status-refit | -0.016 [-0.040, 0.008] | 0.159 | 0.319 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | Majority | -0.192 [-0.219, -0.166] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | SignedEdgeBank | -0.192 [-0.219, -0.166] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | SignedEdgeBank+Rev | -0.192 [-0.219, -0.166] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | Optimism | -0.362 [-0.402, -0.324] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | Reputation | -0.081 [-0.101, -0.059] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | OptRep | -0.231 [-0.266, -0.200] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | DecayedBalance | -0.192 [-0.219, -0.166] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | DecayedStatus | -0.027 [-0.054, 0.001] | 0.055 | 0.164 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | STEM | 0.014 [0.008, 0.020] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | inductive | STEM-full | -0.158 [-0.194, -0.127] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | inductive | STEM-N | -0.070 [-0.083, -0.058] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | inductive | leskovec-static | -0.089 [-0.118, -0.063] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | sgcn-static | -0.023 [-0.051, 0.004] | 0.085 | 0.169 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | inductive | leskovec-refit | -0.089 [-0.118, -0.063] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | status-refit | -0.001 [-0.024, 0.023] | 0.941 | 0.941 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | Majority | -0.410 [-0.421, -0.400] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | SignedEdgeBank | -0.410 [-0.421, -0.400] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | SignedEdgeBank+Rev | -0.232 [-0.247, -0.217] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | Optimism | -0.213 [-0.234, -0.193] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | Reputation | -0.102 [-0.119, -0.086] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | OptRep | -0.071 [-0.086, -0.057] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | DecayedBalance | -0.154 [-0.172, -0.137] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | DecayedStatus | -0.287 [-0.313, -0.263] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | STEM | -0.002 [-0.002, -0.001] | <0.001 | <0.001 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | all | STEM-full | 0.009 [0.003, 0.014] | 0.002 | 0.009 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | all | STEM-N | 0.011 [0.006, 0.015] | <0.001 | <0.001 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | all | leskovec-static | -0.266 [-0.290, -0.243] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | sgcn-static | -0.256 [-0.278, -0.235] | <0.001 | <0.001 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | all | leskovec-refit | -0.087 [-0.104, -0.070] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | status-refit | -0.217 [-0.241, -0.192] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | TGN | 0.005 [-0.004, 0.015] | 0.322 | 0.665 | 0.492 | 1.000 | 10 / 10 |
| bitcoin-otc | stream | all | DyGFormer | -0.001 [-0.010, 0.008] | 0.898 | 0.898 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | SignDyG-reimpl | 0.006 [-0.003, 0.015] | 0.222 | 0.665 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | SEMBA | -0.110 [-0.128, -0.094] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | SEMBA-orig | -0.108 [-0.126, -0.090] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | SEMBA-orig-noleak | -0.156 [-0.174, -0.139] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | IDP-DSN | -0.192 [-0.215, -0.170] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| bitcoin-otc | stream | all | PolarDSN | -0.057 [-0.073, -0.041] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | Majority | -0.426 [-0.438, -0.412] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | SignedEdgeBank | -0.426 [-0.438, -0.412] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | SignedEdgeBank+Rev | -0.242 [-0.260, -0.226] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | Optimism | -0.188 [-0.214, -0.166] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | Reputation | -0.130 [-0.152, -0.111] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | OptRep | -0.078 [-0.096, -0.063] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | DecayedBalance | -0.193 [-0.213, -0.171] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | DecayedStatus | -0.247 [-0.273, -0.220] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | STEM | -0.001 [-0.002, -0.001] | <0.001 | 0.001 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | inductive | STEM-full | 0.005 [-0.001, 0.011] | 0.143 | 0.573 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | inductive | STEM-N | 0.007 [0.001, 0.013] | 0.013 | 0.067 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | inductive | leskovec-static | -0.322 [-0.353, -0.292] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | sgcn-static | -0.257 [-0.282, -0.230] | <0.001 | <0.001 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | inductive | leskovec-refit | -0.099 [-0.120, -0.077] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | status-refit | -0.200 [-0.230, -0.168] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | TGN | -0.001 [-0.011, 0.009] | 0.913 | 1.000 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | inductive | DyGFormer | 0.002 [-0.009, 0.012] | 0.737 | 1.000 | 1.000 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | SignDyG-reimpl | 0.003 [-0.007, 0.013] | 0.573 | 1.000 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | SEMBA | -0.122 [-0.143, -0.102] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | SEMBA-orig | -0.105 [-0.128, -0.083] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | SEMBA-orig-noleak | -0.179 [-0.200, -0.156] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | IDP-DSN | -0.251 [-0.281, -0.220] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| bitcoin-otc | stream | inductive | PolarDSN | -0.100 [-0.121, -0.079] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| reddit-body | stream | all | Majority | -0.253 [-0.262, -0.244] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | SignedEdgeBank | -0.236 [-0.247, -0.223] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | SignedEdgeBank+Rev | -0.144 [-0.155, -0.133] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | Optimism | -0.071 [-0.079, -0.064] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | Reputation | -0.091 [-0.101, -0.082] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | OptRep | -0.068 [-0.076, -0.060] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | DecayedBalance | -0.237 [-0.250, -0.225] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | DecayedStatus | -0.267 [-0.279, -0.254] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | STEM | -0.000 [-0.001, -0.000] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | all | STEM-full | 0.028 [0.022, 0.033] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | all | STEM-N | 0.037 [0.031, 0.042] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | all | leskovec-static | -0.016 [-0.024, -0.009] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | sgcn-static | -0.109 [-0.121, -0.098] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | all | leskovec-refit | 0.011 [0.004, 0.018] | 0.001 | 0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | status-refit | -0.342 [-0.358, -0.326] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | TGN | 0.016 [0.010, 0.022] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | all | DyGFormer | 0.015 [0.010, 0.021] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | all | SignDyG-reimpl | 0.024 [0.019, 0.029] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | all | SEMBA | -0.021 [-0.029, -0.013] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | inductive | Majority | -0.191 [-0.213, -0.169] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | SignedEdgeBank | -0.224 [-0.253, -0.191] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | SignedEdgeBank+Rev | -0.195 [-0.224, -0.168] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | Optimism | -0.136 [-0.160, -0.114] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | Reputation | -0.082 [-0.106, -0.059] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | OptRep | -0.102 [-0.125, -0.082] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | DecayedBalance | -0.196 [-0.228, -0.162] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | DecayedStatus | -0.239 [-0.275, -0.206] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | STEM | 0.000 [-0.000, 0.000] | 0.362 | 1.000 | 0.037 | 0.037 | 10 / 10 |
| reddit-body | stream | inductive | STEM-full | 0.031 [0.015, 0.048] | <0.001 | 0.002 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | inductive | STEM-N | 0.043 [0.027, 0.059] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | inductive | leskovec-static | -0.044 [-0.068, -0.021] | <0.001 | 0.002 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | sgcn-static | -0.108 [-0.138, -0.079] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | inductive | leskovec-refit | -0.009 [-0.030, 0.012] | 0.406 | 1.000 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | status-refit | -0.205 [-0.240, -0.168] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | TGN | 0.031 [0.014, 0.050] | <0.001 | 0.005 | n/a | n/a | 1 / 1 |
| reddit-body | stream | inductive | DyGFormer | 0.026 [0.007, 0.043] | 0.003 | 0.017 | n/a | n/a | 1 / 1 |
| reddit-body | stream | inductive | SignDyG-reimpl | 0.024 [0.007, 0.039] | 0.003 | 0.017 | n/a | n/a | 1 / 1 |
| reddit-body | stream | inductive | SEMBA | -0.003 [-0.026, 0.021] | 0.801 | 1.000 | n/a | n/a | 1 / 1 |
| reddit-body | stream | new_pair | Majority | -0.189 [-0.206, -0.172] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | SignedEdgeBank | -0.189 [-0.206, -0.172] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | SignedEdgeBank+Rev | -0.176 [-0.193, -0.159] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | Optimism | -0.126 [-0.142, -0.111] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | Reputation | -0.113 [-0.131, -0.096] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | OptRep | -0.127 [-0.143, -0.112] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | DecayedBalance | -0.171 [-0.194, -0.149] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | DecayedStatus | -0.204 [-0.226, -0.181] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | STEM | -0.000 [-0.000, 0.000] | 0.903 | 1.000 | 0.027 | 0.027 | 10 / 10 |
| reddit-body | stream | new_pair | STEM-full | 0.034 [0.023, 0.045] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | new_pair | STEM-N | 0.050 [0.039, 0.061] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | new_pair | leskovec-static | -0.018 [-0.034, -0.003] | 0.020 | 0.059 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | sgcn-static | -0.099 [-0.118, -0.080] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | new_pair | leskovec-refit | 0.021 [0.007, 0.033] | <0.001 | 0.003 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | status-refit | -0.260 [-0.287, -0.235] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | TGN | 0.038 [0.025, 0.050] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | new_pair | DyGFormer | 0.031 [0.018, 0.041] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | new_pair | SignDyG-reimpl | 0.036 [0.024, 0.047] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | new_pair | SEMBA | 0.003 [-0.012, 0.019] | 0.683 | 1.000 | n/a | n/a | 1 / 1 |
| wiki-rfa | frozen | all | Majority | -0.039 [-0.048, -0.031] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | SignedEdgeBank | -0.039 [-0.047, -0.030] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | SignedEdgeBank+Rev | -0.039 [-0.047, -0.030] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | Optimism | 0.018 [0.010, 0.026] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | Reputation | -0.063 [-0.071, -0.055] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | OptRep | -0.008 [-0.015, -0.001] | 0.033 | 0.130 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | DecayedBalance | -0.041 [-0.049, -0.032] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | DecayedStatus | -0.020 [-0.026, -0.014] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | STEM | -0.000 [-0.000, 0.000] | 0.078 | 0.155 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | all | STEM-full | -0.002 [-0.008, 0.003] | 0.408 | 0.408 | 0.010 | 0.020 | 10 / 10 |
| wiki-rfa | frozen | all | STEM-N | 0.010 [0.003, 0.018] | 0.013 | 0.066 | 0.160 | 0.160 | 10 / 10 |
| wiki-rfa | frozen | all | leskovec-static | 0.010 [0.003, 0.016] | 0.005 | 0.036 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | sgcn-static | -0.030 [-0.039, -0.021] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | all | leskovec-refit | 0.010 [0.003, 0.016] | 0.005 | 0.036 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | status-refit | -0.009 [-0.018, -0.000] | 0.038 | 0.130 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | Majority | -0.041 [-0.050, -0.032] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | SignedEdgeBank | -0.041 [-0.050, -0.032] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | SignedEdgeBank+Rev | -0.041 [-0.050, -0.032] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | Optimism | 0.011 [0.002, 0.019] | 0.015 | 0.086 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | Reputation | -0.057 [-0.066, -0.049] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | OptRep | -0.009 [-0.017, -0.002] | 0.019 | 0.086 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | DecayedBalance | -0.041 [-0.050, -0.032] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | DecayedStatus | -0.020 [-0.026, -0.013] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | STEM | -0.000 [-0.000, 0.000] | 0.057 | 0.135 | 0.004 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | inductive | STEM-full | -0.003 [-0.009, 0.002] | 0.265 | 0.265 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | inductive | STEM-N | 0.009 [0.001, 0.018] | 0.045 | 0.135 | 0.625 | 0.625 | 10 / 10 |
| wiki-rfa | frozen | inductive | leskovec-static | 0.009 [0.002, 0.016] | 0.012 | 0.086 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | sgcn-static | -0.033 [-0.042, -0.022] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | inductive | leskovec-refit | 0.009 [0.002, 0.016] | 0.012 | 0.086 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | status-refit | -0.014 [-0.023, -0.005] | 0.002 | 0.020 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | Majority | -0.040 [-0.048, -0.031] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | SignedEdgeBank | -0.040 [-0.048, -0.031] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | SignedEdgeBank+Rev | -0.039 [-0.048, -0.031] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | Optimism | 0.017 [0.009, 0.027] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | Reputation | -0.062 [-0.070, -0.055] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | OptRep | -0.007 [-0.015, 0.001] | 0.059 | 0.119 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | DecayedBalance | -0.040 [-0.049, -0.032] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | DecayedStatus | -0.020 [-0.026, -0.014] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | STEM | -0.000 [-0.000, -0.000] | 0.037 | 0.112 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | new_pair | STEM-full | -0.002 [-0.007, 0.004] | 0.454 | 0.454 | 0.010 | 0.020 | 10 / 10 |
| wiki-rfa | frozen | new_pair | STEM-N | 0.011 [0.003, 0.018] | 0.010 | 0.048 | 0.193 | 0.193 | 10 / 10 |
| wiki-rfa | frozen | new_pair | leskovec-static | 0.010 [0.003, 0.017] | 0.007 | 0.048 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | sgcn-static | -0.032 [-0.041, -0.022] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | new_pair | leskovec-refit | 0.010 [0.003, 0.017] | 0.007 | 0.048 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | status-refit | -0.012 [-0.021, -0.003] | 0.010 | 0.048 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | Majority | -0.398 [-0.402, -0.394] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | SignedEdgeBank | -0.381 [-0.385, -0.375] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | SignedEdgeBank+Rev | -0.372 [-0.377, -0.367] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | Optimism | -0.199 [-0.207, -0.192] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | Reputation | -0.054 [-0.059, -0.051] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | OptRep | -0.019 [-0.021, -0.016] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | DecayedBalance | -0.203 [-0.210, -0.195] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | DecayedStatus | -0.026 [-0.028, -0.023] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | STEM | -0.000 [-0.000, -0.000] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | all | STEM-full | 0.004 [0.003, 0.005] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | all | STEM-N | 0.010 [0.008, 0.012] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | all | leskovec-static | -0.349 [-0.357, -0.340] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | sgcn-static | -0.389 [-0.397, -0.380] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | all | leskovec-refit | -0.216 [-0.224, -0.208] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | status-refit | -0.322 [-0.330, -0.313] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | TGN | -0.004 [-0.007, -0.002] | 0.001 | 0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | all | DyGFormer | -0.011 [-0.013, -0.008] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | all | SignDyG-reimpl | -0.010 [-0.012, -0.007] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | all | SEMBA | -0.141 [-0.147, -0.134] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| wiki-rfa | stream | inductive | Majority | -0.400 [-0.405, -0.396] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | SignedEdgeBank | -0.386 [-0.391, -0.381] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | SignedEdgeBank+Rev | -0.377 [-0.382, -0.372] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | Optimism | -0.206 [-0.213, -0.198] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | Reputation | -0.052 [-0.056, -0.048] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | OptRep | -0.019 [-0.021, -0.016] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | DecayedBalance | -0.205 [-0.212, -0.197] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | DecayedStatus | -0.025 [-0.027, -0.022] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | STEM | -0.000 [-0.000, -0.000] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | inductive | STEM-full | 0.004 [0.002, 0.005] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | inductive | STEM-N | 0.010 [0.008, 0.011] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | inductive | leskovec-static | -0.350 [-0.358, -0.341] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | sgcn-static | -0.392 [-0.401, -0.382] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | inductive | leskovec-refit | -0.214 [-0.221, -0.205] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | status-refit | -0.324 [-0.333, -0.315] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | TGN | -0.004 [-0.007, -0.001] | 0.003 | 0.003 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | inductive | DyGFormer | -0.010 [-0.013, -0.007] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | inductive | SignDyG-reimpl | -0.010 [-0.013, -0.007] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | inductive | SEMBA | -0.140 [-0.147, -0.134] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| wiki-rfa | stream | new_pair | Majority | -0.399 [-0.403, -0.395] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | SignedEdgeBank | -0.399 [-0.403, -0.395] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | SignedEdgeBank+Rev | -0.390 [-0.394, -0.385] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | Optimism | -0.204 [-0.211, -0.196] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | Reputation | -0.051 [-0.055, -0.047] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | OptRep | -0.018 [-0.020, -0.015] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | DecayedBalance | -0.204 [-0.211, -0.196] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | DecayedStatus | -0.025 [-0.028, -0.023] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | STEM | -0.000 [-0.000, -0.000] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | new_pair | STEM-full | 0.003 [0.002, 0.004] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | new_pair | STEM-N | 0.009 [0.008, 0.011] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | new_pair | leskovec-static | -0.350 [-0.358, -0.341] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | sgcn-static | -0.391 [-0.400, -0.382] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | new_pair | leskovec-refit | -0.220 [-0.228, -0.212] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | status-refit | -0.326 [-0.335, -0.317] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | TGN | -0.004 [-0.006, -0.001] | 0.002 | 0.002 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | new_pair | DyGFormer | -0.011 [-0.014, -0.008] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | new_pair | SignDyG-reimpl | -0.011 [-0.013, -0.008] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | new_pair | SEMBA | -0.143 [-0.149, -0.136] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |

## 2b. Paired comparison vs STEM-full

ΔAUC = AUC(model) − AUC(STEM-full). DeLong p and Holm on seed-averaged probabilities; Wilcoxon over seeds.

| dataset | state | subset | model | ΔAUC [95% CI] | DeLong p | Holm p | Wilcoxon p (seeds) | Holm (Wilcoxon) | seeds (metrics / preds) |
|---|---|---|---|---|---|---|---|---|---|
| bitcoin-alpha | frozen | all | Majority | 0.010 [-0.017, 0.039] | 0.487 | 1.000 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | SignedEdgeBank | 0.010 [-0.017, 0.039] | 0.487 | 1.000 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | SignedEdgeBank+Rev | 0.028 [0.001, 0.056] | 0.048 | 0.429 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | Optimism | -0.114 [-0.152, -0.072] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | Reputation | -0.016 [-0.048, 0.013] | 0.315 | 1.000 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | OptRep | -0.056 [-0.090, -0.027] | <0.001 | 0.005 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | DecayedBalance | -0.045 [-0.078, -0.011] | 0.010 | 0.104 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | DecayedStatus | -0.014 [-0.046, 0.017] | 0.399 | 1.000 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | STEM-const | 0.048 [0.015, 0.081] | 0.003 | 0.030 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | all | STEM | 0.044 [0.010, 0.076] | 0.006 | 0.064 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | all | STEM-N | -0.002 [-0.020, 0.015] | 0.794 | 1.000 | 0.160 | 0.160 | 10 / 10 |
| bitcoin-alpha | frozen | all | leskovec-static | -0.018 [-0.038, 0.001] | 0.071 | 0.567 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | sgcn-static | -0.016 [-0.048, 0.014] | 0.328 | 1.000 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | all | leskovec-refit | -0.018 [-0.038, 0.001] | 0.071 | 0.567 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | all | status-refit | 0.163 [0.127, 0.198] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | Majority | 0.060 [0.026, 0.093] | <0.001 | 0.004 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | SignedEdgeBank | 0.060 [0.026, 0.093] | <0.001 | 0.004 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | SignedEdgeBank+Rev | 0.060 [0.026, 0.093] | <0.001 | 0.004 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | Optimism | -0.001 [-0.050, 0.043] | 0.967 | 0.967 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | Reputation | 0.086 [0.054, 0.117] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | OptRep | 0.025 [-0.011, 0.061] | 0.188 | 0.564 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | DecayedBalance | 0.060 [0.026, 0.093] | <0.001 | 0.004 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | DecayedStatus | 0.024 [-0.017, 0.061] | 0.218 | 0.564 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | STEM-const | 0.149 [0.113, 0.187] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | inductive | STEM | 0.152 [0.117, 0.189] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | inductive | STEM-N | 0.042 [0.024, 0.060] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | inductive | leskovec-static | 0.034 [0.012, 0.055] | 0.002 | 0.008 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | sgcn-static | 0.110 [0.076, 0.144] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-alpha | frozen | inductive | leskovec-refit | 0.034 [0.012, 0.055] | 0.002 | 0.008 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | frozen | inductive | status-refit | 0.175 [0.133, 0.220] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | Majority | -0.366 [-0.383, -0.348] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | SignedEdgeBank | -0.366 [-0.383, -0.348] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | SignedEdgeBank+Rev | -0.363 [-0.386, -0.340] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | Optimism | -0.478 [-0.509, -0.444] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | Reputation | -0.190 [-0.216, -0.166] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | OptRep | -0.182 [-0.207, -0.158] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | DecayedBalance | -0.254 [-0.285, -0.224] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | DecayedStatus | -0.173 [-0.201, -0.147] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | STEM-const | -0.011 [-0.023, 0.000] | 0.059 | 0.178 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | all | STEM | -0.010 [-0.022, 0.002] | 0.097 | 0.194 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | all | STEM-N | 0.002 [-0.005, 0.008] | 0.626 | 0.626 | 0.010 | 0.078 | 10 / 10 |
| bitcoin-alpha | stream | all | leskovec-static | -0.394 [-0.426, -0.363] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | sgcn-static | -0.391 [-0.421, -0.360] | <0.001 | <0.001 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | all | leskovec-refit | -0.067 [-0.086, -0.049] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | status-refit | -0.167 [-0.194, -0.141] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | all | TGN | -0.044 [-0.061, -0.029] | <0.001 | <0.001 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | all | DyGFormer | -0.038 [-0.051, -0.025] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | SignDyG-reimpl | -0.039 [-0.053, -0.027] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | SignDyG-reimpl-noPW | -0.032 [-0.046, -0.020] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| bitcoin-alpha | stream | all | SEMBA | -0.168 [-0.188, -0.148] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | SEMBA-orig | -0.160 [-0.187, -0.134] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | SEMBA-orig-noleak | -0.241 [-0.269, -0.214] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | IDP-DSN | -0.324 [-0.350, -0.298] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | all | PolarDSN | -0.214 [-0.244, -0.184] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | Majority | -0.350 [-0.373, -0.326] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | SignedEdgeBank | -0.350 [-0.373, -0.326] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | SignedEdgeBank+Rev | -0.361 [-0.388, -0.332] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | Optimism | -0.438 [-0.477, -0.400] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | Reputation | -0.127 [-0.159, -0.099] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | OptRep | -0.117 [-0.149, -0.089] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | DecayedBalance | -0.185 [-0.220, -0.151] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | DecayedStatus | -0.189 [-0.225, -0.155] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | STEM-const | -0.007 [-0.022, 0.008] | 0.359 | 1.000 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | inductive | STEM | -0.004 [-0.019, 0.011] | 0.638 | 1.000 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | inductive | STEM-N | 0.001 [-0.008, 0.010] | 0.866 | 1.000 | 0.006 | 0.047 | 10 / 10 |
| bitcoin-alpha | stream | inductive | leskovec-static | -0.376 [-0.420, -0.336] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | sgcn-static | -0.300 [-0.332, -0.265] | <0.001 | <0.001 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | inductive | leskovec-refit | -0.059 [-0.082, -0.034] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | status-refit | -0.189 [-0.224, -0.156] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-alpha | stream | inductive | TGN | -0.042 [-0.061, -0.024] | <0.001 | <0.001 | 0.002 | 0.023 | 10 / 10 |
| bitcoin-alpha | stream | inductive | DyGFormer | -0.030 [-0.044, -0.014] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | SignDyG-reimpl | -0.026 [-0.041, -0.010] | <0.001 | 0.003 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | SignDyG-reimpl-noPW | -0.022 [-0.037, -0.005] | 0.005 | 0.018 | n/a | n/a | 1 / 1 |
| bitcoin-alpha | stream | inductive | SEMBA | -0.164 [-0.188, -0.139] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | SEMBA-orig | -0.119 [-0.152, -0.083] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | SEMBA-orig-noleak | -0.210 [-0.242, -0.178] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | IDP-DSN | -0.332 [-0.368, -0.297] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-alpha | stream | inductive | PolarDSN | -0.264 [-0.305, -0.222] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | frozen | all | Majority | -0.115 [-0.138, -0.093] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | SignedEdgeBank | -0.115 [-0.138, -0.093] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | SignedEdgeBank+Rev | -0.124 [-0.147, -0.100] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | Optimism | -0.216 [-0.242, -0.191] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | Reputation | 0.003 [-0.024, 0.028] | 0.830 | 0.830 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | OptRep | -0.088 [-0.109, -0.067] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | DecayedBalance | -0.103 [-0.131, -0.077] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | DecayedStatus | 0.014 [-0.017, 0.048] | 0.398 | 0.796 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | STEM-const | 0.051 [0.026, 0.075] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | all | STEM | 0.058 [0.033, 0.081] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | all | STEM-N | 0.023 [0.002, 0.043] | 0.032 | 0.096 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | all | leskovec-static | 0.029 [0.015, 0.044] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | sgcn-static | 0.040 [0.013, 0.066] | 0.004 | 0.022 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | all | leskovec-refit | 0.029 [0.015, 0.044] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | all | status-refit | 0.035 [0.005, 0.065] | 0.019 | 0.077 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | Majority | -0.034 [-0.064, -0.003] | 0.029 | 0.115 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | SignedEdgeBank | -0.034 [-0.064, -0.003] | 0.029 | 0.115 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | SignedEdgeBank+Rev | -0.034 [-0.064, -0.003] | 0.029 | 0.115 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | Optimism | -0.204 [-0.238, -0.168] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | Reputation | 0.078 [0.048, 0.109] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | OptRep | -0.073 [-0.101, -0.049] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | DecayedBalance | -0.034 [-0.064, -0.003] | 0.029 | 0.115 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | DecayedStatus | 0.132 [0.090, 0.176] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | STEM-const | 0.158 [0.127, 0.194] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | inductive | STEM | 0.172 [0.140, 0.207] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | inductive | STEM-N | 0.088 [0.063, 0.116] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | inductive | leskovec-static | 0.069 [0.055, 0.084] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | sgcn-static | 0.135 [0.102, 0.170] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| bitcoin-otc | frozen | inductive | leskovec-refit | 0.069 [0.055, 0.084] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | frozen | inductive | status-refit | 0.157 [0.121, 0.199] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | Majority | -0.419 [-0.430, -0.408] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | SignedEdgeBank | -0.419 [-0.430, -0.408] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | SignedEdgeBank+Rev | -0.241 [-0.257, -0.226] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | Optimism | -0.221 [-0.243, -0.201] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | Reputation | -0.111 [-0.127, -0.094] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | OptRep | -0.079 [-0.094, -0.066] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | DecayedBalance | -0.163 [-0.181, -0.145] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | DecayedStatus | -0.295 [-0.322, -0.271] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | STEM-const | -0.009 [-0.014, -0.003] | 0.002 | 0.011 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | all | STEM | -0.010 [-0.016, -0.005] | <0.001 | 0.002 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | all | STEM-N | 0.002 [-0.001, 0.005] | 0.250 | 0.751 | 0.322 | 1.000 | 10 / 10 |
| bitcoin-otc | stream | all | leskovec-static | -0.275 [-0.300, -0.251] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | sgcn-static | -0.264 [-0.287, -0.243] | <0.001 | <0.001 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | all | leskovec-refit | -0.095 [-0.112, -0.079] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | status-refit | -0.226 [-0.249, -0.202] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | all | TGN | -0.004 [-0.013, 0.005] | 0.408 | 0.816 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | all | DyGFormer | -0.009 [-0.018, -0.000] | 0.053 | 0.212 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | SignDyG-reimpl | -0.003 [-0.013, 0.007] | 0.583 | 0.816 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | SEMBA | -0.119 [-0.136, -0.103] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | SEMBA-orig | -0.116 [-0.133, -0.099] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | SEMBA-orig-noleak | -0.164 [-0.182, -0.149] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | all | IDP-DSN | -0.201 [-0.223, -0.180] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| bitcoin-otc | stream | all | PolarDSN | -0.065 [-0.081, -0.049] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | Majority | -0.431 [-0.444, -0.416] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | SignedEdgeBank | -0.431 [-0.444, -0.416] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | SignedEdgeBank+Rev | -0.247 [-0.265, -0.230] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | Optimism | -0.193 [-0.217, -0.171] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | Reputation | -0.135 [-0.158, -0.114] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | OptRep | -0.083 [-0.102, -0.068] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | DecayedBalance | -0.198 [-0.219, -0.176] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | DecayedStatus | -0.252 [-0.279, -0.225] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | STEM-const | -0.005 [-0.011, 0.001] | 0.143 | 0.716 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | inductive | STEM | -0.006 [-0.013, 0.000] | 0.077 | 0.459 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | inductive | STEM-N | 0.002 [-0.002, 0.007] | 0.291 | 1.000 | 0.492 | 1.000 | 10 / 10 |
| bitcoin-otc | stream | inductive | leskovec-static | -0.327 [-0.356, -0.298] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | sgcn-static | -0.262 [-0.287, -0.235] | <0.001 | <0.001 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | inductive | leskovec-refit | -0.103 [-0.126, -0.080] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | status-refit | -0.205 [-0.236, -0.174] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| bitcoin-otc | stream | inductive | TGN | -0.005 [-0.016, 0.005] | 0.310 | 1.000 | 0.002 | 0.021 | 10 / 10 |
| bitcoin-otc | stream | inductive | DyGFormer | -0.003 [-0.013, 0.007] | 0.583 | 1.000 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | SignDyG-reimpl | -0.002 [-0.013, 0.008] | 0.726 | 1.000 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | SEMBA | -0.127 [-0.147, -0.108] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | SEMBA-orig | -0.109 [-0.131, -0.089] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | SEMBA-orig-noleak | -0.184 [-0.205, -0.163] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| bitcoin-otc | stream | inductive | IDP-DSN | -0.256 [-0.286, -0.224] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| bitcoin-otc | stream | inductive | PolarDSN | -0.105 [-0.127, -0.084] | <0.001 | <0.001 | 0.250 | 1.000 | 3 / 3 |
| reddit-body | stream | all | Majority | -0.281 [-0.289, -0.272] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | SignedEdgeBank | -0.263 [-0.274, -0.250] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | SignedEdgeBank+Rev | -0.172 [-0.182, -0.161] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | Optimism | -0.099 [-0.107, -0.092] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | Reputation | -0.119 [-0.128, -0.111] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | OptRep | -0.096 [-0.104, -0.089] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | DecayedBalance | -0.265 [-0.278, -0.252] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | DecayedStatus | -0.294 [-0.307, -0.281] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | STEM-const | -0.028 [-0.033, -0.022] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | all | STEM | -0.028 [-0.034, -0.022] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | all | STEM-N | 0.009 [0.006, 0.012] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | all | leskovec-static | -0.044 [-0.050, -0.038] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | sgcn-static | -0.137 [-0.148, -0.127] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | all | leskovec-refit | -0.017 [-0.021, -0.013] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | status-refit | -0.370 [-0.385, -0.354] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | all | TGN | -0.011 [-0.016, -0.006] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | all | DyGFormer | -0.013 [-0.017, -0.007] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | all | SignDyG-reimpl | -0.004 [-0.008, 0.001] | 0.103 | 0.103 | n/a | n/a | 1 / 1 |
| reddit-body | stream | all | SEMBA | -0.049 [-0.055, -0.042] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | inductive | Majority | -0.222 [-0.243, -0.200] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | SignedEdgeBank | -0.255 [-0.283, -0.225] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | SignedEdgeBank+Rev | -0.226 [-0.254, -0.198] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | Optimism | -0.167 [-0.193, -0.142] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | Reputation | -0.113 [-0.138, -0.087] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | OptRep | -0.133 [-0.161, -0.105] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | DecayedBalance | -0.227 [-0.255, -0.196] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | DecayedStatus | -0.270 [-0.304, -0.237] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | STEM-const | -0.031 [-0.048, -0.015] | <0.001 | 0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | inductive | STEM | -0.031 [-0.047, -0.015] | <0.001 | 0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | inductive | STEM-N | 0.012 [0.005, 0.019] | <0.001 | 0.004 | 0.027 | 0.027 | 10 / 10 |
| reddit-body | stream | inductive | leskovec-static | -0.075 [-0.092, -0.058] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | sgcn-static | -0.139 [-0.165, -0.114] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | inductive | leskovec-refit | -0.040 [-0.055, -0.026] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | status-refit | -0.236 [-0.273, -0.198] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | inductive | TGN | 0.000 [-0.014, 0.016] | 0.951 | 0.964 | n/a | n/a | 1 / 1 |
| reddit-body | stream | inductive | DyGFormer | -0.005 [-0.021, 0.008] | 0.482 | 0.964 | n/a | n/a | 1 / 1 |
| reddit-body | stream | inductive | SignDyG-reimpl | -0.007 [-0.021, 0.006] | 0.313 | 0.938 | n/a | n/a | 1 / 1 |
| reddit-body | stream | inductive | SEMBA | -0.034 [-0.052, -0.017] | <0.001 | 0.001 | n/a | n/a | 1 / 1 |
| reddit-body | stream | new_pair | Majority | -0.223 [-0.239, -0.208] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | SignedEdgeBank | -0.223 [-0.239, -0.208] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | SignedEdgeBank+Rev | -0.210 [-0.227, -0.194] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | Optimism | -0.161 [-0.177, -0.143] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | Reputation | -0.148 [-0.166, -0.130] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | OptRep | -0.161 [-0.179, -0.143] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | DecayedBalance | -0.206 [-0.229, -0.183] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | DecayedStatus | -0.238 [-0.261, -0.214] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | STEM-const | -0.034 [-0.045, -0.023] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | new_pair | STEM | -0.034 [-0.045, -0.023] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | new_pair | STEM-N | 0.016 [0.010, 0.021] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | new_pair | leskovec-static | -0.052 [-0.064, -0.042] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | sgcn-static | -0.133 [-0.151, -0.115] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| reddit-body | stream | new_pair | leskovec-refit | -0.014 [-0.021, -0.006] | <0.001 | 0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | status-refit | -0.294 [-0.321, -0.268] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| reddit-body | stream | new_pair | TGN | 0.003 [-0.007, 0.014] | 0.541 | 1.000 | n/a | n/a | 1 / 1 |
| reddit-body | stream | new_pair | DyGFormer | -0.004 [-0.014, 0.006] | 0.454 | 1.000 | n/a | n/a | 1 / 1 |
| reddit-body | stream | new_pair | SignDyG-reimpl | 0.002 [-0.008, 0.011] | 0.731 | 1.000 | n/a | n/a | 1 / 1 |
| reddit-body | stream | new_pair | SEMBA | -0.031 [-0.043, -0.020] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| wiki-rfa | frozen | all | Majority | -0.037 [-0.046, -0.029] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | SignedEdgeBank | -0.037 [-0.046, -0.028] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | SignedEdgeBank+Rev | -0.036 [-0.046, -0.028] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | Optimism | 0.020 [0.010, 0.029] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | Reputation | -0.060 [-0.069, -0.052] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | OptRep | -0.006 [-0.015, 0.003] | 0.208 | 0.625 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | DecayedBalance | -0.039 [-0.048, -0.030] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | DecayedStatus | -0.018 [-0.025, -0.011] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | STEM-const | 0.002 [-0.003, 0.008] | 0.408 | 0.817 | 0.010 | 0.029 | 10 / 10 |
| wiki-rfa | frozen | all | STEM | 0.002 [-0.003, 0.008] | 0.431 | 0.817 | 0.010 | 0.029 | 10 / 10 |
| wiki-rfa | frozen | all | STEM-N | 0.012 [0.006, 0.018] | <0.001 | <0.001 | 0.084 | 0.084 | 10 / 10 |
| wiki-rfa | frozen | all | leskovec-static | 0.012 [0.006, 0.018] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | sgcn-static | -0.028 [-0.036, -0.020] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | all | leskovec-refit | 0.012 [0.006, 0.018] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | all | status-refit | -0.007 [-0.017, 0.003] | 0.156 | 0.624 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | Majority | -0.038 [-0.046, -0.029] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | SignedEdgeBank | -0.038 [-0.046, -0.029] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | SignedEdgeBank+Rev | -0.038 [-0.046, -0.029] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | Optimism | 0.014 [0.004, 0.024] | 0.006 | 0.029 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | Reputation | -0.054 [-0.062, -0.046] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | OptRep | -0.006 [-0.015, 0.003] | 0.213 | 0.640 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | DecayedBalance | -0.038 [-0.046, -0.029] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | DecayedStatus | -0.017 [-0.023, -0.010] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | STEM-const | 0.003 [-0.002, 0.009] | 0.265 | 0.640 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | inductive | STEM | 0.003 [-0.003, 0.008] | 0.281 | 0.640 | 0.006 | 0.012 | 10 / 10 |
| wiki-rfa | frozen | inductive | STEM-N | 0.012 [0.005, 0.019] | <0.001 | 0.004 | 0.131 | 0.131 | 10 / 10 |
| wiki-rfa | frozen | inductive | leskovec-static | 0.013 [0.006, 0.019] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | sgcn-static | -0.029 [-0.038, -0.021] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | inductive | leskovec-refit | 0.013 [0.006, 0.019] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | inductive | status-refit | -0.010 [-0.021, -0.001] | 0.038 | 0.152 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | Majority | -0.038 [-0.046, -0.029] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | SignedEdgeBank | -0.038 [-0.046, -0.029] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | SignedEdgeBank+Rev | -0.037 [-0.046, -0.028] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | Optimism | 0.019 [0.010, 0.030] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | Reputation | -0.060 [-0.068, -0.052] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | OptRep | -0.005 [-0.014, 0.004] | 0.274 | 0.821 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | DecayedBalance | -0.038 [-0.047, -0.029] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | DecayedStatus | -0.018 [-0.025, -0.012] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | STEM-const | 0.002 [-0.004, 0.007] | 0.454 | 0.908 | 0.010 | 0.029 | 10 / 10 |
| wiki-rfa | frozen | new_pair | STEM | 0.002 [-0.004, 0.007] | 0.482 | 0.908 | 0.010 | 0.029 | 10 / 10 |
| wiki-rfa | frozen | new_pair | STEM-N | 0.013 [0.006, 0.019] | <0.001 | <0.001 | 0.084 | 0.084 | 10 / 10 |
| wiki-rfa | frozen | new_pair | leskovec-static | 0.012 [0.006, 0.018] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | sgcn-static | -0.030 [-0.038, -0.021] | <0.001 | <0.001 | 0.002 | 0.008 | 10 / 10 |
| wiki-rfa | frozen | new_pair | leskovec-refit | 0.012 [0.006, 0.018] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | frozen | new_pair | status-refit | -0.009 [-0.020, 0.000] | 0.056 | 0.224 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | Majority | -0.402 [-0.406, -0.398] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | SignedEdgeBank | -0.384 [-0.389, -0.380] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | SignedEdgeBank+Rev | -0.376 [-0.381, -0.371] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | Optimism | -0.203 [-0.210, -0.196] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | Reputation | -0.058 [-0.062, -0.055] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | OptRep | -0.022 [-0.025, -0.020] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | DecayedBalance | -0.206 [-0.214, -0.199] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | DecayedStatus | -0.029 [-0.032, -0.027] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | STEM-const | -0.004 [-0.005, -0.003] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | all | STEM | -0.004 [-0.005, -0.003] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | all | STEM-N | 0.006 [0.005, 0.007] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | all | leskovec-static | -0.353 [-0.361, -0.344] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | sgcn-static | -0.393 [-0.401, -0.384] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | all | leskovec-refit | -0.220 [-0.227, -0.212] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | status-refit | -0.325 [-0.334, -0.317] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | all | TGN | -0.008 [-0.011, -0.005] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | all | DyGFormer | -0.014 [-0.017, -0.011] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | all | SignDyG-reimpl | -0.013 [-0.016, -0.011] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | all | SEMBA | -0.144 [-0.151, -0.138] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| wiki-rfa | stream | inductive | Majority | -0.404 [-0.408, -0.400] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | SignedEdgeBank | -0.389 [-0.394, -0.385] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | SignedEdgeBank+Rev | -0.381 [-0.386, -0.376] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | Optimism | -0.209 [-0.217, -0.201] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | Reputation | -0.056 [-0.060, -0.052] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | OptRep | -0.022 [-0.025, -0.020] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | DecayedBalance | -0.208 [-0.216, -0.201] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | DecayedStatus | -0.029 [-0.032, -0.026] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | STEM-const | -0.004 [-0.005, -0.002] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | inductive | STEM | -0.004 [-0.005, -0.003] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | inductive | STEM-N | 0.006 [0.005, 0.007] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | inductive | leskovec-static | -0.354 [-0.362, -0.345] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | sgcn-static | -0.396 [-0.404, -0.386] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | inductive | leskovec-refit | -0.217 [-0.225, -0.208] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | status-refit | -0.328 [-0.336, -0.319] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | inductive | TGN | -0.008 [-0.010, -0.005] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | inductive | DyGFormer | -0.014 [-0.017, -0.011] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | inductive | SignDyG-reimpl | -0.014 [-0.017, -0.011] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | inductive | SEMBA | -0.144 [-0.150, -0.137] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |
| wiki-rfa | stream | new_pair | Majority | -0.402 [-0.406, -0.398] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | SignedEdgeBank | -0.402 [-0.406, -0.398] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | SignedEdgeBank+Rev | -0.393 [-0.397, -0.388] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | Optimism | -0.207 [-0.214, -0.199] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | Reputation | -0.054 [-0.058, -0.051] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | OptRep | -0.021 [-0.024, -0.019] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | DecayedBalance | -0.207 [-0.214, -0.200] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | DecayedStatus | -0.029 [-0.031, -0.026] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | STEM-const | -0.003 [-0.004, -0.002] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | new_pair | STEM | -0.003 [-0.004, -0.002] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | new_pair | STEM-N | 0.006 [0.005, 0.007] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | new_pair | leskovec-static | -0.353 [-0.361, -0.344] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | sgcn-static | -0.394 [-0.403, -0.385] | <0.001 | <0.001 | 0.002 | 0.014 | 10 / 10 |
| wiki-rfa | stream | new_pair | leskovec-refit | -0.223 [-0.231, -0.215] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | status-refit | -0.329 [-0.338, -0.320] | <0.001 | <0.001 | n/a | n/a | 10 / 10 |
| wiki-rfa | stream | new_pair | TGN | -0.007 [-0.010, -0.004] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | new_pair | DyGFormer | -0.014 [-0.017, -0.011] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | new_pair | SignDyG-reimpl | -0.014 [-0.017, -0.011] | <0.001 | <0.001 | 0.250 | 0.750 | 3 / 3 |
| wiki-rfa | stream | new_pair | SEMBA | -0.146 [-0.152, -0.140] | <0.001 | <0.001 | n/a | n/a | 1 / 1 |

## 3. Friedman test and average ranks (dataset cells, state stream, subset all)

Blocks N = 4 (bitcoin-alpha, bitcoin-otc, reddit-body, wiki-rfa), treatments k = 20 (models present in every block).

- Friedman χ²(19) = 65.07, p = <0.001
- Iman–Davenport F(19, 57) = 17.85, p = <0.001
- Nemenyi critical difference (alpha = 0.05): CD = 14.82 ranks.
- With N = 4 blocks the χ² approximation is weak; the Iman–Davenport F is the more reliable of the two. Interpret with care.

| model | average rank |
|---|---|
| STEM-full | 1.50 |
| STEM-N | 1.50 |
| STEM-const | 4.25 |
| STEM | 5.00 |
| TGN | 5.00 |
| SignDyG-reimpl | 5.50 |
| DyGFormer | 5.75 |
| leskovec-refit | 9.25 |
| OptRep | 9.50 |
| SEMBA | 11.00 |
| Reputation | 11.50 |
| DecayedStatus | 14.00 |
| DecayedBalance | 14.00 |
| Optimism | 14.25 |
| status-refit | 14.50 |
| leskovec-static | 14.75 |
| SignedEdgeBank+Rev | 15.50 |
| sgcn-static | 17.25 |
| SignedEdgeBank | 17.50 |
| Majority | 18.50 |

Critical-difference diagram: `cd_stream.png`.

