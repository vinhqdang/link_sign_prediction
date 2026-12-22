# Streaming protocol results (mean ± std over seeds)

- Threshold chosen on validation (macro-F1). Subsets: all, new_pair (u→v unseen before the event; omitted when it equals all), inductive (u or v unseen in training).
- State: `stream` = causal state updated with val/test labels after scoring; `frozen` = state built on training events only, val/test queried without updates (`--state frozen`).
- leskovec-static and sgcn-static: frozen at end of training (fitted once on training events).
- leskovec-refit and status-refit: refitted before each of 20 val+test chunks on all events strictly before the chunk (stream state); in frozen state they use training events only, which equals the static fit.
- val ES = the model uses the validation set for early stopping, so its validation AUC is optimistic (STEM-N).

| dataset | cut | state | subset | model | seeds | n | AUC | macro-F1 | F1 (neg) | Brier | val ES | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bitcoin-alpha | 0.70/0.15 | stream | all | Majority | 10 | 3618 | 0.500 ± 0.000 | 0.458 ± 0.000 | 0.000 ± 0.000 | 0.142 ± 0.000 |  | 0.00 |
| bitcoin-alpha | 0.70/0.15 | stream | all | SignedEdgeBank | 10 | 3618 | 0.500 ± 0.000 | 0.458 ± 0.000 | 0.000 ± 0.000 | 0.142 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | all | SignedEdgeBank+Rev | 10 | 3618 | 0.502 ± 0.000 | 0.507 ± 0.000 | 0.095 ± 0.000 | 0.138 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | all | Optimism | 10 | 3618 | 0.387 ± 0.000 | 0.449 ± 0.000 | 0.018 ± 0.000 | 0.142 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | all | Reputation | 10 | 3618 | 0.676 ± 0.000 | 0.523 ± 0.000 | 0.126 ± 0.000 | 0.139 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | all | OptRep | 10 | 3618 | 0.684 ± 0.000 | 0.529 ± 0.000 | 0.137 ± 0.000 | 0.139 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | all | DecayedBalance | 10 | 3618 | 0.612 ± 0.000 | 0.581 ± 0.000 | 0.240 ± 0.000 | 0.142 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | all | DecayedStatus | 10 | 3618 | 0.692 ± 0.000 | 0.678 ± 0.000 | 0.430 ± 0.000 | 0.111 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | all | STEM-const | 10 | 3618 | 0.846 ± 0.004 | 0.770 ± 0.004 | 0.604 ± 0.008 | 0.085 ± 0.001 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | all | STEM | 10 | 3618 | 0.848 ± 0.004 | 0.769 ± 0.004 | 0.604 ± 0.008 | 0.083 ± 0.001 |  | 0.15 |
| bitcoin-alpha | 0.70/0.15 | stream | all | STEM-full | 10 | 3618 | 0.865 ± 0.001 | 0.765 ± 0.006 | 0.600 ± 0.007 | 0.085 ± 0.000 |  | 0.07 |
| bitcoin-alpha | 0.70/0.15 | stream | all | STEM-N | 10 | 3618 | 0.860 ± 0.004 | 0.769 ± 0.009 | 0.608 ± 0.012 | 0.083 ± 0.001 | yes | 0.68 |
| bitcoin-alpha | 0.70/0.15 | stream | all | leskovec-static | 10 | 3618 | 0.472 ± 0.000 | 0.542 ± 0.000 | 0.195 ± 0.000 | 0.141 ± 0.000 |  | 0.17 |
| bitcoin-alpha | 0.70/0.15 | stream | all | sgcn-static | 10 | 3618 | 0.468 ± 0.014 | 0.487 ± 0.003 | 0.084 ± 0.016 | 0.258 ± 0.011 |  | 16.99 |
| bitcoin-alpha | 0.70/0.15 | stream | all | leskovec-refit | 10 | 3618 | 0.799 ± 0.000 | 0.699 ± 0.000 | 0.485 ± 0.000 | 0.115 ± 0.000 |  | 4.33 |
| bitcoin-alpha | 0.70/0.15 | stream | all | status-refit | 10 | 3618 | 0.698 ± 0.000 | 0.668 ± 0.000 | 0.440 ± 0.000 | 0.124 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | all | DyGFormer | 3 | 3618 | 0.821 ± 0.006 | 0.714 ± 0.015 | 0.503 ± 0.029 | 0.325 ± 0.018 | yes | 1582.90 |
| bitcoin-alpha | 0.70/0.15 | stream | all | IDP-DSN | 3 | 3618 | 0.532 ± 0.058 | 0.515 ± 0.003 | 0.141 ± 0.006 | 0.166 ± 0.035 | yes | 605.92 |
| bitcoin-alpha | 0.70/0.15 | stream | all | PolarDSN | 3 | 3618 | 0.642 ± 0.032 | 0.640 ± 0.006 | 0.362 ± 0.011 | 0.337 ± 0.039 | yes | 4591.68 |
| bitcoin-alpha | 0.70/0.15 | stream | all | SEMBA | 3 | 3618 | 0.679 ± 0.018 | 0.591 ± 0.039 | 0.302 ± 0.077 | 0.286 ± 0.047 | yes | 182.37 |
| bitcoin-alpha | 0.70/0.15 | stream | all | SEMBA-orig | 3 | 3618 | 0.693 ± 0.027 | 0.637 ± 0.014 | 0.374 ± 0.032 | 0.188 ± 0.028 | yes | 182.16 |
| bitcoin-alpha | 0.70/0.15 | stream | all | SEMBA-orig-noleak | 3 | 3618 | 0.621 ± 0.024 | 0.570 ± 0.012 | 0.251 ± 0.013 | 0.214 ± 0.047 | yes | 182.31 |
| bitcoin-alpha | 0.70/0.15 | stream | all | SignDyG-reimpl | 3 | 3618 | 0.822 ± 0.010 | 0.718 ± 0.020 | 0.514 ± 0.034 | 0.698 ± 0.046 | yes | 756.39 |
| bitcoin-alpha | 0.70/0.15 | stream | all | SignDyG-reimpl-noPW | 1 | 3618 | 0.834 ± – | 0.746 ± – | 0.573 ± – | 0.263 ± – | yes | 982.54 |
| bitcoin-alpha | 0.70/0.15 | stream | all | TGN | 10 | 3618 | 0.815 ± 0.004 | 0.693 ± 0.015 | 0.468 ± 0.031 | 0.285 ± 0.014 | yes | 180.17 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | Majority | 10 | 2775 | 0.500 ± 0.000 | 0.468 ± 0.000 | 0.000 ± 0.000 | 0.111 ± 0.000 |  | 0.00 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | SignedEdgeBank | 10 | 2775 | 0.500 ± 0.000 | 0.468 ± 0.000 | 0.000 ± 0.000 | 0.111 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | SignedEdgeBank+Rev | 10 | 2775 | 0.489 ± 0.000 | 0.509 ± 0.000 | 0.080 ± 0.000 | 0.109 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | Optimism | 10 | 2775 | 0.411 ± 0.000 | 0.457 ± 0.000 | 0.012 ± 0.000 | 0.112 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | Reputation | 10 | 2775 | 0.723 ± 0.000 | 0.547 ± 0.000 | 0.155 ± 0.000 | 0.106 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | OptRep | 10 | 2775 | 0.733 ± 0.000 | 0.556 ± 0.000 | 0.173 ± 0.000 | 0.106 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | DecayedBalance | 10 | 2775 | 0.665 ± 0.000 | 0.578 ± 0.000 | 0.219 ± 0.000 | 0.111 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | DecayedStatus | 10 | 2775 | 0.661 ± 0.000 | 0.640 ± 0.000 | 0.342 ± 0.000 | 0.096 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | STEM-const | 10 | 2775 | 0.833 ± 0.006 | 0.738 ± 0.005 | 0.535 ± 0.010 | 0.076 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | STEM | 10 | 2775 | 0.837 ± 0.006 | 0.738 ± 0.006 | 0.536 ± 0.010 | 0.074 ± 0.000 |  | 0.15 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | STEM-full | 10 | 2775 | 0.849 ± 0.001 | 0.726 ± 0.007 | 0.516 ± 0.008 | 0.078 ± 0.000 |  | 0.07 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | STEM-N | 10 | 2775 | 0.841 ± 0.005 | 0.734 ± 0.011 | 0.531 ± 0.016 | 0.076 ± 0.001 | yes | 0.68 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | leskovec-static | 10 | 2775 | 0.474 ± 0.000 | 0.520 ± 0.000 | 0.138 ± 0.000 | 0.113 ± 0.000 |  | 0.17 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | sgcn-static | 10 | 2775 | 0.545 ± 0.030 | 0.495 ± 0.004 | 0.089 ± 0.019 | 0.262 ± 0.014 |  | 16.99 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | leskovec-refit | 10 | 2775 | 0.791 ± 0.000 | 0.673 ± 0.000 | 0.425 ± 0.000 | 0.094 ± 0.000 |  | 4.33 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | status-refit | 10 | 2775 | 0.661 ± 0.000 | 0.636 ± 0.000 | 0.364 ± 0.000 | 0.110 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | DyGFormer | 3 | 2775 | 0.813 ± 0.005 | 0.686 ± 0.008 | 0.436 ± 0.017 | 0.329 ± 0.019 | yes | 1582.90 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | IDP-DSN | 3 | 2775 | 0.521 ± 0.038 | 0.503 ± 0.009 | 0.104 ± 0.014 | 0.151 ± 0.040 | yes | 605.92 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | PolarDSN | 3 | 2775 | 0.578 ± 0.038 | 0.621 ± 0.002 | 0.307 ± 0.004 | 0.333 ± 0.043 | yes | 4591.68 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | SEMBA | 3 | 2775 | 0.667 ± 0.002 | 0.562 ± 0.037 | 0.226 ± 0.079 | 0.281 ± 0.045 | yes | 182.37 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | SEMBA-orig | 3 | 2775 | 0.720 ± 0.013 | 0.638 ± 0.012 | 0.360 ± 0.028 | 0.173 ± 0.029 | yes | 182.16 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | SEMBA-orig-noleak | 3 | 2775 | 0.634 ± 0.016 | 0.546 ± 0.004 | 0.190 ± 0.030 | 0.208 ± 0.050 | yes | 182.31 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | SignDyG-reimpl | 3 | 2775 | 0.816 ± 0.004 | 0.691 ± 0.013 | 0.449 ± 0.022 | 0.723 ± 0.044 | yes | 756.39 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | SignDyG-reimpl-noPW | 1 | 2775 | 0.828 ± – | 0.719 ± – | 0.510 ± – | 0.261 ± – | yes | 982.54 |
| bitcoin-alpha | 0.70/0.15 | stream | inductive | TGN | 10 | 2775 | 0.802 ± 0.006 | 0.671 ± 0.014 | 0.414 ± 0.028 | 0.295 ± 0.015 | yes | 180.17 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | Majority | 10 | 3618 | 0.500 ± 0.000 | 0.458 ± 0.000 | 0.000 ± 0.000 | 0.142 ± 0.000 |  | 0.00 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | SignedEdgeBank | 10 | 3618 | 0.500 ± 0.000 | 0.458 ± 0.000 | 0.000 ± 0.000 | 0.142 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | SignedEdgeBank+Rev | 10 | 3618 | 0.518 ± 0.000 | 0.502 ± 0.000 | 0.091 ± 0.000 | 0.143 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | Optimism | 10 | 3618 | 0.376 ± 0.000 | 0.466 ± 0.000 | 0.020 ± 0.000 | 0.142 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | Reputation | 10 | 3618 | 0.474 ± 0.000 | 0.493 ± 0.000 | 0.066 ± 0.000 | 0.136 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | OptRep | 10 | 3618 | 0.434 ± 0.000 | 0.489 ± 0.000 | 0.062 ± 0.000 | 0.137 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | DecayedBalance | 10 | 3618 | 0.445 ± 0.000 | 0.484 ± 0.000 | 0.051 ± 0.000 | 0.141 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | DecayedStatus | 10 | 3618 | 0.476 ± 0.000 | 0.458 ± 0.000 | 0.000 ± 0.000 | 0.144 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | STEM-const | 10 | 3618 | 0.538 ± 0.001 | 0.466 ± 0.002 | 0.015 ± 0.004 | 0.149 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | STEM | 10 | 3618 | 0.534 ± 0.002 | 0.470 ± 0.003 | 0.022 ± 0.006 | 0.145 ± 0.000 |  | 0.17 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | STEM-full | 10 | 3618 | 0.489 ± 0.002 | 0.509 ± 0.004 | 0.101 ± 0.008 | 0.143 ± 0.000 |  | 0.08 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | STEM-N | 10 | 3618 | 0.504 ± 0.029 | 0.492 ± 0.009 | 0.066 ± 0.020 | 0.146 ± 0.004 | yes | 0.65 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | leskovec-static | 10 | 3618 | 0.472 ± 0.000 | 0.542 ± 0.000 | 0.195 ± 0.000 | 0.141 ± 0.000 |  | 0.17 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | sgcn-static | 10 | 3618 | 0.468 ± 0.014 | 0.487 ± 0.003 | 0.084 ± 0.016 | 0.258 ± 0.011 |  | 16.50 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | leskovec-refit | 10 | 3618 | 0.472 ± 0.000 | 0.542 ± 0.000 | 0.195 ± 0.000 | 0.141 ± 0.000 |  | 0.17 |
| bitcoin-alpha | 0.70/0.15 | frozen | all | status-refit | 10 | 3618 | 0.653 ± 0.000 | 0.662 ± 0.000 | 0.405 ± 0.000 | 0.133 ± 0.000 |  | 0.00 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | Majority | 10 | 2775 | 0.500 ± 0.000 | 0.468 ± 0.000 | 0.000 ± 0.000 | 0.111 ± 0.000 |  | 0.00 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | SignedEdgeBank | 10 | 2775 | 0.500 ± 0.000 | 0.468 ± 0.000 | 0.000 ± 0.000 | 0.111 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | SignedEdgeBank+Rev | 10 | 2775 | 0.500 ± 0.000 | 0.468 ± 0.000 | 0.000 ± 0.000 | 0.112 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | Optimism | 10 | 2775 | 0.439 ± 0.000 | 0.470 ± 0.000 | 0.006 ± 0.000 | 0.111 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | Reputation | 10 | 2775 | 0.526 ± 0.000 | 0.480 ± 0.000 | 0.024 ± 0.000 | 0.107 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | OptRep | 10 | 2775 | 0.465 ± 0.000 | 0.482 ± 0.000 | 0.029 ± 0.000 | 0.107 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | DecayedBalance | 10 | 2775 | 0.500 ± 0.000 | 0.468 ± 0.000 | 0.000 ± 0.000 | 0.110 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | DecayedStatus | 10 | 2775 | 0.464 ± 0.000 | 0.468 ± 0.000 | 0.000 ± 0.000 | 0.112 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | STEM-const | 10 | 2775 | 0.589 ± 0.002 | 0.473 ± 0.002 | 0.010 ± 0.003 | 0.117 ± 0.000 |  | 0.01 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | STEM | 10 | 2775 | 0.592 ± 0.002 | 0.475 ± 0.001 | 0.013 ± 0.002 | 0.113 ± 0.000 |  | 0.17 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | STEM-full | 10 | 2775 | 0.440 ± 0.001 | 0.490 ± 0.003 | 0.045 ± 0.007 | 0.114 ± 0.000 |  | 0.08 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | STEM-N | 10 | 2775 | 0.525 ± 0.058 | 0.480 ± 0.005 | 0.024 ± 0.011 | 0.115 ± 0.002 | yes | 0.65 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | leskovec-static | 10 | 2775 | 0.474 ± 0.000 | 0.520 ± 0.000 | 0.138 ± 0.000 | 0.113 ± 0.000 |  | 0.17 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | sgcn-static | 10 | 2775 | 0.545 ± 0.030 | 0.495 ± 0.004 | 0.089 ± 0.019 | 0.262 ± 0.014 |  | 16.50 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | leskovec-refit | 10 | 2775 | 0.474 ± 0.000 | 0.520 ± 0.000 | 0.138 ± 0.000 | 0.113 ± 0.000 |  | 0.17 |
| bitcoin-alpha | 0.70/0.15 | frozen | inductive | status-refit | 10 | 2775 | 0.615 ± 0.000 | 0.619 ± 0.000 | 0.304 ± 0.000 | 0.112 ± 0.000 |  | 0.00 |
| bitcoin-otc | 0.70/0.15 | stream | all | Majority | 10 | 5339 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.127 ± 0.000 |  | 0.00 |
| bitcoin-otc | 0.70/0.15 | stream | all | SignedEdgeBank | 10 | 5339 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.127 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | all | SignedEdgeBank+Rev | 10 | 5339 | 0.678 ± 0.000 | 0.541 ± 0.000 | 0.153 ± 0.000 | 0.115 ± 0.000 |  | 0.02 |
| bitcoin-otc | 0.70/0.15 | stream | all | Optimism | 10 | 5339 | 0.698 ± 0.000 | 0.682 ± 0.000 | 0.437 ± 0.000 | 0.110 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | all | Reputation | 10 | 5339 | 0.808 ± 0.000 | 0.732 ± 0.000 | 0.520 ± 0.000 | 0.103 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | all | OptRep | 10 | 5339 | 0.840 ± 0.000 | 0.736 ± 0.000 | 0.554 ± 0.000 | 0.082 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | all | DecayedBalance | 10 | 5339 | 0.760 ± 0.000 | 0.690 ± 0.000 | 0.446 ± 0.000 | 0.118 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | all | DecayedStatus | 10 | 5339 | 0.624 ± 0.000 | 0.639 ± 0.000 | 0.357 ± 0.000 | 0.112 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | all | STEM-const | 10 | 5339 | 0.910 ± 0.000 | 0.806 ± 0.001 | 0.664 ± 0.003 | 0.069 ± 0.000 |  | 0.02 |
| bitcoin-otc | 0.70/0.15 | stream | all | STEM | 10 | 5339 | 0.909 ± 0.000 | 0.803 ± 0.005 | 0.657 ± 0.009 | 0.069 ± 0.000 |  | 0.19 |
| bitcoin-otc | 0.70/0.15 | stream | all | STEM-full | 10 | 5339 | 0.919 ± 0.000 | 0.816 ± 0.005 | 0.678 ± 0.010 | 0.063 ± 0.000 |  | 0.09 |
| bitcoin-otc | 0.70/0.15 | stream | all | STEM-N | 10 | 5339 | 0.918 ± 0.003 | 0.814 ± 0.008 | 0.676 ± 0.015 | 0.065 ± 0.002 | yes | 1.23 |
| bitcoin-otc | 0.70/0.15 | stream | all | leskovec-static | 10 | 5339 | 0.644 ± 0.000 | 0.599 ± 0.000 | 0.289 ± 0.000 | 0.123 ± 0.000 |  | 0.25 |
| bitcoin-otc | 0.70/0.15 | stream | all | sgcn-static | 10 | 5339 | 0.644 ± 0.005 | 0.586 ± 0.008 | 0.332 ± 0.016 | 0.235 ± 0.006 |  | 25.88 |
| bitcoin-otc | 0.70/0.15 | stream | all | leskovec-refit | 10 | 5339 | 0.824 ± 0.000 | 0.736 ± 0.000 | 0.546 ± 0.000 | 0.094 ± 0.000 |  | 6.11 |
| bitcoin-otc | 0.70/0.15 | stream | all | status-refit | 10 | 5339 | 0.693 ± 0.000 | 0.637 ± 0.000 | 0.379 ± 0.000 | 0.135 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | all | DyGFormer | 3 | 5339 | 0.907 ± 0.003 | 0.773 ± 0.001 | 0.606 ± 0.009 | 0.217 ± 0.011 | yes | 1371.17 |
| bitcoin-otc | 0.70/0.15 | stream | all | IDP-DSN | 1 | 5339 | 0.718 ± – | 0.638 ± – | 0.400 ± – | 0.188 ± – | yes | 7023.34 |
| bitcoin-otc | 0.70/0.15 | stream | all | PolarDSN | 3 | 5339 | 0.845 ± 0.008 | 0.755 ± 0.009 | 0.566 ± 0.017 | 0.136 ± 0.007 | yes | 59026.79 |
| bitcoin-otc | 0.70/0.15 | stream | all | SEMBA | 3 | 5339 | 0.783 ± 0.010 | 0.662 ± 0.013 | 0.440 ± 0.032 | 0.205 ± 0.031 | yes | 360.24 |
| bitcoin-otc | 0.70/0.15 | stream | all | SEMBA-orig | 3 | 5339 | 0.781 ± 0.046 | 0.674 ± 0.020 | 0.448 ± 0.038 | 0.219 ± 0.033 | yes | 361.82 |
| bitcoin-otc | 0.70/0.15 | stream | all | SEMBA-orig-noleak | 3 | 5339 | 0.734 ± 0.031 | 0.622 ± 0.022 | 0.383 ± 0.039 | 0.236 ± 0.008 | yes | 364.62 |
| bitcoin-otc | 0.70/0.15 | stream | all | SignDyG-reimpl | 3 | 5339 | 0.906 ± 0.002 | 0.790 ± 0.007 | 0.632 ± 0.015 | 0.526 ± 0.016 | yes | 1311.62 |
| bitcoin-otc | 0.70/0.15 | stream | all | TGN | 10 | 5339 | 0.909 ± 0.003 | 0.809 ± 0.012 | 0.667 ± 0.023 | 0.174 ± 0.012 | yes | 315.50 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | Majority | 10 | 3455 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.127 ± 0.000 |  | 0.00 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | SignedEdgeBank | 10 | 3455 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.127 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | SignedEdgeBank+Rev | 10 | 3455 | 0.683 ± 0.000 | 0.526 ± 0.000 | 0.123 ± 0.000 | 0.115 ± 0.000 |  | 0.02 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | Optimism | 10 | 3455 | 0.738 ± 0.000 | 0.741 ± 0.000 | 0.542 ± 0.000 | 0.103 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | Reputation | 10 | 3455 | 0.796 ± 0.000 | 0.709 ± 0.000 | 0.475 ± 0.000 | 0.105 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | OptRep | 10 | 3455 | 0.847 ± 0.000 | 0.743 ± 0.000 | 0.568 ± 0.000 | 0.077 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | DecayedBalance | 10 | 3455 | 0.736 ± 0.000 | 0.661 ± 0.000 | 0.387 ± 0.000 | 0.116 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | DecayedStatus | 10 | 3455 | 0.679 ± 0.000 | 0.687 ± 0.000 | 0.445 ± 0.000 | 0.102 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | STEM-const | 10 | 3455 | 0.926 ± 0.000 | 0.839 ± 0.001 | 0.720 ± 0.001 | 0.059 ± 0.000 |  | 0.02 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | STEM | 10 | 3455 | 0.924 ± 0.000 | 0.837 ± 0.003 | 0.716 ± 0.006 | 0.059 ± 0.000 |  | 0.19 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | STEM-full | 10 | 3455 | 0.930 ± 0.000 | 0.847 ± 0.004 | 0.733 ± 0.007 | 0.054 ± 0.000 |  | 0.09 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | STEM-N | 10 | 3455 | 0.930 ± 0.002 | 0.846 ± 0.005 | 0.731 ± 0.009 | 0.055 ± 0.001 | yes | 1.23 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | leskovec-static | 10 | 3455 | 0.603 ± 0.000 | 0.587 ± 0.000 | 0.269 ± 0.000 | 0.126 ± 0.000 |  | 0.25 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | sgcn-static | 10 | 3455 | 0.667 ± 0.008 | 0.563 ± 0.010 | 0.346 ± 0.015 | 0.294 ± 0.009 |  | 25.88 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | leskovec-refit | 10 | 3455 | 0.827 ± 0.000 | 0.737 ± 0.000 | 0.551 ± 0.000 | 0.090 ± 0.000 |  | 6.11 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | status-refit | 10 | 3455 | 0.726 ± 0.000 | 0.666 ± 0.000 | 0.419 ± 0.000 | 0.119 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | DyGFormer | 3 | 3455 | 0.925 ± 0.003 | 0.814 ± 0.005 | 0.675 ± 0.010 | 0.187 ± 0.010 | yes | 1371.17 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | IDP-DSN | 1 | 3455 | 0.675 ± – | 0.618 ± – | 0.385 ± – | 0.219 ± – | yes | 7023.34 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | PolarDSN | 3 | 3455 | 0.818 ± 0.009 | 0.750 ± 0.009 | 0.555 ± 0.018 | 0.130 ± 0.006 | yes | 59026.79 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | SEMBA | 3 | 3455 | 0.787 ± 0.013 | 0.663 ± 0.026 | 0.431 ± 0.057 | 0.199 ± 0.026 | yes | 360.24 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | SEMBA-orig | 3 | 3455 | 0.803 ± 0.043 | 0.706 ± 0.010 | 0.493 ± 0.021 | 0.189 ± 0.030 | yes | 361.82 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | SEMBA-orig-noleak | 3 | 3455 | 0.723 ± 0.055 | 0.623 ± 0.049 | 0.373 ± 0.082 | 0.227 ± 0.012 | yes | 364.62 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | SignDyG-reimpl | 3 | 3455 | 0.922 ± 0.003 | 0.824 ± 0.009 | 0.691 ± 0.016 | 0.509 ± 0.012 | yes | 1311.62 |
| bitcoin-otc | 0.70/0.15 | stream | inductive | TGN | 10 | 3455 | 0.920 ± 0.003 | 0.836 ± 0.012 | 0.714 ± 0.023 | 0.156 ± 0.008 | yes | 315.50 |
| bitcoin-otc | 0.70/0.15 | frozen | all | Majority | 10 | 5339 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.127 ± 0.000 |  | 0.00 |
| bitcoin-otc | 0.70/0.15 | frozen | all | SignedEdgeBank | 10 | 5339 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.127 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | all | SignedEdgeBank+Rev | 10 | 5339 | 0.491 ± 0.000 | 0.466 ± 0.000 | 0.008 ± 0.000 | 0.125 ± 0.000 |  | 0.02 |
| bitcoin-otc | 0.70/0.15 | frozen | all | Optimism | 10 | 5339 | 0.399 ± 0.000 | 0.470 ± 0.000 | 0.020 ± 0.000 | 0.128 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | all | Reputation | 10 | 5339 | 0.618 ± 0.000 | 0.448 ± 0.000 | 0.275 ± 0.000 | 0.119 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | all | OptRep | 10 | 5339 | 0.527 ± 0.000 | 0.502 ± 0.000 | 0.082 ± 0.000 | 0.137 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | all | DecayedBalance | 10 | 5339 | 0.512 ± 0.000 | 0.491 ± 0.000 | 0.060 ± 0.000 | 0.125 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | all | DecayedStatus | 10 | 5339 | 0.629 ± 0.000 | 0.587 ± 0.000 | 0.245 ± 0.000 | 0.131 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | all | STEM-const | 10 | 5339 | 0.666 ± 0.001 | 0.578 ± 0.012 | 0.237 ± 0.022 | 0.126 ± 0.000 |  | 0.02 |
| bitcoin-otc | 0.70/0.15 | frozen | all | STEM | 10 | 5339 | 0.673 ± 0.001 | 0.609 ± 0.013 | 0.298 ± 0.026 | 0.121 ± 0.000 |  | 0.17 |
| bitcoin-otc | 0.70/0.15 | frozen | all | STEM-full | 10 | 5339 | 0.615 ± 0.001 | 0.573 ± 0.002 | 0.235 ± 0.003 | 0.118 ± 0.000 |  | 0.12 |
| bitcoin-otc | 0.70/0.15 | frozen | all | STEM-N | 10 | 5339 | 0.641 ± 0.015 | 0.569 ± 0.013 | 0.224 ± 0.028 | 0.126 ± 0.000 | yes | 0.63 |
| bitcoin-otc | 0.70/0.15 | frozen | all | leskovec-static | 10 | 5339 | 0.644 ± 0.000 | 0.599 ± 0.000 | 0.289 ± 0.000 | 0.123 ± 0.000 |  | 0.24 |
| bitcoin-otc | 0.70/0.15 | frozen | all | sgcn-static | 10 | 5339 | 0.644 ± 0.005 | 0.586 ± 0.008 | 0.332 ± 0.016 | 0.235 ± 0.006 |  | 26.79 |
| bitcoin-otc | 0.70/0.15 | frozen | all | leskovec-refit | 10 | 5339 | 0.644 ± 0.000 | 0.599 ± 0.000 | 0.289 ± 0.000 | 0.123 ± 0.000 |  | 0.23 |
| bitcoin-otc | 0.70/0.15 | frozen | all | status-refit | 10 | 5339 | 0.650 ± 0.000 | 0.600 ± 0.000 | 0.288 ± 0.000 | 0.135 ± 0.000 |  | 0.00 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | Majority | 10 | 3455 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.127 ± 0.000 |  | 0.00 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | SignedEdgeBank | 10 | 3455 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.127 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | SignedEdgeBank+Rev | 10 | 3455 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.124 ± 0.000 |  | 0.02 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | Optimism | 10 | 3455 | 0.330 ± 0.000 | 0.465 ± 0.000 | 0.008 ± 0.000 | 0.129 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | Reputation | 10 | 3455 | 0.612 ± 0.000 | 0.354 ± 0.000 | 0.282 ± 0.000 | 0.118 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | OptRep | 10 | 3455 | 0.461 ± 0.000 | 0.487 ± 0.000 | 0.053 ± 0.000 | 0.146 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | DecayedBalance | 10 | 3455 | 0.500 ± 0.000 | 0.462 ± 0.000 | 0.000 ± 0.000 | 0.125 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | DecayedStatus | 10 | 3455 | 0.666 ± 0.000 | 0.602 ± 0.000 | 0.272 ± 0.000 | 0.130 ± 0.000 |  | 0.01 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | STEM-const | 10 | 3455 | 0.692 ± 0.002 | 0.572 ± 0.017 | 0.229 ± 0.033 | 0.125 ± 0.000 |  | 0.02 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | STEM | 10 | 3455 | 0.706 ± 0.002 | 0.617 ± 0.019 | 0.317 ± 0.036 | 0.121 ± 0.000 |  | 0.17 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | STEM-full | 10 | 3455 | 0.534 ± 0.002 | 0.533 ± 0.003 | 0.154 ± 0.005 | 0.124 ± 0.000 |  | 0.12 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | STEM-N | 10 | 3455 | 0.631 ± 0.032 | 0.549 ± 0.019 | 0.189 ± 0.042 | 0.127 ± 0.000 | yes | 0.63 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | leskovec-static | 10 | 3455 | 0.603 ± 0.000 | 0.587 ± 0.000 | 0.269 ± 0.000 | 0.126 ± 0.000 |  | 0.24 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | sgcn-static | 10 | 3455 | 0.667 ± 0.008 | 0.563 ± 0.010 | 0.346 ± 0.015 | 0.294 ± 0.009 |  | 26.79 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | leskovec-refit | 10 | 3455 | 0.603 ± 0.000 | 0.587 ± 0.000 | 0.269 ± 0.000 | 0.126 ± 0.000 |  | 0.23 |
| bitcoin-otc | 0.70/0.15 | frozen | inductive | status-refit | 10 | 3455 | 0.691 ± 0.000 | 0.615 ± 0.000 | 0.310 ± 0.000 | 0.125 ± 0.000 |  | 0.00 |
| reddit-body | 0.70/0.15 | stream | all | Majority | 10 | 42982 | 0.500 ± 0.000 | 0.482 ± 0.000 | 0.000 ± 0.000 | 0.063 ± 0.000 |  | 0.00 |
| reddit-body | 0.70/0.15 | stream | all | SignedEdgeBank | 10 | 42982 | 0.518 ± 0.000 | 0.556 ± 0.000 | 0.159 ± 0.000 | 0.062 ± 0.000 |  | 0.06 |
| reddit-body | 0.70/0.15 | stream | all | SignedEdgeBank+Rev | 10 | 42982 | 0.609 ± 0.000 | 0.558 ± 0.000 | 0.168 ± 0.000 | 0.062 ± 0.000 |  | 0.08 |
| reddit-body | 0.70/0.15 | stream | all | Optimism | 10 | 42982 | 0.682 ± 0.000 | 0.533 ± 0.000 | 0.184 ± 0.000 | 0.062 ± 0.000 |  | 0.04 |
| reddit-body | 0.70/0.15 | stream | all | Reputation | 10 | 42982 | 0.662 ± 0.000 | 0.523 ± 0.000 | 0.154 ± 0.000 | 0.063 ± 0.000 |  | 0.05 |
| reddit-body | 0.70/0.15 | stream | all | OptRep | 10 | 42982 | 0.685 ± 0.000 | 0.528 ± 0.000 | 0.169 ± 0.000 | 0.062 ± 0.000 |  | 0.06 |
| reddit-body | 0.70/0.15 | stream | all | DecayedBalance | 10 | 42982 | 0.516 ± 0.000 | 0.483 ± 0.000 | 0.085 ± 0.000 | 0.063 ± 0.000 |  | 0.05 |
| reddit-body | 0.70/0.15 | stream | all | DecayedStatus | 10 | 42982 | 0.487 ± 0.000 | 0.500 ± 0.000 | 0.064 ± 0.000 | 0.063 ± 0.000 |  | 0.05 |
| reddit-body | 0.70/0.15 | stream | all | STEM-const | 10 | 42982 | 0.739 ± 0.002 | 0.613 ± 0.001 | 0.284 ± 0.003 | 0.059 ± 0.000 |  | 0.12 |
| reddit-body | 0.70/0.15 | stream | all | STEM | 10 | 42982 | 0.739 ± 0.002 | 0.613 ± 0.001 | 0.285 ± 0.003 | 0.059 ± 0.000 |  | 1.56 |
| reddit-body | 0.70/0.15 | stream | all | STEM-full | 10 | 42982 | 0.780 ± 0.000 | 0.617 ± 0.001 | 0.298 ± 0.004 | 0.058 ± 0.000 |  | 1.53 |
| reddit-body | 0.70/0.15 | stream | all | STEM-N | 10 | 42982 | 0.785 ± 0.001 | 0.622 ± 0.002 | 0.307 ± 0.004 | 0.057 ± 0.000 | yes | 8.81 |
| reddit-body | 0.70/0.15 | stream | all | leskovec-static | 10 | 42982 | 0.737 ± 0.000 | 0.608 ± 0.000 | 0.276 ± 0.000 | 0.059 ± 0.000 |  | 1.54 |
| reddit-body | 0.70/0.15 | stream | all | sgcn-static | 10 | 42982 | 0.619 ± 0.006 | 0.539 ± 0.004 | 0.169 ± 0.009 | 0.095 ± 0.004 |  | 366.87 |
| reddit-body | 0.70/0.15 | stream | all | leskovec-refit | 10 | 42982 | 0.764 ± 0.000 | 0.614 ± 0.000 | 0.292 ± 0.000 | 0.058 ± 0.000 |  | 39.93 |
| reddit-body | 0.70/0.15 | stream | all | status-refit | 10 | 42982 | 0.409 ± 0.000 | 0.495 ± 0.000 | 0.067 ± 0.000 | 0.203 ± 0.000 |  | 0.08 |
| reddit-body | 0.70/0.15 | stream | all | DyGFormer | 1 | 42982 | 0.769 ± – | 0.613 ± – | 0.288 ± – | 0.175 ± – | yes | 7760.53 |
| reddit-body | 0.70/0.15 | stream | all | SEMBA | 1 | 42982 | 0.732 ± – | 0.589 ± – | 0.243 ± – | 0.288 ± – | yes | 4875.29 |
| reddit-body | 0.70/0.15 | stream | all | SignDyG-reimpl | 1 | 42982 | 0.777 ± – | 0.619 ± – | 0.300 ± – | 0.693 ± – | yes | 3484.20 |
| reddit-body | 0.70/0.15 | stream | all | TGN | 1 | 42982 | 0.770 ± – | 0.605 ± – | 0.265 ± – | 0.167 ± – | yes | 6221.56 |
| reddit-body | 0.70/0.15 | stream | new_pair | Majority | 10 | 17349 | 0.500 ± 0.000 | 0.482 ± 0.000 | 0.000 ± 0.000 | 0.066 ± 0.000 |  | 0.00 |
| reddit-body | 0.70/0.15 | stream | new_pair | SignedEdgeBank | 10 | 17349 | 0.500 ± 0.000 | 0.482 ± 0.000 | 0.000 ± 0.000 | 0.066 ± 0.000 |  | 0.06 |
| reddit-body | 0.70/0.15 | stream | new_pair | SignedEdgeBank+Rev | 10 | 17349 | 0.513 ± 0.000 | 0.482 ± 0.000 | 0.000 ± 0.000 | 0.066 ± 0.000 |  | 0.08 |
| reddit-body | 0.70/0.15 | stream | new_pair | Optimism | 10 | 17349 | 0.563 ± 0.000 | 0.463 ± 0.000 | 0.138 ± 0.000 | 0.066 ± 0.000 |  | 0.04 |
| reddit-body | 0.70/0.15 | stream | new_pair | Reputation | 10 | 17349 | 0.576 ± 0.000 | 0.477 ± 0.000 | 0.137 ± 0.000 | 0.066 ± 0.000 |  | 0.05 |
| reddit-body | 0.70/0.15 | stream | new_pair | OptRep | 10 | 17349 | 0.562 ± 0.000 | 0.458 ± 0.000 | 0.136 ± 0.000 | 0.066 ± 0.000 |  | 0.06 |
| reddit-body | 0.70/0.15 | stream | new_pair | DecayedBalance | 10 | 17349 | 0.518 ± 0.000 | 0.487 ± 0.000 | 0.017 ± 0.000 | 0.066 ± 0.000 |  | 0.05 |
| reddit-body | 0.70/0.15 | stream | new_pair | DecayedStatus | 10 | 17349 | 0.486 ± 0.000 | 0.499 ± 0.000 | 0.056 ± 0.000 | 0.066 ± 0.000 |  | 0.05 |
| reddit-body | 0.70/0.15 | stream | new_pair | STEM-const | 10 | 17349 | 0.671 ± 0.004 | 0.582 ± 0.004 | 0.219 ± 0.009 | 0.063 ± 0.000 |  | 0.12 |
| reddit-body | 0.70/0.15 | stream | new_pair | STEM | 10 | 17349 | 0.671 ± 0.004 | 0.583 ± 0.004 | 0.219 ± 0.009 | 0.063 ± 0.000 |  | 1.56 |
| reddit-body | 0.70/0.15 | stream | new_pair | STEM-full | 10 | 17349 | 0.722 ± 0.001 | 0.593 ± 0.002 | 0.245 ± 0.006 | 0.062 ± 0.000 |  | 1.53 |
| reddit-body | 0.70/0.15 | stream | new_pair | STEM-N | 10 | 17349 | 0.732 ± 0.002 | 0.601 ± 0.002 | 0.262 ± 0.005 | 0.062 ± 0.000 | yes | 8.81 |
| reddit-body | 0.70/0.15 | stream | new_pair | leskovec-static | 10 | 17349 | 0.671 ± 0.000 | 0.585 ± 0.000 | 0.224 ± 0.000 | 0.063 ± 0.000 |  | 1.54 |
| reddit-body | 0.70/0.15 | stream | new_pair | sgcn-static | 10 | 17349 | 0.557 ± 0.007 | 0.515 ± 0.006 | 0.145 ± 0.007 | 0.113 ± 0.006 |  | 366.87 |
| reddit-body | 0.70/0.15 | stream | new_pair | leskovec-refit | 10 | 17349 | 0.710 ± 0.000 | 0.597 ± 0.000 | 0.253 ± 0.000 | 0.062 ± 0.000 |  | 39.93 |
| reddit-body | 0.70/0.15 | stream | new_pair | status-refit | 10 | 17349 | 0.432 ± 0.000 | 0.502 ± 0.000 | 0.075 ± 0.000 | 0.186 ± 0.000 |  | 0.08 |
| reddit-body | 0.70/0.15 | stream | new_pair | DyGFormer | 1 | 17349 | 0.720 ± – | 0.591 ± – | 0.241 ± – | 0.187 ± – | yes | 7760.53 |
| reddit-body | 0.70/0.15 | stream | new_pair | SEMBA | 1 | 17349 | 0.692 ± – | 0.554 ± – | 0.159 ± – | 0.262 ± – | yes | 4875.29 |
| reddit-body | 0.70/0.15 | stream | new_pair | SignDyG-reimpl | 1 | 17349 | 0.725 ± – | 0.594 ± – | 0.244 ± – | 0.739 ± – | yes | 3484.20 |
| reddit-body | 0.70/0.15 | stream | new_pair | TGN | 1 | 17349 | 0.727 ± – | 0.585 ± – | 0.221 ± – | 0.169 ± – | yes | 6221.56 |
| reddit-body | 0.70/0.15 | stream | inductive | Majority | 10 | 11252 | 0.500 ± 0.000 | 0.486 ± 0.000 | 0.000 ± 0.000 | 0.051 ± 0.000 |  | 0.00 |
| reddit-body | 0.70/0.15 | stream | inductive | SignedEdgeBank | 10 | 11252 | 0.467 ± 0.000 | 0.521 ± 0.000 | 0.076 ± 0.000 | 0.050 ± 0.000 |  | 0.06 |
| reddit-body | 0.70/0.15 | stream | inductive | SignedEdgeBank+Rev | 10 | 11252 | 0.496 ± 0.000 | 0.525 ± 0.000 | 0.086 ± 0.000 | 0.051 ± 0.000 |  | 0.08 |
| reddit-body | 0.70/0.15 | stream | inductive | Optimism | 10 | 11252 | 0.555 ± 0.000 | 0.417 ± 0.000 | 0.113 ± 0.000 | 0.051 ± 0.000 |  | 0.04 |
| reddit-body | 0.70/0.15 | stream | inductive | Reputation | 10 | 11252 | 0.609 ± 0.000 | 0.462 ± 0.000 | 0.127 ± 0.000 | 0.051 ± 0.000 |  | 0.05 |
| reddit-body | 0.70/0.15 | stream | inductive | OptRep | 10 | 11252 | 0.588 ± 0.000 | 0.415 ± 0.000 | 0.120 ± 0.000 | 0.051 ± 0.000 |  | 0.06 |
| reddit-body | 0.70/0.15 | stream | inductive | DecayedBalance | 10 | 11252 | 0.495 ± 0.000 | 0.488 ± 0.000 | 0.003 ± 0.000 | 0.051 ± 0.000 |  | 0.05 |
| reddit-body | 0.70/0.15 | stream | inductive | DecayedStatus | 10 | 11252 | 0.452 ± 0.000 | 0.496 ± 0.000 | 0.040 ± 0.000 | 0.051 ± 0.000 |  | 0.05 |
| reddit-body | 0.70/0.15 | stream | inductive | STEM-const | 10 | 11252 | 0.670 ± 0.006 | 0.575 ± 0.004 | 0.189 ± 0.008 | 0.049 ± 0.000 |  | 0.12 |
| reddit-body | 0.70/0.15 | stream | inductive | STEM | 10 | 11252 | 0.670 ± 0.006 | 0.575 ± 0.004 | 0.189 ± 0.009 | 0.049 ± 0.000 |  | 1.56 |
| reddit-body | 0.70/0.15 | stream | inductive | STEM-full | 10 | 11252 | 0.720 ± 0.001 | 0.570 ± 0.003 | 0.178 ± 0.006 | 0.048 ± 0.000 |  | 1.53 |
| reddit-body | 0.70/0.15 | stream | inductive | STEM-N | 10 | 11252 | 0.725 ± 0.004 | 0.580 ± 0.005 | 0.199 ± 0.012 | 0.048 ± 0.000 | yes | 8.81 |
| reddit-body | 0.70/0.15 | stream | inductive | leskovec-static | 10 | 11252 | 0.647 ± 0.000 | 0.543 ± 0.000 | 0.120 ± 0.000 | 0.049 ± 0.000 |  | 1.54 |
| reddit-body | 0.70/0.15 | stream | inductive | sgcn-static | 10 | 11252 | 0.567 ± 0.014 | 0.484 ± 0.015 | 0.123 ± 0.008 | 0.114 ± 0.014 |  | 366.87 |
| reddit-body | 0.70/0.15 | stream | inductive | leskovec-refit | 10 | 11252 | 0.682 ± 0.000 | 0.581 ± 0.000 | 0.199 ± 0.000 | 0.048 ± 0.000 |  | 39.93 |
| reddit-body | 0.70/0.15 | stream | inductive | status-refit | 10 | 11252 | 0.489 ± 0.000 | 0.508 ± 0.000 | 0.068 ± 0.000 | 0.152 ± 0.000 |  | 0.08 |
| reddit-body | 0.70/0.15 | stream | inductive | DyGFormer | 1 | 11252 | 0.717 ± – | 0.576 ± – | 0.188 ± – | 0.148 ± – | yes | 7760.53 |
| reddit-body | 0.70/0.15 | stream | inductive | SEMBA | 1 | 11252 | 0.688 ± – | 0.536 ± – | 0.106 ± – | 0.222 ± – | yes | 4875.29 |
| reddit-body | 0.70/0.15 | stream | inductive | SignDyG-reimpl | 1 | 11252 | 0.715 ± – | 0.576 ± – | 0.189 ± – | 0.714 ± – | yes | 3484.20 |
| reddit-body | 0.70/0.15 | stream | inductive | TGN | 1 | 11252 | 0.722 ± – | 0.578 ± – | 0.190 ± – | 0.144 ± – | yes | 6221.56 |
| wiki-rfa | 0.70/0.15 | stream | all | Majority | 10 | 26577 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.176 ± 0.000 |  | 0.00 |
| wiki-rfa | 0.70/0.15 | stream | all | SignedEdgeBank | 10 | 26577 | 0.517 ± 0.000 | 0.459 ± 0.000 | 0.047 ± 0.000 | 0.175 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | stream | all | SignedEdgeBank+Rev | 10 | 26577 | 0.526 ± 0.000 | 0.461 ± 0.000 | 0.053 ± 0.000 | 0.175 ± 0.000 |  | 0.05 |
| wiki-rfa | 0.70/0.15 | stream | all | Optimism | 10 | 26577 | 0.699 ± 0.000 | 0.608 ± 0.000 | 0.439 ± 0.000 | 0.160 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | stream | all | Reputation | 10 | 26577 | 0.844 ± 0.000 | 0.733 ± 0.000 | 0.576 ± 0.000 | 0.124 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | all | OptRep | 10 | 26577 | 0.879 ± 0.000 | 0.769 ± 0.000 | 0.641 ± 0.000 | 0.111 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | all | DecayedBalance | 10 | 26577 | 0.695 ± 0.000 | 0.611 ± 0.000 | 0.442 ± 0.000 | 0.161 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | all | DecayedStatus | 10 | 26577 | 0.872 ± 0.000 | 0.770 ± 0.000 | 0.650 ± 0.000 | 0.113 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | all | STEM-const | 10 | 26577 | 0.898 ± 0.000 | 0.792 ± 0.000 | 0.678 ± 0.001 | 0.103 ± 0.000 |  | 0.08 |
| wiki-rfa | 0.70/0.15 | stream | all | STEM | 10 | 26577 | 0.898 ± 0.000 | 0.792 ± 0.000 | 0.678 ± 0.001 | 0.103 ± 0.000 |  | 1.24 |
| wiki-rfa | 0.70/0.15 | stream | all | STEM-full | 10 | 26577 | 0.902 ± 0.000 | 0.794 ± 0.001 | 0.678 ± 0.002 | 0.101 ± 0.000 |  | 0.65 |
| wiki-rfa | 0.70/0.15 | stream | all | STEM-N | 10 | 26577 | 0.906 ± 0.001 | 0.797 ± 0.001 | 0.684 ± 0.003 | 0.098 ± 0.000 | yes | 5.13 |
| wiki-rfa | 0.70/0.15 | stream | all | leskovec-static | 10 | 26577 | 0.549 ± 0.000 | 0.529 ± 0.000 | 0.207 ± 0.000 | 0.275 ± 0.000 |  | 1.81 |
| wiki-rfa | 0.70/0.15 | stream | all | sgcn-static | 10 | 26577 | 0.506 ± 0.007 | 0.509 ± 0.008 | 0.209 ± 0.020 | 0.326 ± 0.036 |  | 150.08 |
| wiki-rfa | 0.70/0.15 | stream | all | leskovec-refit | 10 | 26577 | 0.682 ± 0.000 | 0.627 ± 0.000 | 0.427 ± 0.000 | 0.274 ± 0.000 |  | 44.89 |
| wiki-rfa | 0.70/0.15 | stream | all | status-refit | 10 | 26577 | 0.577 ± 0.000 | 0.533 ± 0.000 | 0.324 ± 0.000 | 0.311 ± 0.000 |  | 0.07 |
| wiki-rfa | 0.70/0.15 | stream | all | DyGFormer | 3 | 26577 | 0.887 ± 0.000 | 0.774 ± 0.001 | 0.649 ± 0.004 | 0.146 ± 0.002 | yes | 7308.93 |
| wiki-rfa | 0.70/0.15 | stream | all | SEMBA | 1 | 26577 | 0.757 ± – | 0.668 ± – | 0.493 ± – | 0.177 ± – | yes | 2642.89 |
| wiki-rfa | 0.70/0.15 | stream | all | SignDyG-reimpl | 3 | 26577 | 0.887 ± 0.001 | 0.773 ± 0.002 | 0.646 ± 0.006 | 0.272 ± 0.013 | yes | 3556.25 |
| wiki-rfa | 0.70/0.15 | stream | all | TGN | 3 | 26577 | 0.892 ± 0.000 | 0.783 ± 0.002 | 0.664 ± 0.006 | 0.135 ± 0.002 | yes | 2637.03 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | Majority | 10 | 25715 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.176 ± 0.000 |  | 0.00 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | SignedEdgeBank | 10 | 25715 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.176 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | SignedEdgeBank+Rev | 10 | 25715 | 0.509 ± 0.000 | 0.439 ± 0.000 | 0.008 ± 0.000 | 0.176 ± 0.000 |  | 0.05 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | Optimism | 10 | 25715 | 0.695 ± 0.000 | 0.606 ± 0.000 | 0.436 ± 0.000 | 0.160 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | Reputation | 10 | 25715 | 0.847 ± 0.000 | 0.735 ± 0.000 | 0.579 ± 0.000 | 0.124 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | OptRep | 10 | 25715 | 0.881 ± 0.000 | 0.770 ± 0.000 | 0.642 ± 0.000 | 0.111 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | DecayedBalance | 10 | 25715 | 0.695 ± 0.000 | 0.610 ± 0.000 | 0.443 ± 0.000 | 0.161 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | DecayedStatus | 10 | 25715 | 0.873 ± 0.000 | 0.771 ± 0.000 | 0.651 ± 0.000 | 0.112 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | STEM-const | 10 | 25715 | 0.899 ± 0.000 | 0.793 ± 0.000 | 0.679 ± 0.001 | 0.103 ± 0.000 |  | 0.08 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | STEM | 10 | 25715 | 0.899 ± 0.000 | 0.793 ± 0.000 | 0.679 ± 0.001 | 0.103 ± 0.000 |  | 1.24 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | STEM-full | 10 | 25715 | 0.902 ± 0.000 | 0.793 ± 0.001 | 0.677 ± 0.002 | 0.101 ± 0.000 |  | 0.65 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | STEM-N | 10 | 25715 | 0.906 ± 0.001 | 0.797 ± 0.001 | 0.683 ± 0.003 | 0.099 ± 0.000 | yes | 5.13 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | leskovec-static | 10 | 25715 | 0.549 ± 0.000 | 0.526 ± 0.000 | 0.203 ± 0.000 | 0.275 ± 0.000 |  | 1.81 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | sgcn-static | 10 | 25715 | 0.505 ± 0.007 | 0.507 ± 0.008 | 0.206 ± 0.020 | 0.327 ± 0.036 |  | 150.08 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | leskovec-refit | 10 | 25715 | 0.679 ± 0.000 | 0.624 ± 0.000 | 0.423 ± 0.000 | 0.278 ± 0.000 |  | 44.89 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | status-refit | 10 | 25715 | 0.573 ± 0.000 | 0.531 ± 0.000 | 0.321 ± 0.000 | 0.312 ± 0.000 |  | 0.07 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | DyGFormer | 3 | 25715 | 0.887 ± 0.000 | 0.773 ± 0.001 | 0.648 ± 0.004 | 0.146 ± 0.002 | yes | 7308.93 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | SEMBA | 1 | 25715 | 0.756 ± – | 0.667 ± – | 0.491 ± – | 0.178 ± – | yes | 2642.89 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | SignDyG-reimpl | 3 | 25715 | 0.886 ± 0.001 | 0.773 ± 0.002 | 0.645 ± 0.005 | 0.273 ± 0.013 | yes | 3556.25 |
| wiki-rfa | 0.70/0.15 | stream | new_pair | TGN | 3 | 25715 | 0.893 ± 0.000 | 0.784 ± 0.002 | 0.665 ± 0.006 | 0.135 ± 0.002 | yes | 2637.03 |
| wiki-rfa | 0.70/0.15 | stream | inductive | Majority | 10 | 24873 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.175 ± 0.000 |  | 0.00 |
| wiki-rfa | 0.70/0.15 | stream | inductive | SignedEdgeBank | 10 | 24873 | 0.515 ± 0.000 | 0.455 ± 0.000 | 0.039 ± 0.000 | 0.174 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | stream | inductive | SignedEdgeBank+Rev | 10 | 24873 | 0.523 ± 0.000 | 0.458 ± 0.000 | 0.046 ± 0.000 | 0.174 ± 0.000 |  | 0.05 |
| wiki-rfa | 0.70/0.15 | stream | inductive | Optimism | 10 | 24873 | 0.695 ± 0.000 | 0.605 ± 0.000 | 0.434 ± 0.000 | 0.159 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | stream | inductive | Reputation | 10 | 24873 | 0.848 ± 0.000 | 0.737 ± 0.000 | 0.582 ± 0.000 | 0.122 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | inductive | OptRep | 10 | 24873 | 0.882 ± 0.000 | 0.771 ± 0.000 | 0.644 ± 0.000 | 0.109 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | inductive | DecayedBalance | 10 | 24873 | 0.696 ± 0.000 | 0.610 ± 0.000 | 0.442 ± 0.000 | 0.160 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | inductive | DecayedStatus | 10 | 24873 | 0.875 ± 0.000 | 0.773 ± 0.000 | 0.653 ± 0.000 | 0.111 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | stream | inductive | STEM-const | 10 | 24873 | 0.900 ± 0.000 | 0.795 ± 0.001 | 0.682 ± 0.001 | 0.102 ± 0.000 |  | 0.08 |
| wiki-rfa | 0.70/0.15 | stream | inductive | STEM | 10 | 24873 | 0.900 ± 0.000 | 0.795 ± 0.000 | 0.681 ± 0.001 | 0.101 ± 0.000 |  | 1.24 |
| wiki-rfa | 0.70/0.15 | stream | inductive | STEM-full | 10 | 24873 | 0.904 ± 0.000 | 0.795 ± 0.001 | 0.679 ± 0.002 | 0.099 ± 0.000 |  | 0.65 |
| wiki-rfa | 0.70/0.15 | stream | inductive | STEM-N | 10 | 24873 | 0.908 ± 0.001 | 0.799 ± 0.001 | 0.686 ± 0.003 | 0.097 ± 0.000 | yes | 5.13 |
| wiki-rfa | 0.70/0.15 | stream | inductive | leskovec-static | 10 | 24873 | 0.550 ± 0.000 | 0.524 ± 0.000 | 0.194 ± 0.000 | 0.275 ± 0.000 |  | 1.81 |
| wiki-rfa | 0.70/0.15 | stream | inductive | sgcn-static | 10 | 24873 | 0.506 ± 0.007 | 0.507 ± 0.009 | 0.199 ± 0.021 | 0.322 ± 0.039 |  | 150.08 |
| wiki-rfa | 0.70/0.15 | stream | inductive | leskovec-refit | 10 | 24873 | 0.687 ± 0.000 | 0.629 ± 0.000 | 0.428 ± 0.000 | 0.276 ± 0.000 |  | 44.89 |
| wiki-rfa | 0.70/0.15 | stream | inductive | status-refit | 10 | 24873 | 0.577 ± 0.000 | 0.532 ± 0.000 | 0.319 ± 0.000 | 0.310 ± 0.000 |  | 0.07 |
| wiki-rfa | 0.70/0.15 | stream | inductive | DyGFormer | 3 | 24873 | 0.890 ± 0.000 | 0.775 ± 0.001 | 0.650 ± 0.004 | 0.144 ± 0.002 | yes | 7308.93 |
| wiki-rfa | 0.70/0.15 | stream | inductive | SEMBA | 1 | 24873 | 0.760 ± – | 0.668 ± – | 0.493 ± – | 0.176 ± – | yes | 2642.89 |
| wiki-rfa | 0.70/0.15 | stream | inductive | SignDyG-reimpl | 3 | 24873 | 0.888 ± 0.001 | 0.774 ± 0.002 | 0.646 ± 0.005 | 0.269 ± 0.013 | yes | 3556.25 |
| wiki-rfa | 0.70/0.15 | stream | inductive | TGN | 3 | 24873 | 0.895 ± 0.000 | 0.786 ± 0.002 | 0.668 ± 0.005 | 0.133 ± 0.002 | yes | 2637.03 |
| wiki-rfa | 0.70/0.15 | frozen | all | Majority | 10 | 26577 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.176 ± 0.000 |  | 0.00 |
| wiki-rfa | 0.70/0.15 | frozen | all | SignedEdgeBank | 10 | 26577 | 0.500 ± 0.000 | 0.437 ± 0.000 | 0.002 ± 0.000 | 0.176 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | frozen | all | SignedEdgeBank+Rev | 10 | 26577 | 0.501 ± 0.000 | 0.437 ± 0.000 | 0.002 ± 0.000 | 0.176 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | frozen | all | Optimism | 10 | 26577 | 0.557 ± 0.000 | 0.397 ± 0.000 | 0.376 ± 0.000 | 0.188 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | frozen | all | Reputation | 10 | 26577 | 0.477 ± 0.000 | 0.456 ± 0.000 | 0.051 ± 0.000 | 0.251 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | frozen | all | OptRep | 10 | 26577 | 0.531 ± 0.000 | 0.502 ± 0.000 | 0.142 ± 0.000 | 0.347 ± 0.000 |  | 0.05 |
| wiki-rfa | 0.70/0.15 | frozen | all | DecayedBalance | 10 | 26577 | 0.498 ± 0.000 | 0.443 ± 0.000 | 0.017 ± 0.000 | 0.182 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | frozen | all | DecayedStatus | 10 | 26577 | 0.519 ± 0.000 | 0.518 ± 0.000 | 0.203 ± 0.000 | 0.219 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | frozen | all | STEM-const | 10 | 26577 | 0.539 ± 0.006 | 0.520 ± 0.002 | 0.203 ± 0.006 | 0.247 ± 0.011 |  | 0.08 |
| wiki-rfa | 0.70/0.15 | frozen | all | STEM | 10 | 26577 | 0.539 ± 0.006 | 0.521 ± 0.002 | 0.206 ± 0.007 | 0.245 ± 0.010 |  | 1.27 |
| wiki-rfa | 0.70/0.15 | frozen | all | STEM-full | 10 | 26577 | 0.537 ± 0.005 | 0.520 ± 0.001 | 0.198 ± 0.002 | 0.208 ± 0.004 |  | 0.70 |
| wiki-rfa | 0.70/0.15 | frozen | all | STEM-N | 10 | 26577 | 0.544 ± 0.008 | 0.532 ± 0.003 | 0.230 ± 0.011 | 0.209 ± 0.007 | yes | 5.43 |
| wiki-rfa | 0.70/0.15 | frozen | all | leskovec-static | 10 | 26577 | 0.549 ± 0.000 | 0.529 ± 0.000 | 0.207 ± 0.000 | 0.275 ± 0.000 |  | 1.82 |
| wiki-rfa | 0.70/0.15 | frozen | all | sgcn-static | 10 | 26577 | 0.506 ± 0.007 | 0.509 ± 0.008 | 0.209 ± 0.020 | 0.326 ± 0.036 |  | 150.62 |
| wiki-rfa | 0.70/0.15 | frozen | all | leskovec-refit | 10 | 26577 | 0.549 ± 0.000 | 0.529 ± 0.000 | 0.207 ± 0.000 | 0.275 ± 0.000 |  | 1.81 |
| wiki-rfa | 0.70/0.15 | frozen | all | status-refit | 10 | 26577 | 0.530 ± 0.000 | 0.500 ± 0.000 | 0.178 ± 0.000 | 0.214 ± 0.000 |  | 0.00 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | Majority | 10 | 25715 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.176 ± 0.000 |  | 0.00 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | SignedEdgeBank | 10 | 25715 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.176 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | SignedEdgeBank+Rev | 10 | 25715 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.176 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | Optimism | 10 | 25715 | 0.557 ± 0.000 | 0.396 ± 0.000 | 0.377 ± 0.000 | 0.188 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | Reputation | 10 | 25715 | 0.478 ± 0.000 | 0.455 ± 0.000 | 0.048 ± 0.000 | 0.251 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | OptRep | 10 | 25715 | 0.532 ± 0.000 | 0.500 ± 0.000 | 0.139 ± 0.000 | 0.348 ± 0.000 |  | 0.05 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | DecayedBalance | 10 | 25715 | 0.499 ± 0.000 | 0.443 ± 0.000 | 0.016 ± 0.000 | 0.182 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | DecayedStatus | 10 | 25715 | 0.519 ± 0.000 | 0.517 ± 0.000 | 0.201 ± 0.000 | 0.219 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | STEM-const | 10 | 25715 | 0.539 ± 0.006 | 0.519 ± 0.002 | 0.199 ± 0.006 | 0.247 ± 0.011 |  | 0.08 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | STEM | 10 | 25715 | 0.539 ± 0.006 | 0.519 ± 0.002 | 0.202 ± 0.008 | 0.245 ± 0.010 |  | 1.27 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | STEM-full | 10 | 25715 | 0.537 ± 0.005 | 0.518 ± 0.001 | 0.194 ± 0.002 | 0.207 ± 0.004 |  | 0.70 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | STEM-N | 10 | 25715 | 0.544 ± 0.009 | 0.530 ± 0.003 | 0.226 ± 0.012 | 0.209 ± 0.007 | yes | 5.43 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | leskovec-static | 10 | 25715 | 0.549 ± 0.000 | 0.526 ± 0.000 | 0.203 ± 0.000 | 0.275 ± 0.000 |  | 1.82 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | sgcn-static | 10 | 25715 | 0.505 ± 0.007 | 0.507 ± 0.008 | 0.206 ± 0.020 | 0.327 ± 0.036 |  | 150.62 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | leskovec-refit | 10 | 25715 | 0.549 ± 0.000 | 0.526 ± 0.000 | 0.203 ± 0.000 | 0.275 ± 0.000 |  | 1.81 |
| wiki-rfa | 0.70/0.15 | frozen | new_pair | status-refit | 10 | 25715 | 0.528 ± 0.000 | 0.499 ± 0.000 | 0.176 ± 0.000 | 0.214 ± 0.000 |  | 0.00 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | Majority | 10 | 24873 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.175 ± 0.000 |  | 0.00 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | SignedEdgeBank | 10 | 24873 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.175 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | SignedEdgeBank+Rev | 10 | 24873 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.175 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | Optimism | 10 | 24873 | 0.552 ± 0.000 | 0.375 ± 0.000 | 0.376 ± 0.000 | 0.189 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | Reputation | 10 | 24873 | 0.484 ± 0.000 | 0.452 ± 0.000 | 0.037 ± 0.000 | 0.248 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | OptRep | 10 | 24873 | 0.532 ± 0.000 | 0.496 ± 0.000 | 0.128 ± 0.000 | 0.353 ± 0.000 |  | 0.05 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | DecayedBalance | 10 | 24873 | 0.500 ± 0.000 | 0.436 ± 0.000 | 0.000 ± 0.000 | 0.181 ± 0.000 |  | 0.03 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | DecayedStatus | 10 | 24873 | 0.521 ± 0.000 | 0.515 ± 0.000 | 0.191 ± 0.000 | 0.214 ± 0.000 |  | 0.04 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | STEM-const | 10 | 24873 | 0.540 ± 0.007 | 0.516 ± 0.002 | 0.189 ± 0.006 | 0.244 ± 0.011 |  | 0.08 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | STEM | 10 | 24873 | 0.540 ± 0.007 | 0.517 ± 0.002 | 0.192 ± 0.007 | 0.243 ± 0.010 |  | 1.27 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | STEM-full | 10 | 24873 | 0.538 ± 0.006 | 0.515 ± 0.000 | 0.183 ± 0.002 | 0.203 ± 0.004 |  | 0.70 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | STEM-N | 10 | 24873 | 0.544 ± 0.009 | 0.530 ± 0.003 | 0.220 ± 0.012 | 0.206 ± 0.007 | yes | 5.43 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | leskovec-static | 10 | 24873 | 0.550 ± 0.000 | 0.524 ± 0.000 | 0.194 ± 0.000 | 0.275 ± 0.000 |  | 1.82 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | sgcn-static | 10 | 24873 | 0.506 ± 0.007 | 0.507 ± 0.009 | 0.199 ± 0.021 | 0.322 ± 0.039 |  | 150.62 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | leskovec-refit | 10 | 24873 | 0.550 ± 0.000 | 0.524 ± 0.000 | 0.194 ± 0.000 | 0.275 ± 0.000 |  | 1.81 |
| wiki-rfa | 0.70/0.15 | frozen | inductive | status-refit | 10 | 24873 | 0.527 ± 0.000 | 0.494 ± 0.000 | 0.161 ± 0.000 | 0.208 ± 0.000 |  | 0.00 |
