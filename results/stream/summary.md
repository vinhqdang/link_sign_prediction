# Streaming protocol results (mean ± std over seeds)

- Threshold chosen on validation (macro-F1). Subsets: all, new_pair (u→v unseen before the event; omitted when it equals all), inductive (u or v unseen in training).
- State: `stream` = causal state updated with val/test labels after scoring; `frozen` = state built on training events only, val/test queried without updates (`--state frozen`).
- leskovec-static and sgcn-static: frozen at end of training (fitted once on training events).
- leskovec-refit and status-refit: refitted before each of 20 val+test chunks on all events strictly before the chunk (stream state); in frozen state they use training events only, which equals the static fit.
- val ES = the model uses the validation set for early stopping, so its validation AUC is optimistic (STEM-N).

| dataset | state | subset | model | seeds | n | AUC | macro-F1 | F1 (neg) | Brier | val ES | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bitcoin-alpha | stream | all | Majority | 1 | 3618 | 0.500 ± – | 0.458 ± – | 0.000 ± – | 0.142 ± – |  | 0.00 |
| bitcoin-alpha | stream | all | SignedEdgeBank | 1 | 3618 | 0.500 ± – | 0.458 ± – | 0.000 ± – | 0.142 ± – |  | 0.01 |
| bitcoin-alpha | stream | all | SignedEdgeBank+Rev | 1 | 3618 | 0.502 ± – | 0.507 ± – | 0.095 ± – | 0.138 ± – |  | 0.02 |
| bitcoin-alpha | stream | all | Optimism | 1 | 3618 | 0.387 ± – | 0.449 ± – | 0.018 ± – | 0.142 ± – |  | 0.06 |
| bitcoin-alpha | stream | all | Reputation | 1 | 3618 | 0.676 ± – | 0.523 ± – | 0.126 ± – | 0.139 ± – |  | 0.08 |
| bitcoin-alpha | stream | all | OptRep | 1 | 3618 | 0.684 ± – | 0.529 ± – | 0.137 ± – | 0.139 ± – |  | 0.01 |
| bitcoin-alpha | stream | all | DecayedBalance | 1 | 3618 | 0.612 ± – | 0.581 ± – | 0.240 ± – | 0.142 ± – |  | 0.07 |
| bitcoin-alpha | stream | all | DecayedStatus | 1 | 3618 | 0.692 ± – | 0.678 ± – | 0.430 ± – | 0.111 ± – |  | 0.09 |
| bitcoin-alpha | stream | all | STEM-const | 1 | 3618 | 0.839 ± – | 0.765 ± – | 0.591 ± – | 0.086 ± – |  | 0.01 |
| bitcoin-alpha | stream | all | STEM | 1 | 3618 | 0.842 ± – | 0.762 ± – | 0.592 ± – | 0.084 ± – |  | 1.06 |
| bitcoin-alpha | stream | all | STEM-full | 1 | 3618 | 0.864 ± – | 0.767 ± – | 0.600 ± – | 0.086 ± – |  | 0.55 |
| bitcoin-alpha | stream | all | STEM-N | 1 | 3618 | 0.860 ± – | 0.756 ± – | 0.590 ± – | 0.085 ± – | yes | 0.61 |
| bitcoin-alpha | stream | all | leskovec-static | 1 | 3618 | 0.472 ± – | 0.542 ± – | 0.195 ± – | 0.141 ± – |  | 0.16 |
| bitcoin-alpha | stream | all | sgcn-static | 1 | 3618 | 0.462 ± – | 0.489 ± – | 0.098 ± – | 0.259 ± – |  | 9.17 |
| bitcoin-alpha | stream | all | leskovec-refit | 1 | 3618 | 0.799 ± – | 0.699 ± – | 0.485 ± – | 0.115 ± – |  | 15.79 |
| bitcoin-alpha | stream | all | status-refit | 1 | 3618 | 0.698 ± – | 0.668 ± – | 0.440 ± – | 0.124 ± – |  | 0.01 |
| bitcoin-alpha | stream | inductive | Majority | 1 | 2775 | 0.500 ± – | 0.468 ± – | 0.000 ± – | 0.111 ± – |  | 0.00 |
| bitcoin-alpha | stream | inductive | SignedEdgeBank | 1 | 2775 | 0.500 ± – | 0.468 ± – | 0.000 ± – | 0.111 ± – |  | 0.01 |
| bitcoin-alpha | stream | inductive | SignedEdgeBank+Rev | 1 | 2775 | 0.489 ± – | 0.509 ± – | 0.080 ± – | 0.109 ± – |  | 0.02 |
| bitcoin-alpha | stream | inductive | Optimism | 1 | 2775 | 0.411 ± – | 0.457 ± – | 0.012 ± – | 0.112 ± – |  | 0.06 |
| bitcoin-alpha | stream | inductive | Reputation | 1 | 2775 | 0.723 ± – | 0.547 ± – | 0.155 ± – | 0.106 ± – |  | 0.08 |
| bitcoin-alpha | stream | inductive | OptRep | 1 | 2775 | 0.733 ± – | 0.556 ± – | 0.173 ± – | 0.106 ± – |  | 0.01 |
| bitcoin-alpha | stream | inductive | DecayedBalance | 1 | 2775 | 0.665 ± – | 0.578 ± – | 0.219 ± – | 0.111 ± – |  | 0.07 |
| bitcoin-alpha | stream | inductive | DecayedStatus | 1 | 2775 | 0.661 ± – | 0.640 ± – | 0.342 ± – | 0.096 ± – |  | 0.09 |
| bitcoin-alpha | stream | inductive | STEM-const | 1 | 2775 | 0.819 ± – | 0.732 ± – | 0.517 ± – | 0.076 ± – |  | 0.01 |
| bitcoin-alpha | stream | inductive | STEM | 1 | 2775 | 0.825 ± – | 0.731 ± – | 0.525 ± – | 0.075 ± – |  | 1.06 |
| bitcoin-alpha | stream | inductive | STEM-full | 1 | 2775 | 0.847 ± – | 0.728 ± – | 0.515 ± – | 0.078 ± – |  | 0.55 |
| bitcoin-alpha | stream | inductive | STEM-N | 1 | 2775 | 0.836 ± – | 0.716 ± – | 0.505 ± – | 0.078 ± – | yes | 0.61 |
| bitcoin-alpha | stream | inductive | leskovec-static | 1 | 2775 | 0.474 ± – | 0.520 ± – | 0.138 ± – | 0.113 ± – |  | 0.16 |
| bitcoin-alpha | stream | inductive | sgcn-static | 1 | 2775 | 0.544 ± – | 0.499 ± – | 0.112 ± – | 0.263 ± – |  | 9.17 |
| bitcoin-alpha | stream | inductive | leskovec-refit | 1 | 2775 | 0.791 ± – | 0.673 ± – | 0.425 ± – | 0.094 ± – |  | 15.79 |
| bitcoin-alpha | stream | inductive | status-refit | 1 | 2775 | 0.661 ± – | 0.636 ± – | 0.364 ± – | 0.110 ± – |  | 0.01 |
| bitcoin-alpha | frozen | all | Majority | 1 | 3618 | 0.500 ± – | 0.458 ± – | 0.000 ± – | 0.142 ± – |  | 0.00 |
| bitcoin-alpha | frozen | all | SignedEdgeBank | 1 | 3618 | 0.500 ± – | 0.458 ± – | 0.000 ± – | 0.142 ± – |  | 0.01 |
| bitcoin-alpha | frozen | all | SignedEdgeBank+Rev | 1 | 3618 | 0.518 ± – | 0.502 ± – | 0.091 ± – | 0.143 ± – |  | 0.01 |
| bitcoin-alpha | frozen | all | Optimism | 1 | 3618 | 0.376 ± – | 0.466 ± – | 0.020 ± – | 0.142 ± – |  | 0.05 |
| bitcoin-alpha | frozen | all | Reputation | 1 | 3618 | 0.474 ± – | 0.493 ± – | 0.066 ± – | 0.136 ± – |  | 0.08 |
| bitcoin-alpha | frozen | all | OptRep | 1 | 3618 | 0.434 ± – | 0.489 ± – | 0.062 ± – | 0.137 ± – |  | 0.01 |
| bitcoin-alpha | frozen | all | DecayedBalance | 1 | 3618 | 0.445 ± – | 0.484 ± – | 0.051 ± – | 0.141 ± – |  | 0.05 |
| bitcoin-alpha | frozen | all | DecayedStatus | 1 | 3618 | 0.476 ± – | 0.458 ± – | 0.000 ± – | 0.144 ± – |  | 0.07 |
| bitcoin-alpha | frozen | all | STEM-const | 1 | 3618 | 0.537 ± – | 0.468 ± – | 0.018 ± – | 0.149 ± – |  | 0.01 |
| bitcoin-alpha | frozen | all | STEM | 1 | 3618 | 0.531 ± – | 0.475 ± – | 0.032 ± – | 0.145 ± – |  | 0.97 |
| bitcoin-alpha | frozen | all | STEM-full | 1 | 3618 | 0.487 ± – | 0.507 ± – | 0.096 ± – | 0.143 ± – |  | 0.71 |
| bitcoin-alpha | frozen | all | STEM-N | 1 | 3618 | 0.464 ± – | 0.497 ± – | 0.077 ± – | 0.147 ± – | yes | 0.54 |
| bitcoin-alpha | frozen | all | leskovec-static | 1 | 3618 | 0.472 ± – | 0.542 ± – | 0.195 ± – | 0.141 ± – |  | 0.15 |
| bitcoin-alpha | frozen | all | sgcn-static | 1 | 3618 | 0.462 ± – | 0.489 ± – | 0.098 ± – | 0.259 ± – |  | 7.61 |
| bitcoin-alpha | frozen | all | leskovec-refit | 1 | 3618 | 0.472 ± – | 0.542 ± – | 0.195 ± – | 0.141 ± – |  | 0.15 |
| bitcoin-alpha | frozen | all | status-refit | 1 | 3618 | 0.653 ± – | 0.662 ± – | 0.405 ± – | 0.133 ± – |  | 0.00 |
| bitcoin-alpha | frozen | inductive | Majority | 1 | 2775 | 0.500 ± – | 0.468 ± – | 0.000 ± – | 0.111 ± – |  | 0.00 |
| bitcoin-alpha | frozen | inductive | SignedEdgeBank | 1 | 2775 | 0.500 ± – | 0.468 ± – | 0.000 ± – | 0.111 ± – |  | 0.01 |
| bitcoin-alpha | frozen | inductive | SignedEdgeBank+Rev | 1 | 2775 | 0.500 ± – | 0.468 ± – | 0.000 ± – | 0.112 ± – |  | 0.01 |
| bitcoin-alpha | frozen | inductive | Optimism | 1 | 2775 | 0.439 ± – | 0.470 ± – | 0.006 ± – | 0.111 ± – |  | 0.05 |
| bitcoin-alpha | frozen | inductive | Reputation | 1 | 2775 | 0.526 ± – | 0.480 ± – | 0.024 ± – | 0.107 ± – |  | 0.08 |
| bitcoin-alpha | frozen | inductive | OptRep | 1 | 2775 | 0.465 ± – | 0.482 ± – | 0.029 ± – | 0.107 ± – |  | 0.01 |
| bitcoin-alpha | frozen | inductive | DecayedBalance | 1 | 2775 | 0.500 ± – | 0.468 ± – | 0.000 ± – | 0.110 ± – |  | 0.05 |
| bitcoin-alpha | frozen | inductive | DecayedStatus | 1 | 2775 | 0.464 ± – | 0.468 ± – | 0.000 ± – | 0.112 ± – |  | 0.07 |
| bitcoin-alpha | frozen | inductive | STEM-const | 1 | 2775 | 0.588 ± – | 0.474 ± – | 0.012 ± – | 0.117 ± – |  | 0.01 |
| bitcoin-alpha | frozen | inductive | STEM | 1 | 2775 | 0.591 ± – | 0.477 ± – | 0.018 ± – | 0.113 ± – |  | 0.97 |
| bitcoin-alpha | frozen | inductive | STEM-full | 1 | 2775 | 0.439 ± – | 0.488 ± – | 0.040 ± – | 0.114 ± – |  | 0.71 |
| bitcoin-alpha | frozen | inductive | STEM-N | 1 | 2775 | 0.473 ± – | 0.482 ± – | 0.029 ± – | 0.116 ± – | yes | 0.54 |
| bitcoin-alpha | frozen | inductive | leskovec-static | 1 | 2775 | 0.474 ± – | 0.520 ± – | 0.138 ± – | 0.113 ± – |  | 0.15 |
| bitcoin-alpha | frozen | inductive | sgcn-static | 1 | 2775 | 0.544 ± – | 0.499 ± – | 0.112 ± – | 0.263 ± – |  | 7.61 |
| bitcoin-alpha | frozen | inductive | leskovec-refit | 1 | 2775 | 0.474 ± – | 0.520 ± – | 0.138 ± – | 0.113 ± – |  | 0.15 |
| bitcoin-alpha | frozen | inductive | status-refit | 1 | 2775 | 0.615 ± – | 0.619 ± – | 0.304 ± – | 0.112 ± – |  | 0.00 |
| bitcoin-otc | stream | all | Majority | 1 | 5339 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.127 ± – |  | 0.00 |
| bitcoin-otc | stream | all | SignedEdgeBank | 1 | 5339 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.127 ± – |  | 0.01 |
| bitcoin-otc | stream | all | SignedEdgeBank+Rev | 1 | 5339 | 0.678 ± – | 0.541 ± – | 0.153 ± – | 0.115 ± – |  | 0.01 |
| bitcoin-otc | stream | all | Optimism | 1 | 5339 | 0.698 ± – | 0.682 ± – | 0.437 ± – | 0.110 ± – |  | 0.11 |
| bitcoin-otc | stream | all | Reputation | 1 | 5339 | 0.808 ± – | 0.732 ± – | 0.520 ± – | 0.103 ± – |  | 0.05 |
| bitcoin-otc | stream | all | OptRep | 1 | 5339 | 0.840 ± – | 0.736 ± – | 0.554 ± – | 0.082 ± – |  | 0.01 |
| bitcoin-otc | stream | all | DecayedBalance | 1 | 5339 | 0.760 ± – | 0.690 ± – | 0.446 ± – | 0.118 ± – |  | 0.06 |
| bitcoin-otc | stream | all | DecayedStatus | 1 | 5339 | 0.624 ± – | 0.639 ± – | 0.357 ± – | 0.112 ± – |  | 0.08 |
| bitcoin-otc | stream | all | STEM-const | 1 | 5339 | 0.910 ± – | 0.807 ± – | 0.665 ± – | 0.069 ± – |  | 0.02 |
| bitcoin-otc | stream | all | STEM | 1 | 5339 | 0.908 ± – | 0.790 ± – | 0.631 ± – | 0.069 ± – |  | 1.06 |
| bitcoin-otc | stream | all | STEM-full | 1 | 5339 | 0.919 ± – | 0.815 ± – | 0.677 ± – | 0.063 ± – |  | 0.64 |
| bitcoin-otc | stream | all | STEM-N | 1 | 5339 | 0.916 ± – | 0.798 ± – | 0.643 ± – | 0.066 ± – | yes | 0.83 |
| bitcoin-otc | stream | all | leskovec-static | 1 | 5339 | 0.644 ± – | 0.599 ± – | 0.289 ± – | 0.123 ± – |  | 0.72 |
| bitcoin-otc | stream | all | sgcn-static | 1 | 5339 | 0.646 ± – | 0.589 ± – | 0.342 ± – | 0.231 ± – |  | 13.03 |
| bitcoin-otc | stream | all | leskovec-refit | 1 | 5339 | 0.824 ± – | 0.736 ± – | 0.546 ± – | 0.094 ± – |  | 16.75 |
| bitcoin-otc | stream | all | status-refit | 1 | 5339 | 0.693 ± – | 0.637 ± – | 0.379 ± – | 0.135 ± – |  | 0.01 |
| bitcoin-otc | stream | inductive | Majority | 1 | 3455 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.127 ± – |  | 0.00 |
| bitcoin-otc | stream | inductive | SignedEdgeBank | 1 | 3455 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.127 ± – |  | 0.01 |
| bitcoin-otc | stream | inductive | SignedEdgeBank+Rev | 1 | 3455 | 0.683 ± – | 0.526 ± – | 0.123 ± – | 0.115 ± – |  | 0.01 |
| bitcoin-otc | stream | inductive | Optimism | 1 | 3455 | 0.738 ± – | 0.741 ± – | 0.542 ± – | 0.103 ± – |  | 0.11 |
| bitcoin-otc | stream | inductive | Reputation | 1 | 3455 | 0.796 ± – | 0.709 ± – | 0.475 ± – | 0.105 ± – |  | 0.05 |
| bitcoin-otc | stream | inductive | OptRep | 1 | 3455 | 0.847 ± – | 0.743 ± – | 0.568 ± – | 0.077 ± – |  | 0.01 |
| bitcoin-otc | stream | inductive | DecayedBalance | 1 | 3455 | 0.736 ± – | 0.661 ± – | 0.387 ± – | 0.116 ± – |  | 0.06 |
| bitcoin-otc | stream | inductive | DecayedStatus | 1 | 3455 | 0.679 ± – | 0.687 ± – | 0.445 ± – | 0.102 ± – |  | 0.08 |
| bitcoin-otc | stream | inductive | STEM-const | 1 | 3455 | 0.925 ± – | 0.839 ± – | 0.721 ± – | 0.059 ± – |  | 0.02 |
| bitcoin-otc | stream | inductive | STEM | 1 | 3455 | 0.924 ± – | 0.828 ± – | 0.699 ± – | 0.059 ± – |  | 1.06 |
| bitcoin-otc | stream | inductive | STEM-full | 1 | 3455 | 0.930 ± – | 0.849 ± – | 0.735 ± – | 0.054 ± – |  | 0.64 |
| bitcoin-otc | stream | inductive | STEM-N | 1 | 3455 | 0.930 ± – | 0.835 ± – | 0.710 ± – | 0.055 ± – | yes | 0.83 |
| bitcoin-otc | stream | inductive | leskovec-static | 1 | 3455 | 0.603 ± – | 0.587 ± – | 0.269 ± – | 0.126 ± – |  | 0.72 |
| bitcoin-otc | stream | inductive | sgcn-static | 1 | 3455 | 0.664 ± – | 0.564 ± – | 0.352 ± – | 0.288 ± – |  | 13.03 |
| bitcoin-otc | stream | inductive | leskovec-refit | 1 | 3455 | 0.827 ± – | 0.737 ± – | 0.551 ± – | 0.090 ± – |  | 16.75 |
| bitcoin-otc | stream | inductive | status-refit | 1 | 3455 | 0.726 ± – | 0.666 ± – | 0.419 ± – | 0.119 ± – |  | 0.01 |
| bitcoin-otc | frozen | all | Majority | 1 | 5339 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.127 ± – |  | 0.00 |
| bitcoin-otc | frozen | all | SignedEdgeBank | 1 | 5339 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.127 ± – |  | 0.01 |
| bitcoin-otc | frozen | all | SignedEdgeBank+Rev | 1 | 5339 | 0.491 ± – | 0.466 ± – | 0.008 ± – | 0.125 ± – |  | 0.01 |
| bitcoin-otc | frozen | all | Optimism | 1 | 5339 | 0.399 ± – | 0.470 ± – | 0.020 ± – | 0.128 ± – |  | 0.06 |
| bitcoin-otc | frozen | all | Reputation | 1 | 5339 | 0.618 ± – | 0.448 ± – | 0.275 ± – | 0.119 ± – |  | 0.05 |
| bitcoin-otc | frozen | all | OptRep | 1 | 5339 | 0.527 ± – | 0.502 ± – | 0.082 ± – | 0.137 ± – |  | 0.01 |
| bitcoin-otc | frozen | all | DecayedBalance | 1 | 5339 | 0.512 ± – | 0.491 ± – | 0.060 ± – | 0.125 ± – |  | 0.07 |
| bitcoin-otc | frozen | all | DecayedStatus | 1 | 5339 | 0.629 ± – | 0.587 ± – | 0.245 ± – | 0.131 ± – |  | 0.06 |
| bitcoin-otc | frozen | all | STEM-const | 1 | 5339 | 0.667 ± – | 0.579 ± – | 0.240 ± – | 0.126 ± – |  | 0.02 |
| bitcoin-otc | frozen | all | STEM | 1 | 5339 | 0.672 ± – | 0.617 ± – | 0.313 ± – | 0.121 ± – |  | 0.93 |
| bitcoin-otc | frozen | all | STEM-full | 1 | 5339 | 0.615 ± – | 0.572 ± – | 0.233 ± – | 0.118 ± – |  | 0.83 |
| bitcoin-otc | frozen | all | STEM-N | 1 | 5339 | 0.633 ± – | 0.577 ± – | 0.248 ± – | 0.127 ± – | yes | 0.46 |
| bitcoin-otc | frozen | all | leskovec-static | 1 | 5339 | 0.644 ± – | 0.599 ± – | 0.289 ± – | 0.123 ± – |  | 0.84 |
| bitcoin-otc | frozen | all | sgcn-static | 1 | 5339 | 0.646 ± – | 0.589 ± – | 0.342 ± – | 0.231 ± – |  | 11.85 |
| bitcoin-otc | frozen | all | leskovec-refit | 1 | 5339 | 0.644 ± – | 0.599 ± – | 0.289 ± – | 0.123 ± – |  | 0.65 |
| bitcoin-otc | frozen | all | status-refit | 1 | 5339 | 0.650 ± – | 0.600 ± – | 0.288 ± – | 0.135 ± – |  | 0.00 |
| bitcoin-otc | frozen | inductive | Majority | 1 | 3455 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.127 ± – |  | 0.00 |
| bitcoin-otc | frozen | inductive | SignedEdgeBank | 1 | 3455 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.127 ± – |  | 0.01 |
| bitcoin-otc | frozen | inductive | SignedEdgeBank+Rev | 1 | 3455 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.124 ± – |  | 0.01 |
| bitcoin-otc | frozen | inductive | Optimism | 1 | 3455 | 0.330 ± – | 0.465 ± – | 0.008 ± – | 0.129 ± – |  | 0.06 |
| bitcoin-otc | frozen | inductive | Reputation | 1 | 3455 | 0.612 ± – | 0.354 ± – | 0.282 ± – | 0.118 ± – |  | 0.05 |
| bitcoin-otc | frozen | inductive | OptRep | 1 | 3455 | 0.461 ± – | 0.487 ± – | 0.053 ± – | 0.146 ± – |  | 0.01 |
| bitcoin-otc | frozen | inductive | DecayedBalance | 1 | 3455 | 0.500 ± – | 0.462 ± – | 0.000 ± – | 0.125 ± – |  | 0.07 |
| bitcoin-otc | frozen | inductive | DecayedStatus | 1 | 3455 | 0.666 ± – | 0.602 ± – | 0.272 ± – | 0.130 ± – |  | 0.06 |
| bitcoin-otc | frozen | inductive | STEM-const | 1 | 3455 | 0.693 ± – | 0.574 ± – | 0.234 ± – | 0.125 ± – |  | 0.02 |
| bitcoin-otc | frozen | inductive | STEM | 1 | 3455 | 0.705 ± – | 0.629 ± – | 0.339 ± – | 0.121 ± – |  | 0.93 |
| bitcoin-otc | frozen | inductive | STEM-full | 1 | 3455 | 0.532 ± – | 0.532 ± – | 0.151 ± – | 0.124 ± – |  | 0.83 |
| bitcoin-otc | frozen | inductive | STEM-N | 1 | 3455 | 0.613 ± – | 0.561 ± – | 0.223 ± – | 0.127 ± – | yes | 0.46 |
| bitcoin-otc | frozen | inductive | leskovec-static | 1 | 3455 | 0.603 ± – | 0.587 ± – | 0.269 ± – | 0.126 ± – |  | 0.84 |
| bitcoin-otc | frozen | inductive | sgcn-static | 1 | 3455 | 0.664 ± – | 0.564 ± – | 0.352 ± – | 0.288 ± – |  | 11.85 |
| bitcoin-otc | frozen | inductive | leskovec-refit | 1 | 3455 | 0.603 ± – | 0.587 ± – | 0.269 ± – | 0.126 ± – |  | 0.65 |
| bitcoin-otc | frozen | inductive | status-refit | 1 | 3455 | 0.691 ± – | 0.615 ± – | 0.310 ± – | 0.125 ± – |  | 0.00 |
| wiki-rfa | stream | all | Majority | 1 | 26577 | 0.500 ± – | 0.436 ± – | 0.000 ± – | 0.176 ± – |  | 0.00 |
| wiki-rfa | stream | all | SignedEdgeBank | 1 | 26577 | 0.517 ± – | 0.459 ± – | 0.047 ± – | 0.175 ± – |  | 0.03 |
| wiki-rfa | stream | all | SignedEdgeBank+Rev | 1 | 26577 | 0.526 ± – | 0.461 ± – | 0.053 ± – | 0.175 ± – |  | 0.08 |
| wiki-rfa | stream | all | Optimism | 1 | 26577 | 0.699 ± – | 0.608 ± – | 0.439 ± – | 0.160 ± – |  | 0.07 |
| wiki-rfa | stream | all | Reputation | 1 | 26577 | 0.844 ± – | 0.733 ± – | 0.576 ± – | 0.124 ± – |  | 0.08 |
| wiki-rfa | stream | all | OptRep | 1 | 26577 | 0.879 ± – | 0.769 ± – | 0.641 ± – | 0.111 ± – |  | 0.04 |
| wiki-rfa | stream | all | DecayedBalance | 1 | 26577 | 0.695 ± – | 0.611 ± – | 0.442 ± – | 0.161 ± – |  | 0.06 |
| wiki-rfa | stream | all | DecayedStatus | 1 | 26577 | 0.872 ± – | 0.770 ± – | 0.650 ± – | 0.113 ± – |  | 0.06 |
| wiki-rfa | stream | all | STEM-const | 1 | 26577 | 0.898 ± – | 0.792 ± – | 0.679 ± – | 0.103 ± – |  | 0.09 |
| wiki-rfa | stream | all | STEM | 1 | 26577 | 0.898 ± – | 0.792 ± – | 0.679 ± – | 0.103 ± – |  | 1.01 |
| wiki-rfa | stream | all | STEM-full | 1 | 26577 | 0.902 ± – | 0.795 ± – | 0.681 ± – | 0.101 ± – |  | 1.08 |
| wiki-rfa | stream | all | STEM-N | 1 | 26577 | 0.906 ± – | 0.797 ± – | 0.684 ± – | 0.098 ± – | yes | 5.51 |
| wiki-rfa | stream | all | leskovec-static | 1 | 26577 | 0.549 ± – | 0.529 ± – | 0.207 ± – | 0.275 ± – |  | 2.36 |
| wiki-rfa | stream | all | sgcn-static | 1 | 26577 | 0.503 ± – | 0.511 ± – | 0.220 ± – | 0.289 ± – |  | 82.98 |
| wiki-rfa | stream | all | leskovec-refit | 1 | 26577 | 0.682 ± – | 0.627 ± – | 0.427 ± – | 0.274 ± – |  | 58.07 |
| wiki-rfa | stream | all | status-refit | 1 | 26577 | 0.577 ± – | 0.533 ± – | 0.324 ± – | 0.311 ± – |  | 0.07 |
| wiki-rfa | stream | new_pair | Majority | 1 | 25715 | 0.500 ± – | 0.436 ± – | 0.000 ± – | 0.176 ± – |  | 0.00 |
| wiki-rfa | stream | new_pair | SignedEdgeBank | 1 | 25715 | 0.500 ± – | 0.436 ± – | 0.000 ± – | 0.176 ± – |  | 0.03 |
| wiki-rfa | stream | new_pair | SignedEdgeBank+Rev | 1 | 25715 | 0.509 ± – | 0.439 ± – | 0.008 ± – | 0.176 ± – |  | 0.08 |
| wiki-rfa | stream | new_pair | Optimism | 1 | 25715 | 0.695 ± – | 0.606 ± – | 0.436 ± – | 0.160 ± – |  | 0.07 |
| wiki-rfa | stream | new_pair | Reputation | 1 | 25715 | 0.847 ± – | 0.735 ± – | 0.579 ± – | 0.124 ± – |  | 0.08 |
| wiki-rfa | stream | new_pair | OptRep | 1 | 25715 | 0.881 ± – | 0.770 ± – | 0.642 ± – | 0.111 ± – |  | 0.04 |
| wiki-rfa | stream | new_pair | DecayedBalance | 1 | 25715 | 0.695 ± – | 0.610 ± – | 0.443 ± – | 0.161 ± – |  | 0.06 |
| wiki-rfa | stream | new_pair | DecayedStatus | 1 | 25715 | 0.873 ± – | 0.771 ± – | 0.651 ± – | 0.112 ± – |  | 0.06 |
| wiki-rfa | stream | new_pair | STEM-const | 1 | 25715 | 0.899 ± – | 0.793 ± – | 0.680 ± – | 0.103 ± – |  | 0.09 |
| wiki-rfa | stream | new_pair | STEM | 1 | 25715 | 0.899 ± – | 0.793 ± – | 0.680 ± – | 0.103 ± – |  | 1.01 |
| wiki-rfa | stream | new_pair | STEM-full | 1 | 25715 | 0.902 ± – | 0.794 ± – | 0.680 ± – | 0.101 ± – |  | 1.08 |
| wiki-rfa | stream | new_pair | STEM-N | 1 | 25715 | 0.906 ± – | 0.797 ± – | 0.684 ± – | 0.099 ± – | yes | 5.51 |
| wiki-rfa | stream | new_pair | leskovec-static | 1 | 25715 | 0.549 ± – | 0.526 ± – | 0.203 ± – | 0.275 ± – |  | 2.36 |
| wiki-rfa | stream | new_pair | sgcn-static | 1 | 25715 | 0.503 ± – | 0.510 ± – | 0.218 ± – | 0.290 ± – |  | 82.98 |
| wiki-rfa | stream | new_pair | leskovec-refit | 1 | 25715 | 0.679 ± – | 0.624 ± – | 0.423 ± – | 0.278 ± – |  | 58.07 |
| wiki-rfa | stream | new_pair | status-refit | 1 | 25715 | 0.573 ± – | 0.531 ± – | 0.321 ± – | 0.312 ± – |  | 0.07 |
| wiki-rfa | stream | inductive | Majority | 1 | 24873 | 0.500 ± – | 0.436 ± – | 0.000 ± – | 0.175 ± – |  | 0.00 |
| wiki-rfa | stream | inductive | SignedEdgeBank | 1 | 24873 | 0.515 ± – | 0.455 ± – | 0.039 ± – | 0.174 ± – |  | 0.03 |
| wiki-rfa | stream | inductive | SignedEdgeBank+Rev | 1 | 24873 | 0.523 ± – | 0.458 ± – | 0.046 ± – | 0.174 ± – |  | 0.08 |
| wiki-rfa | stream | inductive | Optimism | 1 | 24873 | 0.695 ± – | 0.605 ± – | 0.434 ± – | 0.159 ± – |  | 0.07 |
| wiki-rfa | stream | inductive | Reputation | 1 | 24873 | 0.848 ± – | 0.737 ± – | 0.582 ± – | 0.122 ± – |  | 0.08 |
| wiki-rfa | stream | inductive | OptRep | 1 | 24873 | 0.882 ± – | 0.771 ± – | 0.644 ± – | 0.109 ± – |  | 0.04 |
| wiki-rfa | stream | inductive | DecayedBalance | 1 | 24873 | 0.696 ± – | 0.610 ± – | 0.442 ± – | 0.160 ± – |  | 0.06 |
| wiki-rfa | stream | inductive | DecayedStatus | 1 | 24873 | 0.875 ± – | 0.773 ± – | 0.653 ± – | 0.111 ± – |  | 0.06 |
| wiki-rfa | stream | inductive | STEM-const | 1 | 24873 | 0.900 ± – | 0.794 ± – | 0.682 ± – | 0.102 ± – |  | 0.09 |
| wiki-rfa | stream | inductive | STEM | 1 | 24873 | 0.900 ± – | 0.794 ± – | 0.682 ± – | 0.101 ± – |  | 1.01 |
| wiki-rfa | stream | inductive | STEM-full | 1 | 24873 | 0.904 ± – | 0.797 ± – | 0.682 ± – | 0.099 ± – |  | 1.08 |
| wiki-rfa | stream | inductive | STEM-N | 1 | 24873 | 0.908 ± – | 0.798 ± – | 0.685 ± – | 0.097 ± – | yes | 5.51 |
| wiki-rfa | stream | inductive | leskovec-static | 1 | 24873 | 0.550 ± – | 0.524 ± – | 0.194 ± – | 0.275 ± – |  | 2.36 |
| wiki-rfa | stream | inductive | sgcn-static | 1 | 24873 | 0.506 ± – | 0.511 ± – | 0.214 ± – | 0.281 ± – |  | 82.98 |
| wiki-rfa | stream | inductive | leskovec-refit | 1 | 24873 | 0.687 ± – | 0.629 ± – | 0.428 ± – | 0.276 ± – |  | 58.07 |
| wiki-rfa | stream | inductive | status-refit | 1 | 24873 | 0.577 ± – | 0.532 ± – | 0.319 ± – | 0.310 ± – |  | 0.07 |
