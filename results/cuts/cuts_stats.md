# Chronological cuts: statistics (lsp.cuts_stats)

- Protocol: streaming state (`--state stream`), seed 0 (one run per model), subset `all`, grid `small`, threshold on validation (macro-F1); AUC is threshold-free.
- Cuts used in the statistics: train fraction 0.50, 0.60, 0.70, 0.80 with validation 0.10 and a test window of the next 0.10 of the stream. The standard cut 0.70/0.15 (test = rest of the stream) is shown in the cut table only.
- Four cuts per dataset: the sign test cannot reach p < 0.125 for one dataset; the pooled test over the 16 dataset × cut blocks is reported as well.
- Models with no AUC in a block are left out of that block's comparisons.

## 1. Test AUC by dataset, model and cut

| dataset | model | 0.70/0.15 (std) | 0.50/0.10/0.10 | 0.60/0.10/0.10 | 0.70/0.10/0.10 | 0.80/0.10/0.10 | mean ± std (4 cuts) |
|---|---|---|---|---|---|---|---|
| bitcoin-alpha | Majority | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 ± 0.000 |
| bitcoin-alpha | SignedEdgeBank | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 ± 0.000 |
| bitcoin-alpha | SignedEdgeBank+Rev | 0.502 | 0.510 | 0.595 | 0.497 | 0.524 | 0.532 ± 0.044 |
| bitcoin-alpha | Optimism | 0.387 | 0.422 | 0.595 | 0.373 | 0.564 | 0.489 ± 0.107 |
| bitcoin-alpha | Reputation | 0.676 | 0.772 | 0.789 | 0.728 | 0.739 | 0.757 ± 0.029 |
| bitcoin-alpha | OptRep | 0.684 | 0.704 | 0.818 | 0.738 | 0.759 | 0.755 ± 0.048 |
| bitcoin-alpha | DecayedBalance | 0.612 | 0.667 | 0.612 | 0.596 | 0.706 | 0.645 ± 0.051 |
| bitcoin-alpha | DecayedStatus | 0.692 | 0.731 | 0.711 | 0.716 | 0.608 | 0.691 ± 0.056 |
| bitcoin-alpha | STEM-const | 0.839 | 0.867 | 0.838 | 0.845 | 0.809 | 0.840 ± 0.024 |
| bitcoin-alpha | STEM | 0.842 | 0.869 | 0.831 | 0.849 | 0.808 | 0.839 ± 0.026 |
| bitcoin-alpha | STEM-full | 0.864 | 0.862 | 0.895 | 0.870 | 0.832 | 0.865 ± 0.026 |
| bitcoin-alpha | STEM-N | 0.860 | 0.858 | 0.885 | 0.855 | 0.828 | 0.857 ± 0.023 |
| bitcoin-alpha | leskovec-static | 0.472 | 0.588 | 0.575 | 0.460 | 0.593 | 0.554 ± 0.063 |
| bitcoin-alpha | sgcn-static | 0.462 | 0.639 | 0.531 | 0.509 | 0.564 | 0.561 ± 0.057 |
| bitcoin-alpha | leskovec-refit | 0.799 | 0.865 | 0.836 | 0.838 | 0.823 | 0.841 ± 0.018 |
| bitcoin-alpha | status-refit | 0.698 | 0.692 | 0.708 | 0.769 | 0.647 | 0.704 ± 0.051 |
| bitcoin-otc | Majority | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 ± 0.000 |
| bitcoin-otc | SignedEdgeBank | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 ± 0.000 |
| bitcoin-otc | SignedEdgeBank+Rev | 0.678 | 0.650 | 0.701 | 0.700 | 0.674 | 0.681 ± 0.024 |
| bitcoin-otc | Optimism | 0.698 | 0.622 | 0.863 | 0.731 | 0.644 | 0.715 ± 0.109 |
| bitcoin-otc | Reputation | 0.808 | 0.816 | 0.819 | 0.772 | 0.777 | 0.796 ± 0.025 |
| bitcoin-otc | OptRep | 0.840 | 0.843 | 0.904 | 0.811 | 0.802 | 0.840 ± 0.046 |
| bitcoin-otc | DecayedBalance | 0.760 | 0.663 | 0.867 | 0.742 | 0.758 | 0.758 ± 0.084 |
| bitcoin-otc | DecayedStatus | 0.624 | 0.655 | 0.747 | 0.724 | 0.578 | 0.676 ± 0.076 |
| bitcoin-otc | STEM-const | 0.910 | 0.909 | 0.951 | 0.921 | 0.899 | 0.920 ± 0.023 |
| bitcoin-otc | STEM | 0.908 | 0.906 | 0.951 | 0.920 | 0.897 | 0.919 ± 0.023 |
| bitcoin-otc | STEM-full | 0.919 | 0.928 | 0.954 | 0.923 | 0.908 | 0.928 ± 0.019 |
| bitcoin-otc | STEM-N | 0.916 | 0.927 | 0.955 | 0.926 | 0.899 | 0.927 ± 0.023 |
| bitcoin-otc | leskovec-static | 0.644 | 0.635 | 0.758 | 0.624 | 0.685 | 0.675 ± 0.061 |
| bitcoin-otc | sgcn-static | 0.646 | 0.552 | 0.743 | 0.682 | 0.648 | 0.656 ± 0.080 |
| bitcoin-otc | leskovec-refit | 0.824 | 0.836 | 0.874 | 0.826 | 0.815 | 0.838 ± 0.026 |
| bitcoin-otc | status-refit | 0.693 | 0.707 | 0.484 | 0.721 | 0.660 | 0.643 ± 0.109 |
| reddit-body | Majority | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 ± 0.000 |
| reddit-body | SignedEdgeBank | 0.518 | 0.559 | 0.541 | 0.528 | 0.511 | 0.535 ± 0.020 |
| reddit-body | SignedEdgeBank+Rev | 0.609 | 0.609 | 0.596 | 0.604 | 0.616 | 0.606 ± 0.009 |
| reddit-body | Optimism | 0.682 | 0.639 | 0.648 | 0.669 | 0.673 | 0.657 ± 0.016 |
| reddit-body | Reputation | 0.662 | 0.624 | 0.631 | 0.647 | 0.656 | 0.639 ± 0.014 |
| reddit-body | OptRep | 0.685 | 0.640 | 0.656 | 0.673 | 0.678 | 0.662 ± 0.017 |
| reddit-body | DecayedBalance | 0.516 | 0.561 | 0.573 | 0.550 | 0.481 | 0.541 ± 0.041 |
| reddit-body | DecayedStatus | 0.487 | 0.529 | 0.499 | 0.460 | 0.500 | 0.497 ± 0.028 |
| reddit-body | STEM-const | 0.736 | 0.729 | 0.735 | 0.749 | 0.728 | 0.735 ± 0.010 |
| reddit-body | STEM | 0.736 | 0.729 | 0.735 | 0.749 | 0.732 | 0.736 ± 0.009 |
| reddit-body | STEM-full | 0.780 | 0.759 | 0.759 | 0.782 | 0.784 | 0.771 ± 0.014 |
| reddit-body | STEM-N | 0.784 | 0.760 | 0.763 | 0.784 | 0.792 | 0.775 ± 0.016 |
| reddit-body | leskovec-static | 0.737 | 0.720 | 0.728 | 0.726 | 0.764 | 0.735 ± 0.020 |
| reddit-body | sgcn-static | 0.612 | 0.610 | 0.629 | 0.618 | 0.630 | 0.622 ± 0.009 |
| reddit-body | leskovec-refit | 0.764 | 0.739 | 0.735 | 0.754 | 0.772 | 0.750 ± 0.017 |
| reddit-body | status-refit | 0.409 | 0.404 | 0.412 | 0.419 | 0.409 | 0.411 ± 0.006 |
| wiki-rfa | Majority | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 ± 0.000 |
| wiki-rfa | SignedEdgeBank | 0.517 | 0.524 | 0.530 | 0.528 | 0.514 | 0.524 ± 0.007 |
| wiki-rfa | SignedEdgeBank+Rev | 0.526 | 0.532 | 0.540 | 0.538 | 0.520 | 0.533 ± 0.009 |
| wiki-rfa | Optimism | 0.699 | 0.692 | 0.697 | 0.685 | 0.703 | 0.694 ± 0.008 |
| wiki-rfa | Reputation | 0.844 | 0.842 | 0.797 | 0.856 | 0.837 | 0.833 ± 0.025 |
| wiki-rfa | OptRep | 0.879 | 0.872 | 0.849 | 0.883 | 0.874 | 0.870 ± 0.015 |
| wiki-rfa | DecayedBalance | 0.695 | 0.667 | 0.696 | 0.700 | 0.692 | 0.689 ± 0.015 |
| wiki-rfa | DecayedStatus | 0.872 | 0.861 | 0.850 | 0.879 | 0.869 | 0.865 ± 0.012 |
| wiki-rfa | STEM-const | 0.898 | 0.886 | 0.877 | 0.901 | 0.893 | 0.889 ± 0.010 |
| wiki-rfa | STEM | 0.898 | 0.886 | 0.877 | 0.901 | 0.893 | 0.889 ± 0.010 |
| wiki-rfa | STEM-full | 0.902 | 0.892 | 0.882 | 0.906 | 0.897 | 0.894 ± 0.010 |
| wiki-rfa | STEM-N | 0.906 | 0.896 | 0.888 | 0.909 | 0.901 | 0.899 ± 0.009 |
| wiki-rfa | leskovec-static | 0.549 | 0.588 | 0.579 | 0.539 | 0.589 | 0.574 ± 0.023 |
| wiki-rfa | sgcn-static | 0.503 | 0.560 | 0.544 | 0.512 | 0.524 | 0.535 ± 0.021 |
| wiki-rfa | leskovec-refit | 0.682 | 0.691 | 0.693 | 0.674 | 0.689 | 0.687 ± 0.008 |
| wiki-rfa | status-refit | 0.577 | 0.601 | 0.579 | 0.553 | 0.592 | 0.581 ± 0.021 |

Test sizes (rows of the test window, subset all):

| dataset | 0.70/0.15 | 0.50/0.10/0.10 | 0.60/0.10/0.10 | 0.70/0.10/0.10 | 0.80/0.10/0.10 |
|---|---|---|---|---|---|
| bitcoin-alpha | 3618 | 2408 | 2424 | 2408 | 2414 |
| bitcoin-otc | 5339 | 3559 | 3560 | 3559 | 3559 |
| reddit-body | 42982 | 28656 | 28656 | 28656 | 28656 |
| wiki-rfa | 26577 | 17718 | 17718 | 17718 | 17718 |

## 2a. Paired across cuts vs STEM-const

ΔAUC = AUC(model) − AUC(STEM-const) per cut, averaged over the cuts. wins = cuts where the model's AUC is higher, out of the cuts with a difference. Sign test: two-sided exact binomial on wins vs losses (ties dropped). `pooled` = all 16 blocks.

| scope | model | cuts | mean ΔAUC | wins | sign-test p |
|---|---|---|---|---|---|
| bitcoin-alpha | Majority | 4 | -0.340 | 0/4 | 0.125 |
| bitcoin-alpha | SignedEdgeBank | 4 | -0.340 | 0/4 | 0.125 |
| bitcoin-alpha | SignedEdgeBank+Rev | 4 | -0.308 | 0/4 | 0.125 |
| bitcoin-alpha | Optimism | 4 | -0.351 | 0/4 | 0.125 |
| bitcoin-alpha | Reputation | 4 | -0.082 | 0/4 | 0.125 |
| bitcoin-alpha | OptRep | 4 | -0.085 | 0/4 | 0.125 |
| bitcoin-alpha | DecayedBalance | 4 | -0.194 | 0/4 | 0.125 |
| bitcoin-alpha | DecayedStatus | 4 | -0.148 | 0/4 | 0.125 |
| bitcoin-alpha | STEM | 4 | -0.000 | 2/4 | 1.000 |
| bitcoin-alpha | STEM-full | 4 | 0.025 | 3/4 | 0.625 |
| bitcoin-alpha | STEM-N | 4 | 0.017 | 3/4 | 0.625 |
| bitcoin-alpha | leskovec-static | 4 | -0.286 | 0/4 | 0.125 |
| bitcoin-alpha | sgcn-static | 4 | -0.279 | 0/4 | 0.125 |
| bitcoin-alpha | leskovec-refit | 4 | 0.001 | 1/4 | 0.625 |
| bitcoin-alpha | status-refit | 4 | -0.135 | 0/4 | 0.125 |
| bitcoin-otc | Majority | 4 | -0.420 | 0/4 | 0.125 |
| bitcoin-otc | SignedEdgeBank | 4 | -0.420 | 0/4 | 0.125 |
| bitcoin-otc | SignedEdgeBank+Rev | 4 | -0.238 | 0/4 | 0.125 |
| bitcoin-otc | Optimism | 4 | -0.205 | 0/4 | 0.125 |
| bitcoin-otc | Reputation | 4 | -0.124 | 0/4 | 0.125 |
| bitcoin-otc | OptRep | 4 | -0.080 | 0/4 | 0.125 |
| bitcoin-otc | DecayedBalance | 4 | -0.162 | 0/4 | 0.125 |
| bitcoin-otc | DecayedStatus | 4 | -0.244 | 0/4 | 0.125 |
| bitcoin-otc | STEM | 4 | -0.001 | 0/4 | 0.125 |
| bitcoin-otc | STEM-full | 4 | 0.008 | 4/4 | 0.125 |
| bitcoin-otc | STEM-N | 4 | 0.007 | 4/4 | 0.125 |
| bitcoin-otc | leskovec-static | 4 | -0.245 | 0/4 | 0.125 |
| bitcoin-otc | sgcn-static | 4 | -0.264 | 0/4 | 0.125 |
| bitcoin-otc | leskovec-refit | 4 | -0.082 | 0/4 | 0.125 |
| bitcoin-otc | status-refit | 4 | -0.277 | 0/4 | 0.125 |
| reddit-body | Majority | 4 | -0.235 | 0/4 | 0.125 |
| reddit-body | SignedEdgeBank | 4 | -0.201 | 0/4 | 0.125 |
| reddit-body | SignedEdgeBank+Rev | 4 | -0.129 | 0/4 | 0.125 |
| reddit-body | Optimism | 4 | -0.078 | 0/4 | 0.125 |
| reddit-body | Reputation | 4 | -0.096 | 0/4 | 0.125 |
| reddit-body | OptRep | 4 | -0.074 | 0/4 | 0.125 |
| reddit-body | DecayedBalance | 4 | -0.194 | 0/4 | 0.125 |
| reddit-body | DecayedStatus | 4 | -0.238 | 0/4 | 0.125 |
| reddit-body | STEM | 4 | 0.001 | 2/4 | 1.000 |
| reddit-body | STEM-full | 4 | 0.036 | 4/4 | 0.125 |
| reddit-body | STEM-N | 4 | 0.039 | 4/4 | 0.125 |
| reddit-body | leskovec-static | 4 | -0.001 | 1/4 | 0.625 |
| reddit-body | sgcn-static | 4 | -0.114 | 0/4 | 0.125 |
| reddit-body | leskovec-refit | 4 | 0.015 | 3/4 | 0.625 |
| reddit-body | status-refit | 4 | -0.324 | 0/4 | 0.125 |
| wiki-rfa | Majority | 4 | -0.389 | 0/4 | 0.125 |
| wiki-rfa | SignedEdgeBank | 4 | -0.366 | 0/4 | 0.125 |
| wiki-rfa | SignedEdgeBank+Rev | 4 | -0.357 | 0/4 | 0.125 |
| wiki-rfa | Optimism | 4 | -0.195 | 0/4 | 0.125 |
| wiki-rfa | Reputation | 4 | -0.056 | 0/4 | 0.125 |
| wiki-rfa | OptRep | 4 | -0.020 | 0/4 | 0.125 |
| wiki-rfa | DecayedBalance | 4 | -0.201 | 0/4 | 0.125 |
| wiki-rfa | DecayedStatus | 4 | -0.025 | 0/4 | 0.125 |
| wiki-rfa | STEM | 4 | -0.000 | 1/4 | 0.625 |
| wiki-rfa | STEM-full | 4 | 0.005 | 4/4 | 0.125 |
| wiki-rfa | STEM-N | 4 | 0.009 | 4/4 | 0.125 |
| wiki-rfa | leskovec-static | 4 | -0.316 | 0/4 | 0.125 |
| wiki-rfa | sgcn-static | 4 | -0.354 | 0/4 | 0.125 |
| wiki-rfa | leskovec-refit | 4 | -0.203 | 0/4 | 0.125 |
| wiki-rfa | status-refit | 4 | -0.308 | 0/4 | 0.125 |
| pooled | Majority | 16 | -0.346 | 0/16 | <0.001 |
| pooled | SignedEdgeBank | 16 | -0.331 | 0/16 | <0.001 |
| pooled | SignedEdgeBank+Rev | 16 | -0.258 | 0/16 | <0.001 |
| pooled | Optimism | 16 | -0.207 | 0/16 | <0.001 |
| pooled | Reputation | 16 | -0.090 | 0/16 | <0.001 |
| pooled | OptRep | 16 | -0.065 | 0/16 | <0.001 |
| pooled | DecayedBalance | 16 | -0.188 | 0/16 | <0.001 |
| pooled | DecayedStatus | 16 | -0.164 | 0/16 | <0.001 |
| pooled | STEM | 16 | -0.000 | 5/16 | 0.210 |
| pooled | STEM-full | 16 | 0.019 | 15/16 | <0.001 |
| pooled | STEM-N | 16 | 0.018 | 15/16 | <0.001 |
| pooled | leskovec-static | 16 | -0.212 | 1/16 | <0.001 |
| pooled | sgcn-static | 16 | -0.253 | 0/16 | <0.001 |
| pooled | leskovec-refit | 16 | -0.067 | 4/16 | 0.077 |
| pooled | status-refit | 16 | -0.261 | 0/16 | <0.001 |

## 2b. Paired across cuts vs STEM-full

ΔAUC = AUC(model) − AUC(STEM-full) per cut, averaged over the cuts. wins = cuts where the model's AUC is higher, out of the cuts with a difference. Sign test: two-sided exact binomial on wins vs losses (ties dropped). `pooled` = all 16 blocks.

| scope | model | cuts | mean ΔAUC | wins | sign-test p |
|---|---|---|---|---|---|
| bitcoin-alpha | Majority | 4 | -0.365 | 0/4 | 0.125 |
| bitcoin-alpha | SignedEdgeBank | 4 | -0.365 | 0/4 | 0.125 |
| bitcoin-alpha | SignedEdgeBank+Rev | 4 | -0.333 | 0/4 | 0.125 |
| bitcoin-alpha | Optimism | 4 | -0.376 | 0/4 | 0.125 |
| bitcoin-alpha | Reputation | 4 | -0.108 | 0/4 | 0.125 |
| bitcoin-alpha | OptRep | 4 | -0.110 | 0/4 | 0.125 |
| bitcoin-alpha | DecayedBalance | 4 | -0.220 | 0/4 | 0.125 |
| bitcoin-alpha | DecayedStatus | 4 | -0.173 | 0/4 | 0.125 |
| bitcoin-alpha | STEM-const | 4 | -0.025 | 1/4 | 0.625 |
| bitcoin-alpha | STEM | 4 | -0.026 | 1/4 | 0.625 |
| bitcoin-alpha | STEM-N | 4 | -0.008 | 0/4 | 0.125 |
| bitcoin-alpha | leskovec-static | 4 | -0.311 | 0/4 | 0.125 |
| bitcoin-alpha | sgcn-static | 4 | -0.304 | 0/4 | 0.125 |
| bitcoin-alpha | leskovec-refit | 4 | -0.024 | 1/4 | 0.625 |
| bitcoin-alpha | status-refit | 4 | -0.161 | 0/4 | 0.125 |
| bitcoin-otc | Majority | 4 | -0.428 | 0/4 | 0.125 |
| bitcoin-otc | SignedEdgeBank | 4 | -0.428 | 0/4 | 0.125 |
| bitcoin-otc | SignedEdgeBank+Rev | 4 | -0.247 | 0/4 | 0.125 |
| bitcoin-otc | Optimism | 4 | -0.214 | 0/4 | 0.125 |
| bitcoin-otc | Reputation | 4 | -0.132 | 0/4 | 0.125 |
| bitcoin-otc | OptRep | 4 | -0.088 | 0/4 | 0.125 |
| bitcoin-otc | DecayedBalance | 4 | -0.171 | 0/4 | 0.125 |
| bitcoin-otc | DecayedStatus | 4 | -0.252 | 0/4 | 0.125 |
| bitcoin-otc | STEM-const | 4 | -0.008 | 0/4 | 0.125 |
| bitcoin-otc | STEM | 4 | -0.010 | 0/4 | 0.125 |
| bitcoin-otc | STEM-N | 4 | -0.002 | 2/4 | 1.000 |
| bitcoin-otc | leskovec-static | 4 | -0.253 | 0/4 | 0.125 |
| bitcoin-otc | sgcn-static | 4 | -0.272 | 0/4 | 0.125 |
| bitcoin-otc | leskovec-refit | 4 | -0.091 | 0/4 | 0.125 |
| bitcoin-otc | status-refit | 4 | -0.285 | 0/4 | 0.125 |
| reddit-body | Majority | 4 | -0.271 | 0/4 | 0.125 |
| reddit-body | SignedEdgeBank | 4 | -0.236 | 0/4 | 0.125 |
| reddit-body | SignedEdgeBank+Rev | 4 | -0.165 | 0/4 | 0.125 |
| reddit-body | Optimism | 4 | -0.114 | 0/4 | 0.125 |
| reddit-body | Reputation | 4 | -0.132 | 0/4 | 0.125 |
| reddit-body | OptRep | 4 | -0.109 | 0/4 | 0.125 |
| reddit-body | DecayedBalance | 4 | -0.230 | 0/4 | 0.125 |
| reddit-body | DecayedStatus | 4 | -0.274 | 0/4 | 0.125 |
| reddit-body | STEM-const | 4 | -0.036 | 0/4 | 0.125 |
| reddit-body | STEM | 4 | -0.035 | 0/4 | 0.125 |
| reddit-body | STEM-N | 4 | 0.004 | 4/4 | 0.125 |
| reddit-body | leskovec-static | 4 | -0.036 | 0/4 | 0.125 |
| reddit-body | sgcn-static | 4 | -0.149 | 0/4 | 0.125 |
| reddit-body | leskovec-refit | 4 | -0.021 | 0/4 | 0.125 |
| reddit-body | status-refit | 4 | -0.360 | 0/4 | 0.125 |
| wiki-rfa | Majority | 4 | -0.394 | 0/4 | 0.125 |
| wiki-rfa | SignedEdgeBank | 4 | -0.370 | 0/4 | 0.125 |
| wiki-rfa | SignedEdgeBank+Rev | 4 | -0.362 | 0/4 | 0.125 |
| wiki-rfa | Optimism | 4 | -0.200 | 0/4 | 0.125 |
| wiki-rfa | Reputation | 4 | -0.061 | 0/4 | 0.125 |
| wiki-rfa | OptRep | 4 | -0.025 | 0/4 | 0.125 |
| wiki-rfa | DecayedBalance | 4 | -0.205 | 0/4 | 0.125 |
| wiki-rfa | DecayedStatus | 4 | -0.030 | 0/4 | 0.125 |
| wiki-rfa | STEM-const | 4 | -0.005 | 0/4 | 0.125 |
| wiki-rfa | STEM | 4 | -0.005 | 0/4 | 0.125 |
| wiki-rfa | STEM-N | 4 | 0.004 | 4/4 | 0.125 |
| wiki-rfa | leskovec-static | 4 | -0.321 | 0/4 | 0.125 |
| wiki-rfa | sgcn-static | 4 | -0.359 | 0/4 | 0.125 |
| wiki-rfa | leskovec-refit | 4 | -0.207 | 0/4 | 0.125 |
| wiki-rfa | status-refit | 4 | -0.313 | 0/4 | 0.125 |
| pooled | Majority | 16 | -0.365 | 0/16 | <0.001 |
| pooled | SignedEdgeBank | 16 | -0.350 | 0/16 | <0.001 |
| pooled | SignedEdgeBank+Rev | 16 | -0.277 | 0/16 | <0.001 |
| pooled | Optimism | 16 | -0.226 | 0/16 | <0.001 |
| pooled | Reputation | 16 | -0.108 | 0/16 | <0.001 |
| pooled | OptRep | 16 | -0.083 | 0/16 | <0.001 |
| pooled | DecayedBalance | 16 | -0.206 | 0/16 | <0.001 |
| pooled | DecayedStatus | 16 | -0.182 | 0/16 | <0.001 |
| pooled | STEM-const | 16 | -0.019 | 1/16 | <0.001 |
| pooled | STEM | 16 | -0.019 | 1/16 | <0.001 |
| pooled | STEM-N | 16 | -0.001 | 10/16 | 0.454 |
| pooled | leskovec-static | 16 | -0.230 | 0/16 | <0.001 |
| pooled | sgcn-static | 16 | -0.271 | 0/16 | <0.001 |
| pooled | leskovec-refit | 16 | -0.086 | 1/16 | <0.001 |
| pooled | status-refit | 16 | -0.280 | 0/16 | <0.001 |

## 3. Per-cut DeLong: STEM-full vs the best non-STEM baseline in that cut

Baseline = highest test AUC among models not named STEM*, in that cut. Two-sided DeLong p on the test predictions; Holm over the 16 comparisons. `AUC check` = AUC from the saved predictions minus the AUC in results.csv; it is 0 up to the float32 rounding of the saved probabilities (about 1e-5 at most).

| dataset | cut | baseline | AUC STEM-full | AUC baseline | ΔAUC | DeLong p | Holm p | AUC check |
|---|---|---|---|---|---|---|---|---|
| bitcoin-alpha | 0.50/0.10/0.10 | leskovec-refit | 0.862 | 0.865 | -0.003 | 0.832 | 1.000 | 0.0e+00 |
| bitcoin-alpha | 0.60/0.10/0.10 | leskovec-refit | 0.895 | 0.836 | 0.059 | <0.001 | <0.001 | 1.6e-05 |
| bitcoin-alpha | 0.70/0.10/0.10 | leskovec-refit | 0.870 | 0.838 | 0.032 | 0.002 | 0.007 | -1.1e-16 |
| bitcoin-alpha | 0.80/0.10/0.10 | leskovec-refit | 0.832 | 0.823 | 0.008 | 0.547 | 1.000 | 1.0e-05 |
| bitcoin-otc | 0.50/0.10/0.10 | OptRep | 0.928 | 0.843 | 0.086 | <0.001 | <0.001 | -3.5e-06 |
| bitcoin-otc | 0.60/0.10/0.10 | OptRep | 0.954 | 0.904 | 0.050 | <0.001 | <0.001 | 2.1e-07 |
| bitcoin-otc | 0.70/0.10/0.10 | leskovec-refit | 0.923 | 0.826 | 0.097 | <0.001 | <0.001 | 1.1e-16 |
| bitcoin-otc | 0.80/0.10/0.10 | leskovec-refit | 0.908 | 0.815 | 0.093 | <0.001 | <0.001 | -1.0e-06 |
| reddit-body | 0.50/0.10/0.10 | leskovec-refit | 0.759 | 0.739 | 0.020 | <0.001 | <0.001 | -8.9e-09 |
| reddit-body | 0.60/0.10/0.10 | leskovec-refit | 0.759 | 0.735 | 0.025 | <0.001 | <0.001 | 1.1e-16 |
| reddit-body | 0.70/0.10/0.10 | leskovec-refit | 0.782 | 0.754 | 0.028 | <0.001 | <0.001 | 7.9e-08 |
| reddit-body | 0.80/0.10/0.10 | leskovec-refit | 0.784 | 0.772 | 0.012 | <0.001 | <0.001 | 3.0e-08 |
| wiki-rfa | 0.50/0.10/0.10 | OptRep | 0.892 | 0.872 | 0.020 | <0.001 | <0.001 | 4.2e-08 |
| wiki-rfa | 0.60/0.10/0.10 | DecayedStatus | 0.882 | 0.850 | 0.032 | <0.001 | <0.001 | -8.6e-09 |
| wiki-rfa | 0.70/0.10/0.10 | OptRep | 0.906 | 0.883 | 0.023 | <0.001 | <0.001 | 8.4e-09 |
| wiki-rfa | 0.80/0.10/0.10 | OptRep | 0.897 | 0.874 | 0.023 | <0.001 | <0.001 | 8.9e-09 |

## 4. Friedman test over dataset × cut blocks

Blocks N = 16 (dataset × cut), treatments k = 16 (models present in every block).

- Friedman χ²(15) = 195.92, p = <0.001
- Iman–Davenport F(15, 225) = 66.67, p = <0.001
- Nemenyi critical difference (alpha = 0.05): CD = 5.77 ranks.

| model | average rank |
|---|---|
| STEM-N | 1.56 |
| STEM-full | 1.81 |
| STEM-const | 3.50 |
| STEM | 3.94 |
| leskovec-refit | 5.62 |
| OptRep | 6.12 |
| Reputation | 7.62 |
| DecayedBalance | 9.81 |
| DecayedStatus | 9.94 |
| Optimism | 10.31 |
| leskovec-static | 10.38 |
| status-refit | 11.69 |
| sgcn-static | 12.06 |
| SignedEdgeBank+Rev | 12.31 |
| SignedEdgeBank | 14.31 |
| Majority | 15.00 |

Critical-difference diagram: `cd_cuts.png`.

