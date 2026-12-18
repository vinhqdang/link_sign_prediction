# Legacy: 2017 per-node LSTM

`lstm_time_series.py` is a PyTorch port of the 2017 Keras script that lived at the
top level of this repository. For each node in `node_distances/` (one whitespace-
separated time series of floats per file) it:

1. keeps the node if the file is larger than 5 bytes and has at least 10 values;
2. builds lag-5 windows (`y[t-5..t-1] -> y[t]`);
3. trains an LSTM on every window except the last one;
4. predicts the last value and compares the **sign** of the prediction with the sign
   of the true value (`>= 0` counts as positive) to fill tp / tn / fp / fn.

```
python legacy/lstm_time_series.py --max-nodes 200 --epochs 50 --hidden 64
```

The script prints one line per node and a final accuracy with the confusion counts.

## Context

The 2017 pipeline was: random walks over the Wikipedia RfA signed network, Doc2Vec
embeddings of the walks, a signed "distance" between node embeddings over time, and an
LSTM on each node's distance series to predict the sign of its next value.
`node_distances/` is the output of that pipeline: per-node time series of signed
embedding distances on Wikipedia RfA. **The random-walk and Doc2Vec code that produced
these files is not in this repository.** The modern random-walk model is in
`lsp/models/random_walk.py` and is not a reproduction of it.

## Deviations from the original script

| Original (Keras 1, 2017) | This port |
|---|---|
| Keras `LSTM(output_dim=512, stateful=True, dropout 0.5)` with `batch_input_shape=(1,5,1)` | `nn.LSTM(1, 64)` (`--hidden`, default 64), non-stateful, no dropout |
| `fit` one window at a time (`batch_size=1`), state reset after each window | mini-batches of 16 (`--batch-size`), shuffled, Adam (`--lr 0.01`), MSE |
| No input or target scaling (scalers commented out) | Standardised with the mean and standard deviation of the training targets; predictions are mapped back before the sign is taken |
| Lag features in reverse order (`yt_1 ... yt_5` from `shift`) | Chronological order `y[t-5] ... y[t-1]` |
| Nodes from file index 227 onward, first 200 eligible | Random sample of `--max-nodes` (default 200) eligible nodes, seeded by `--seed` |
| `pred <= 0 and truth >= 0` counted as fn | Sign convention otherwise identical: `pred >= 0` is positive, `fn` is `pred < 0 and truth >= 0` |
| Writes `time_lstm.txt` with per-fit timings | Not written; timings are not part of the result |

Other notes:

* Each node gets exactly one test prediction (its last window), so the accuracy is
  computed over at most 200 samples and is noisy. Treat it as a sanity check of the
  legacy pipeline, not as a benchmark result.
* The original `multi_run` loop and the Keras `fit`/`evaluate` prints are not kept.
* Requires only `torch` and `numpy`; no Keras or TensorFlow.
