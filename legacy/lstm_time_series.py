"""PyTorch port of the 2017 per-node LSTM that predicted the sign of the next value of a node's series.

For every node file in ``node_distances/`` (whitespace-separated floats, one time
series per node) the script builds lag-5 windows, trains an LSTM on all windows
but the last, predicts the last value and compares the sign of the prediction
with the sign of the true value.

    python legacy/lstm_time_series.py --max-nodes 200 --epochs 50 --hidden 64

See legacy/README.md for the deviations from the original Keras 1 script.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
NODE_DIR = ROOT / "node_distances"
LAG = 5
MIN_VALUES = 10

LOG = logging.getLogger("legacy.lstm")


def load_series(path: Path) -> np.ndarray:
    """All whitespace-separated floats in the file, in order (empty array if none)."""
    if not path.is_file():
        return np.zeros(0)
    text = path.read_text(encoding="utf-8", errors="replace")
    values = []
    for tok in text.split():
        try:
            values.append(float(tok))
        except ValueError:
            continue
    return np.asarray(values, dtype=np.float64)


def eligible_nodes(node_dir: Path) -> list[int]:
    """Node ids whose file is non-trivial (>5 bytes) and has at least MIN_VALUES values."""
    ids = []
    for entry in os.scandir(node_dir):
        if not entry.name.isdigit() or not entry.is_file():
            continue
        if entry.stat().st_size <= 5:
            continue
        ids.append(int(entry.name))
    ids.sort()
    return [i for i in ids if len(load_series(node_dir / str(i))) >= MIN_VALUES]


def make_windows(y: np.ndarray, lag: int = LAG) -> tuple[np.ndarray, np.ndarray]:
    """X[i] = y[i .. i+lag-1] (chronological), target = y[i+lag]."""
    n = len(y) - lag
    X = np.stack([y[i:i + lag] for i in range(n)])[:, :, None]
    t = y[lag:]
    return X, t


class LSTMForecaster(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def train_and_predict(y: np.ndarray, epochs: int, hidden: int, lr: float, batch_size: int,
                      seed: int) -> tuple[float, float]:
    """Train on all lag-5 windows except the last; return (prediction, truth) for the last window."""
    torch.manual_seed(seed)
    X, t = make_windows(y)
    X_train, t_train = X[:-1], t[:-1]
    X_test, t_test = X[-1:], t[-1:]

    # standardise with statistics of the training targets only (the original left scaling commented out)
    mu = float(t_train.mean())
    sd = float(t_train.std()) or 1.0
    Xtr = torch.tensor((X_train - mu) / sd, dtype=torch.float32)
    ytr = torch.tensor((t_train - mu) / sd, dtype=torch.float32)

    model = LSTMForecaster(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), generator=gen)
        for start in range(0, len(perm), batch_size):
            idx = perm[start:start + batch_size]
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred_n = model(torch.tensor((X_test - mu) / sd, dtype=torch.float32)).item()
    return float(pred_n * sd + mu), float(t_test[0])


def sign_bucket(pred: float, truth: float) -> str:
    """Same convention as the original script: >= 0 counts as positive."""
    if pred >= 0 and truth >= 0:
        return "tp"
    if pred < 0 and truth < 0:
        return "tn"
    if pred >= 0 and truth < 0:
        return "fp"
    return "fn"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PyTorch port of the 2017 per-node LSTM (legacy).")
    p.add_argument("--node-dir", type=Path, default=NODE_DIR)
    p.add_argument("--max-nodes", type=int, default=200,
                   help="evaluate at most this many eligible nodes (random sample, see --seed)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--hidden", type=int, default=64, help="LSTM units (original: 512)")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    args = parse_args(argv)
    random.seed(args.seed)
    nodes = eligible_nodes(args.node_dir)
    if not nodes:
        LOG.error("no eligible node files in %s", args.node_dir)
        return 1
    n_eligible = len(nodes)
    if n_eligible > args.max_nodes:
        nodes = sorted(random.Random(args.seed).sample(nodes, args.max_nodes))
    LOG.info("eligible nodes: %d; evaluating %d", n_eligible, len(nodes))

    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for node in nodes:
        y = load_series(args.node_dir / str(node))
        pred, truth = train_and_predict(y, args.epochs, args.hidden, args.lr, args.batch_size,
                                        seed=args.seed)
        bucket = sign_bucket(pred, truth)
        counts[bucket] += 1
        LOG.info("node %6d len=%4d pred=% .4f truth=% .4f -> %s", node, len(y), pred, truth, bucket)

    total = sum(counts.values())
    acc = (counts["tp"] + counts["tn"]) / total if total else float("nan")
    LOG.info("")
    LOG.info("nodes=%d accuracy=%.4f tp=%d tn=%d fp=%d fn=%d", total, acc,
             counts["tp"], counts["tn"], counts["fp"], counts["fn"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
