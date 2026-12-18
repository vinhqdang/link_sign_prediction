"""Random-walk node embeddings (DeepWalk-style, Perozzi et al. KDD 2014) for sign prediction.

Inspired by the 2017 random-walk + Doc2Vec pipeline in ``legacy/``: uniform random
walks on the undirected training graph, Skip-gram embeddings (gensim Word2Vec,
sg=1), then a logistic regression on [z_u, z_v, z_u * z_v] plus the seven
degree/common-neighbour features from Leskovec et al. Walks ignore edge signs;
signs enter only through the degree features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..graph import build_from_df, undirected_binary
from .base import SignPredictor
from .leskovec import LeskovecFeatures

_MAX_TRAIN_PAIRS = 200000


class _WalkCorpus:
    """Re-iterable corpus: walks stored as int32, converted to string tokens on the fly."""

    def __init__(self, walks: np.ndarray):
        self.walks = walks

    def __iter__(self):
        for row in self.walks:
            yield list(map(str, row.tolist()))


class RandomWalkEmbedding(SignPredictor):
    name = "random-walk"

    def __init__(self, seed: int = 0, dim: int = 64, num_walks: int = 10, walk_length: int = 40,
                 window: int = 5, workers: int = 1, max_train: int = _MAX_TRAIN_PAIRS):
        super().__init__(seed)
        self.dim = int(dim)
        self.num_walks = int(num_walks)
        self.walk_length = int(walk_length)
        self.window = int(window)
        self.workers = int(workers)
        self.max_train = int(max_train)

    # -- walks -------------------------------------------------------------
    def _generate_walks(self, U, rng: np.random.Generator) -> np.ndarray:
        indptr, indices = U.indptr, U.indices
        deg = np.diff(indptr)
        starts = np.nonzero(deg > 0)[0].astype(np.int64)  # cold nodes get no walks
        L = self.walk_length
        walks = np.empty((self.num_walks * len(starts), L), dtype=np.int32)
        for r in range(self.num_walks):
            cur = starts.copy()
            block = slice(r * len(starts), (r + 1) * len(starts))
            walks[block, 0] = cur
            for t in range(1, L):
                d = deg[cur]
                off = np.floor(rng.random(len(cur)) * d).astype(np.int64)
                cur = indices[indptr[cur] + off].astype(np.int64)
                walks[block, t] = cur
        return walks

    # -- API ---------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame, n_nodes: int) -> "RandomWalkEmbedding":
        self._set_base(train_df, n_nodes)
        A = build_from_df(train_df, self.n_nodes)
        U = undirected_binary(A)
        rng = np.random.default_rng(self.seed)
        walks = self._generate_walks(U, rng)

        Z = np.zeros((self.n_nodes, self.dim), dtype=np.float64)
        if len(walks):
            model = Word2Vec(sentences=_WalkCorpus(walks), vector_size=self.dim, window=self.window,
                             min_count=1, sg=1, workers=self.workers, epochs=1, seed=self.seed)
            ids = np.array([int(k) for k in model.wv.index_to_key], dtype=np.int64)
            Z[ids] = model.wv.vectors
        self.Z = Z
        self.feats = LeskovecFeatures(A)

        n = len(train_df)
        idx = np.arange(n)
        if n > self.max_train:
            idx = np.sort(np.random.default_rng(self.seed + 1).choice(n, size=self.max_train, replace=False))
        sub = train_df.iloc[idx]
        us = sub["src"].to_numpy(np.int64)
        vs = sub["dst"].to_numpy(np.int64)
        y = (sub["sign"].to_numpy() > 0).astype(int)
        X = self._edge_features(us, vs)
        self.scaler = StandardScaler().fit(X)
        self.const = None
        self.clf = None
        if len(np.unique(y)) < 2:
            self.const = float(y[0]) if len(y) else self.p0
            return self
        self.clf = LogisticRegression(max_iter=2000, random_state=self.seed)
        self.clf.fit(self.scaler.transform(X), y)
        return self

    def _edge_features(self, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
        zu = self.Z[us]
        zv = self.Z[vs]
        deg = np.log1p(self.feats.degree_features(us, vs))
        return np.hstack([zu, zv, zu * zv, deg])

    def predict_proba(self, pairs) -> np.ndarray:
        us, vs = self._check_pairs(pairs)
        if len(us) == 0:
            return np.zeros(0)
        if self.clf is None:
            return np.full(len(us), self.const, dtype=np.float64)
        return self.clf.predict_proba(self.scaler.transform(self._edge_features(us, vs)))[:, 1]
