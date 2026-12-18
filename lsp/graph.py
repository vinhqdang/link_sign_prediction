"""Sparse graph helpers for signed networks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def build_signed_adjacency(src: np.ndarray, dst: np.ndarray, sign: np.ndarray,
                           n_nodes: int) -> sp.csr_matrix:
    """Directed signed adjacency A (n x n, entries +1/-1, 0 elsewhere).

    If the same ordered pair occurs several times the LAST occurrence wins.
    Self-loops are ignored.
    """
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    sign = np.asarray(sign)
    keep = src != dst
    src, dst, sign = src[keep], dst[keep], sign[keep]
    if len(src):
        key = src * np.int64(n_nodes) + dst
        # last occurrence of each key: reverse, take first occurrence, map back
        _, first_rev = np.unique(key[::-1], return_index=True)
        idx = len(key) - 1 - first_rev
        src, dst, sign = src[idx], dst[idx], sign[idx]
    data = np.where(sign > 0, 1.0, -1.0)
    A = sp.csr_matrix((data, (src, dst)), shape=(n_nodes, n_nodes), dtype=np.float64)
    A.sort_indices()
    return A


def build_from_df(df: pd.DataFrame, n_nodes: int) -> sp.csr_matrix:
    return build_signed_adjacency(df["src"].to_numpy(), df["dst"].to_numpy(),
                                  df["sign"].to_numpy(), n_nodes)


def split_pos_neg(A: sp.spmatrix) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Binary positive and negative parts of a signed matrix (same shape)."""
    A = sp.csr_matrix(A)
    A_pos = A.copy()
    A_pos.data = (A_pos.data > 0).astype(np.float64)
    A_pos.eliminate_zeros()
    A_neg = A.copy()
    A_neg.data = (A_neg.data < 0).astype(np.float64)
    A_neg.eliminate_zeros()
    return A_pos.tocsr(), A_neg.tocsr()


def undirected_sign(A: sp.spmatrix) -> sp.csr_matrix:
    """S = sign(A + A^T): +1/-1 for undirected pairs, ties (0) removed."""
    S = sp.csr_matrix(A + sp.csr_matrix(A).T)
    S.data = np.sign(S.data)
    S.eliminate_zeros()
    return S.tocsr()


def undirected_binary(A: sp.spmatrix) -> sp.csr_matrix:
    """Unweighted undirected adjacency (1 if the pair is connected in either direction)."""
    U = sp.csr_matrix(abs(A) + abs(A).T)
    U.data = np.ones_like(U.data)
    U.eliminate_zeros()
    return U.tocsr()


def pair_values(M: sp.spmatrix, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
    """M[us[i], vs[i]] for every i, as a flat float array."""
    if len(us) == 0:
        return np.zeros(0)
    return np.asarray(sp.csr_matrix(M)[us, vs]).ravel().astype(np.float64)


def row_products_sum(X: sp.csr_matrix, Y: sp.csr_matrix, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
    """For each i: sum_w X[us[i], w] * Y[vs[i], w]  (= (X Y^T)[u, v])."""
    if len(us) == 0:
        return np.zeros(0)
    return np.asarray(X[us].multiply(Y[vs]).sum(axis=1)).ravel()


def factorize_nodes(*columns: pd.Series | np.ndarray) -> tuple[list[np.ndarray], int]:
    """Factorize several id columns jointly into a shared 0..n-1 integer index."""
    lengths = [len(c) for c in columns]
    codes, uniques = pd.factorize(pd.concat([pd.Series(c) for c in columns], ignore_index=True))
    out, start = [], 0
    for L in lengths:
        out.append(codes[start:start + L].astype(np.int64))
        start += L
    return out, len(uniques)
