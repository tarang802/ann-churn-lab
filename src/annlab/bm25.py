"""Okapi BM25 scoring.

    score(D, Q) = sum over distinct terms t in Q of
                  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |D| / avgdl))

    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

This is the Lucene form of idf, which stays positive for very common terms.
N, df and avgdl are computed over live (non-deleted) documents only.
"""

from __future__ import annotations

import numpy as np


def idf(n_docs: int, df: int) -> float:
    return float(np.log1p((n_docs - df + 0.5) / (df + 0.5)))


def term_scores(tf: np.ndarray, doc_len: np.ndarray, avgdl: float, idf_t: float, k1: float, b: float) -> np.ndarray:
    tf = np.asarray(tf, dtype=np.float64)
    norm = 1.0 - b + b * (np.asarray(doc_len, dtype=np.float64) / avgdl)
    return idf_t * tf * (k1 + 1.0) / (tf + k1 * norm)
