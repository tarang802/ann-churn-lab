"""Distance functions shared by every vector index.

Two metrics are supported. ``l2`` is squared Euclidean distance. ``cosine`` is
``1 - cos(a, b)``; vectors are normalised once on insert so the distance is
``1 - a . b``. Smaller is always closer.
"""

from __future__ import annotations

import numpy as np

METRICS = ("l2", "cosine")


def check_metric(metric: str) -> str:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    return metric


def prepare(vector, metric: str) -> np.ndarray:
    """Return a float32 copy of ``vector`` ready for storage under ``metric``."""
    v = np.asarray(vector, dtype=np.float32).reshape(-1).copy()
    if metric == "cosine":
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v /= norm
    return v


def prepare_many(vectors, metric: str) -> np.ndarray:
    m = np.asarray(vectors, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError("expected a 2-D array of vectors")
    m = m.copy()
    if metric == "cosine":
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        m /= norms
    return m


def to_many(query: np.ndarray, matrix: np.ndarray, metric: str) -> np.ndarray:
    """Distances from one prepared query to each row of a prepared matrix."""
    if metric == "l2":
        diff = matrix - query
        return np.einsum("ij,ij->i", diff, diff)
    return 1.0 - matrix @ query


def pairwise(queries: np.ndarray, matrix: np.ndarray, metric: str) -> np.ndarray:
    """Distance matrix of shape (len(queries), len(matrix))."""
    if metric == "l2":
        q2 = np.einsum("ij,ij->i", queries, queries)[:, None]
        m2 = np.einsum("ij,ij->i", matrix, matrix)[None, :]
        d = q2 + m2 - 2.0 * (queries @ matrix.T)
        np.maximum(d, 0.0, out=d)
        return d
    return 1.0 - queries @ matrix.T
