"""Exact brute-force index. It is the oracle every recall figure is measured against."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np

from . import distances
from .base import VectorStore
from .filters import Filter


class FlatIndex:
    def __init__(self, dim: int, metric: str = "l2") -> None:
        self.store = VectorStore(dim, metric)

    @property
    def metric(self) -> str:
        return self.store.metric

    def add(self, id: Hashable, vector, attrs: Mapping[str, Any] | None = None) -> None:
        self.store.append(id, vector, attrs)

    def delete(self, id: Hashable) -> bool:
        return self.store.delete(id)

    def __contains__(self, id: Hashable) -> bool:
        return id in self.store.ordinal_of

    def __len__(self) -> int:
        return self.store.n_live

    def search(self, query, k: int, filter: Filter = None) -> list[tuple[Hashable, float]]:
        q = distances.prepare(query, self.metric)
        return self.store.exact(q, k, filter)

    def distance(self, query, id: Hashable) -> float:
        """True distance from ``query`` to the live item ``id``."""
        q = distances.prepare(query, self.metric)
        ordinal = self.store.ordinal_of[id]
        return float(distances.to_many(q, self.store.vectors[ordinal : ordinal + 1], self.metric)[0])

    def search_batch(self, queries, k: int, filter: Filter = None, block: int = 256):
        """Exact top-k for many queries; returns a list of ``[(id, distance), ...]``."""
        Q = distances.prepare_many(queries, self.metric)
        candidates = np.flatnonzero(self.store.allowed_mask(filter))
        if candidates.size == 0:
            return [[] for _ in range(len(Q))]
        M = self.store.vectors[candidates]
        kk = min(k, candidates.size)
        out = []
        for start in range(0, len(Q), block):
            D = distances.pairwise(Q[start : start + block], M, self.metric)
            for q, row in zip(Q[start : start + block], D):
                # The expanded-form distance matrix loses precision in float32,
                # so shortlist a margin and re-rank it with direct differences.
                take = min(kk + 32, row.shape[0])
                if take < row.shape[0]:
                    part = np.argpartition(row, take - 1)[:take]
                else:
                    part = np.arange(row.shape[0])
                exact = distances.to_many(q, M[part], self.metric)
                order = np.lexsort((candidates[part], exact))[:kk]
                out.append([(self.store.ids[candidates[part[i]]], float(exact[i])) for i in order])
        return out

    def stats(self) -> dict:
        s = self.store
        return {
            "type": "flat",
            "metric": s.metric,
            "dim": s.dim,
            "n_live": s.n_live,
            "n_deleted": s.n_deleted,
            "vector_bytes": int(s.n * s.dim * 4),
        }
