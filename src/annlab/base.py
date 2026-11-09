"""Shared storage for vector indexes: id mapping, vectors, attributes, tombstones."""

from __future__ import annotations

import hashlib
from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np

from . import distances
from .filters import AttrStore, Filter


class VectorStore:
    """Append-only vector storage addressed by dense internal ordinals.

    External ids map to the ordinal of their current version. Deleting marks the
    ordinal as a tombstone; the slot is never reused, so an update is a delete
    followed by an insert that gets a fresh ordinal.
    """

    def __init__(self, dim: int, metric: str = "l2", capacity: int = 1024) -> None:
        self.dim = int(dim)
        self.metric = distances.check_metric(metric)
        self._vectors = np.zeros((max(capacity, 1), self.dim), dtype=np.float32)
        self._deleted = np.zeros(max(capacity, 1), dtype=bool)
        self.n = 0
        self.ids: list[Hashable] = []
        self.ordinal_of: dict[Hashable, int] = {}
        self.attrs = AttrStore()
        self.n_deleted = 0

    # -- storage ---------------------------------------------------------
    @property
    def vectors(self) -> np.ndarray:
        return self._vectors[: self.n]

    @property
    def deleted(self) -> np.ndarray:
        return self._deleted[: self.n]

    def _grow(self) -> None:
        cap = self._vectors.shape[0] * 2
        vectors = np.zeros((cap, self.dim), dtype=np.float32)
        vectors[: self.n] = self._vectors[: self.n]
        deleted = np.zeros(cap, dtype=bool)
        deleted[: self.n] = self._deleted[: self.n]
        self._vectors, self._deleted = vectors, deleted

    def append(self, id: Hashable, vector, attrs: Mapping[str, Any] | None, prepared: bool = False) -> int:
        """Store a vector and return its ordinal. Replaces any live version of ``id``.

        ``prepared=True`` stores the vector as given. Rebuilds use it so that
        re-normalising an already unit-length vector cannot change its bits.
        """
        v = np.asarray(vector, dtype=np.float32).reshape(-1) if prepared else distances.prepare(vector, self.metric)
        if v.shape[0] != self.dim:
            raise ValueError(f"vector has dimension {v.shape[0]}, index expects {self.dim}")
        if id in self.ordinal_of:
            self.delete(id)
        if self.n == self._vectors.shape[0]:
            self._grow()
        ordinal = self.n
        self._vectors[ordinal] = v
        self.n += 1
        self.ids.append(id)
        self.attrs.append(attrs)
        self.ordinal_of[id] = ordinal
        return ordinal

    def delete(self, id: Hashable) -> bool:
        ordinal = self.ordinal_of.pop(id, None)
        if ordinal is None:
            return False
        self._deleted[ordinal] = True
        self.n_deleted += 1
        return True

    # -- queries ---------------------------------------------------------
    @property
    def n_live(self) -> int:
        return self.n - self.n_deleted

    def live_ordinals(self) -> np.ndarray:
        return np.flatnonzero(~self.deleted)

    def allowed_mask(self, filter: Filter) -> np.ndarray:
        """Mask of ordinals that are live and match ``filter``."""
        mask = self.attrs.mask(filter, self.n)
        live = ~self.deleted
        return live if mask is None else (mask & live)

    def live_items(self):
        """Yield ``(id, vector, attrs)`` for every live item in insertion order."""
        for ordinal in self.live_ordinals():
            yield self.ids[ordinal], self._vectors[ordinal], self.attrs.get(int(ordinal))

    def fingerprint(self) -> str:
        """Identity of the live data: a digest of sorted live ids, vectors and attributes.

        Attributes are part of the data: the same vectors with different
        attributes give different answers to a filtered query.
        """
        h = hashlib.sha256()
        for id in sorted(self.ordinal_of, key=repr):
            ordinal = self.ordinal_of[id]
            h.update(repr(id).encode())
            h.update(self._vectors[ordinal].tobytes())
            h.update(repr(sorted(self.attrs.get(ordinal).items(), key=repr)).encode())
        return h.hexdigest()

    def exact(self, query: np.ndarray, k: int, filter: Filter = None) -> list[tuple[Hashable, float]]:
        """Brute-force top-k over live items matching ``filter``."""
        candidates = np.flatnonzero(self.allowed_mask(filter))
        return self.exact_among(query, k, candidates)

    def exact_among(self, query: np.ndarray, k: int, candidates: np.ndarray) -> list[tuple[Hashable, float]]:
        if candidates.size == 0 or k <= 0:
            return []
        d = distances.to_many(query, self._vectors[candidates], self.metric)
        top = _top_k(d, candidates, k)
        return [(self.ids[o], float(d_)) for o, d_ in top]


def _top_k(d: np.ndarray, ordinals: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Top-k (ordinal, distance) pairs, ties broken by ordinal for determinism."""
    k = min(k, d.shape[0])
    if k < d.shape[0]:
        part = np.argpartition(d, k - 1)[:k]
    else:
        part = np.arange(d.shape[0])
    order = np.lexsort((ordinals[part], d[part]))
    return [(int(ordinals[part[i]]), float(d[part[i]])) for i in order]
