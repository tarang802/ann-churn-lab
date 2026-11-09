"""Hierarchical Navigable Small World graph (Malkov & Yashunin, 2018).

Insertion follows Algorithm 1 of the paper with neighbour selection by the
heuristic of Algorithm 4 (no candidate extension, pruned connections dropped,
which is also what hnswlib does). Deletes are tombstones: a deleted node keeps
its edges and still routes searches, but it is never returned.

Filtered search has three modes:

``post``
    Ordinary search with ``ef`` candidates, then drop the ones that do not
    match. Cheap, but can return fewer than ``k`` items when the filter is
    selective.
``traversal``
    Non-matching nodes are never expanded while walking layer 0. The walk can
    be cut off from the matching region, which is the failure being measured.
``adaptive``
    Estimates the filter's selectivity ``s`` from the attribute index. If a
    brute-force scan over the matching items is cheaper than the expected graph
    work (``count <= ef/s * M0``) it scans them exactly; otherwise it walks the
    graph through every node, collecting only matching ones, with ``ef`` scaled
    up to ``ef/s``.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np

from . import distances
from .base import VectorStore
from .filters import Filter

FILTER_MODES = ("post", "traversal", "adaptive")


class HNSW:
    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 0,
        filter_mode: str = "adaptive",
    ) -> None:
        if M < 2:
            raise ValueError("M must be at least 2")
        if filter_mode not in FILTER_MODES:
            raise ValueError(f"filter_mode must be one of {FILTER_MODES}")
        self.M = int(M)
        self.M0 = 2 * self.M
        self.mL = 1.0 / math.log(self.M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.seed = int(seed)
        self.filter_mode = filter_mode
        self._reset(dim, metric)

    def _reset(self, dim: int, metric: str) -> None:
        self.store = VectorStore(dim, metric)
        self._rng = np.random.default_rng(self.seed)
        self.levels: list[int] = []
        self.links: list[list[list[int]]] = []  # links[node][level] -> neighbour ordinals
        self.entry = -1
        self.max_level = -1
        self.n_distance = 0  # distance computations, cumulative

    @property
    def metric(self) -> str:
        return self.store.metric

    def __len__(self) -> int:
        return self.store.n_live

    def __contains__(self, id: Hashable) -> bool:
        return id in self.store.ordinal_of

    # -- distances -------------------------------------------------------
    def _dist(self, q: np.ndarray, nodes) -> np.ndarray:
        self.n_distance += len(nodes)
        return distances.to_many(q, self.store._vectors[nodes], self.metric)

    # -- core search on one layer ---------------------------------------
    def _search_layer(self, q, entry_points, ef, level, accept=None, expand=None):
        """Best-first search of one layer.

        ``entry_points`` is a list of ``(distance, node)``. ``accept`` (a bool
        mask) limits which nodes may enter the result set; ``expand`` limits
        which nodes may be visited at all. Returns up to ``ef`` accepted
        ``(distance, node)`` pairs sorted by distance.
        """
        links = self.links
        visited = {n for _, n in entry_points}
        candidates = list(entry_points)
        heapq.heapify(candidates)
        results: list[tuple[float, int]] = []  # max-heap via (-d, -node)
        for d, n in entry_points:
            if accept is None or accept[n]:
                heapq.heappush(results, (-d, -n))
                if len(results) > ef:
                    heapq.heappop(results)
        bound = -results[0][0] if results else math.inf
        while candidates:
            d, c = heapq.heappop(candidates)
            if d > bound and len(results) >= ef:
                break
            if level >= len(links[c]):
                continue
            fresh = [e for e in links[c][level] if e not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            if expand is not None:
                fresh = [e for e in fresh if expand[e]]
                if not fresh:
                    continue
            ds = self._dist(q, fresh)
            for e, de in zip(fresh, ds.tolist()):
                if len(results) < ef or de < bound:
                    heapq.heappush(candidates, (de, e))
                    if accept is None or accept[e]:
                        heapq.heappush(results, (-de, -e))
                        if len(results) > ef:
                            heapq.heappop(results)
                        bound = -results[0][0]
        self._last_visited = len(visited)
        return sorted((-d, -n) for d, n in results)

    def _select_neighbours(self, candidates, m: int) -> list[int]:
        """Heuristic neighbour selection (paper, Algorithm 4).

        ``candidates`` are ``(distance to base, node)`` sorted ascending. A
        candidate is kept only if it is closer to the base than to every
        neighbour already kept, which spreads links across directions.
        """
        selected: list[int] = []
        for d, e in candidates:
            if len(selected) >= m:
                break
            if selected:
                to_selected = self._dist(self.store._vectors[e], selected)
                if np.any(to_selected < d):
                    continue
            selected.append(e)
        return selected

    # -- mutation --------------------------------------------------------
    def add(self, id: Hashable, vector, attrs: Mapping[str, Any] | None = None) -> None:
        """Insert ``vector`` under ``id``. An existing ``id`` is updated (delete + insert)."""
        self._link(self.store.append(id, vector, attrs))

    def _draw_level(self) -> int:
        """Random level with P(level >= l) = M**-l, as in the paper."""
        return int(-math.log(1.0 - self._rng.random()) * self.mL)

    def _link(self, node: int) -> None:
        level = self._draw_level()
        self.levels.append(level)
        self.links.append([[] for _ in range(level + 1)])
        if self.entry < 0:
            self.entry, self.max_level = node, level
            return
        q = self.store._vectors[node]
        ep = [(float(self._dist(q, [self.entry])[0]), self.entry)]
        for lc in range(self.max_level, level, -1):
            ep = self._search_layer(q, ep, 1, lc)
        for lc in range(min(level, self.max_level), -1, -1):
            W = self._search_layer(q, ep, self.ef_construction, lc)
            neighbours = self._select_neighbours(W, self.M)
            self.links[node][lc] = neighbours
            m_max = self.M0 if lc == 0 else self.M
            for e in neighbours:
                el = self.links[e][lc]
                el.append(node)
                if len(el) > m_max:
                    ds = self._dist(self.store._vectors[e], el)
                    ranked = sorted(zip(ds.tolist(), el))
                    self.links[e][lc] = self._select_neighbours(ranked, m_max)
            ep = W
        if level > self.max_level:
            self.entry, self.max_level = node, level

    def delete(self, id: Hashable) -> bool:
        """Tombstone ``id``. Its node keeps routing searches but is never returned."""
        return self.store.delete(id)

    def rebuild(self) -> None:
        """Rebuild the graph from live items only, dropping every tombstone."""
        items = [(i, v.copy(), dict(a)) for i, v, a in self.store.live_items()]
        self._reset(self.store.dim, self.store.metric)
        for i, v, a in items:
            self._link(self.store.append(i, v, a, prepared=True))

    # -- search ----------------------------------------------------------
    def search(
        self,
        query,
        k: int,
        filter: Filter = None,
        ef_search: int | None = None,
        mode: str | None = None,
    ) -> list[tuple[Hashable, float]]:
        mode = mode or self.filter_mode
        if mode not in FILTER_MODES:
            raise ValueError(f"mode must be one of {FILTER_MODES}")
        if k <= 0 or self.store.n_live == 0:
            return []
        q = distances.prepare(query, self.metric)
        ef = max(ef_search or self.ef_search, k)
        store = self.store
        live = ~store.deleted if store.n_deleted else None
        match = store.attrs.mask(filter, store.n)

        if match is not None and mode == "adaptive":
            allowed = match if live is None else (match & live)
            count = int(allowed.sum())
            if count == 0:
                return []
            selectivity = count / store.n_live
            ef_eff = min(store.n, int(math.ceil(ef / selectivity)))
            if count <= ef_eff * self.M0:
                self.n_distance += count
                return store.exact_among(q, k, np.flatnonzero(allowed))
            return self._search(q, k, ef_eff, accept=allowed)

        if match is None or mode == "post":
            hits = self._search_layers(q, ef, accept=live)
            if match is not None:
                hits = [(d, n) for d, n in hits if match[n]]
            return [(store.ids[n], d) for d, n in hits[:k]]

        # traversal: never step onto a node that fails the filter
        allowed = match if live is None else (match & live)
        return self._search(q, k, ef, accept=allowed, expand=match)

    def _search(self, q, k, ef, accept=None, expand=None):
        hits = self._search_layers(q, ef, accept=accept, expand=expand)
        return [(self.store.ids[n], d) for d, n in hits[:k]]

    def _search_layers(self, q, ef, accept=None, expand=None):
        ep = [(float(self._dist(q, [self.entry])[0]), self.entry)]
        for lc in range(self.max_level, 0, -1):
            ep = self._search_layer(q, ep, 1, lc)
        return self._search_layer(q, ep, ef, 0, accept=accept, expand=expand)

    # -- introspection ---------------------------------------------------
    def stats(self) -> dict:
        s = self.store
        edges = sum(len(l) for node in self.links for l in node)
        return {
            "type": "hnsw",
            "metric": s.metric,
            "dim": s.dim,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "n_nodes": s.n,
            "n_live": s.n_live,
            "n_deleted": s.n_deleted,
            "tombstone_fraction": s.n_deleted / s.n if s.n else 0.0,
            "max_level": self.max_level,
            "edges": edges,
            "index_bytes": int(s.n * s.dim * 4 + edges * 4),
        }
