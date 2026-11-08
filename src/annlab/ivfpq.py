"""Inverted file index with product quantization (Jegou, Douze & Schmid, 2011).

A k-means coarse quantizer splits the space into ``nlist`` cells. Each vector
is stored in its cell as a PQ code of its residual from the cell centroid: the
residual is cut into ``m`` sub-vectors and each is replaced by the index of its
nearest sub-codebook centroid (``2**nbits`` per sub-space). A query visits the
``nprobe`` nearest cells and scores codes with a lookup table of query-to-
centroid sub-distances. Optional rescoring takes ``k * rescore`` candidates by
PQ distance and re-ranks them with the original vectors.

Vectors added before :meth:`train` are buffered and encoded when training runs
(explicitly, or lazily on the first search).
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np

from . import distances
from .base import VectorStore
from .filters import Filter


def kmeans(X: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> np.ndarray:
    """Lloyd's k-means with k-means++ seeding. Returns ``(k', d)`` centroids.

    ``k'`` is ``min(k, number of distinct rows)``: asking for more clusters than
    there are distinct points would only create empty or duplicate centroids.
    """
    X = np.asarray(X, dtype=np.float32)
    n_distinct = len(np.unique(X, axis=0)) if len(X) <= 50_000 else len(X)
    k = max(1, min(k, n_distinct))
    rng = np.random.default_rng(seed)
    centroids = np.empty((k, X.shape[1]), dtype=np.float32)
    centroids[0] = X[rng.integers(len(X))]
    closest = distances.pairwise(X, centroids[:1], "l2")[:, 0]
    for i in range(1, k):
        total = closest.sum()
        if total <= 0:
            centroids[i] = X[rng.integers(len(X))]
        else:
            centroids[i] = X[rng.choice(len(X), p=closest / total)]
        closest = np.minimum(closest, distances.pairwise(X, centroids[i : i + 1], "l2")[:, 0])
    for _ in range(iters):
        D = distances.pairwise(X, centroids, "l2")
        assign = D.argmin(axis=1)
        counts = np.bincount(assign, minlength=k)
        sums = np.stack([np.bincount(assign, weights=X[:, j], minlength=k) for j in range(X.shape[1])], axis=1)
        new = centroids.copy()
        nonempty = counts > 0
        new[nonempty] = sums[nonempty] / counts[nonempty, None]
        empty = np.flatnonzero(~nonempty)
        if empty.size:  # reseed empty clusters on the worst-served points
            far = np.argsort(-D[np.arange(len(X)), assign], kind="stable")[: empty.size]
            new[empty] = X[far]
        if np.allclose(new, centroids):
            centroids = new
            break
        centroids = new
    return centroids


class ProductQuantizer:
    def __init__(self, dim: int, m: int, nbits: int = 8, seed: int = 0) -> None:
        if not 1 <= m <= dim:
            raise ValueError("m must be between 1 and the vector dimension")
        if not 1 <= nbits <= 8:
            raise ValueError("nbits must be between 1 and 8")
        self.dim, self.m, self.nbits, self.seed = dim, m, nbits, seed
        self.ksub = 2**nbits
        # Sub-spaces may be uneven when m does not divide dim.
        self.slices = [(int(s[0]), int(s[-1]) + 1) for s in np.array_split(np.arange(dim), m)]
        self.codebooks: list[np.ndarray] = []

    def train(self, X: np.ndarray) -> None:
        self.codebooks = [
            kmeans(X[:, a:b], self.ksub, seed=self.seed + j) for j, (a, b) in enumerate(self.slices)
        ]
        # Padded (m, ksub, width) tensor so a lookup table is one broadcast op.
        # Padding is zero in both codebook and query, so it adds nothing; rows of
        # undersized codebooks are marked so their distance becomes inf.
        width = max(b - a for a, b in self.slices)
        self._padded = np.zeros((self.m, self.ksub, width), dtype=np.float32)
        self._missing = np.ones((self.m, self.ksub), dtype=bool)
        for j, ((a, b), cb) in enumerate(zip(self.slices, self.codebooks)):
            self._padded[j, : len(cb), : b - a] = cb
            self._missing[j, : len(cb)] = False
        self._width = width

    def encode(self, X: np.ndarray) -> np.ndarray:
        codes = np.empty((len(X), self.m), dtype=np.uint8)
        for j, (a, b) in enumerate(self.slices):
            codes[:, j] = distances.pairwise(X[:, a:b], self.codebooks[j], "l2").argmin(axis=1)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        out = np.empty((len(codes), self.dim), dtype=np.float32)
        for j, (a, b) in enumerate(self.slices):
            out[:, a:b] = self.codebooks[j][codes[:, j]]
        return out

    def lookup_table(self, residual: np.ndarray) -> np.ndarray:
        """``(m, ksub)`` squared distances from each query sub-vector to each centroid.

        Rows are padded with ``inf`` when a sub-codebook has fewer than ``ksub``
        centroids (too little training data).
        """
        r = np.zeros((self.m, self._width), dtype=np.float32)
        for j, (a, b) in enumerate(self.slices):
            r[j, : b - a] = residual[a:b]
        diff = self._padded - r[:, None, :]
        lut = np.einsum("jkw,jkw->jk", diff, diff)
        lut[self._missing] = np.inf
        return lut

    @property
    def code_bytes(self) -> int:
        return math.ceil(self.m * self.nbits / 8)


class IVFPQ:
    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        nlist: int = 64,
        m: int = 8,
        nbits: int = 8,
        nprobe: int = 8,
        rescore: int = 0,
        seed: int = 0,
        keep_vectors: bool = True,
    ) -> None:
        self.store = VectorStore(dim, metric)
        self.nlist, self.nprobe, self.rescore, self.seed = int(nlist), int(nprobe), int(rescore), int(seed)
        self.keep_vectors = keep_vectors
        self.pq = ProductQuantizer(dim, m, nbits, seed)
        self.centroids: np.ndarray | None = None
        self._list_of: list[int] = []  # ordinal -> cell
        self._codes = np.zeros((0, m), dtype=np.uint8)  # ordinal -> code
        self._cells: list[list[int]] = []  # cell -> ordinals
        self._cell_arrays: list[tuple[np.ndarray, np.ndarray]] | None = None
        self.n_distance = 0

    @property
    def metric(self) -> str:
        return self.store.metric

    @property
    def trained(self) -> bool:
        return self.centroids is not None

    def __len__(self) -> int:
        return self.store.n_live

    def __contains__(self, id: Hashable) -> bool:
        return id in self.store.ordinal_of

    # Cosine is ranked as l2 on unit vectors: |a-b|^2 = 2 - 2cos, so the
    # reported cosine distance is half the l2 distance.
    def _scale(self) -> float:
        return 0.5 if self.metric == "cosine" else 1.0

    def train(self, X=None) -> None:
        """Train the coarse quantizer and codebooks on ``X`` (default: stored vectors)."""
        if X is None:
            X = self.store.vectors[self.store.live_ordinals()]
        X = distances.prepare_many(X, self.metric)
        if len(X) == 0:
            raise ValueError("cannot train on zero vectors")
        self.centroids = kmeans(X, self.nlist, seed=self.seed)
        assign = distances.pairwise(X, self.centroids, "l2").argmin(axis=1)
        self.pq.train(X - self.centroids[assign])
        self._cells = [[] for _ in range(len(self.centroids))]
        self._list_of = []
        self._codes = np.zeros((0, self.pq.m), dtype=np.uint8)
        self._encode_range(0, self.store.n)

    def _encode_range(self, start: int, stop: int) -> None:
        if stop <= start:
            return
        V = self.store.vectors[start:stop]
        assign = distances.pairwise(V, self.centroids, "l2").argmin(axis=1)
        codes = self.pq.encode(V - self.centroids[assign])
        if stop > len(self._codes):
            grown = np.zeros((max(stop, 2 * len(self._codes)), self.pq.m), dtype=np.uint8)
            grown[: len(self._codes)] = self._codes
            self._codes = grown
        self._codes[start:stop] = codes
        for offset, cell in enumerate(assign.tolist()):
            self._list_of.append(cell)
            self._cells[cell].append(start + offset)
        self._cell_arrays = None

    def add(self, id: Hashable, vector, attrs: Mapping[str, Any] | None = None) -> None:
        ordinal = self.store.append(id, vector, attrs)
        if self.trained:
            self._encode_range(ordinal, ordinal + 1)

    def delete(self, id: Hashable) -> bool:
        return self.store.delete(id)

    def rebuild(self) -> None:
        """Re-encode live items only, keeping the trained quantizers."""
        items = [(i, v.copy(), dict(a)) for i, v, a in self.store.live_items()]
        centroids, pq = self.centroids, self.pq
        self.__init__(self.store.dim, self.metric, self.nlist, self.pq.m, self.pq.nbits,
                      self.nprobe, self.rescore, self.seed, self.keep_vectors)
        for i, v, a in items:
            self.store.append(i, v, a, prepared=True)
        if centroids is not None:
            self.centroids, self.pq = centroids, pq
            self._cells = [[] for _ in range(len(centroids))]
            self._encode_range(0, self.store.n)

    def _arrays(self):
        if self._cell_arrays is None:
            self._cell_arrays = [
                (np.asarray(c, dtype=np.int64), self._codes[c] if c else self._codes[:0]) for c in self._cells
            ]
        return self._cell_arrays

    def search(
        self,
        query,
        k: int,
        filter: Filter = None,
        nprobe: int | None = None,
        rescore: int | None = None,
        mode: str = "traversal",
    ) -> list[tuple[Hashable, float]]:
        """Approximate top-k.

        With a filter, ``mode="traversal"`` scores only matching codes inside the
        probed cells; ``"post"`` scores every code and filters the top
        candidates afterwards; ``"adaptive"`` scans matching items exactly when
        there are few of them and otherwise widens ``nprobe`` by ``1/s``.
        """
        if k <= 0 or self.store.n_live == 0:
            return []
        if not self.trained:
            self.train()
        q = distances.prepare(query, self.metric)
        nprobe = max(1, nprobe or self.nprobe)
        rescore = self.rescore if rescore is None else rescore
        store = self.store
        live = ~store.deleted
        match = store.attrs.mask(filter, store.n)
        allowed = live if match is None else (match & live)

        if match is not None and mode == "adaptive":
            count = int(allowed.sum())
            selectivity = count / store.n_live
            if count == 0:
                return []
            avg_cell = store.n / len(self.centroids)
            if count <= nprobe * avg_cell / selectivity * 0.25 and self.keep_vectors:
                self.n_distance += count
                return store.exact_among(q, k, np.flatnonzero(allowed))
            nprobe = int(math.ceil(nprobe / selectivity))

        accept = live if (match is not None and mode == "post") else allowed
        cd = distances.to_many(q, self.centroids, "l2")
        probe = np.argsort(cd, kind="stable")[: min(nprobe, len(cd))]
        want = k * rescore if rescore else k
        ords, dists = [], []
        arrays = self._arrays()
        for cell in probe.tolist():
            ordinals, codes = arrays[cell]
            if ordinals.size == 0:
                continue
            keep = accept[ordinals]
            if not keep.all():
                ordinals, codes = ordinals[keep], codes[keep]
                if ordinals.size == 0:
                    continue
            lut = self.pq.lookup_table(q - self.centroids[cell])
            d = lut[np.arange(self.pq.m), codes].sum(axis=1)
            self.n_distance += ordinals.size
            ords.append(ordinals)
            dists.append(d)
        if not ords:
            return []
        ords = np.concatenate(ords)
        dists = np.concatenate(dists)
        n_take = min(want, ords.size)
        top = np.argpartition(dists, n_take - 1)[:n_take] if n_take < ords.size else np.arange(ords.size)
        top = top[np.lexsort((ords[top], dists[top]))]
        cand, cand_d = ords[top], dists[top]
        if match is not None and mode == "post":
            keep = match[cand]
            cand, cand_d = cand[keep], cand_d[keep]
        if rescore and self.keep_vectors and cand.size:
            exact = distances.to_many(q, store._vectors[cand], self.metric)
            self.n_distance += cand.size
            order = np.lexsort((cand, exact))[:k]
            return [(store.ids[cand[i]], float(exact[i])) for i in order]
        scale = self._scale()
        return [(store.ids[o], float(d) * scale) for o, d in zip(cand[:k].tolist(), cand_d[:k].tolist())]

    def stats(self) -> dict:
        s = self.store
        code_bytes = s.n * self.pq.code_bytes
        id_bytes = s.n * 8
        codebook_bytes = sum(cb.nbytes for cb in self.pq.codebooks)
        centroid_bytes = self.centroids.nbytes if self.centroids is not None else 0
        return {
            "type": "ivfpq",
            "metric": s.metric,
            "dim": s.dim,
            "nlist": len(self.centroids) if self.centroids is not None else self.nlist,
            "nprobe": self.nprobe,
            "m": self.pq.m,
            "nbits": self.pq.nbits,
            "code_bytes_per_vector": self.pq.code_bytes,
            "rescore": self.rescore,
            "n_live": s.n_live,
            "n_deleted": s.n_deleted,
            "index_bytes": int(code_bytes + id_bytes + codebook_bytes + centroid_bytes),
            "raw_vector_bytes": int(s.n * s.dim * 4) if self.keep_vectors else 0,
        }
