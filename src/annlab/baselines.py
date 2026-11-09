"""Adapters exposing hnswlib and pgvector through the library's index interface.

They exist only as comparison baselines on identical data. Each adapter keeps
a :class:`VectorStore` mirror of what it holds so recall can be checked against
the exact oracle the same way as for the from-scratch indexes.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np

from . import distances
from .base import VectorStore
from .filters import Filter


class HnswlibIndex:
    def __init__(self, dim: int, metric: str = "l2", M: int = 16, ef_construction: int = 200,
                 ef_search: int = 50, seed: int = 0, capacity: int = 1024, **_: Any) -> None:
        import hnswlib

        self.store = VectorStore(dim, metric)
        self.params = dict(M=M, ef_construction=ef_construction, seed=seed)
        self.ef_search = ef_search
        self._index = hnswlib.Index(space="l2" if metric == "l2" else "cosine", dim=dim)
        self._index.init_index(max_elements=capacity, M=M, ef_construction=ef_construction, random_seed=seed)
        self._capacity = capacity

    @property
    def metric(self) -> str:
        return self.store.metric

    def __len__(self) -> int:
        return self.store.n_live

    def add(self, id: Hashable, vector, attrs: Mapping[str, Any] | None = None) -> None:
        old = self.store.ordinal_of.get(id)
        if old is not None:
            self._index.mark_deleted(old)
        ordinal = self.store.append(id, vector, attrs)
        if ordinal >= self._capacity:
            self._capacity *= 2
            self._index.resize_index(self._capacity)
        self._index.add_items(self.store.vectors[ordinal : ordinal + 1], np.array([ordinal]))

    def add_batch(self, ids, vectors, attrs, prepared: bool = False) -> None:
        start = self.store.n
        for i, v, a in zip(ids, vectors, attrs):
            self.store.append(i, v, a, prepared=prepared)
        if self.store.n > self._capacity:
            self._capacity = max(self.store.n, 2 * self._capacity)
            self._index.resize_index(self._capacity)
        self._index.add_items(self.store.vectors[start:], np.arange(start, self.store.n), num_threads=1)

    def delete(self, id: Hashable) -> bool:
        ordinal = self.store.ordinal_of.get(id)
        if ordinal is None:
            return False
        self._index.mark_deleted(ordinal)
        return self.store.delete(id)

    def rebuild(self) -> None:
        items = [(i, v.copy(), dict(a)) for i, v, a in self.store.live_items()]
        self.__init__(self.store.dim, self.metric, ef_search=self.ef_search,
                      capacity=max(1024, len(items)), **self.params)
        if items:
            ids, vecs, attrs = zip(*items)
            self.add_batch(ids, np.stack(vecs), attrs, prepared=True)

    def search(self, query, k: int, filter: Filter = None, ef_search: int | None = None, **_: Any):
        if self.store.n_live == 0:
            return []
        q = distances.prepare(query, self.metric)[None, :]
        self._index.set_ef(max(ef_search or self.ef_search, k))
        allowed = self.store.allowed_mask(filter) if filter is not None else None
        n_ok = self.store.n_live if allowed is None else int(allowed.sum())
        kk = min(k, n_ok)
        if kk == 0:
            return []
        fn = (lambda label: bool(allowed[label])) if allowed is not None else None
        try:
            labels, dists = self._index.knn_query(q, k=kk, filter=fn, num_threads=1)
        except RuntimeError:  # hnswlib raises when it finds fewer than k
            return []
        return [(self.store.ids[int(l)], float(d)) for l, d in zip(labels[0], dists[0])]

    def stats(self) -> dict:
        return {"type": "hnswlib", **self.params, "n_live": self.store.n_live, "n_deleted": self.store.n_deleted}


def read_hnswlib_graph(path) -> tuple[list[list[list[int]]], int, int]:
    """Read the graph out of an index saved by ``hnswlib.Index.save_index``.

    Returns ``(links, entry_point, max_level)`` with ``links[node][level]`` in
    hnswlib's internal ids, which equal labels when items were added in order
    with labels ``0..n-1``. Used to check this library's HNSW against hnswlib
    edge by edge.
    """
    b = open(path, "rb").read()
    pos = 0

    def take(fmt):
        nonlocal pos
        (v,) = struct.unpack_from(fmt, b, pos)
        pos += struct.calcsize(fmt)
        return v

    take("<Q")  # offsetLevel0
    take("<Q")  # max_elements
    n, size_per_element, label_offset = take("<Q"), take("<Q"), take("<Q")
    take("<Q")  # offsetData
    max_level, entry = take("<i"), take("<I")
    max_m = take("<Q")
    take("<Q"), take("<Q"), take("<d"), take("<Q")  # maxM0, M, mult, ef_construction
    base = pos
    links = []
    for i in range(n):
        p = base + i * size_per_element
        if struct.unpack_from("<Q", b, p + label_offset)[0] != i:
            raise ValueError("internal ids differ from labels; add items in order with labels 0..n-1")
        count = struct.unpack_from("<I", b, p)[0] & 0xFFFF
        links.append([list(struct.unpack_from(f"<{count}I", b, p + 4))])
    pos = base + n * size_per_element
    per_level = max_m * 4 + 4
    for i in range(n):
        size = take("<I")
        for level in range(size // per_level):
            p = pos + level * per_level
            count = struct.unpack_from("<I", b, p)[0] & 0xFFFF
            links[i].append(list(struct.unpack_from(f"<{count}I", b, p + 4)))
        pos += size
    return links, entry, max_level


class PgvectorIndex:
    """pgvector HNSW index in PostgreSQL. Supports ``{"bucket": values}`` filters.

    Connection string from ``ANNLAB_PG_DSN`` (default
    ``postgresql://postgres:postgres@localhost:5432/postgres``).
    """

    def __init__(self, dim: int, metric: str = "l2", M: int = 16, ef_construction: int = 200,
                 ef_search: int = 50, iterative_scan: str | None = None, table: str = "annlab_items",
                 dsn: str | None = None, **_: Any) -> None:
        import psycopg

        self.store = VectorStore(dim, metric)
        self.M, self.ef_construction, self.ef_search = M, ef_construction, ef_search
        self.iterative_scan = iterative_scan
        self.table = table
        self.dsn = dsn or os.environ.get("ANNLAB_PG_DSN", "postgresql://postgres:postgres@localhost:5432/postgres")
        self.conn = psycopg.connect(self.dsn, autocommit=True)
        self.op = "<->" if metric == "l2" else "<=>"
        self.opclass = "vector_l2_ops" if metric == "l2" else "vector_cosine_ops"
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"DROP TABLE IF EXISTS {table}")
            cur.execute(f"CREATE TABLE {table} (ord bigint PRIMARY KEY, bucket int, embedding vector({dim}))")
        self._indexed = False

    @property
    def metric(self) -> str:
        return self.store.metric

    def __len__(self) -> int:
        return self.store.n_live

    @staticmethod
    def _lit(v: np.ndarray) -> str:
        return "[" + ",".join(f"{x:.7g}" for x in v.tolist()) + "]"

    def create_index(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(f"CREATE INDEX ON {self.table} USING hnsw (embedding {self.opclass}) "
                        f"WITH (m = {self.M}, ef_construction = {self.ef_construction})")
            cur.execute(f"ANALYZE {self.table}")
        self._indexed = True

    def add_batch(self, ids, vectors, attrs) -> None:
        start = self.store.n
        for i, v, a in zip(ids, vectors, attrs):
            self.store.append(i, v, a)
        with self.conn.cursor() as cur:
            with cur.copy(f"COPY {self.table} (ord, bucket, embedding) FROM STDIN") as cp:
                for o in range(start, self.store.n):
                    a = self.store.attrs.get(o)
                    cp.write_row((o, a.get("bucket"), self._lit(self.store.vectors[o])))
        if not self._indexed:
            self.create_index()

    def add(self, id: Hashable, vector, attrs: Mapping[str, Any] | None = None) -> None:
        old = self.store.ordinal_of.get(id)
        if old is not None:
            self.delete(id)
        o = self.store.append(id, vector, attrs)
        with self.conn.cursor() as cur:
            cur.execute(f"INSERT INTO {self.table} (ord, bucket, embedding) VALUES (%s, %s, %s)",
                        (o, (attrs or {}).get("bucket"), self._lit(self.store.vectors[o])))

    def delete(self, id: Hashable) -> bool:
        o = self.store.ordinal_of.get(id)
        if o is None:
            return False
        with self.conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table} WHERE ord = %s", (o,))
        return self.store.delete(id)

    def rebuild(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(f"VACUUM {self.table}")
            cur.execute(f"REINDEX TABLE {self.table}")

    def search(self, query, k: int, filter: Filter = None, ef_search: int | None = None, **_: Any):
        q = distances.prepare(query, self.metric)
        where, params = "", []
        if filter is not None:
            if callable(filter) or set(filter) != {"bucket"}:
                raise ValueError("the pgvector adapter supports only {'bucket': values} filters")
            values = filter["bucket"]
            values = list(values) if isinstance(values, (list, set, tuple, range, frozenset)) else [values]
            where, params = "WHERE bucket = ANY(%s)", [values]
        with self.conn.cursor() as cur:
            cur.execute(f"SET hnsw.ef_search = {int(max(ef_search or self.ef_search, k))}")
            if self.iterative_scan:
                cur.execute(f"SET hnsw.iterative_scan = {self.iterative_scan}")
            cur.execute(
                f"SELECT ord, embedding {self.op} %s::vector AS d FROM {self.table} {where} ORDER BY d LIMIT %s",
                [self._lit(q), *params, k],
            )
            rows = cur.fetchall()
        square = self.metric == "l2"  # <-> is Euclidean, the library reports squared
        return [(self.store.ids[o], float(d) ** 2 if square else float(d)) for o, d in rows]

    def stats(self) -> dict:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT pg_total_relation_size('{self.table}')")
            size = cur.fetchone()[0]
        return {"type": "pgvector", "M": self.M, "ef_construction": self.ef_construction,
                "n_live": self.store.n_live, "n_deleted": self.store.n_deleted, "index_bytes": int(size)}
