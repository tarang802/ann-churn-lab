"""Recall against the exact oracle, ranking metrics and bootstrap intervals."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Hashable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from . import distances
from .filters import Filter

# Two distances closer than this (relative to the k-th) are treated as a tie when deciding whether an
# approximate result is as good as the k-th exact neighbour.
TIE_EPS = 1e-5


class MismatchedDataError(RuntimeError):
    """Raised when an index and the oracle do not hold the same live data."""


def recall_at_k(
    returned: Sequence[Hashable],
    exact: Sequence[tuple[Hashable, float]],
    true_distance,
) -> float:
    """Fraction of the exact top-k matched by ``returned``.

    A returned id counts as a hit when its true distance is no worse than the
    k-th exact distance, so ties among equidistant items (duplicate vectors) do
    not penalise an index for picking a different but equally close item.
    ``true_distance(id)`` gives the exact distance, or ``None`` if the id is not
    a valid answer (deleted, or not matching the filter).
    """
    if not exact:
        return 1.0
    kth = exact[-1][1]
    tolerance = TIE_EPS * max(1.0, abs(kth))
    hits = 0
    seen = set()
    for id in returned[: len(exact)]:
        if id in seen:
            continue
        seen.add(id)
        d = true_distance(id)
        if d is not None and d <= kth + tolerance:
            hits += 1
    return min(hits, len(exact)) / len(exact)


def filter_key(filter: Filter) -> str | None:
    """Stable cache key for a filter, or ``None`` if it cannot be cached."""
    if filter is None:
        return "none"
    if callable(filter):
        return None
    def norm(v):
        if isinstance(v, (list, set, frozenset, tuple, range)):
            return sorted(map(repr, v))
        return repr(v)
    return json.dumps({k: norm(v) for k, v in sorted(filter.items())})


class GroundTruth:
    """Exact top-k per query, computed once by the oracle and cached on disk.

    The cache key covers the oracle's live data fingerprint, the queries, k, the
    metric and the filter, so a cached answer is only ever reused for the same
    data.
    """

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._memory: dict[str, list] = {}
        self.hits = 0
        self.misses = 0

    def get(self, oracle, queries: np.ndarray, k: int, filter: Filter = None) -> list:
        fkey = filter_key(filter)
        if fkey is None:
            self.misses += 1
            return oracle.search_batch(queries, k, filter)
        h = hashlib.sha256()
        h.update(oracle.store.fingerprint().encode())
        h.update(np.ascontiguousarray(queries, dtype=np.float32).tobytes())
        h.update(f"{k}|{oracle.metric}|{fkey}".encode())
        key = h.hexdigest()
        if key in self._memory:
            self.hits += 1
            return self._memory[key]
        path = self.cache_dir / f"gt_{key[:24]}.json" if self.cache_dir else None
        if path is not None and path.exists():
            self.hits += 1
            result = [[(i, d) for i, d in row] for row in json.loads(path.read_text())]
            self._memory[key] = result
            return result
        self.misses += 1
        result = oracle.search_batch(queries, k, filter)
        self._memory[key] = result
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps([[(_dump_id(i), d) for i, d in row] for row in result]))
            tmp.replace(path)
        return result


def _dump_id(id):
    return id if isinstance(id, (int, str)) else repr(id)



def evaluate_recall(
    index,
    oracle,
    queries: np.ndarray,
    k: int,
    filter: Filter = None,
    ground_truth: GroundTruth | None = None,
    search_kwargs: Mapping | None = None,
) -> dict:
    """Recall@k of ``index`` against ``oracle`` on the same live data.

    Raises :class:`MismatchedDataError` if the index and oracle disagree on
    what is live, so a recall figure can never be computed against stale or
    different ground truth.
    """
    if index.store.fingerprint() != oracle.store.fingerprint():
        raise MismatchedDataError("index and oracle hold different live data")
    gt = (ground_truth or GroundTruth()).get(oracle, queries, k, filter)
    search_kwargs = dict(search_kwargs or {})
    allowed = oracle.store.allowed_mask(filter)
    store = oracle.store

    recalls, latencies, violations = [], [], 0
    for q, exact in zip(queries, gt):
        t0 = time.perf_counter()
        result = index.search(q, k, filter=filter, **search_kwargs)
        latencies.append(time.perf_counter() - t0)
        qp = distances.prepare(q, store.metric)

        def true_distance(id, qp=qp):
            o = store.ordinal_of.get(id)
            if o is None or not allowed[o]:
                return None
            return float(distances.to_many(qp, store.vectors[o : o + 1], store.metric)[0])

        ids = [i for i, _ in result]
        violations += sum(1 for i in ids if true_distance(i) is None)
        recalls.append(recall_at_k(ids, exact, true_distance))
    recalls = np.asarray(recalls)
    lat = np.asarray(latencies) * 1000.0
    lo, hi = bootstrap_ci(recalls)
    return {
        "recall": float(recalls.mean()) if recalls.size else float("nan"),
        "recall_ci95": [lo, hi],
        "latency_ms_p50": float(np.percentile(lat, 50)) if lat.size else float("nan"),
        "latency_ms_p95": float(np.percentile(lat, 95)) if lat.size else float("nan"),
        "invalid_results": int(violations),
        "n_queries": int(recalls.size),
        "per_query_recall": recalls.tolist(),
    }


def bootstrap_ci(values: Iterable[float], n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap interval for the mean over queries."""
    x = np.asarray(list(values), dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def ndcg_at_k(ranked: Sequence[Hashable], relevance: Mapping[Hashable, float], k: int = 10) -> float:
    gains = [relevance.get(d, 0.0) for d in ranked[:k]]
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def label_recall_at_k(ranked: Sequence[Hashable], relevance: Mapping[Hashable, float], k: int = 100) -> float:
    relevant = {d for d, g in relevance.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)
