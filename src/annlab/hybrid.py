"""Hybrid search by reciprocal rank fusion (Cormack, Clarke & Buettcher, 2009)."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence

from .filters import Filter


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Hashable]], k: int = 60) -> list[tuple[Hashable, float]]:
    """Fuse ranked id lists: ``score(d) = sum over lists of 1 / (k + rank(d))``.

    Ranks start at 1. Ties are broken by the order in which ids were first seen,
    so the output is deterministic.
    """
    scores: dict[Hashable, float] = {}
    first_seen: dict[Hashable, int] = {}
    for ranking in rankings:
        for rank, id in enumerate(ranking, start=1):
            scores[id] = scores.get(id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(id, len(first_seen))
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


class HybridSearcher:
    """Runs a keyword index and a vector index on the same query and fuses them.

    ``embed`` turns query text into a vector for the vector index.
    """

    def __init__(self, keyword, vector, embed: Callable[[str], object], rrf_k: int = 60, depth: int = 100) -> None:
        self.keyword, self.vector, self.embed = keyword, vector, embed
        self.rrf_k, self.depth = rrf_k, depth

    def search(self, query: str, k: int = 10, filter: Filter = None, **vector_kwargs) -> list[tuple[Hashable, float]]:
        depth = max(self.depth, k)
        kw = [i for i, _ in self.keyword.search(query, depth, filter=filter)]
        vec = [i for i, _ in self.vector.search(self.embed(query), depth, filter=filter, **vector_kwargs)]
        return reciprocal_rank_fusion([kw, vec], self.rrf_k)[:k]
