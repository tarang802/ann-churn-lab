"""Deletes, updates and rebuilds on the vector indexes."""

import numpy as np
import pytest

from annlab import evaluate_recall

from .conftest import build, clustered


@pytest.mark.parametrize("kind", ["hnsw", "ivfpq"])
def test_half_deleted_then_reinserted(kind, data):
    X, Q = data
    index, oracle = build(kind, X), build("flat", X)
    rng = np.random.default_rng(0)
    victims = rng.choice(len(X), size=len(X) // 2, replace=False)
    fresh = clustered(len(victims), seed=11)
    for v in victims:
        index.delete(int(v))
        oracle.delete(int(v))
    for j, x in enumerate(fresh):
        index.add(50_000 + j, x, {"bucket": j % 100})
        oracle.add(50_000 + j, x, {"bucket": j % 100})
    deleted = set(victims.tolist())
    for q in Q:
        assert not {i for i, _ in index.search(q, 50)} & deleted
    churned = evaluate_recall(index, oracle, Q, 10)
    index.rebuild()
    rebuilt = evaluate_recall(index, oracle, Q, 10)
    assert churned["invalid_results"] == rebuilt["invalid_results"] == 0
    assert index.stats()["n_deleted"] == 0 and len(index) == len(oracle)


def test_update_moves_item(data):
    X, _ = data
    index = build("hnsw", X[:300])
    target = np.full(X.shape[1], 50.0, dtype=np.float32)
    index.add(7, target, {"bucket": 7})  # update: delete + insert
    assert index.search(target, 1)[0][0] == 7
    assert index.stats()["n_deleted"] == 1
    assert sum(1 for i, _ in index.search(X[7], 300) if i == 7) <= 1


def test_rebuild_is_deterministic(data):
    X, Q = data
    a, b = build("hnsw", X[:400]), build("hnsw", X[:400])
    for idx in (a, b):
        for i in range(0, 400, 3):
            idx.delete(i)
        idx.rebuild()
    assert [a.search(q, 10) for q in Q] == [b.search(q, 10) for q in Q]


@pytest.mark.parametrize("kind", ["hnsw", "ivfpq"])
def test_rebuild_keeps_cosine_vectors_bit_identical(kind, data):
    # Re-normalising stored unit vectors on rebuild would flip low bits and the
    # index would no longer hold the same data as the oracle.
    X, Q = data
    index, oracle = build(kind, X[:400], metric="cosine"), build("flat", X[:400], metric="cosine")
    for i in range(0, 400, 4):
        index.delete(i)
        oracle.delete(i)
    index.rebuild()
    assert index.store.fingerprint() == oracle.store.fingerprint()
    assert evaluate_recall(index, oracle, Q, 10)["invalid_results"] == 0
