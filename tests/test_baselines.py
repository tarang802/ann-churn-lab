"""Checks against hnswlib and pgvector. Skipped when they are not available."""

import os

import pytest

from annlab import evaluate_recall
from annlab.experiments import make_index

from .conftest import build, clustered

pytestmark = pytest.mark.baseline


def _pg_available() -> bool:
    try:
        import psycopg

        dsn = os.environ.get("ANNLAB_PG_DSN", "postgresql://postgres:postgres@localhost:5432/postgres")
        psycopg.connect(dsn, connect_timeout=2).close()
        return True
    except Exception:
        return False


def _load(index, X):
    index.add_batch(list(range(len(X))), X, [{"bucket": i % 100} for i in range(len(X))])
    return index


def test_recall_vs_efsearch_curve_tracks_hnswlib():
    pytest.importorskip("hnswlib")
    X, Q = clustered(3000, dim=24, seed=21), clustered(100, dim=24, seed=22)
    ours = build("hnsw", X, metric="cosine", M=12, ef_construction=100)
    theirs = _load(make_index({"type": "hnswlib", "M": 12, "ef_construction": 100}, 24, "cosine", 0), X)
    oracle = build("flat", X, metric="cosine")
    for ef in (10, 20, 40, 80, 160):
        a = evaluate_recall(ours, oracle, Q, 10, search_kwargs={"ef_search": ef})["recall"]
        b = evaluate_recall(theirs, oracle, Q, 10, search_kwargs={"ef_search": ef})["recall"]
        assert abs(a - b) <= 0.05, f"ef={ef}: ours {a:.3f} vs hnswlib {b:.3f}"


def test_hnswlib_adapter_deletes_and_filters():
    pytest.importorskip("hnswlib")
    X, Q = clustered(500, seed=3), clustered(10, seed=4)
    ix = _load(make_index({"type": "hnswlib", "M": 8, "ef_construction": 50}, X.shape[1], "l2", 0), X)
    for i in range(0, 500, 2):
        ix.delete(i)
    for q in Q:
        assert all(i % 2 for i, _ in ix.search(q, 20))
        assert all(i % 100 < 10 and i % 2 for i, _ in ix.search(q, 20, filter={"bucket": range(10)}))
    ix.rebuild()
    assert len(ix) == 250 and all(i % 2 for i, _ in ix.search(Q[0], 20))


@pytest.mark.skipif(not _pg_available(), reason="no PostgreSQL with pgvector at ANNLAB_PG_DSN")
def test_pgvector_adapter_matches_oracle_at_high_ef():
    X, Q = clustered(1000, seed=5), clustered(20, seed=6)
    ix = _load(make_index({"type": "pgvector", "M": 8, "ef_construction": 64, "table": "annlab_test"},
                          X.shape[1], "l2", 0), X)
    oracle = build("flat", X)
    assert evaluate_recall(ix, oracle, Q, 10, search_kwargs={"ef_search": 200})["recall"] > 0.95
    ix.delete(0)
    oracle.delete(0)
    r = evaluate_recall(ix, oracle, Q, 10, filter={"bucket": range(10)}, search_kwargs={"ef_search": 200})
    assert r["invalid_results"] == 0
    ix.conn.close()
