"""Checks against hnswlib and pgvector. Skipped when they are not available."""

import os

import numpy as np
import pytest

from annlab import HNSW, evaluate_recall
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


EFS = (10, 20, 40, 80, 160)


@pytest.fixture(scope="module")
def hnswlib_reference(tmp_path_factory):
    """An hnswlib index, its graph read back from disk, and the shared data."""
    pytest.importorskip("hnswlib")
    from annlab.baselines import read_hnswlib_graph

    X, Q = clustered(2000, dim=24, seed=21), clustered(100, dim=24, seed=22)
    lib = _load(make_index({"type": "hnswlib", "M": 12, "ef_construction": 100}, 24, "cosine", 1), X)
    path = tmp_path_factory.mktemp("hnswlib") / "index.bin"
    lib._index.save_index(str(path))
    return X, Q, lib, read_hnswlib_graph(path), build("flat", X, metric="cosine")


def _curve(index, oracle, Q):
    return np.array([evaluate_recall(index, oracle, Q, 10, search_kwargs={"ef_search": ef})["recall"] for ef in EFS])


def _empty_hnsw(X):
    ix = HNSW(24, "cosine", M=12, ef_construction=100)
    for i, x in enumerate(X):
        ix.store.append(i, x, {"bucket": i % 100})
    return ix


def test_search_on_hnswlib_graph_matches_hnswlib(hnswlib_reference):
    """Same graph in, same recall out: the layer search is the same algorithm."""
    X, Q, lib, (links, entry, max_level), oracle = hnswlib_reference
    ours = _empty_hnsw(X)
    ours.links, ours.levels = links, [len(l) - 1 for l in links]
    ours.entry, ours.max_level = entry, max_level
    np.testing.assert_allclose(_curve(ours, oracle, Q), _curve(lib, oracle, Q), atol=0.005)


def test_construction_matches_hnswlib_given_the_same_levels(hnswlib_reference):
    """With hnswlib's random levels, insertion produces nearly the same edges.

    Comparing recall curves of independent builds is not enough: which nodes
    draw high levels moves recall at efSearch=10 by about 0.03 (one standard
    deviation) between seeds for both libraries, so curves from a few seeds
    can differ by more than any real algorithmic difference.
    """
    X, Q, lib, (links, _, _), oracle = hnswlib_reference
    levels = iter([len(l) - 1 for l in links])
    ours = HNSW(24, "cosine", M=12, ef_construction=100)
    ours._draw_level = lambda: next(levels)
    for i, x in enumerate(X):
        ours.add(i, x, {"bucket": i % 100})
    overlap = np.mean([len(set(a[0]) & set(b[0])) / max(1, len(b[0])) for a, b in zip(ours.links, links)])
    assert overlap >= 0.98, f"only {overlap:.3f} of hnswlib's layer-0 edges reproduced"
    diff = np.abs(_curve(ours, oracle, Q) - _curve(lib, oracle, Q))
    assert diff.max() <= 0.04, dict(zip(EFS, diff.round(3)))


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
