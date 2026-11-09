"""The six guarantees, one test each. Other test files cover them in more depth."""

import numpy as np
import pytest

from annlab import KeywordIndex, MismatchedDataError, evaluate_recall

from .conftest import build, clustered
from .test_bm25 import test_bm25_matches_hand_computed_fixture as _bm25_fixture
from .test_segments import test_crash_mid_merge_leaves_previous_manifest_valid as _crash


def test_1_bm25_matches_fixture():
    _bm25_fixture()


def test_2_no_deleted_item_is_ever_returned(data, tmp_path):
    X, Q = data
    rng = np.random.default_rng(1)
    for kind in ("flat", "hnsw", "ivfpq"):
        index = build(kind, X)
        gone = set(rng.choice(len(X), size=600, replace=False).tolist())
        for i in gone:
            index.delete(i)
        for j, x in enumerate(clustered(100, seed=5)):  # updates of deleted ids
            if j in gone:
                index.add(j, x, {"bucket": 0})
                gone.discard(j)
        for step in ("churned", "rebuilt"):
            for q in Q:
                for f in (None, {"bucket": range(10)}):
                    for mode in ("post", "traversal", "adaptive"):
                        kw = {} if kind == "flat" else {"mode": mode}
                        assert not {i for i, _ in index.search(q, 100, filter=f, **kw)} & gone, (kind, step)
            if kind != "flat":
                index.rebuild()
    text = KeywordIndex(tmp_path)
    for i in range(50):
        text.add(i, "same words here")
    text.flush()
    for i in range(0, 50, 2):
        text.delete(i)
    text.flush()
    text.merge()
    assert all(i % 2 for i, _ in KeywordIndex(tmp_path).search("words", 100))


def test_3_filtered_search_returns_only_matching(data):
    X, Q = data
    for kind in ("flat", "hnsw", "ivfpq"):
        index = build(kind, X)
        for buckets in (range(1), range(10), range(50)):
            for mode in ("post", "traversal", "adaptive"):
                kw = {} if kind == "flat" else {"mode": mode}
                for q in Q[:10]:
                    assert all(i % 100 in buckets for i, _ in index.search(q, 20, filter={"bucket": buckets}, **kw))


@pytest.mark.parametrize("point", ["merge:after_segment", "manifest:before_rename"])
def test_4_crash_mid_merge_leaves_previous_manifest_valid(tmp_path, point):
    _crash(tmp_path, point)


def test_5_deterministic_for_fixed_seed(data):
    X, Q = data
    for kind in ("hnsw", "ivfpq"):
        a, b = build(kind, X, seed=3), build(kind, X, seed=3)
        assert [a.search(q, 10) for q in Q] == [b.search(q, 10) for q in Q]
    from annlab.experiments import run_workload

    spec = {"name": "det", "experiment": "efsearch_sweep", "seed": 4,
            "dataset": {"name": "synthetic", "n_base": 300, "n_queries": 10, "dim": 8},
            "index": {"type": "hnsw", "M": 6, "ef_construction": 32}, "k": 5, "ef_search": [8, 32]}
    r1, r2 = run_workload(spec), run_workload(spec)
    strip = lambda r: [{k: v for k, v in row.items() if "latency" not in k and "time" not in k} for row in r["rows"]]
    assert strip(r1) == strip(r2)


def test_6_recall_is_always_against_exact_search_on_same_data(data):
    X, Q = data
    index, oracle = build("hnsw", X), build("flat", X)
    assert evaluate_recall(index, oracle, Q, 10)["recall"] > 0.9
    index.add(-1, X[0])
    with pytest.raises(MismatchedDataError):
        evaluate_recall(index, oracle, Q, 10)
    oracle.add(-1, X[0] + 1e-3)  # same ids, different vector is still different data
    with pytest.raises(MismatchedDataError):
        evaluate_recall(index, oracle, Q, 10)
