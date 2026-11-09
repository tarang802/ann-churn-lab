import numpy as np
import pytest

from annlab import HNSW, IVFPQ, FlatIndex, GroundTruth, MismatchedDataError, evaluate_recall
from annlab.ivfpq import kmeans
from annlab.metrics import bootstrap_ci, recall_at_k

from .conftest import build, clustered


# -- oracle and recall -----------------------------------------------------
def test_oracle_matches_naive_sort(data):
    X, Q = data
    oracle = build("flat", X)
    for q in Q[:5]:
        d = ((X - q) ** 2).sum(axis=1)
        expected = np.argsort(d, kind="stable")[:10].tolist()
        assert [i for i, _ in oracle.search(q, 10)] == expected


def test_batch_oracle_equals_single_queries(data):
    X, Q = data
    oracle = build("flat", X, metric="cosine")
    batch = oracle.search_batch(Q, 10, filter={"bucket": range(30)})
    for q, row in zip(Q, batch):
        assert [i for i, _ in row] == [i for i, _ in oracle.search(q, 10, filter={"bucket": range(30)})]


def test_recall_counts_equidistant_duplicates_as_hits():
    exact = [("a", 0.0), ("b", 1.0)]
    dist = {"a": 0.0, "b": 1.0, "b_copy": 1.0, "far": 5.0}.get
    assert recall_at_k(["a", "b_copy"], exact, dist) == 1.0
    assert recall_at_k(["a", "far"], exact, dist) == 0.5
    assert recall_at_k(["a", "a"], exact, dist) == 0.5  # duplicates in output count once
    assert recall_at_k([], [], dist) == 1.0


def test_ground_truth_is_cached_and_keyed_by_data(tmp_path, data):
    X, Q = data
    oracle = build("flat", X[:300])
    gt = GroundTruth(tmp_path)
    first = gt.get(oracle, Q, 10)
    assert gt.get(oracle, Q, 10) == first and gt.hits == 1
    assert GroundTruth(tmp_path).get(oracle, Q, 10) == [[(i, pytest.approx(d)) for i, d in r] for r in first]
    oracle.delete(first[0][0][0])
    changed = gt.get(oracle, Q, 10)
    assert changed[0][0][0] != first[0][0][0], "a change in live data must not reuse cached truth"


def test_bootstrap_interval_is_deterministic_and_brackets_mean():
    values = np.linspace(0, 1, 50)
    assert bootstrap_ci(values) == bootstrap_ci(values)
    lo, hi = bootstrap_ci(values)
    assert lo < values.mean() < hi


# -- HNSW ------------------------------------------------------------------
def test_hnsw_recall_rises_with_ef(hnsw_and_oracle, data):
    index, oracle = hnsw_and_oracle
    _, Q = data
    recalls = [evaluate_recall(index, oracle, Q, 10, search_kwargs={"ef_search": ef})["recall"] for ef in (10, 40, 160)]
    assert recalls[0] <= recalls[1] <= recalls[2]
    assert recalls[2] > 0.97


def test_hnsw_respects_degree_bounds(hnsw_and_oracle):
    index, _ = hnsw_and_oracle
    for node in index.links:
        assert len(node[0]) <= index.M0
        assert all(len(level) <= index.M for level in node[1:])


def test_hnsw_cosine_metric(data):
    X, Q = data
    index, oracle = build("hnsw", X, metric="cosine"), build("flat", X, metric="cosine")
    assert evaluate_recall(index, oracle, Q, 10, search_kwargs={"ef_search": 100})["recall"] > 0.95


@pytest.mark.parametrize("mode", ["post", "traversal", "adaptive"])
def test_hnsw_filter_modes_return_only_matching(hnsw_and_oracle, data, mode):
    index, _ = hnsw_and_oracle
    _, Q = data
    for buckets in (range(1), range(10), range(50)):
        for q in Q[:10]:
            for id, _ in index.search(q, 10, filter={"bucket": buckets}, mode=mode):
                assert id % 100 in buckets


def test_adaptive_filter_beats_post_filter_when_selective(hnsw_and_oracle, data):
    index, oracle = hnsw_and_oracle
    _, Q = data
    f = {"bucket": range(2)}
    post = evaluate_recall(index, oracle, Q, 10, f, search_kwargs={"mode": "post"})["recall"]
    adaptive = evaluate_recall(index, oracle, Q, 10, f, search_kwargs={"mode": "adaptive"})["recall"]
    assert adaptive == 1.0 and post < 0.5


def test_hnsw_tiny_and_empty_index():
    index = HNSW(4)
    assert index.search(np.zeros(4), 5) == []
    index.add("only", [1, 0, 0, 0])
    assert index.search(np.zeros(4), 5) == [("only", 1.0)]
    index.delete("only")
    assert index.search(np.zeros(4), 5) == []


def test_hnsw_duplicate_vectors():
    v = np.ones(8, dtype=np.float32)
    index, oracle = HNSW(8, M=4, ef_construction=16), FlatIndex(8)
    for i in range(200):
        index.add(i, v if i < 150 else v * (i - 148))
        oracle.add(i, v if i < 150 else v * (i - 148))
    q = v[None, :]
    r = evaluate_recall(index, oracle, q, 10)
    assert r["recall"] == 1.0 and r["invalid_results"] == 0


def test_hnsw_new_documents_from_another_region(data):
    X, Q = data
    index, oracle = build("hnsw", X), build("flat", X)
    shifted = clustered(200, seed=9) + 40.0
    for i, x in enumerate(shifted):
        index.add(10_000 + i, x, {"bucket": 0})
        oracle.add(10_000 + i, x, {"bucket": 0})
    r_new = evaluate_recall(index, oracle, shifted[:20] + 0.1, 10, search_kwargs={"ef_search": 64})
    r_old = evaluate_recall(index, oracle, Q, 10, search_kwargs={"ef_search": 64})
    assert r_new["invalid_results"] == r_old["invalid_results"] == 0
    assert r_new["recall"] > 0.8 and r_old["recall"] > 0.9


# -- IVF-PQ ----------------------------------------------------------------
def test_kmeans_caps_clusters_at_distinct_points():
    X = np.repeat(np.eye(3, dtype=np.float32), 5, axis=0)
    assert kmeans(X, 10).shape == (3, 3)


def test_ivfpq_rescoring_improves_recall(data):
    X, Q = data
    index, oracle = build("ivfpq", X, m=2), build("flat", X)
    plain = evaluate_recall(index, oracle, Q, 10, search_kwargs={"rescore": 0, "nprobe": 16})["recall"]
    rescored = evaluate_recall(index, oracle, Q, 10, search_kwargs={"rescore": 8, "nprobe": 16})["recall"]
    assert rescored > plain and rescored > 0.95


def test_ivfpq_more_probes_more_recall(data):
    X, Q = data
    index, oracle = build("ivfpq", X, m=8, rescore=4), build("flat", X)
    r = [evaluate_recall(index, oracle, Q, 10, search_kwargs={"nprobe": p})["recall"] for p in (1, 4, 16)]
    assert r[0] <= r[1] <= r[2]


def test_ivfpq_trained_on_too_little_data(data):
    X, Q = data
    index = IVFPQ(X.shape[1], nlist=64, m=4, nbits=8, nprobe=8, rescore=4)
    index.train(X[:20])  # fewer points than lists and than codebook entries
    oracle = FlatIndex(X.shape[1])
    for i, x in enumerate(X):
        index.add(i, x)
        oracle.add(i, x)
    r = evaluate_recall(index, oracle, Q, 10)
    assert r["invalid_results"] == 0 and 0.0 <= r["recall"] <= 1.0
    assert index.stats()["nlist"] <= 20


def test_ivfpq_lazy_training_and_filters(data):
    X, Q = data
    index = IVFPQ(X.shape[1], nlist=8, m=4)
    for i, x in enumerate(X):
        index.add(i, x, {"bucket": i % 100})
    assert not index.trained
    for mode in ("post", "traversal", "adaptive"):
        res = index.search(Q[0], 10, filter={"bucket": range(5)}, mode=mode)
        assert index.trained and all(i % 100 < 5 for i, _ in res)


# -- shared behaviour ------------------------------------------------------
@pytest.mark.parametrize("kind", ["flat", "hnsw", "ivfpq"])
def test_index_interface_and_stats(kind, data):
    X, Q = data
    index = build(kind, X[:200])
    assert len(index) == 200 and 5 in index
    index.delete(5)
    assert 5 not in index and len(index) == 199
    stats = index.stats()
    assert stats["n_live"] == 199 and stats["n_deleted"] == 1
    assert len(index.search(Q[0], 500)) <= 199


def test_recall_refuses_mismatched_data(data):
    X, Q = data
    index, oracle = build("hnsw", X[:200]), build("flat", X[:200])
    index.delete(0)
    with pytest.raises(MismatchedDataError):
        evaluate_recall(index, oracle, Q, 10)


def test_ground_truth_cache_is_keyed_by_attributes(tmp_path, data):
    # Same ids and vectors, different attributes: a filtered query has a
    # different answer, so cached truth must not be reused.
    X, Q = data
    a = build("flat", X[:300], attrs=lambda i: {"bucket": i % 100})
    b = build("flat", X[:300], attrs=lambda i: {"bucket": (i + 1) % 100})
    gt = GroundTruth(tmp_path)
    f = {"bucket": 0}
    first = gt.get(a, Q, 5, f)
    second = gt.get(b, Q, 5, f)
    assert gt.misses == 2
    assert {i for i, _ in first[0]} <= {i for i in range(300) if i % 100 == 0}
    assert {i for i, _ in second[0]} <= {i for i in range(300) if (i + 1) % 100 == 0}
