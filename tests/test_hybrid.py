import pytest

from annlab import FlatIndex, HybridSearcher, KeywordIndex, reciprocal_rank_fusion


def test_rrf_scores():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["d"] == pytest.approx(1 / 62)
    assert list(dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]])))[0] == "b"


def test_rrf_ties_broken_by_first_seen():
    assert [i for i, _ in reciprocal_rank_fusion([["x", "y"], ["y", "x"]])] == ["x", "y"]


def test_hybrid_combines_both_retrievers():
    kw = KeywordIndex()
    vec = FlatIndex(2)
    docs = {"k_only": ("rare keyword", [10, 10]), "v_only": ("nothing", [1, 0]), "both": ("rare", [0.9, 0.1])}
    for i, (text, v) in docs.items():
        kw.add(i, text)
        vec.add(i, v)
    kw.flush()
    hybrid = HybridSearcher(kw, vec, embed=lambda q: [1, 0])
    ids = [i for i, _ in hybrid.search("rare", k=3)]
    assert ids[0] == "both" and set(ids) == set(docs)
