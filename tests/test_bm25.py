import math

import pytest

from annlab import KeywordIndex
from annlab.text import tokenize

DOCS = {
    "d1": "The cat sat",
    "d2": "the cat cat ran",
    "d3": "A dog ran",
}


def build(**kw):
    index = KeywordIndex(**kw)
    for id, text in DOCS.items():
        index.add(id, text)
    index.flush()
    return index


def test_bm25_matches_hand_computed_fixture():
    # N = 3 documents, lengths 3, 4, 3, so avgdl = 10/3. k1 = 1.2, b = 0.75.
    # Query "cat ran": both terms appear in two documents.
    #   idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6) = 0.4700036292
    # Length normalisation 1 - b + b * dl / avgdl:
    #   dl = 3 -> 0.25 + 0.75 * 0.9 = 0.925      dl = 4 -> 0.25 + 0.75 * 1.2 = 1.15
    # d1: cat tf=1 -> 2.2 / (1 + 1.2 * 0.925) = 2.2 / 2.11 = 1.0426540284
    #     score = 0.4700036292 * 1.0426540284 = 0.4900511774
    # d2: cat tf=2 -> 4.4 / (2 + 1.38) = 1.3017751479 -> 0.6118390413
    #     ran tf=1 -> 2.2 / (1 + 1.38) = 0.9243697479 -> 0.4344571388
    #     score = 1.0462961801
    # d3: ran tf=1, dl=3 -> same as d1 = 0.4900511774
    results = build(k1=1.2, b=0.75).search("cat ran", k=10)
    assert [id for id, _ in results] == ["d2", "d1", "d3"]  # d1/d3 tie, broken by index order
    scores = dict(results)
    assert scores["d2"] == pytest.approx(1.0462961801, abs=1e-9)
    assert scores["d1"] == pytest.approx(0.4900511774, abs=1e-9)
    assert scores["d3"] == pytest.approx(0.4900511774, abs=1e-9)


def test_idf_formula_is_lucene_form():
    assert math.isclose(math.log1p((3 - 2 + 0.5) / 2.5), math.log(1.6))


def test_repeated_query_terms_count_once():
    index = build()
    assert index.search("cat cat ran", 10) == index.search("cat ran", 10)


def test_empty_and_punctuation_queries_return_nothing():
    index = build()
    assert index.search("", 10) == []
    assert index.search("   ?!  ", 10) == []
    assert index.search("unknownterm", 10) == []


def test_unicode_normalisation():
    assert tokenize("Café") == tokenize("café") == ["café"]
    assert tokenize("ＦＵＬＬ width") == ["full", "width"]
    assert tokenize("STRASSE straße") == ["strasse", "strasse"]
    index = KeywordIndex()
    index.add(1, "Ｃａｆé society")
    index.flush()
    assert [i for i, _ in index.search("café", 5)] == [1]


def test_b_zero_ignores_length():
    index = KeywordIndex(b=0.0)
    index.add("short", "cat")
    index.add("long", "cat dog dog dog dog dog")
    index.flush()
    scores = dict(index.search("cat", 5))
    assert scores["short"] == pytest.approx(scores["long"])


def test_statistics_ignore_deleted_documents():
    index = build()
    index.delete("d3")
    index.flush()
    # Now N = 2, avgdl = 3.5, df(ran) = 1.
    idf_ran = math.log1p((2 - 1 + 0.5) / 1.5)
    norm = 0.25 + 0.75 * 4 / 3.5
    expected = idf_ran * 2.2 / (1 + 1.2 * norm)
    assert dict(index.search("ran", 5)) == {"d2": pytest.approx(expected)}
