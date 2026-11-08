import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from annlab import KeywordIndex
from annlab.keyword import CRASH_ENV, MANIFEST
from annlab.varint import decode_postings, decode_uvarints, encode_postings, encode_uvarints

SRC = str(Path(__file__).resolve().parents[1] / "src")

WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split()


def corpus(n, seed=0):
    rng = np.random.default_rng(seed)
    return {i: " ".join(rng.choice(WORDS, size=rng.integers(3, 12))) for i in range(n)}


def same(a, b):
    return [i for i, _ in a] == [i for i, _ in b] and np.allclose([s for _, s in a], [s for _, s in b])


def fill(index, docs, flush_every=None):
    for n, (i, t) in enumerate(docs.items(), 1):
        index.add(i, t, {"parity": i % 2})
        if flush_every and n % flush_every == 0:
            index.flush()
    index.flush()


def test_varint_roundtrip():
    values = [0, 1, 127, 128, 300, 2**31, 2**40]
    decoded, end = decode_uvarints(encode_uvarints(values), len(values))
    assert decoded == values and end == len(encode_uvarints(values))
    ords = np.array([0, 3, 4, 1000, 70000], dtype=np.int32)
    tfs = np.array([1, 2, 1, 9, 1], dtype=np.int32)
    o, t = decode_postings(encode_postings(ords, tfs), len(ords))
    assert o.tolist() == ords.tolist() and t.tolist() == tfs.tolist()
    with pytest.raises(ValueError):
        encode_postings(np.array([3, 3]), np.array([1, 1]))


def test_segments_flush_merge_and_reopen_give_same_results(tmp_path):
    docs = corpus(300)
    memory = KeywordIndex(flush_every=None)
    fill(memory, docs)
    disk = KeywordIndex(tmp_path, flush_every=None)
    fill(disk, docs, flush_every=70)
    assert disk.stats()["n_segments"] == 5
    for q in ["alpha", "beta gamma", "kappa mu zeta"]:
        expected = memory.search(q, 20)
        assert same(disk.search(q, 20), expected)
        disk.merge()
        assert disk.stats()["n_segments"] == 1
        assert same(disk.search(q, 20), expected)
        assert same(KeywordIndex(tmp_path).search(q, 20), expected)


def test_deleted_document_never_returned_across_flush_merge_reopen(tmp_path):
    docs = corpus(200)
    index = KeywordIndex(tmp_path, flush_every=None)
    fill(index, docs, flush_every=50)
    gone = set(range(0, 200, 3))
    for i in gone:
        index.delete(i)

    def check(ix):
        for w in WORDS:
            returned = {i for i, _ in ix.search(w, 200)}
            assert not returned & gone

    check(index)  # deletes pending in memory
    index.flush()
    check(index)
    check(KeywordIndex(tmp_path))  # tombstones persisted
    index.merge()
    check(index)
    check(KeywordIndex(tmp_path))
    assert len(KeywordIndex(tmp_path)) == 200 - len(gone)


def test_update_is_delete_plus_insert(tmp_path):
    index = KeywordIndex(tmp_path)
    index.add("x", "alpha beta")
    index.flush()
    index.add("x", "gamma")
    index.flush()
    assert index.search("alpha", 5) == []
    assert [i for i, _ in index.search("gamma", 5)] == ["x"]
    assert len(index) == 1


def test_filter_returns_only_matching(tmp_path):
    index = KeywordIndex(tmp_path, flush_every=None)
    fill(index, corpus(100), flush_every=30)
    for w in WORDS:
        assert all(i % 2 == 1 for i, _ in index.search(w, 100, filter={"parity": 1}))
        assert all(i % 2 == 0 for i, _ in index.search(w, 100, filter=lambda a: a["parity"] == 0))


def test_snapshot_is_isolated_from_later_writes(tmp_path):
    index = KeywordIndex(tmp_path, flush_every=None)
    fill(index, corpus(100), flush_every=25)
    snap = index.snapshot()
    before = snap.search("alpha", 100)
    for i in range(0, 100, 2):
        index.delete(i)
    index.add(1000, "alpha alpha alpha")
    index.merge()
    assert snap.search("alpha", 100) == before
    assert index.search("alpha", 100) != before


def test_readers_during_merge_always_see_a_consistent_index(tmp_path):
    index = KeywordIndex(tmp_path, flush_every=None)
    fill(index, corpus(400), flush_every=40)
    expected = {i for i, _ in index.search("alpha", 1000)}
    errors = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            got = {i for i, _ in index.search("alpha", 1000)}
            if got != expected:
                errors.append(got ^ expected)

    threads = [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    for _ in range(3):
        index.merge()
        index.add(9999, "zzz")  # touches no "alpha" results
        index.flush()
    stop.set()
    for t in threads:
        t.join()
    assert not errors


def test_compressed_postings_are_smaller_and_equivalent(tmp_path):
    docs = corpus(500, seed=3)
    raw = KeywordIndex(tmp_path / "raw", compress=False, flush_every=None)
    packed = KeywordIndex(tmp_path / "packed", compress=True, flush_every=None)
    fill(raw, docs)
    fill(packed, docs)
    assert packed.stats()["postings_bytes"] < raw.stats()["postings_bytes"]
    assert same(packed.search("alpha beta", 50), raw.search("alpha beta", 50))


CRASH_SCRIPT = """
import sys
from annlab import KeywordIndex
index = KeywordIndex(sys.argv[1], flush_every=None)
index.merge()
"""


@pytest.mark.parametrize("point", ["merge:after_segment", "manifest:before_rename"])
def test_crash_mid_merge_leaves_previous_manifest_valid(tmp_path, point):
    index = KeywordIndex(tmp_path, flush_every=None)
    fill(index, corpus(60), flush_every=20)
    for i in range(0, 60, 2):  # committed deletes, so the merge has work to do
        index.delete(i)
    index.flush()
    manifest_before = (tmp_path / MANIFEST).read_text()
    expected = {w: index.search(w, 100) for w in WORDS}

    env = {**os.environ, CRASH_ENV: point, "PYTHONPATH": SRC}
    proc = subprocess.run([sys.executable, "-c", CRASH_SCRIPT, str(tmp_path)], env=env)
    assert proc.returncode == 70, "the child should have died at the crash point"
    assert (tmp_path / MANIFEST).read_text() == manifest_before

    reopened = KeywordIndex(tmp_path)
    for w in WORDS:
        assert same(reopened.search(w, 100), expected[w])
    live = {s["name"] for s in json.loads(manifest_before)["segments"]}
    on_disk = {p.name for p in tmp_path.iterdir() if p.is_dir()}
    assert on_disk == live, "unreferenced files from the interrupted merge are cleaned up"
    reopened.merge()  # and the index keeps working
    assert reopened.stats()["n_segments"] == 1


def test_crash_after_manifest_rename_keeps_new_state(tmp_path):
    index = KeywordIndex(tmp_path, flush_every=None)
    fill(index, corpus(60), flush_every=20)
    for i in range(0, 60, 2):
        index.delete(i)
    index.flush()
    env = {**os.environ, CRASH_ENV: "merge:after_manifest", "PYTHONPATH": SRC}
    proc = subprocess.run([sys.executable, "-c", CRASH_SCRIPT, str(tmp_path)], env=env)
    assert proc.returncode == 70
    reopened = KeywordIndex(tmp_path)
    assert reopened.stats()["n_segments"] == 1
    assert len(reopened) == 30
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 1
