"""Segment-based inverted index with BM25 ranking.

Layout of an index directory::

    manifest.json            live segments and their tombstone files
    seg_000001/
        meta.json            format, document count, postings encoding
        docs.json            external ids, document lengths, attributes
        terms.json           term -> [byte offset, byte length, document frequency]
        postings.bin         per term: document ordinals and term frequencies
        tomb_000003.bin      tombstone bitmap, one file per generation

Segments are immutable once written. A delete never edits a segment: it writes
a new tombstone file and a new manifest that points at it. A merge writes a new
segment containing the live documents of the old ones, then installs a new
manifest by atomic rename, so a crash at any point leaves the previous
manifest, and every segment it names, intact.

Readers work on a :class:`Snapshot`, an immutable list of loaded segments plus
their tombstones. Writers build new lists; they never change one a reader holds.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import bm25
from .filters import AttrStore, Filter
from .text import tokenize
from .varint import decode_postings, encode_postings

FORMAT_VERSION = 1
MANIFEST = "manifest.json"
CRASH_ENV = "ANNLAB_CRASH_AT"


def _crash_point(name: str) -> None:
    """Test hook: die abruptly (no cleanup, no flush) at a named point."""
    if os.environ.get(CRASH_ENV) == name:
        os._exit(70)


def _fsync_file(path: Path) -> None:
    with open(path, "rb+") as fh:
        fh.flush()
        os.fsync(fh.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # Windows cannot open directories; rename is still atomic there
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_durable(path: Path, data: bytes) -> None:
    with open(path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


class Segment:
    """An immutable batch of documents. Tombstones live beside it, not in it."""

    def __init__(self, name: str, ids: list, lengths: np.ndarray, attrs: list[dict],
                 postings: dict[str, tuple[np.ndarray, np.ndarray]], compressed: bool,
                 postings_bytes: int = 0) -> None:
        self.name = name
        self.ids = ids
        self.lengths = np.asarray(lengths, dtype=np.int32)
        self.attr_list = attrs
        self.attrs = AttrStore()
        for a in attrs:
            self.attrs.append(a)
        self.postings = postings
        self.compressed = compressed
        self.postings_bytes = postings_bytes

    @property
    def n_docs(self) -> int:
        return len(self.ids)

    @classmethod
    def from_documents(cls, name: str, docs: list[tuple[Hashable, list[str], dict]], compressed: bool) -> "Segment":
        index: dict[str, dict[int, int]] = {}
        for ordinal, (_, tokens, _) in enumerate(docs):
            for t in tokens:
                index.setdefault(t, {})
                index[t][ordinal] = index[t].get(ordinal, 0) + 1
        postings = {}
        for term in sorted(index):
            ords = np.fromiter(index[term].keys(), dtype=np.int32)
            tfs = np.fromiter(index[term].values(), dtype=np.int32)
            order = np.argsort(ords)
            postings[term] = (ords[order], tfs[order])
        return cls(
            name,
            [d[0] for d in docs],
            np.array([len(d[1]) for d in docs], dtype=np.int32),
            [dict(d[2]) for d in docs],
            postings,
            compressed,
        )

    # -- disk format -----------------------------------------------------
    def write(self, root: Path) -> None:
        d = root / self.name
        d.mkdir(parents=True, exist_ok=False)
        blob = bytearray()
        terms = {}
        for term, (ords, tfs) in self.postings.items():
            if self.compressed:
                chunk = encode_postings(ords, tfs)
            else:
                chunk = ords.astype("<u4").tobytes() + tfs.astype("<u4").tobytes()
            terms[term] = [len(blob), len(chunk), int(ords.size)]
            blob += chunk
        self.postings_bytes = len(blob)
        _write_durable(d / "postings.bin", bytes(blob))
        _write_durable(d / "terms.json", json.dumps(terms, ensure_ascii=False).encode())
        docs = {"ids": self.ids, "lengths": self.lengths.tolist(), "attrs": self.attr_list}
        _write_durable(d / "docs.json", json.dumps(docs, ensure_ascii=False).encode())
        meta = {"format": FORMAT_VERSION, "n_docs": self.n_docs, "compressed": self.compressed}
        _write_durable(d / "meta.json", json.dumps(meta).encode())
        _fsync_dir(d)

    @classmethod
    def read(cls, root: Path, name: str) -> "Segment":
        d = root / name
        meta = json.loads((d / "meta.json").read_text())
        if meta["format"] != FORMAT_VERSION:
            raise ValueError(f"segment {name} has unsupported format {meta['format']}")
        docs = json.loads((d / "docs.json").read_text(encoding="utf-8"))
        terms = json.loads((d / "terms.json").read_text(encoding="utf-8"))
        blob = (d / "postings.bin").read_bytes()
        postings = {}
        for term, (offset, length, df) in terms.items():
            chunk = blob[offset : offset + length]
            if meta["compressed"]:
                postings[term] = decode_postings(chunk, df)
            else:
                raw = np.frombuffer(chunk, dtype="<u4")
                postings[term] = (raw[:df].astype(np.int32), raw[df:].astype(np.int32))
        ids = [tuple(i) if isinstance(i, list) else i for i in docs["ids"]]
        return cls(name, ids, np.asarray(docs["lengths"]), docs["attrs"], postings, meta["compressed"], len(blob))


@dataclass(frozen=True)
class _Entry:
    segment: Segment
    deleted: np.ndarray  # read-only bool mask; replaced, never edited
    tomb_file: str | None


class Snapshot:
    """A frozen view of the index. Safe to search while the index changes."""

    def __init__(self, entries: tuple[_Entry, ...], k1: float, b: float) -> None:
        self.entries = entries
        self.k1, self.b = k1, b
        n_live = 0
        total_len = 0
        for e in entries:
            live = ~e.deleted
            n_live += int(live.sum())
            total_len += int(e.segment.lengths[live].sum())
        self.n_live = n_live
        self.avgdl = total_len / n_live if n_live else 0.0

    def ids(self) -> list:
        return [e.segment.ids[i] for e in self.entries for i in np.flatnonzero(~e.deleted)]

    def df(self, term: str) -> int:
        total = 0
        for e in self.entries:
            p = e.segment.postings.get(term)
            if p is not None:
                total += int((~e.deleted[p[0]]).sum())
        return total

    def search(self, query: str, k: int, filter: Filter = None) -> list[tuple[Hashable, float]]:
        terms = list(dict.fromkeys(tokenize(query)))  # distinct terms, query order
        if not terms or k <= 0 or self.n_live == 0:
            return []
        idfs = {t: bm25.idf(self.n_live, self.df(t)) for t in terms}
        hits: list[tuple[float, int, int]] = []  # (score, entry index, ordinal)
        for ei, e in enumerate(self.entries):
            seg = e.segment
            ok = ~e.deleted
            match = seg.attrs.mask(filter, seg.n_docs)
            if match is not None:
                ok = ok & match
            scores = np.zeros(seg.n_docs, dtype=np.float64)
            touched = np.zeros(seg.n_docs, dtype=bool)
            for t in terms:
                p = seg.postings.get(t)
                if p is None:
                    continue
                ords, tfs = p
                keep = ok[ords]
                ords, tfs = ords[keep], tfs[keep]
                scores[ords] += bm25.term_scores(tfs, seg.lengths[ords], self.avgdl, idfs[t], self.k1, self.b)
                touched[ords] = True
            for o in np.flatnonzero(touched):
                hits.append((-scores[o], ei, int(o)))
        hits.sort()
        return [(self.entries[ei].segment.ids[o], -s) for s, ei, o in hits[:k]]


class KeywordIndex:
    """BM25 keyword index over immutable segments.

    ``path=None`` keeps everything in memory (segments are still immutable and
    merges still swap the segment list atomically). Documents are buffered until
    :meth:`flush`, or automatically every ``flush_every`` documents.
    """

    def __init__(self, path: str | Path | None = None, k1: float = 1.2, b: float = 0.75,
                 compress: bool = True, flush_every: int | None = 1000) -> None:
        self.path = Path(path) if path is not None else None
        self.k1, self.b = k1, b
        self.compress = compress
        self.flush_every = flush_every
        self._lock = threading.RLock()
        self._entries: tuple[_Entry, ...] = ()
        self._buffer: list[tuple[Hashable, list[str], dict]] = []
        self._where: dict[Hashable, tuple[str, int]] = {}  # id -> (segment name or "", ordinal)
        self._dirty: set[str] = set()  # segments whose tombstones are not yet on disk
        self._generation = 0
        self._next_segment = 1
        if self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)
            self._open()

    # -- persistence -----------------------------------------------------
    def _open(self) -> None:
        manifest_path = self.path / MANIFEST
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text())
            self._generation = m["generation"]
            self._next_segment = m["next_segment"]
            if m.get("k1") is not None:
                self.k1, self.b = m["k1"], m["b"]
            entries = []
            for s in m["segments"]:
                seg = Segment.read(self.path, s["name"])
                deleted = np.zeros(seg.n_docs, dtype=bool)
                if s["tombstones"]:
                    bits = np.frombuffer((self.path / s["name"] / s["tombstones"]).read_bytes(), dtype=np.uint8)
                    deleted = np.unpackbits(bits)[: seg.n_docs].astype(bool)
                deleted.flags.writeable = False
                entries.append(_Entry(seg, deleted, s["tombstones"]))
            self._entries = tuple(entries)
            for e in self._entries:
                for o in np.flatnonzero(~e.deleted):
                    self._where[e.segment.ids[o]] = (e.segment.name, int(o))
        self._collect_garbage()

    def _collect_garbage(self) -> None:
        """Remove files no manifest refers to: leftovers of an interrupted write."""
        if self.path is None:
            return
        live = {e.segment.name: e.tomb_file for e in self._entries}
        for child in self.path.iterdir():
            if child.name == MANIFEST:
                continue
            if child.is_dir() and child.name.startswith("seg_"):
                if child.name not in live:
                    shutil.rmtree(child, ignore_errors=True)
                    continue
                for f in child.glob("tomb_*.bin"):
                    if f.name != live[child.name]:
                        f.unlink(missing_ok=True)
            elif child.suffix == ".tmp":
                child.unlink(missing_ok=True)

    def _write_manifest(self, entries: tuple[_Entry, ...]) -> None:
        self._generation += 1
        if self.path is None:
            return
        manifest = {
            "format": FORMAT_VERSION,
            "generation": self._generation,
            "next_segment": self._next_segment,
            "k1": self.k1,
            "b": self.b,
            "segments": [{"name": e.segment.name, "tombstones": e.tomb_file} for e in entries],
        }
        tmp = self.path / (MANIFEST + ".tmp")
        _write_durable(tmp, json.dumps(manifest, indent=1).encode())
        _crash_point("manifest:before_rename")
        os.replace(tmp, self.path / MANIFEST)
        _fsync_dir(self.path)

    def _persist_tombstones(self, entries: tuple[_Entry, ...]) -> tuple[_Entry, ...]:
        out = []
        for e in entries:
            if e.segment.name in self._dirty and self.path is not None:
                name = f"tomb_{self._generation + 1:06d}.bin"
                _write_durable(self.path / e.segment.name / name, np.packbits(e.deleted).tobytes())
                e = _Entry(e.segment, e.deleted, name)
            out.append(e)
        return tuple(out)

    def _new_segment_name(self) -> str:
        name = f"seg_{self._next_segment:06d}"
        self._next_segment += 1
        return name

    # -- writes ----------------------------------------------------------
    def add(self, id: Hashable, text: str, attrs: Mapping[str, Any] | None = None) -> None:
        """Index ``text`` under ``id``. An existing ``id`` is replaced (delete + insert)."""
        with self._lock:
            if id in self._where:
                self.delete(id)
            self._buffer.append((id, tokenize(text), dict(attrs or {})))
            self._where[id] = ("", len(self._buffer) - 1)
            if self.flush_every and len(self._buffer) >= self.flush_every:
                self.flush()

    def delete(self, id: Hashable) -> bool:
        with self._lock:
            loc = self._where.pop(id, None)
            if loc is None:
                return False
            seg_name, ordinal = loc
            if seg_name == "":
                self._buffer[ordinal] = None  # type: ignore[assignment]
                return True
            entries = list(self._entries)
            for i, e in enumerate(entries):
                if e.segment.name == seg_name:
                    deleted = e.deleted.copy()
                    deleted[ordinal] = True
                    deleted.flags.writeable = False
                    entries[i] = _Entry(e.segment, deleted, e.tomb_file)
                    break
            self._entries = tuple(entries)
            self._dirty.add(seg_name)
            return True

    def flush(self) -> None:
        """Write buffered documents as a new segment and persist pending deletes."""
        with self._lock:
            docs = [d for d in self._buffer if d is not None]
            entries = list(self._entries)
            if docs:
                seg = Segment.from_documents(self._new_segment_name(), docs, self.compress)
                if self.path is not None:
                    seg.write(self.path)
                deleted = np.zeros(seg.n_docs, dtype=bool)
                deleted.flags.writeable = False
                entries.append(_Entry(seg, deleted, None))
            if not docs and not self._dirty:
                self._buffer = []
                return
            new_entries = self._persist_tombstones(tuple(entries))
            self._write_manifest(new_entries)
            self._entries = new_entries
            self._dirty.clear()
            self._buffer = []
            if docs:
                for o, d in enumerate(docs):
                    self._where[d[0]] = (seg.name, o)

    commit = flush

    def merge(self) -> None:
        """Merge every segment into one, dropping deleted documents.

        Order of operations: write the new segment and fsync it, write the new
        manifest to a temporary file and fsync it, rename it over the old
        manifest, then remove the old segments. A crash before the rename leaves
        the old manifest in place and the new segment unreferenced (it is
        removed on the next open).
        """
        with self._lock:
            self.flush()
            if len(self._entries) <= 1 and not any(e.deleted.any() for e in self._entries):
                return
            docs = []
            for e in self._entries:
                seg = e.segment
                inverse: dict[int, dict[str, int]] = {}
                for term, (ords, tfs) in seg.postings.items():
                    for o, tf in zip(ords.tolist(), tfs.tolist()):
                        if not e.deleted[o]:
                            inverse.setdefault(o, {})[term] = tf
                for o in np.flatnonzero(~e.deleted):
                    o = int(o)
                    tokens = [t for t, tf in sorted(inverse.get(o, {}).items()) for _ in range(tf)]
                    docs.append((seg.ids[o], tokens, seg.attr_list[o]))
            old = self._entries
            merged = Segment.from_documents(self._new_segment_name(), docs, self.compress)
            if self.path is not None:
                merged.write(self.path)
            _crash_point("merge:after_segment")
            deleted = np.zeros(merged.n_docs, dtype=bool)
            deleted.flags.writeable = False
            new_entries = (_Entry(merged, deleted, None),)
            self._write_manifest(new_entries)
            _crash_point("merge:after_manifest")
            self._entries = new_entries
            self._where = {d[0]: (merged.name, o) for o, d in enumerate(docs)}
            if self.path is not None:
                for e in old:
                    shutil.rmtree(self.path / e.segment.name, ignore_errors=True)

    # -- reads -----------------------------------------------------------
    def snapshot(self) -> Snapshot:
        """Freeze the current state, including unflushed documents."""
        with self._lock:
            entries = self._entries
            pending = [d for d in self._buffer if d is not None]
            if pending:
                seg = Segment.from_documents("buffer", pending, False)
                deleted = np.zeros(seg.n_docs, dtype=bool)
                deleted.flags.writeable = False
                entries = entries + (_Entry(seg, deleted, None),)
            return Snapshot(entries, self.k1, self.b)

    def search(self, query: str, k: int = 10, filter: Filter = None) -> list[tuple[Hashable, float]]:
        return self.snapshot().search(query, k, filter)

    def __contains__(self, id: Hashable) -> bool:
        return id in self._where

    def __len__(self) -> int:
        return len(self._where)

    def stats(self) -> dict:
        with self._lock:
            entries = self._entries
            n_live = len(self._where)
            disk = 0
            if self.path is not None:
                for e in entries:
                    for f in (self.path / e.segment.name).iterdir():
                        disk += f.stat().st_size
            postings = sum(e.segment.postings_bytes for e in entries)
            n_flushed = sum(int((~e.deleted).sum()) for e in entries)
            return {
                "type": "bm25",
                "k1": self.k1,
                "b": self.b,
                "compressed_postings": self.compress,
                "n_live": n_live,
                "n_segments": len(entries),
                "n_buffered": sum(1 for d in self._buffer if d is not None),
                "n_deleted": sum(int(e.deleted.sum()) for e in entries),
                "postings_bytes": postings,
                "disk_bytes": disk,
                "bytes_per_doc": disk / n_flushed if n_flushed and disk else None,
                "generation": self._generation,
            }
