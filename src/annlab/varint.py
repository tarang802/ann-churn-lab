"""Delta plus variable-length integer (LEB128) encoding for postings lists."""

from __future__ import annotations

import numpy as np


def encode_uvarints(values) -> bytes:
    out = bytearray()
    for v in values:
        v = int(v)
        if v < 0:
            raise ValueError("varints encode non-negative integers only")
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
    return bytes(out)


def decode_uvarints(data: bytes, count: int, offset: int = 0) -> tuple[list[int], int]:
    """Decode ``count`` varints starting at ``offset``; returns values and the new offset."""
    values = []
    pos = offset
    for _ in range(count):
        shift = result = 0
        while True:
            byte = data[pos]
            pos += 1
            result |= (byte & 0x7F) << shift
            if byte < 0x80:
                break
            shift += 7
        values.append(result)
    return values, pos


def encode_postings(doc_ordinals: np.ndarray, tfs: np.ndarray) -> bytes:
    """Encode sorted document ordinals as gaps, followed by term frequencies."""
    ords = np.asarray(doc_ordinals, dtype=np.int64)
    if ords.size and (np.diff(ords) <= 0).any():
        raise ValueError("document ordinals must be strictly increasing")
    gaps = np.diff(ords, prepend=0)
    return encode_uvarints(gaps.tolist()) + encode_uvarints(np.asarray(tfs).tolist())


def decode_postings(data: bytes, df: int) -> tuple[np.ndarray, np.ndarray]:
    gaps, pos = decode_uvarints(data, df)
    tfs, _ = decode_uvarints(data, df, pos)
    return np.cumsum(np.asarray(gaps, dtype=np.int64)).astype(np.int32), np.asarray(tfs, dtype=np.int32)
