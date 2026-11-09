"""Experiments driven by YAML workload files.

A workload names an ``experiment``, a ``dataset``, an ``index`` (or a list of
``indexes``), a ``seed`` and experiment-specific parameters. :func:`run_workload`
returns a JSON-serialisable dict with the dataset description (name and
sizes), the full workload, one row per measurement and environment details.
Everything random is drawn from generators seeded by the workload seed.
"""

from __future__ import annotations

import copy
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import datasets
from .flat import FlatIndex
from .hnsw import HNSW
from .hybrid import reciprocal_rank_fusion
from .ivfpq import IVFPQ
from .keyword import KeywordIndex
from .metrics import GroundTruth, bootstrap_ci, evaluate_recall, label_recall_at_k, ndcg_at_k

GT_CACHE = Path("data") / "gt_cache"


# -- building --------------------------------------------------------------
def make_index(spec: dict, dim: int, metric: str, seed: int):
    spec = dict(spec)
    kind = spec.pop("type")
    spec.pop("label", None)
    if kind == "flat":
        return FlatIndex(dim, metric)
    if kind == "hnsw":
        return HNSW(dim, metric, seed=seed, **spec)
    if kind == "ivfpq":
        return IVFPQ(dim, metric, seed=seed, **spec)
    if kind == "hnswlib":
        from .baselines import HnswlibIndex
        return HnswlibIndex(dim, metric, seed=seed, **spec)
    if kind == "pgvector":
        from .baselines import PgvectorIndex
        return PgvectorIndex(dim, metric, **spec)
    raise ValueError(f"unknown index type {kind!r}")


def label_of(spec: dict) -> str:
    return spec.get("label") or spec["type"]


def build(spec: dict, ds: datasets.VectorDataset, seed: int):
    """Build an index and its exact oracle on the dataset's base vectors."""
    index = make_index(spec, ds.dim, ds.metric, seed)
    oracle = FlatIndex(ds.dim, ds.metric)
    ids = list(range(len(ds.base)))
    t0 = time.perf_counter()
    train_time = 0.0
    if isinstance(index, IVFPQ):
        index.train(ds.base)
        train_time = time.perf_counter() - t0
    if hasattr(index, "add_batch"):
        index.add_batch(ids, ds.base, ds.attrs)
    else:
        for i in ids:
            index.add(i, ds.base[i], ds.attrs[i])
    build_time = time.perf_counter() - t0
    for i in ids:
        oracle.add(i, ds.base[i], ds.attrs[i])
    return index, oracle, {"build_time_s": build_time, "train_time_s": train_time}


def measure(index, oracle, queries, k, filter=None, gt=None, **search_kwargs) -> dict:
    before = getattr(index, "n_distance", None)
    r = evaluate_recall(index, oracle, queries, k, filter, gt, search_kwargs)
    r.pop("per_query_recall")
    if before is not None:
        r["distances_per_query"] = (index.n_distance - before) / max(1, len(queries))
    return r


def bucket_filter(selectivity: float, n_buckets: int = 100) -> dict:
    return {"bucket": range(max(1, round(selectivity * n_buckets)))}


# -- experiments -----------------------------------------------------------
def efsearch_sweep(spec, ds, seed, gt):
    rows = []
    for ix_spec in spec.get("indexes", [spec.get("index")]):
        index, oracle, cost = build(ix_spec, ds, seed)
        for ef in spec["ef_search"]:
            r = measure(index, oracle, ds.queries, spec["k"], gt=gt, ef_search=ef)
            rows.append({"index": label_of(ix_spec), "ef_search": ef, **r, **cost})
        _close(index)
    return rows


def nprobe_sweep(spec, ds, seed, gt):
    index, oracle, cost = build(spec["index"], ds, seed)
    rows = []
    for rescore in spec.get("rescore", [0]):
        for nprobe in spec["nprobe"]:
            r = measure(index, oracle, ds.queries, spec["k"], gt=gt, nprobe=nprobe, rescore=rescore)
            rows.append({"nprobe": nprobe, "rescore": rescore, **r, **cost})
    return rows


def filter_selectivity(spec, ds, seed, gt):
    rows = []
    for ix_spec in spec.get("indexes", [spec.get("index")]):
        index, oracle, cost = build(ix_spec, ds, seed)
        for s in spec["selectivity"]:
            f = bucket_filter(s)
            matching = int(oracle.store.allowed_mask(f).sum())
            modes = spec.get("modes", ["post", "traversal", "adaptive"]) if _has_modes(index) else ["builtin"]
            for mode in modes:
                kwargs = {"ef_search": spec.get("ef_search", 64)}
                if mode != "builtin":
                    kwargs["mode"] = mode
                r = measure(index, oracle, ds.queries, spec["k"], f, gt, **kwargs)
                returned = np.mean([len(index.search(q, spec["k"], filter=f, **kwargs)) for q in ds.queries])
                rows.append({"index": label_of(ix_spec), "selectivity": s, "matching_items": matching,
                             "mode": mode,
                             "mean_returned": float(returned), **r})
        _close(index)
    return rows


def churn(spec, ds, seed, gt):
    """Delete (and optionally re-insert) a growing fraction of items.

    At each step the cumulative number of deletions reaches ``fraction * n_base``.
    Victims are drawn from items live at that moment, so re-inserted items can be
    deleted again, as in a knowledge base re-indexed daily. After measuring
    the churned index, a copy is rebuilt and measured again.
    """
    rng = np.random.default_rng(seed + 1)
    rows = []
    for ix_spec in spec.get("indexes", [spec.get("index")]):
        index, oracle, cost = build(ix_spec, ds, seed)
        live = list(range(len(ds.base)))
        next_pool = 0
        done = 0
        replace = spec.get("mode", "replace") == "replace"
        for fraction in spec["fractions"]:
            target = int(round(fraction * len(ds.base)))
            for _ in range(target - done):
                victim = live.pop(int(rng.integers(len(live))))
                index.delete(victim)
                oracle.delete(victim)
                if replace:
                    new_id = len(ds.base) + next_pool
                    attrs = {"bucket": int(rng.integers(100))}
                    index.add(new_id, ds.pool[next_pool], attrs)
                    oracle.add(new_id, ds.pool[next_pool], attrs)
                    live.append(new_id)
                    next_pool += 1
            done = target
            states = [("churned", index, 0.0)]
            if spec.get("rebuild", True) and fraction > 0:
                clone = copy.deepcopy(index) if not hasattr(index, "conn") else index
                t0 = time.perf_counter()
                clone.rebuild()
                states.append(("rebuilt", clone, time.perf_counter() - t0))
            for state, ix, rebuild_time in states:
                st = ix.stats()
                for ef in spec.get("ef_search", [64]):
                    for s in spec.get("selectivity", [None]):
                        f = bucket_filter(s) if s else None
                        kwargs = {"ef_search": ef}
                        if spec.get("filter_mode") and _has_modes(ix):
                            kwargs["mode"] = spec["filter_mode"]
                        r = measure(ix, oracle, ds.queries, spec["k"], f, gt, **kwargs)
                        rows.append({"index": label_of(ix_spec), "churn_fraction": fraction,
                                     "mode": "replace" if replace else "delete", "state": state,
                                     "tombstone_fraction": st.get("tombstone_fraction",
                                                                  st["n_deleted"] / max(1, st["n_live"] + st["n_deleted"])),
                                     "n_live": st["n_live"], "ef_search": ef, "selectivity": s,
                                     "rebuild_time_s": rebuild_time, **r})
        _close(index)
    return rows


def pq_code_size(spec, ds, seed, gt):
    rows = []
    _, oracle, _ = build({"type": "flat"}, ds, seed)
    for m in spec["m"]:
        ix_spec = {**spec["index"], "m": m}
        index, _, cost = build(ix_spec, ds, seed)
        st = index.stats()
        for rescore in spec.get("rescore", [0]):
            r = measure(index, oracle, ds.queries, spec["k"], gt=gt, rescore=rescore)
            rows.append({"m": m, "code_bytes_per_vector": st["code_bytes_per_vector"], "rescore": rescore,
                         "index_bytes": st["index_bytes"], "raw_vector_bytes": st["raw_vector_bytes"],
                         **r, **cost})
    return rows


def build_cost(spec, ds, seed, gt):
    rows = []
    for ix_spec in spec["indexes"]:
        index, oracle, cost = build(ix_spec, ds, seed)
        st = index.stats()
        r = measure(index, oracle, ds.queries, spec["k"], gt=gt)
        rows.append({"index": label_of(ix_spec), "index_bytes": st.get("index_bytes", st.get("vector_bytes")),
                     "bytes_per_vector": st.get("index_bytes", st.get("vector_bytes", 0)) / len(ds.base),
                     **r, **cost})
        _close(index)
    return rows


def _has_modes(index) -> bool:
    """Whether the index implements the library's three filter modes."""
    return isinstance(index, (HNSW, IVFPQ))


def _close(index) -> None:
    conn = getattr(index, "conn", None)
    if conn is not None:
        conn.close()


VECTOR_EXPERIMENTS = {
    "efsearch_sweep": efsearch_sweep,
    "nprobe_sweep": nprobe_sweep,
    "filter_selectivity": filter_selectivity,
    "churn": churn,
    "pq_code_size": pq_code_size,
    "build_cost": build_cost,
}


# -- text experiments ------------------------------------------------------
def hybrid(spec, seed):
    td = datasets.scifact()
    doc_ids = sorted(td.docs)
    texts = [td.docs[d] for d in doc_ids]
    kw = KeywordIndex(k1=spec.get("k1", 1.2), b=spec.get("b", 0.75), flush_every=None)
    t0 = time.perf_counter()
    for d, t in zip(doc_ids, texts):
        kw.add(d, t)
    kw.flush()
    kw_time = time.perf_counter() - t0
    emb = datasets.LSAEmbedder(dim=spec.get("embedding_dim", 128), seed=seed)
    t0 = time.perf_counter()
    V = emb.fit(texts)
    embed_time = time.perf_counter() - t0
    vec = make_index(spec.get("index", {"type": "hnsw", "M": 16, "ef_construction": 100}), V.shape[1], "cosine", seed)
    for d, v in zip(doc_ids, V):
        vec.add(d, v)
    depth, k_rrf = spec.get("depth", 100), spec.get("rrf_k", 60)
    per = {"bm25": [], "vector": [], "hybrid": []}
    lat = {"bm25": [], "vector": [], "hybrid": []}
    for qid, qtext in sorted(td.queries.items()):
        rel = td.qrels[qid]
        t0 = time.perf_counter()
        a = [i for i, _ in kw.search(qtext, depth)]
        t1 = time.perf_counter()
        b = [i for i, _ in vec.search(emb.embed(qtext), depth)]
        t2 = time.perf_counter()
        c = [i for i, _ in reciprocal_rank_fusion([a, b], k_rrf)]
        t3 = time.perf_counter()
        for name, ranked, dt in (("bm25", a, t1 - t0), ("vector", b, t2 - t1), ("hybrid", c, t3 - t0)):
            per[name].append((ndcg_at_k(ranked, rel, 10), label_recall_at_k(ranked, rel, depth)))
            lat[name].append(dt * 1000)
    rows = []
    for name, vals in per.items():
        nd = np.array([v[0] for v in vals])
        rc = np.array([v[1] for v in vals])
        rows.append({"retriever": name, "ndcg@10": float(nd.mean()), "ndcg@10_ci95": list(bootstrap_ci(nd)),
                     f"recall@{depth}": float(rc.mean()), f"recall@{depth}_ci95": list(bootstrap_ci(rc)),
                     "latency_ms_p50": float(np.percentile(lat[name], 50)),
                     "latency_ms_p95": float(np.percentile(lat[name], 95)), "n_queries": len(vals)})
    info = {**td.describe(), "embedding": f"LSA (TF-IDF + truncated SVD), {V.shape[1]} dims",
            "bm25_build_time_s": kw_time, "embedding_fit_time_s": embed_time}
    return rows, info


def keyword_size(spec, seed):
    td = datasets.scifact()
    rows = []
    for compress in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            kw = KeywordIndex(Path(tmp) / "ix", compress=compress, flush_every=spec.get("flush_every", 1000))
            t0 = time.perf_counter()
            for d, t in sorted(td.docs.items()):
                kw.add(d, t)
            kw.flush()
            kw.merge()
            elapsed = time.perf_counter() - t0
            st = kw.stats()
            rows.append({"compressed_postings": compress, "postings_bytes": st["postings_bytes"],
                         "disk_bytes": st["disk_bytes"], "bytes_per_doc": st["bytes_per_doc"],
                         "build_and_merge_time_s": elapsed, "n_docs": st["n_live"]})
    return rows, td.describe()


TEXT_EXPERIMENTS = {"hybrid": hybrid, "keyword_size": keyword_size}


# -- entry point -----------------------------------------------------------
def environment() -> dict:
    return {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
            "machine": platform.machine()}


def run_workload(spec: dict, gt_cache: str | Path | None = None) -> dict:
    seed = int(spec.get("seed", 0))
    name = spec["experiment"]
    started = time.perf_counter()
    if name in TEXT_EXPERIMENTS:
        rows, dataset = TEXT_EXPERIMENTS[name](spec, seed)
    elif name in VECTOR_EXPERIMENTS:
        ds = datasets.load_vectors(spec["dataset"], seed)
        gt = GroundTruth(gt_cache)
        rows = VECTOR_EXPERIMENTS[name](spec, ds, seed, gt)
        dataset = ds.describe()
    else:
        raise ValueError(f"unknown experiment {name!r}")
    return {
        "name": spec.get("name", name),
        "experiment": name,
        "seed": seed,
        "dataset": dataset,
        "workload": spec,
        "rows": rows,
        "environment": environment(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_time_s": time.perf_counter() - started,
    }
