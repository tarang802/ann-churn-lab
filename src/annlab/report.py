"""Markdown tables from result files, so README figures come from the JSON."""

from __future__ import annotations

import json
from pathlib import Path


def _f(v, digits=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _ci(row, key="recall"):
    ci = row.get(f"{key}_ci95")
    return f"{row[key]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else _f(row[key])


def _table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


def _header(r) -> str:
    d = r["dataset"]
    size = f"n={d['n_base']}, {d['n_queries']} queries" if "n_base" in d else f"{d['n_docs']} docs, {d['n_queries']} queries"
    return f"### {r['name']}\n\n`{d['name']}`, {size}, seed {r['seed']}, Python {r['environment']['python']}\n"


def efsearch(r):
    rows = [[x["index"], x["ef_search"], _ci(x), _f(x.get("distances_per_query"), 0),
             _f(x["latency_ms_p50"], 2), _f(x["latency_ms_p95"], 2)] for x in r["rows"]]
    return _table(["index", "efSearch", "recall@10 [95% CI]", "distances/query", "p50 ms", "p95 ms"], rows)


def nprobe(r):
    rows = [[x["nprobe"], x["rescore"] or "-", _ci(x), _f(x["latency_ms_p50"], 2), _f(x["latency_ms_p95"], 2)]
            for x in r["rows"]]
    return _table(["nprobe", "rescore", "recall@10 [95% CI]", "p50 ms", "p95 ms"], rows)


def filters(r):
    rows = [[x["index"], f"{x['selectivity']:.0%}", x["matching_items"], x["mode"], _ci(x),
             _f(x["mean_returned"], 2), _f(x.get("distances_per_query"), 0), _f(x["latency_ms_p50"], 2),
             _f(x["latency_ms_p95"], 2)] for x in r["rows"]]
    return _table(["index", "selectivity", "matching", "mode", "recall@10 [95% CI]", "returned (of 10)",
                   "distances/query", "p50 ms", "p95 ms"], rows)


def churn(r):
    rows = [[x["index"], f"{x['churn_fraction']:.0%}", x["state"], _f(x["tombstone_fraction"], 2), x["n_live"],
             x["ef_search"], f"{x['selectivity']:.0%}" if x.get("selectivity") else "-", _ci(x),
             _f(x.get("distances_per_query"), 0), _f(x["latency_ms_p50"], 2), _f(x["latency_ms_p95"], 2),
             _f(x["rebuild_time_s"], 1) if x["state"] == "rebuilt" else "-"] for x in r["rows"]]
    return _table(["index", "deleted", "state", "tombstones", "live", "efSearch", "filter", "recall@10 [95% CI]",
                   "distances/query", "p50 ms", "p95 ms", "rebuild s"], rows)


def pq(r):
    rows = [[x["m"], x["code_bytes_per_vector"], x["rescore"] or "-", _ci(x), _f(x["index_bytes"] / 1e6, 2),
             _f(x["train_time_s"], 1)] for x in r["rows"]]
    return _table(["m", "code bytes", "rescore", "recall@10 [95% CI]", "index MB (no raw vectors)", "train s"], rows)


def build_cost(r):
    rows = [[x["index"], _f(x["build_time_s"], 1), _f(x["index_bytes"] / 1e6, 2), _f(x["bytes_per_vector"], 0),
             _ci(x), _f(x["latency_ms_p50"], 2), _f(x["latency_ms_p95"], 2)] for x in r["rows"]]
    return _table(["index", "build s", "size MB", "bytes/vector", "recall@10 [95% CI]", "p50 ms", "p95 ms"], rows)


def hybrid(r):
    keys = [k for k in r["rows"][0] if k.startswith(("ndcg", "recall")) and not k.endswith("ci95")]
    rows = [[x["retriever"], *[_ci(x, k) for k in keys], _f(x["latency_ms_p50"], 2), _f(x["latency_ms_p95"], 2)]
            for x in r["rows"]]
    return _table(["retriever", *keys, "p50 ms", "p95 ms"], rows) + f"\n\nVectors: {r['dataset']['embedding']}."


def keyword_size(r):
    rows = [["delta + varint" if x["compressed_postings"] else "raw uint32", x["n_docs"],
             _f(x["postings_bytes"] / 1e6, 2), _f(x["disk_bytes"] / 1e6, 2), _f(x["bytes_per_doc"], 0),
             _f(x["build_and_merge_time_s"], 1)] for x in r["rows"]]
    return _table(["postings", "docs", "postings MB", "on disk MB", "bytes/doc", "build+merge s"], rows)


RENDER = {"efsearch_sweep": efsearch, "nprobe_sweep": nprobe, "filter_selectivity": filters, "churn": churn,
          "pq_code_size": pq, "build_cost": build_cost, "hybrid": hybrid, "keyword_size": keyword_size}


def render(results: Path) -> str:
    parts = []
    for f in sorted(results.glob("*.json")):
        r = json.loads(f.read_text())
        fn = RENDER.get(r["experiment"])
        if fn:
            parts.append(_header(r) + "\n" + fn(r))
    return "\n\n".join(parts) + "\n"
