"""Plots generated from result files. Each plot reads one JSON file by name."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load(results: Path, name: str):
    path = results / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _subtitle(r) -> str:
    d = r["dataset"]
    n = d.get("n_base", d.get("n_docs"))
    return f"{d['name']}, n={n}, queries={d.get('n_queries')}, seed={r['seed']}"


def _errbar(ax, xs, rows, key="recall", **kw):
    ys = [row[key] for row in rows]
    ci = [row.get(f"{key}_ci95") for row in rows]
    if all(ci):
        lo = [y - c[0] for y, c in zip(ys, ci)]
        hi = [c[1] - y for y, c in zip(ys, ci)]
        ax.errorbar(xs, ys, yerr=[lo, hi], capsize=3, marker="o", **kw)
    else:
        ax.plot(xs, ys, marker="o", **kw)


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_efsearch(r, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for label in dict.fromkeys(row["index"] for row in r["rows"]):
        rows = [row for row in r["rows"] if row["index"] == label]
        _errbar(a, [row["ef_search"] for row in rows], rows, label=label)
        b.plot([row["latency_ms_p50"] for row in rows], [row["recall"] for row in rows], marker="o", label=label)
    a.set(xscale="log", xlabel="efSearch", ylabel=f"recall@{r['workload']['k']}", title="Recall vs efSearch")
    b.set(xscale="log", xlabel="p50 latency (ms)", ylabel="recall", title="Recall vs latency")
    for ax in (a, b):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(_subtitle(r), fontsize=9)
    return _save(fig, out, r["name"])


def plot_nprobe(r, out):
    fig, ax = plt.subplots(figsize=(6, 4))
    for rescore in dict.fromkeys(row["rescore"] for row in r["rows"]):
        rows = [row for row in r["rows"] if row["rescore"] == rescore]
        _errbar(ax, [row["nprobe"] for row in rows], rows, label=f"rescore x{rescore}" if rescore else "PQ only")
    ax.set(xscale="log", xlabel="nprobe", ylabel=f"recall@{r['workload']['k']}", title="IVF-PQ recall vs nprobe")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.suptitle(_subtitle(r), fontsize=9)
    return _save(fig, out, r["name"])


def plot_filter(r, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    groups = dict.fromkeys((row["index"], row["mode"]) for row in r["rows"])
    for index, mode in groups:
        rows = [row for row in r["rows"] if row["index"] == index and row["mode"] == mode]
        label = mode if index in ("hnsw", "ivfpq") else f"{index} ({mode})"
        xs = [row["selectivity"] * 100 for row in rows]
        _errbar(a, xs, rows, label=label)
        b.plot(xs, [row["latency_ms_p50"] for row in rows], marker="o", label=label)
    a.set(xscale="log", xlabel="filter selectivity (% of items matching)", ylabel=f"recall@{r['workload']['k']}",
          title="Filtered recall by mode")
    b.set(xscale="log", yscale="log", xlabel="filter selectivity (%)", ylabel="p50 latency (ms)", title="Latency")
    for ax in (a, b):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(_subtitle(r), fontsize=9)
    return _save(fig, out, r["name"])


def plot_churn(r, out):
    efs = list(dict.fromkeys(row["ef_search"] for row in r["rows"]))
    # One work measure for the whole figure: distance counts when every index
    # reports them (only this library does), otherwise latency on a log scale.
    if all("distances_per_query" in row for row in r["rows"]):
        key, ylabel, yscale = "distances_per_query", "distance computations per query", "linear"
    else:
        key, ylabel, yscale = "latency_ms_p50", "p50 latency (ms)", "log"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for index in dict.fromkeys(row["index"] for row in r["rows"]):
        for ef in efs:
            for state, style in (("churned", "-"), ("rebuilt", "--")):
                rows = [row for row in r["rows"] if row["index"] == index and row["ef_search"] == ef
                        and (row["state"] == state or (state == "rebuilt" and row["churn_fraction"] == 0))]
                rows.sort(key=lambda row: row["churn_fraction"])
                if not rows:
                    continue
                xs = [row["churn_fraction"] * 100 for row in rows]
                label = f"{index} ef={ef} {state}"
                _errbar(axes[0], xs, rows, linestyle=style, label=label)
                axes[1].plot(xs, [row[key] for row in rows], marker="o", linestyle=style, label=label)
    axes[0].set(xlabel="items deleted (% of initial size)", ylabel=f"recall@{r['workload']['k']}",
                title=f"Recall under churn ({r['workload'].get('mode', 'replace')})")
    axes[1].set(xlabel="items deleted (% of initial size)", ylabel=ylabel, yscale=yscale, title="Search work")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(_subtitle(r), fontsize=9)
    return _save(fig, out, r["name"])


def plot_pq(r, out):
    fig, ax = plt.subplots(figsize=(6, 4))
    for rescore in dict.fromkeys(row["rescore"] for row in r["rows"]):
        rows = [row for row in r["rows"] if row["rescore"] == rescore]
        _errbar(ax, [row["code_bytes_per_vector"] for row in rows], rows,
                label=f"rescore x{rescore}" if rescore else "PQ distances only")
    ax.set(xlabel="PQ code size (bytes per vector)", ylabel=f"recall@{r['workload']['k']}",
           title="Code size vs recall")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.suptitle(_subtitle(r), fontsize=9)
    return _save(fig, out, r["name"])


def plot_hybrid(r, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    rows = r["rows"]
    metrics = [k for k in rows[0] if k.startswith(("ndcg", "recall")) and not k.endswith("ci95")]
    width = 0.8 / len(rows)
    for i, row in enumerate(rows):
        xs = [j + i * width for j in range(len(metrics))]
        ys = [row[m] for m in metrics]
        err = [[y - row[f"{m}_ci95"][0] for y, m in zip(ys, metrics)], [row[f"{m}_ci95"][1] - y for y, m in zip(ys, metrics)]]
        ax.bar(xs, ys, width, yerr=err, capsize=3, label=row["retriever"])
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(metrics))], metrics)
    ax.set(ylim=(0, 1), title="BM25 vs vector (LSA) vs hybrid (RRF)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle(_subtitle(r), fontsize=9)
    return _save(fig, out, r["name"])


PLOTTERS = {
    "efsearch_sweep": plot_efsearch,
    "nprobe_sweep": plot_nprobe,
    "filter_selectivity": plot_filter,
    "churn": plot_churn,
    "pq_code_size": plot_pq,
    "hybrid": plot_hybrid,
}


def plot_all(results: Path, out: Path) -> list[Path]:
    paths = []
    for f in sorted(results.glob("*.json")):
        r = json.loads(f.read_text())
        plotter = PLOTTERS.get(r["experiment"])
        if plotter:
            paths.append(plotter(r, out))
    return paths
