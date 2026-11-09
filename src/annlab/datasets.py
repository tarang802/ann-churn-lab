"""Datasets used by the experiments.

``synthetic``
    Gaussian clusters. Fast, no download, used by tests and smoke runs.
``glove-25``
    GloVe word vectors, 25 dimensions, angular distance, from ann-benchmarks
    (``glove-25-angular.hdf5``, 1,183,514 train / 10,000 test vectors). We
    subsample it; the subsample size is recorded in every result file.
``scifact``
    BEIR SciFact: 5,183 scientific abstracts, 300 test queries with relevance
    labels. Used for BM25 versus vector versus hybrid. Its dense vectors come
    from :class:`LSAEmbedder` (TF-IDF plus truncated SVD), not a neural model.

Downloads go to ``data/raw`` (override with ``ANNLAB_DATA``).
"""

from __future__ import annotations

import io
import json
import math
import os
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .text import tokenize

SOURCES = {
    "glove-25": "http://ann-benchmarks.com/glove-25-angular.hdf5",
    "scifact": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
}


def data_dir() -> Path:
    return Path(os.environ.get("ANNLAB_DATA", Path.cwd() / "data" / "raw"))


def fetch(name: str) -> Path:
    url = SOURCES[name]
    path = data_dir() / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        print(f"downloading {url} -> {path}")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


@dataclass
class VectorDataset:
    name: str
    metric: str
    base: np.ndarray  # (n_base, dim); item i has id i
    queries: np.ndarray
    pool: np.ndarray  # unused vectors from the same source, for replacements in churn runs
    attrs: list[dict]  # attrs[i] for base item i
    info: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.base.shape[1])

    def describe(self) -> dict:
        return {
            "name": self.name,
            "metric": self.metric,
            "dim": self.dim,
            "n_base": int(len(self.base)),
            "n_queries": int(len(self.queries)),
            "n_pool": int(len(self.pool)),
            **self.info,
        }


def random_attrs(n: int, rng: np.random.Generator, n_buckets: int = 100) -> list[dict]:
    """Uniform ``bucket`` attribute in ``[0, n_buckets)``, uncorrelated with the vectors.

    A filter ``bucket in range(s)`` then matches about ``s`` percent of items.
    """
    return [{"bucket": int(b)} for b in rng.integers(0, n_buckets, size=n)]


def synthetic(n_base: int = 2000, n_queries: int = 100, dim: int = 16, n_clusters: int = 20,
              n_pool: int | None = None, seed: int = 0, metric: str = "l2") -> VectorDataset:
    rng = np.random.default_rng(seed)
    n_pool = n_base if n_pool is None else n_pool
    centres = rng.standard_normal((n_clusters, dim)) * 3.0

    def draw(n):
        return (centres[rng.integers(n_clusters, size=n)] + rng.standard_normal((n, dim))).astype(np.float32)

    base, queries, pool = draw(n_base), draw(n_queries), draw(n_pool)
    return VectorDataset("synthetic-gaussian-clusters", metric, base, queries, pool,
                         random_attrs(n_base, rng), {"n_clusters": n_clusters, "source": "generated"})


def glove25(n_base: int = 10_000, n_queries: int = 200, n_pool: int | None = None, seed: int = 0) -> VectorDataset:
    """Seeded subsample of GloVe-25. Cached as ``.npz`` so later runs skip the HDF5 file."""
    n_pool = n_base if n_pool is None else n_pool
    cache = data_dir() / f"glove-25_{n_base}_{n_queries}_{n_pool}_seed{seed}.npz"
    if not cache.exists():
        _glove25_sample(cache, n_base, n_queries, n_pool, seed)
    z = np.load(cache, allow_pickle=False)
    rng = np.random.default_rng([seed, 1])
    return VectorDataset("glove-25-angular", "cosine", z["base"], z["queries"], z["pool"],
                         random_attrs(n_base, rng),
                         {"source": SOURCES["glove-25"], "full_train_size": int(z["full_train_size"]),
                          "full_test_size": int(z["full_test_size"]), "subsample_seed": seed})


def _glove25_sample(cache: Path, n_base: int, n_queries: int, n_pool: int, seed: int) -> None:
    import h5py

    path = fetch("glove-25")
    rng = np.random.default_rng(seed)
    with h5py.File(path, "r") as f:
        train, test = f["train"], f["test"]
        rows = np.sort(rng.choice(train.shape[0], size=n_base + n_pool, replace=False))
        sample = train[rows].astype(np.float32)
        qrows = np.sort(rng.choice(test.shape[0], size=n_queries, replace=False))
        queries = test[qrows].astype(np.float32)
        total_train, total_test = int(train.shape[0]), int(test.shape[0])
    perm = rng.permutation(len(sample))
    sample = sample[perm]
    base, pool = sample[:n_base], sample[n_base:]
    # GloVe contains a few all-zero vectors; cosine is undefined for them.
    base[np.linalg.norm(base, axis=1) == 0] += 1e-6
    pool[np.linalg.norm(pool, axis=1) == 0] += 1e-6
    tmp = cache.with_name(cache.stem + ".part.npz")
    np.savez(tmp, base=base, queries=queries, pool=pool,
             full_train_size=total_train, full_test_size=total_test)
    tmp.replace(cache)


def load_vectors(spec: dict, seed: int) -> VectorDataset:
    spec = dict(spec)
    name = spec.pop("name")
    if name == "synthetic":
        return synthetic(seed=seed, **spec)
    if name == "glove-25":
        return glove25(seed=seed, **spec)
    raise ValueError(f"unknown vector dataset {name!r}")


# -- labelled text ---------------------------------------------------------
@dataclass
class TextDataset:
    name: str
    docs: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    info: dict = field(default_factory=dict)

    def describe(self) -> dict:
        return {"name": self.name, "n_docs": len(self.docs), "n_queries": len(self.queries), **self.info}


HF_SCIFACT = {
    "corpus.parquet": "https://huggingface.co/datasets/BeIR/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "queries.parquet": "https://huggingface.co/datasets/BeIR/scifact/resolve/main/queries/queries-00000-of-00001.parquet",
    "test.tsv": "https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/main/test.tsv",
}


def _scifact_records() -> tuple[list[dict], list[dict], list[str], str]:
    """Corpus rows, query rows, qrels lines and the source used.

    Prefers the BEIR zip; if it cannot be fetched, uses the Hugging Face copy of
    the same files (Parquet, needs ``pyarrow``).
    """
    zip_path = data_dir() / "scifact.zip"
    mirrored = (data_dir() / "scifact" / "corpus.parquet").exists()
    if not zip_path.exists() and not mirrored:
        try:
            fetch("scifact")
        except OSError as exc:
            print(f"BEIR download failed ({exc}); using the Hugging Face mirror")
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as z:
            def lines(member):
                with z.open(member) as fh:
                    return io.TextIOWrapper(fh, encoding="utf-8").read().splitlines()
            return ([json.loads(l) for l in lines("scifact/corpus.jsonl")],
                    [json.loads(l) for l in lines("scifact/queries.jsonl")],
                    lines("scifact/qrels/test.tsv"), SOURCES["scifact"])
    import pyarrow.parquet as pq

    d = data_dir() / "scifact"
    d.mkdir(parents=True, exist_ok=True)
    for name, url in HF_SCIFACT.items():
        if not (d / name).exists():
            urllib.request.urlretrieve(url, d / (name + ".part"))
            (d / (name + ".part")).replace(d / name)
    corpus = pq.read_table(d / "corpus.parquet").to_pylist()
    queries = pq.read_table(d / "queries.parquet").to_pylist()
    qrels = (d / "test.tsv").read_text(encoding="utf-8").splitlines()
    return corpus, queries, qrels, "huggingface.co/datasets/BeIR/scifact (+ scifact-qrels)"


def scifact() -> TextDataset:
    """SciFact test split: queries that have at least one relevant document."""
    corpus, query_rows, qrel_lines, source = _scifact_records()
    docs = {str(d["_id"]): (str(d.get("title") or "") + " " + str(d.get("text") or "")).strip() for d in corpus}
    all_queries = {str(q["_id"]): q["text"] for q in query_rows}
    qrels: dict[str, dict[str, int]] = {}
    for line in qrel_lines[1:]:
        qid, did, score = line.split("	")
        if int(score) > 0:
            qrels.setdefault(qid, {})[did] = int(score)
    queries = {q: all_queries[q] for q in qrels}
    return TextDataset("beir-scifact", docs, queries, qrels, {"source": source, "split": "test"})


class LSAEmbedder:
    """Dense document vectors from TF-IDF followed by truncated SVD.

    Latent semantic analysis: a weak embedding compared to a neural encoder,
    chosen because it needs no model download and is a few lines of NumPy. The
    vocabulary is cut to the ``max_terms`` terms with the highest document
    frequency (ignoring terms in more than half the documents).
    """

    def __init__(self, dim: int = 128, max_terms: int = 8000, seed: int = 0) -> None:
        self.dim, self.max_terms, self.seed = dim, max_terms, seed

    def fit(self, texts: list[str]) -> np.ndarray:
        token_lists = [tokenize(t) for t in texts]
        df = Counter(t for toks in token_lists for t in set(toks))
        n = len(texts)
        eligible = [t for t, c in df.items() if 2 <= c <= n / 2]
        eligible.sort(key=lambda t: (-df[t], t))
        self.vocab = {t: i for i, t in enumerate(eligible[: self.max_terms])}
        self.idf = np.zeros(len(self.vocab), dtype=np.float32)
        for t, i in self.vocab.items():
            self.idf[i] = math.log((1 + n) / (1 + df[t])) + 1
        X = np.stack([self._tfidf(toks) for toks in token_lists])
        # Randomised range finder (Halko et al.) then an exact SVD of the small matrix.
        rng = np.random.default_rng(self.seed)
        k = min(self.dim, min(X.shape) - 1)
        omega = rng.standard_normal((X.shape[1], k + 10)).astype(np.float32)
        Y = X @ omega
        for _ in range(2):
            Y = X @ (X.T @ Y)
        Qm, _ = np.linalg.qr(Y)
        B = Qm.T @ X
        _, s, Vt = np.linalg.svd(B, full_matrices=False)
        self.components = Vt[:k].astype(np.float32)
        return self._project(X)

    def _tfidf(self, tokens: list[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for t in tokens:
            i = self.vocab.get(t)
            if i is not None:
                v[i] += 1
        v = np.log1p(v) * self.idf
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def _project(self, X: np.ndarray) -> np.ndarray:
        Z = X @ self.components.T
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return (Z / norms).astype(np.float32)

    def embed(self, text: str) -> np.ndarray:
        return self._project(self._tfidf(tokenize(text))[None, :])[0]
