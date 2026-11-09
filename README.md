# ann-churn-lab

A small search library written from scratch, and the experiments it was built for:
**how accurate approximate nearest-neighbour search stays when results are filtered by
metadata and when documents keep getting deleted and re-inserted.**

It contains a BM25 keyword index on immutable segments, an exact brute-force vector
index, two approximate vector indexes (HNSW and IVF-PQ), and hybrid search by reciprocal
rank fusion. Every recall number is measured against exact search on the same data,
with bootstrap confidence intervals over queries.

> **Speed.** This is pure Python with NumPy for arithmetic. hnswlib (C++) and pgvector
> (C, inside PostgreSQL) are expected to be much faster, and they are. The point here is
> *relative accuracy behaviour* at small, stated dataset sizes, not throughput, and the
> conclusions do not extend beyond the sizes tested.

## Results

GloVe-25 subsamples (10,000 vectors; 5,000 for churn runs), 200 test queries, recall@10
against exact search with 95% bootstrap intervals over queries, seed 0. Every table
below is a subset of [`docs/results.md`](docs/results.md), which `annlab report`
generates from the JSON in [`results/`](results). Plots are in [`plots/`](plots).
Latencies quoted for comparisons come from the Python 3.12 Docker runs, where all
three libraries ran on the same machine back to back.

### Filtered search loses recall in two different ways

![filtered recall](plots/compare_filter.png)

| matching items | post-filter | in-traversal | adaptive | hnswlib (filter fn) | pgvector | pgvector, iterative scan |
|---|---|---|---|---|---|---|
| 1% (104) | 0.086 | 0.028 | 1.000 | 1.000 | 1.000 | 1.000 |
| 5% (499) | 0.295 | 0.089 | 1.000 | 1.000 | 0.295 | 0.998 |
| 10% (1,028) | 0.647 | 0.460 | 1.000 | 1.000 | 0.650 | 0.998 |
| 25% (2,509) | 0.983 | 0.874 | 1.000 | 1.000 | 0.988 | 0.990 |
| 50% (4,970) | 0.992 | 0.973 | 1.000 | 1.000 | 0.993 | 0.993 |

*HNSW, M=16, efConstruction=100, efSearch=64.*

- **Post-filtering runs out of candidates.** At 1% selectivity it returns 0.86 items on
  average instead of 10: the 64 candidates rarely include a matching one.
- **In-traversal filtering gets cut off, and is the worst mode.** At 1% it computes only
  49 distances per query before the walk has nowhere left to go (post-filter computes
  858). Skipping non-matching nodes disconnects the matching region from the entry point.
- **Adaptive is exact here, mostly because it brute-forces.** At these sizes its cost
  rule chooses an exact scan of the matching items at every selectivity up to 25%. Only
  at 50% does it walk the graph (with `ef` raised to `ef/s`), at 2,338 distances per
  query against 858 unfiltered. The graph-walking branch is barely exercised at 10k vectors.
- **hnswlib's filter callback** keeps walking through non-matching nodes until it has `ef`
  matching ones, and is exact at every selectivity tested.
- **pgvector without iterative scan matches post-filter almost exactly** at 5% and 10%
  (0.295 vs 0.295, 0.650 vs 0.647). `EXPLAIN` shows why: at 1% the planner picks a
  sequential scan (exact), and at 5–10% it uses the HNSW index and filters afterwards.
  `hnsw.iterative_scan = relaxed_order` (pgvector 0.8) recovers it.

### Tombstones cost work, not recall (a negative result)

![churn](plots/compare_churn.png)

| deleted | tombstones | recall, churned | recall, rebuilt | distances/query, churned | rebuilt | hnswlib recall, churned | rebuilt |
|---|---|---|---|---|---|---|---|
| 0% | 0.00 | 0.923 | – | 310 | – | 0.924 | – |
| 25% | 0.20 | 0.934 | 0.933 | 367 | 315 | 0.937 | 0.931 |
| 50% | 0.33 | 0.956 | 0.938 | 428 | 312 | 0.933 | 0.929 |
| 100% | 0.50 | 0.952 | 0.934 | 544 | 312 | 0.956 | 0.936 |

*Replace churn: each deleted item is replaced by an unused GloVe vector, and victims are
drawn from whatever is live, so replacements get deleted too. HNSW M=16, efSearch=16,
5,000 live vectors throughout.*

The expected story was that recall falls as tombstones accumulate and a rebuild restores
it. **That did not happen at these sizes.** At a fixed efSearch, recall stayed level or
rose slightly, for this library and for hnswlib alike. Delete-only churn shows the same:
0.923 → 0.966 with half the items deleted, and 0.997 at 90%.

What grows is the work. A tombstoned node still routes the search, but it cannot fill a
result slot, so the search keeps going until it holds `efSearch` live candidates. Distance
computations per query rise from 310 to 544 at 50% tombstones, and hnswlib's latency
roughly doubles (0.024 → 0.053 ms). A rebuild brings the work back to the fresh-graph level
(312) and recall back to about 0.934. So the churned graph's extra recall is paid for with
more search, and I did not measure recall at *equal* work. These results concern uniform
random deletes of uncorrelated items. Deleting a whole region of the space (an entire
topic) is a different case, and it is not tested here.

With a 10% filter in in-traversal mode, recall is low throughout (0.48 fresh,
0.53–0.57 churned, 0.57–0.63 rebuilt). The intervals overlap at most points, so I read
no trend into it.

### HNSW matches hnswlib; it is just much slower

![efsearch](plots/compare_efsearch.png)

| efSearch | this library | hnswlib | pgvector | p50 ms: this library | hnswlib | pgvector |
|---|---|---|---|---|---|---|
| 10 | 0.865 | 0.860 | 0.913 | 0.23 | 0.02 | 0.37 |
| 40 | 0.988 | 0.988 | 0.995 | 0.55 | 0.03 | 0.53 |
| 160 | 1.000 | 1.000 | 1.000 | 2.11 | 0.10 | 1.21 |

Recall curves agree with hnswlib within the intervals, and hnswlib is 10–20 times faster.
pgvector's times include a SQL round trip per query. It reaches higher recall at low
efSearch on this data; I have not looked into why.

Comparing curves from independent builds turned out to be a weak check. Which nodes
draw high levels moves recall at efSearch=10 by about 0.03 between seeds, for both
libraries. The baseline tests therefore compare the algorithms directly. This library's
search, run on hnswlib's own graph read back from disk, gives hnswlib's recall to three
decimals. Built with hnswlib's random levels, this library reproduces 99.8% of its
layer-0 edges.

### IVF-PQ: rescoring buys back most of what small codes lose

![pq](plots/pq_code_size.png)

| code bytes per vector | PQ distances only | rescore ×4 |
|---|---|---|
| 2 | 0.380 | 0.698 |
| 5 | 0.603 | 0.913 |
| 8 | 0.748 | 0.960 |
| 25 | 0.958 | 0.963 |

*nlist=100, nprobe=16, 8 bits per sub-quantizer.* With 5-byte codes, PQ-only recall
plateaus at 0.61 however many lists are probed. With ×4 rescoring it reaches 0.94 at
nprobe=64. With rescoring, an 8-byte code does as well as a 25-byte one (one byte per
dimension), but the original vectors must be kept for the rescoring step.

### Keyword vs vector vs hybrid on SciFact (a negative result)

| retriever | nDCG@10 | recall@100 |
|---|---|---|
| BM25 | 0.662 [0.617, 0.704] | 0.886 [0.851, 0.918] |
| vector (LSA, 128 dims) | 0.359 [0.317, 0.404] | 0.802 [0.757, 0.843] |
| hybrid (RRF, k=60) | 0.495 [0.448, 0.541] | 0.910 [0.878, 0.940] |

Fusing BM25 with a much weaker retriever *lowered* nDCG@10 by 0.17. Recall@100 rose
slightly, but the intervals overlap. The vectors come from LSA rather than a neural
encoder, so this says that RRF needs two retrievers of comparable quality, not that
hybrid search does not help.

### Size and build cost

| index | build s | bytes/vector | recall@10 |
|---|---|---|---|
| flat | 0.1 | 100 | 1.000 |
| HNSW (M=16, efC=100) | 79.5 | 184 | 0.992 |
| IVF-PQ (m=5, rescore ×4) | 4.9 | 17 (+100 raw for rescoring) | 0.913 |

Delta + varint postings shrink the SciFact keyword index from 1,203 to 486 bytes per
document on disk (postings alone 5.07 → 1.39 MB). Building and merging gets slower
(4.9 → 13.3 s) because the encoder is pure Python.

## What is in the library

| Module | What it does |
|---|---|
| `annlab.keyword` | Tokenizer (NFKC + case folding), BM25 (`k1`, `b`), segments with term dictionary, postings, document lengths and tombstone bitmaps; atomic manifest swap on merge; snapshot readers |
| `annlab.varint` | Delta + LEB128 postings compression |
| `annlab.flat` | Exact brute-force search: the oracle |
| `annlab.hnsw` | HNSW: `M`, `efConstruction`, `efSearch`, the paper's neighbour-selection heuristic, three filter modes, tombstones, rebuild |
| `annlab.ivfpq` | IVF-PQ: k-means coarse quantizer, `nprobe`, product quantization with lookup-table distances, optional oversample-and-rescore |
| `annlab.hybrid` | Reciprocal rank fusion of keyword and vector rankings |
| `annlab.metrics` | recall@k against the oracle (tie-aware), cached ground truth, bootstrap intervals, nDCG |
| `annlab.experiments` | YAML workload runner writing JSON |
| `annlab.baselines` | hnswlib and pgvector behind the same interface, for comparison only |

Every index implements the same interface:

```python
index.add(id, vector_or_text, attrs)    # existing id = update (delete + insert)
index.delete(id)                        # tombstone
index.search(query, k, filter=None)     # -> [(id, distance_or_score), ...]
index.stats()
```

A filter is a dict (`{"bucket": range(10)}`, `{"lang": "en"}`) or any callable on the
item's attributes.

```python
import numpy as np
from annlab import HNSW, FlatIndex, evaluate_recall

rng = np.random.default_rng(0)
X = rng.standard_normal((2000, 32)).astype(np.float32)
index, oracle = HNSW(32, "cosine", M=16, ef_construction=100), FlatIndex(32, "cosine")
for i, x in enumerate(X):
    attrs = {"bucket": i % 100}
    index.add(i, x, attrs)
    oracle.add(i, x, attrs)

q = rng.standard_normal(32)
index.search(q, 10, filter={"bucket": range(5)}, mode="adaptive")
evaluate_recall(index, oracle, X[:50] + 0.01, k=10)["recall"]
```

## Guarantees

Each has its own test in `tests/test_guarantees.py`, and is covered in more depth elsewhere.

1. **BM25 matches a hand-computed fixture.** The arithmetic is written out in the test.
2. **No deleted item is ever returned**, by any index, in any filter mode, after updates,
   after a rebuild, after a merge, and after reopening from disk.
3. **Filtered search returns only matching items**, in all three modes.
4. **A crash during a merge leaves the previous manifest valid and queryable.** The test
   kills a child process with `os._exit` after the new segment is written, and again
   after the new manifest is written but before the rename, then reopens the directory
   and checks that results are unchanged and leftover files are cleaned up.
5. **Results are deterministic for a fixed seed**, including a full workload run.
6. **Recall is always computed against exact search on the same data.**
   `evaluate_recall` compares a digest of the index's live ids, vectors and attributes
   with the oracle's, and refuses to run if they differ. Ground truth is cached under that
   same digest. (Attributes were added after a run reused truth computed under
   different filter attributes; the regression test is
   `test_ground_truth_cache_is_keyed_by_attributes`.)

## Design notes

**HNSW.** Insertion follows Algorithm 1 of Malkov & Yashunin, with neighbour selection by
the heuristic of Algorithm 4 (no candidate extension, pruned connections dropped, as in
hnswlib). Layer 0 allows `2M` links. Deleted nodes keep their edges and keep routing
searches; they are never returned. `rebuild()` builds a fresh graph from live items.

**Filter modes.**
- `post`: ordinary search with `ef` candidates, then drop non-matching ones. Can return
  fewer than `k`.
- `traversal`: never step onto a non-matching node while walking layer 0. The walk can
  get cut off from the matching region.
- `adaptive`: estimate selectivity `s` from the attribute index. If scanning the matching
  items is cheaper than the expected graph work (`count <= ef/s * 2M` distance
  computations), scan them exactly; otherwise walk the whole graph, collecting only
  matching nodes, with `ef` raised to `ef/s`.

**IVF-PQ.** k-means++ seeding and Lloyd iterations; residuals from the coarse centroid
are product-quantized with `2^nbits` centroids per sub-space (uneven sub-spaces are
allowed when `m` does not divide the dimension). Search builds one `(m, 2^nbits)` lookup
table per probed cell. With `rescore=r`, it keeps `k * r` candidates by PQ distance and
re-ranks them with the original vectors. Training on too little data caps the number of
clusters at the number of distinct points.

**Keyword index on disk.** `manifest.json` lists live segments and their current
tombstone file. Segments (`terms.json`, `postings.bin`, `docs.json`, `meta.json`) are
never modified. A delete writes a new tombstone file and a new manifest. A merge writes
the merged segment, fsyncs it, writes `manifest.json.tmp`, fsyncs it, renames it over
`manifest.json`, then removes old segments. Opening an index deletes anything the
manifest does not name. Readers take a `Snapshot` (a tuple of segments plus read-only
tombstone arrays), so a merge never changes what a running query sees.

**Recall.** `recall@k = |hits| / |exact top-k|`. A returned item counts as a hit if its
true distance is no worse than the k-th exact distance, so equidistant duplicates are not
penalised. If a filter matches fewer than `k` items, the denominator is the number that
match. The oracle shortlists with a float32 distance matrix, then re-ranks with direct
differences, because the expanded form `|q|² + |x|² − 2q·x` loses enough precision to
misorder near-ties. An early version under-reported HNSW recall by about two points
because of it.

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,plots,datasets]"
pytest -q                                      # baseline tests skip without hnswlib/pgvector
annlab run workloads/smoke.yaml                # seconds, synthetic data
annlab run workloads/*.yaml --out results      # downloads GloVe-25 (127 MB) and SciFact
annlab plot --results results --out plots
annlab report --results results                # the tables in this README
```

Baselines run on Python 3.12 in Docker, next to PostgreSQL with pgvector:

```bash
docker compose up -d db
docker compose run --rm lab pytest -m baseline
docker compose run --rm lab python -m annlab.cli run workloads/baselines/*.yaml --out results
```

Each results file records the dataset name, source, subsample sizes and seed, the full
workload, per-row measurements with 95% bootstrap intervals, and the Python, NumPy and
platform versions.

## Data

- **GloVe-25** (`glove-25-angular.hdf5` from ann-benchmarks; 1,183,514 train and 10,000
  test vectors, 25 dimensions, cosine). Experiments use seeded subsamples of 5,000 or
  10,000 base vectors, an equally sized pool of unused vectors for re-insertion, and 200
  test queries. Each item gets a `bucket` attribute drawn uniformly from 0–99,
  independent of its vector, so `bucket in range(s)` matches about `s`% of items.
- **BEIR SciFact** (5,183 abstracts, 300 test queries with relevance labels). Loaded from
  the BEIR zip, or from the Hugging Face copy of the same files if that host is down.
  Its dense vectors come from LSA (TF-IDF plus a randomised truncated SVD, 128
  dimensions, written here in NumPy), **not** a neural encoder.

## Limits

- Sizes are 5k–10k vectors and 5k documents. Graph behaviour at millions of vectors can differ.
- Latencies are single-threaded Python on a laptop and are noisy; distance computations per
  query are reported beside them as a steadier measure of work.
- The filter attribute is uncorrelated with the vectors. Filters correlated (or
  anti-correlated) with the query neighbourhood are a known harder case and are not
  tested here.
- The hybrid experiment's vector side is LSA, so it says little about hybrid search
  with a strong encoder.

## License

MIT
