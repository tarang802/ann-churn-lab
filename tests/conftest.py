import numpy as np
import pytest

from annlab import HNSW, IVFPQ, FlatIndex


def clustered(n, dim=16, n_clusters=20, seed=0, spread=3.0):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_clusters, dim)) * spread
    return (centres[rng.integers(n_clusters, size=n)] + rng.standard_normal((n, dim))).astype(np.float32)


@pytest.fixture(scope="session")
def data():
    X = clustered(1200, seed=1)
    Q = clustered(40, seed=2)
    return X, Q


def build(kind, X, metric="l2", attrs=None, **params):
    dim = X.shape[1]
    if kind == "flat":
        index = FlatIndex(dim, metric)
    elif kind == "hnsw":
        index = HNSW(dim, metric, **{"M": 8, "ef_construction": 64, "seed": 0, **params})
    elif kind == "ivfpq":
        index = IVFPQ(dim, metric, **{"nlist": 16, "m": 4, "nprobe": 4, "seed": 0, **params})
    else:
        raise ValueError(kind)
    for i, x in enumerate(X):
        index.add(i, x, attrs(i) if attrs else {"bucket": i % 100})
    if kind == "ivfpq":
        index.train()
    return index


@pytest.fixture(scope="session")
def hnsw_and_oracle(data):
    X, _ = data
    return build("hnsw", X), build("flat", X)
