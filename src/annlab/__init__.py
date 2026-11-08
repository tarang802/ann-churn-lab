"""Small from-scratch search library for measuring ANN accuracy under filters and churn."""

from .flat import FlatIndex
from .hnsw import HNSW
from .hybrid import HybridSearcher, reciprocal_rank_fusion
from .ivfpq import IVFPQ
from .keyword import KeywordIndex
from .metrics import GroundTruth, MismatchedDataError, evaluate_recall

__all__ = [
    "FlatIndex",
    "HNSW",
    "IVFPQ",
    "KeywordIndex",
    "HybridSearcher",
    "reciprocal_rank_fusion",
    "GroundTruth",
    "MismatchedDataError",
    "evaluate_recall",
]

__version__ = "0.1.0"
