"""Model registry: name -> SignPredictor class."""

from .base import SignPredictor
from .heuristics import BalanceTheory, MajorityClass, StatusTheory, TrustPropagation
from .leskovec import LeskovecLR
from .random_walk import RandomWalkEmbedding
from .sgcn import SGCN

MODELS: dict[str, type[SignPredictor]] = {
    "majority": MajorityClass,
    "status": StatusTheory,
    "balance": BalanceTheory,
    "trust": TrustPropagation,
    "leskovec": LeskovecLR,
    "random-walk": RandomWalkEmbedding,
    "sgcn": SGCN,
}

__all__ = ["MODELS", "SignPredictor", "MajorityClass", "StatusTheory", "BalanceTheory",
           "TrustPropagation", "LeskovecLR", "RandomWalkEmbedding", "SGCN"]
