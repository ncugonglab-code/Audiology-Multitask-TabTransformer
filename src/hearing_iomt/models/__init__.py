from typing import Any

from .joint_mtl import JointMTLClassifier
from .numeric_transformer import (
    NumericFeatureTransformer,
    OriginalNumericTabTransformerBackbone,
)

__all__ = [
    "BaselineDependencyError",
    "JointMTLClassifier",
    "NumericFeatureTransformer",
    "OriginalNumericTabTransformerBackbone",
    "make_baseline",
]


def __getattr__(name: str) -> Any:
    if name in {"BaselineDependencyError", "make_baseline"}:
        from . import baselines

        return getattr(baselines, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
