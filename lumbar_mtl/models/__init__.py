"""
Lumbar Spine Multi-Task Model Package.

Exposes `BaseLumbarMTLModel`, concrete architectures (`ResidualUNetMTL`,
`AttentionUNetMTL`, `HybridUNetMTL`), `MODEL_REGISTRY`, and `build_model()`.
"""

from typing import Any

from .attention import AttentionUNetMTL, build_attention_unet_branch
from .base import BaseLumbarMTLModel, HookedUNetBranch, SoftArgmax2D
from .hybrid import HybridUNetMTL,ReverseHybridUNetMTL
from .unet import ResidualUNetMTL, build_residual_unet_branch

MODEL_REGISTRY: dict[str, type[BaseLumbarMTLModel]] = {
    "unet": ResidualUNetMTL,
    "attention": AttentionUNetMTL,
    "hybrid": HybridUNetMTL,
    "reverse_hybrid": ReverseHybridUNetMTL,
}


def build_model(backend: str = "hybrid", **kwargs: Any) -> BaseLumbarMTLModel:
    """Instantiate a registered Lumbar MTL model backend by name."""
    key = backend.lower().strip()
    if key not in MODEL_REGISTRY:
        available = ", ".join(f"'{k}'" for k in MODEL_REGISTRY)
        raise ValueError(f"Unknown model backend '{backend}'. Available: {available}.")
    return MODEL_REGISTRY[key](**kwargs)


__all__ = [
    "BaseLumbarMTLModel",
    "HookedUNetBranch",
    "SoftArgmax2D",
    "ResidualUNetMTL",
    "AttentionUNetMTL",
    "HybridUNetMTL",
    "ReverseHybridUNetMTL",
    "build_residual_unet_branch",
    "build_attention_unet_branch",
    "MODEL_REGISTRY",
    "build_model",
]
