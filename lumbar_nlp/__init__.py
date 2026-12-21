"""Lumbar Spine Radiology NLP Extraction Package.

Provides offline, GPU-accelerated clinical entity classification for lumbar
MRI reports across spinal levels L3-L4, L4-L5, and L5-S1 using llama-cpp-python.
"""

from .config import AppConfig
from .engine import LocalLLMEngine, ensure_local_model
from .pipeline import ClinicalExtractionPipeline

__all__ = [
    "AppConfig",
    "ClinicalExtractionPipeline",
    "LocalLLMEngine",
    "ensure_local_model",
]
