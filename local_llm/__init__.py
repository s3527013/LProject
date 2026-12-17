"""
Local GGUF LLM Download, Audit Reporting & Production Service Package (`local_llm`).
"""

from .download import (
    DEFAULT_FILENAME,
    DEFAULT_MODEL_DIR,
    DEFAULT_REPO_ID,
    ensure_local_model,
)
from .production import LumbarProductionPipeline
from .reporter import (
    LlamaCppReporter,
    enrich_patient_prediction,
    predict_and_explain_unseen_scan,
)

__all__ = [
    "DEFAULT_MODEL_DIR",
    "DEFAULT_REPO_ID",
    "DEFAULT_FILENAME",
    "ensure_local_model",
    "LlamaCppReporter",
    "enrich_patient_prediction",
    "predict_and_explain_unseen_scan",
    "LumbarProductionPipeline",
]
