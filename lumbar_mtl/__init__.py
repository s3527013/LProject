"""
Lumbar Spine 2D Multi-View Multi-Task Learning Package.

Re-exports canonical constants, data preparation utilities, PyTorch datasets,
MONAI 2D U-Net multi-task models, masked losses, per-structure & per-level
evaluation metrics, training runners, visualization helpers, and `llama-cpp-python`
production reporting pipelines.
"""

from .config import (
    AXIAL_CLASSES,
    AXIAL_PIXEL_VALUES,
    CANONICAL_CLASSES,
    LEVELS,
    SAG_SEQUENCES,
    TARGETS,
    TrainConfig,
)
from .dataset import (
    LumbarSpineStudyDataset,
    LumbarSyncAugment,
    build_imbalance_sampler_and_weights,
    split_patients,
)
from .infer import (
    AXIAL_CLASS_COLORS,
    export_predictions,
    load_trained_model,
    plot_test_diagnostics,
    predict_and_plot_patient,
    render_axial_multiclass_overlay,
)
from .llm_reporter import (
    LlamaCppReporter,
    enrich_patient_prediction,
    predict_and_explain_unseen_scan,
)
from .losses import LumbarSpineMTLLoss
from .metrics import ThresholdMap, evaluate, find_optimal_f1_thresholds
from .model import LumbarSpineMONAIMTLModel, MONAIUNetBranch, SoftArgmax2D
from .prepare import audit_missing_sagittal_masks, build_studies_json, scan_sagittal_masks
from .production import LumbarProductionPipeline
from .train import train_monai_mtl

__all__ = [
    # Constants & Config
    "AXIAL_CLASSES",
    "AXIAL_PIXEL_VALUES",
    "CANONICAL_CLASSES",
    "LEVELS",
    "SAG_SEQUENCES",
    "TARGETS",
    "TrainConfig",
    # Preparation
    "scan_sagittal_masks",
    "audit_missing_sagittal_masks",
    "build_studies_json",
    # Dataset & Splitting
    "LumbarSpineStudyDataset",
    "LumbarSyncAugment",
    "build_imbalance_sampler_and_weights",
    "split_patients",
    # Model & Losses
    "LumbarSpineMONAIMTLModel",
    "MONAIUNetBranch",
    "SoftArgmax2D",
    "LumbarSpineMTLLoss",
    # Metrics & Training
    "ThresholdMap",
    "evaluate",
    "find_optimal_f1_thresholds",
    "train_monai_mtl",
    # Inference & Visualization
    "AXIAL_CLASS_COLORS",
    "render_axial_multiclass_overlay",
    "load_trained_model",
    "predict_and_plot_patient",
    "plot_test_diagnostics",
    "export_predictions",
    # Local LLM & Production Reporting
    "LlamaCppReporter",
    "enrich_patient_prediction",
    "predict_and_explain_unseen_scan",
    "LumbarProductionPipeline",
]
