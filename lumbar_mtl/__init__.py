"""
Lumbar Spine 2D Multi-View Multi-Task Learning Package.

Re-exports core constants, data preparation utilities, PyTorch datasets,
MONAI U-Net models, masked multi-task losses, evaluation metrics, training
runners, and inference/visualization helpers.
"""

from .config import CANONICAL_CLASSES, LEVELS, SAG_SEQUENCES, TARGETS, TrainConfig
from .dataset import (
    LumbarSpineStudyDataset,
    LumbarSyncAugment,
    build_imbalance_sampler_and_weights,
    split_patients,
)
from .infer import export_predictions, load_trained_model, predict_and_plot_patient,plot_test_diagnostics
from .losses import LumbarSpineMTLLoss
from .metrics import evaluate
from .model import LumbarSpineMONAIMTLModel, MONAIUNetBranch, SoftArgmax2D
from .prepare import audit_missing_sagittal_masks, build_studies_json, scan_sagittal_masks
from .train import train_monai_mtl
from .llm_reporter import LlamaCppReporter, predict_and_explain_unseen_scan
from .production import LumbarProductionPipeline

__all__ = [
    "CANONICAL_CLASSES",
    "LEVELS",
    "SAG_SEQUENCES",
    "TARGETS",
    "TrainConfig",
    "scan_sagittal_masks",
    "audit_missing_sagittal_masks",
    "build_studies_json",
    "LumbarSpineStudyDataset",
    "LumbarSyncAugment",
    "build_imbalance_sampler_and_weights",
    "split_patients",
    "LumbarSpineMTLLoss",
    "evaluate",
    "LumbarSpineMONAIMTLModel",
    "MONAIUNetBranch",
    "SoftArgmax2D",
    "train_monai_mtl",
    "load_trained_model",
    "predict_and_plot_patient",
    "export_predictions",
    "plot_test_diagnostics",
    "LlamaCppReporter",
    "predict_and_explain_unseen_scan",
    "LumbarProductionPipeline"
]
