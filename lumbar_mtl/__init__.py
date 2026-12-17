"""
Lumbar Spine 2D Multi-View Multi-Task Learning Package (`lumbar_mtl`).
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
from .losses import LumbarSpineMTLLoss
from .metrics import ThresholdMap, evaluate, find_optimal_f1_thresholds
from .model import LumbarSpineMONAIMTLModel, MONAIUNetBranch, SoftArgmax2D
from .prepare import audit_missing_sagittal_masks, build_studies_json, scan_sagittal_masks
from .train import train_monai_mtl
from .visualise import (
    plot_imbalance_ablation,
    visualize_affected_findings,
    visualize_augmentation_alignment,
    visualize_augmentation_products,
    visualize_augmented_distribution,
    visualize_data_distribution,
)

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
    # Inference & Diagnostics
    "AXIAL_CLASS_COLORS",
    "render_axial_multiclass_overlay",
    "load_trained_model",
    "predict_and_plot_patient",
    "plot_test_diagnostics",
    "export_predictions",
    # Visualizations (`lumbar_mtl.visualise`)
    "visualize_data_distribution",
    "visualize_augmentation_alignment",
    "visualize_augmentation_products",
    "visualize_augmented_distribution",
    "visualize_affected_findings",
    "plot_imbalance_ablation",
]
