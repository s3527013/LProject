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
from .metrics import (
    ThresholdMap,
    bootstrap_test_comparison,
    evaluate,
    find_optimal_f1_thresholds,
)
from .models import (
    MODEL_REGISTRY,
    AttentionUNetMTL,
    BaseLumbarMTLModel,
    HookedUNetBranch,
    HybridUNetMTL,
    ResidualUNetMTL,
    ReverseHybridUNetMTL,
    SoftArgmax2D,
    build_attention_unet_branch,
    build_model,
    build_residual_unet_branch,
)
from .prepare import audit_missing_sagittal_masks, build_studies_json, scan_sagittal_masks
from .production import LumbarProductionPipeline
from .train import (
    ExperimentResult,
    summarize_task_winners,
    train,
)
from .visualise import (
    plot_architecture_ablation,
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
    # Models & Losses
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
    "LumbarSpineMTLLoss",
    # Metrics & Training
    "ThresholdMap",
    "evaluate",
    "find_optimal_f1_thresholds",
    "bootstrap_test_comparison",
    "ExperimentResult",
    "train",
    "summarize_task_winners",
    # Inference, Production & Diagnostics
    "AXIAL_CLASS_COLORS",
    "render_axial_multiclass_overlay",
    "load_trained_model",
    "predict_and_plot_patient",
    "plot_test_diagnostics",
    "export_predictions",
    "LumbarProductionPipeline",
    # Visualizations (`lumbar_mtl.visualise`)
    "visualize_data_distribution",
    "visualize_augmentation_alignment",
    "visualize_augmentation_products",
    "visualize_augmented_distribution",
    "visualize_affected_findings",
    "plot_imbalance_ablation",
    "plot_architecture_ablation",
]
