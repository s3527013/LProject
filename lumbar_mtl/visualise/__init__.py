"""
Visualization Subpackage for `lumbar_mtl`.

Re-exports exploratory data analysis (`eda`), augmentation inspection (`augmentation`),
targeted clinical report cards (`clinical`), and ablation visualizations (`ablation`).
"""

from .ablation import plot_architecture_ablation, plot_imbalance_ablation
from .augmentation import (
    visualize_augmentation_alignment,
    visualize_augmentation_products,
    visualize_augmented_distribution,
)
from .clinical import visualize_affected_findings
from .common import (
    AFFECTED_STRUCTURE_COLORS,
    PATHOLOGY_TO_STRUCTURES,
    SAG_CLASS_COLORS,
    overlay_sagittal_masks,
)
from .eda import visualize_data_distribution

__all__ = [
    "AFFECTED_STRUCTURE_COLORS",
    "PATHOLOGY_TO_STRUCTURES",
    "SAG_CLASS_COLORS",
    "overlay_sagittal_masks",
    "visualize_data_distribution",
    "visualize_augmentation_alignment",
    "visualize_augmentation_products",
    "visualize_augmented_distribution",
    "visualize_affected_findings",
    "plot_imbalance_ablation",
    "plot_architecture_ablation",
]
