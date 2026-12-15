"""
Configuration and Canonical Constants for the Lumbar Spine MTL Package.

Defines the anatomical spinal levels, binary pathology targets, canonical
sagittal mask labels, expected MRI sequences, and the `TrainConfig` dataclass
governing filesystem paths, image dimensions, and training hyperparameters.
"""

from dataclasses import dataclass
from pathlib import Path

# Target lumbar intervertebral disc levels evaluated across axial slices
LEVELS: tuple[str, ...] = ("L3-L4", "L4-L5", "L5-S1")

# Binary clinical pathology targets predicted per spinal level
TARGETS: tuple[str, ...] = ("herniation", "lss", "bulge")

# Canonical sagittal segmentation mask classes ordered by tensor channel index
CANONICAL_CLASSES: tuple[str, ...] = ("LDB", "Normal IVD", "SS")

# Expected sagittal MRI sequences stacked along the sagittal branch channel dimension
SAG_SEQUENCES: tuple[str, ...] = ("T1_TSE_SAG", "T2_TSE_SAG")

AXIAL_CLASSES: tuple[str, ...] = ("IVD", "Posterior Element", "Thecal Sac", "AAP")
AXIAL_PIXEL_VALUES: tuple[int, ...] = (50, 100, 150, 200)



@dataclass
class TrainConfig:
    """Central configuration for paths, image dimensions, and hyperparameters."""

    # Filesystem paths
    root_path: Path = Path(".")
    studies_json: Path = Path("data/studies.json")
    img_root: Path = Path("data/prepared/mri")
    sag_mask_root: Path = Path("sag_masks")
    ax_mask_root: Path = Path("ax_mask")
    ckpt_path: Path = Path("checkpoints/lumbar_monai_mtl_best.pt")

    # Spatial resolution and architecture sizing
    sag_size: tuple[int, int] = (256, 256)
    ax_size: tuple[int, int] = (256, 256)
    unet_channels: tuple[int, ...] = (32, 64, 128, 256)

    # Dataset splitting and class-imbalance controls
    train_frac: float = 0.70
    val_frac: float = 0.15
    oversample_power: float = 0.5
    seed: int = 42

    # Optimization hyperparameters
    epochs: int = 30
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 0

    # Multi-task loss objective weights
    seg_weight: float = 1.0
    coord_weight: float = 0.5
    cls_weight: float = 1.0
