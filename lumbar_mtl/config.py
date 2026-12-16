"""
Canonical Constants and Training Configuration for the Lumbar Spine MTL Pipeline.
"""

from dataclasses import dataclass
from pathlib import Path

# Evaluated lumbar intervertebral disc levels
LEVELS: tuple[str, ...] = ("L3-L4", "L4-L5", "L5-S1")

# Multi-label binary pathology targets predicted per spinal level
TARGETS: tuple[str, ...] = ("herniation", "lss", "bulge")

# Sagittal sequences and canonical sagittal segmentation classes
SAG_SEQUENCES: tuple[str, ...] = ("T1_TSE_SAG", "T2_TSE_SAG")
CANONICAL_CLASSES: tuple[str, ...] = ("LDB", "Normal IVD", "SS")

# 4-class axial anatomical structures and their exact grayscale pixel values in PNG masks
AXIAL_CLASSES: tuple[str, ...] = ("IVD", "Posterior Element", "Thecal Sac", "AAP")
AXIAL_PIXEL_VALUES: tuple[int, ...] = (50, 100, 150, 200)


@dataclass
class TrainConfig:
    """Hyperparameters, dataset paths, and loss/imbalance settings for MONAI 2D U-Net MTL."""

    # Dataset & mask paths
    studies_json: Path | str = Path("data/studies.json")
    img_root: Path | str = Path("data/prepared/mri")
    sag_mask_root: Path | str = Path("sag_masks")
    ax_mask_root: Path | str = Path("ax_mask")
    ckpt_path: Path | str = Path("checkpoints/lumbar_monai_mtl_best.pt")

    # Input image dimensions (height, width)
    sag_size: tuple[int, int] = (256, 256)
    ax_size: tuple[int, int] = (256, 256)

    # MONAI 2D U-Net encoder/decoder channel progression
    unet_channels: tuple[int, ...] = (32, 64, 128, 256)

    # Patient-disjoint split fractions & random seed
    train_frac: float = 0.70
    val_frac: float = 0.15
    seed: int = 42

    # Optimization & batch settings
    epochs: int = 30
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0

    # Multi-task objective weights
    seg_weight: float = 1.0
    coord_weight: float = 0.5
    cls_weight: float = 1.0

    # Class-imbalance handling (set False for uniform shuffle + unweighted BCE ablation)
    use_imbalance_handling: bool = True
    oversample_power: float = 0.5
