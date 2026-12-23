"""
Package Constants, Label Definitions, and Training Configuration (`lumbar_mtl.config`).
"""

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Anatomical, Sequence, Spinal Level, and Pathology Constants
# ---------------------------------------------------------------------------

SAG_SEQUENCES: tuple[str, ...] = ("T1", "T2")

CANONICAL_CLASSES: tuple[str, ...] = (
    "LDB",
    "Normal IVD",
    "SS",
)

AXIAL_CLASSES: tuple[str, ...] = (  
    "IVD",
    "Posterior Element",
    "Thecal Sac",
    "AAP",
)

# Pixel intensities stored in ground-truth axial segmentation masks
AXIAL_PIXEL_VALUES: dict[str, int] = {
    "IVD": 1,
    "Posterior Element": 2,
    "Thecal Sac": 3,
    "AAP": 4,
}

LEVELS: tuple[str, ...] = (
    "L3-L4",
    "L4-L5",
    "L5-S1",
)

TARGETS: tuple[str, ...] = (
    "herniation",
    "lss",
    "bulge",
)


# ---------------------------------------------------------------------------
# Training & Architecture Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Configuration for dataset paths, splits, model architecture, and training loop."""

    # Dataset paths
    studies_json: Path | str = Path("data/studies.json")
    img_root: Path | str = Path("data/images")
    sag_mask_root: Path | str = Path("data/sag_masks")
    ax_mask_root: Path | str = Path("data/ax_masks")
    ckpt_path: Path | str = Path("checkpoints/hybrid_ax_attn.pt")

    # Experiment & Backbone Architecture Flags (Hybrid default: UNet sag + AttentionUnet ax)
    exp_name: str = "hybrid_ax_attn"
    sag_attention: bool = False
    ax_attention: bool = True
    unet_channels: tuple[int, ...] = (32, 64, 128, 256)

    # Image spatial dimensions (divisible by 8 for 3-stride U-Net / AttentionUnet)
    sag_size: tuple[int, int] = (256, 256)
    ax_size: tuple[int, int] = (256, 256)

    # Patient-disjoint dataset split
    train_frac: float = 0.80
    val_frac: float = 0.10
    seed: int = 42

    # Optimization & DataLoader settings
    epochs: int = 30
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 0

    # Class-imbalance handling
    use_imbalance_handling: bool = True
    oversample_power: float = 0.5

    # Multi-task loss weights
    seg_weight: float = 1.0
    coord_weight: float = 1.0
    cls_weight: float = 1.0
