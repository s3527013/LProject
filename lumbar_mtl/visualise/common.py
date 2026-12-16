"""
Shared Color Palettes, Anatomical Mappings, and Overlay Helpers for Visualizations.
"""

import numpy as np
import torch

from ..config import CANONICAL_CLASSES

# Sagittal overlay palette: LDB=Red, Normal IVD=Green, SS=Blue
SAG_CLASS_COLORS: tuple[tuple[float, float, float], ...] = (
    (0.95, 0.20, 0.20),  # LDB
    (0.20, 0.85, 0.25),  # Normal IVD
    (0.20, 0.55, 1.00),  # SS
)

# Maps each predicted pathology to the primary axial anatomical structure(s) affected
PATHOLOGY_TO_STRUCTURES: dict[str, tuple[str, ...]] = {
    "herniation": ("IVD", "Thecal Sac"),
    "bulge": ("IVD",),
    "lss": ("Thecal Sac",),
}

# Highlight colors for affected structures on clinical report cards
AFFECTED_STRUCTURE_COLORS: dict[str, tuple[float, float, float]] = {
    "IVD": (1.00, 0.55, 0.00),         # Amber-Orange for Disc Bulge / Herniation
    "Thecal Sac": (0.95, 0.15, 0.15),  # Crimson Red for Stenosis / Canal Compression
}

def overlay_sagittal_masks(
    img: torch.Tensor,
    masks: torch.Tensor,
    has_mask: torch.Tensor,
    alpha: float = 0.50,
) -> np.ndarray:
    """Blend 3-channel sagittal masks onto a grayscale sagittal slice.

    Args:
        img: Grayscale sagittal image tensor of shape `(1, H, W)` in `[0, 1]`.
        masks: Binary sagittal mask tensor of shape `(3, H, W)`.
        has_mask: Boolean availability tensor of shape `(3,)`.
        alpha: Overlay opacity in `[0, 1]`.

    Returns:
        RGB float array of shape `(H, W, 3)` clipped to `[0, 1]`.
    """
    rgb = np.repeat(img[0].numpy()[..., None], 3, axis=-1)
    for c_i in range(len(CANONICAL_CLASSES)):
        if has_mask[c_i]:
            m = masks[c_i].numpy() > 0.5
            for ch in range(3):
                rgb[..., ch] = np.where(
                    m,
                    (1.0 - alpha) * rgb[..., ch] + alpha * SAG_CLASS_COLORS[c_i][ch],
                    rgb[..., ch],
                )
    return np.clip(rgb, 0.0, 1.0)
