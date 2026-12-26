"""
MONAI 2D Hybrid Multi-View, Multi-Task Architecture (`hybrid` backend).

Combines:
    1. Sagittal Branch: MONAI 2D Residual `UNet` (`[T1, T2]` -> `2 * num_sag_classes`)
       to preserve subtle intensity gradients for pathology classification.
    2. Axial Branch: MONAI 2D `AttentionUnet` (`T2` -> `num_ax_classes`) with
       gated decoder skip connections for sharp anatomical boundaries and
       sub-pixel centroid localization.
"""

from .attention import build_attention_unet_branch
from .base import BaseLumbarMTLModel, HookedUNetBranch
from .unet import build_residual_unet_branch


class HybridUNetMTL(BaseLumbarMTLModel):
    """Hybrid multi-task model pairing a Residual UNet sagittal branch with an AttentionUnet axial branch."""

    BACKEND_NAME: str = "hybrid"

    def __init__(
        self,
        num_res_units: int = 2,
        norm: str = "BATCH",
        ax_branch_dropout: float = 0.0,
        **kwargs,
    ) -> None:
        """Initialize the Hybrid multi-task model.

        Args:
            num_res_units: Number of residual blocks per stage in the sagittal `UNet`.
            norm: Normalization type passed to the sagittal `UNet` (default: `"BATCH"`).
            ax_branch_dropout: Dropout rate passed to the axial `AttentionUnet` (default: `0.0`).
            **kwargs: Forwarded to `BaseLumbarMTLModel` (e.g., `channels`, `dropout`).
        """
        self.num_res_units = num_res_units
        self.norm = norm
        self.ax_branch_dropout = ax_branch_dropout
        super().__init__(**kwargs)

    @property
    def architecture_description(self) -> str:
        return "Sagittal=Residual UNet | Axial=AttentionUnet"

    def _build_sag_branch(self) -> HookedUNetBranch:
        return build_residual_unet_branch(
            in_channels=2,
            out_channels=self.num_sag_classes * 2,
            channels=self.channels,
            strides=self.strides,
            num_res_units=self.num_res_units,
            norm=self.norm,
        )

    def _build_ax_branch(self) -> HookedUNetBranch:
        return build_attention_unet_branch(
            in_channels=1,
            out_channels=self.num_ax_classes,
            channels=self.channels,
            strides=self.strides,
            dropout=self.ax_branch_dropout,
        )

class ReverseHybridUNetMTL(BaseLumbarMTLModel):
    """Reverse hybrid model: AttentionUnet on sagittal + Residual UNet on axial."""

    BACKEND_NAME: str = "reverse_hybrid"

    def __init__(self, num_res_units: int = 2, norm: str = "BATCH", sag_branch_dropout: float = 0.0, **kwargs) -> None:
        self.num_res_units = num_res_units
        self.norm = norm
        self.sag_branch_dropout = sag_branch_dropout
        super().__init__(**kwargs)

    @property
    def architecture_description(self) -> str:
        return "Sagittal=AttentionUnet | Axial=Residual UNet"

    def _build_sag_branch(self) -> HookedUNetBranch:
        return build_attention_unet_branch(
            in_channels=2, out_channels=self.num_sag_classes * 2,
            channels=self.channels, strides=self.strides, dropout=self.sag_branch_dropout,
        )

    def _build_ax_branch(self) -> HookedUNetBranch:
        return build_residual_unet_branch(
            in_channels=1, out_channels=self.num_ax_classes,
            channels=self.channels, strides=self.strides, num_res_units=self.num_res_units, norm=self.norm,
        )
