"""
MONAI 2D Residual UNet Multi-View, Multi-Task Architecture (`unet` backend).

Uses MONAI's 2D residual `UNet` with batch normalization on both the sagittal
(`[T1, T2]`) and axial (`T2`) branches to preserve subtle intensity gradients
across anatomical regions and pathology classification heads.
"""

from monai.networks.nets import UNet as MonaiUNet

from .base import BaseLumbarMTLModel, HookedUNetBranch


def build_residual_unet_branch(
    in_channels: int,
    out_channels: int,
    channels: tuple[int, ...],
    strides: tuple[int, ...],
    num_res_units: int = 2,
    norm: str = "BATCH",
) -> HookedUNetBranch:
    """Construct a hooked MONAI 2D residual `UNet` branch.

    Args:
        in_channels: Number of input image channels.
        out_channels: Number of output segmentation mask channels.
        channels: Feature channel progression across U-Net encoder/decoder stages.
        strides: Downsampling strides between U-Net stages.
        num_res_units: Number of residual convolutional blocks per stage.
        norm: Normalization layer type passed to MONAI `UNet` (default: `"BATCH"`).

    Returns:
        `HookedUNetBranch` yielding `(seg_logits, bottleneck_features)`.
    """
    network = MonaiUNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
        norm=norm,
    )
    return HookedUNetBranch(network=network, bottleneck_channels=channels[-1])


class ResidualUNetMTL(BaseLumbarMTLModel):
    """Multi-task model using MONAI 2D Residual UNet on both sagittal and axial views."""

    BACKEND_NAME: str = "unet"

    def __init__(
        self,
        num_res_units: int = 2,
        norm: str = "BATCH",
        **kwargs,
    ) -> None:
        """Initialize the dual Residual UNet multi-task model.

        Args:
            num_res_units: Number of residual blocks per encoder/decoder stage.
            norm: Normalization type passed to MONAI `UNet`.
            **kwargs: Forwarded to `BaseLumbarMTLModel` (e.g., `channels`, `dropout`).
        """
        self.num_res_units = num_res_units
        self.norm = norm
        super().__init__(**kwargs)

    @property
    def architecture_description(self) -> str:
        return "Sagittal=Residual UNet | Axial=Residual UNet"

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
        return build_residual_unet_branch(
            in_channels=1,
            out_channels=self.num_ax_classes,
            channels=self.channels,
            strides=self.strides,
            num_res_units=self.num_res_units,
            norm=self.norm,
        )
