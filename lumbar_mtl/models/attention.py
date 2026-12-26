"""
MONAI 2D AttentionUnet Multi-View, Multi-Task Architecture (`attention` backend).

Uses MONAI's 2D `AttentionUnet` with gated decoder skip connections on both the
sagittal (`[T1, T2]`) and axial (`T2`) branches for sharp anatomical mask
boundaries and sub-pixel centroid localization.
"""

from monai.networks.nets import AttentionUnet

from .base import BaseLumbarMTLModel, HookedUNetBranch


def build_attention_unet_branch(
    in_channels: int,
    out_channels: int,
    channels: tuple[int, ...],
    strides: tuple[int, ...],
    dropout: float = 0.0,
) -> HookedUNetBranch:
    """Construct a hooked MONAI 2D `AttentionUnet` branch.

    Args:
        in_channels: Number of input image channels.
        out_channels: Number of output segmentation mask channels.
        channels: Feature channel progression across encoder/decoder stages.
        strides: Downsampling strides between encoder stages.
        dropout: Dropout rate passed to MONAI `AttentionUnet` (default: `0.0`).

    Returns:
        `HookedUNetBranch` yielding `(seg_logits, bottleneck_features)`.
    """
    network = AttentionUnet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        dropout=dropout,
    )
    return HookedUNetBranch(network=network, bottleneck_channels=channels[-1])


class AttentionUNetMTL(BaseLumbarMTLModel):
    """Multi-task model using MONAI 2D AttentionUnet on both sagittal and axial views."""

    BACKEND_NAME: str = "attention"

    def __init__(self, branch_dropout: float = 0.0, **kwargs) -> None:
        """Initialize the dual AttentionUnet multi-task model.

        Args:
            branch_dropout: Dropout probability inside each `AttentionUnet` branch.
            **kwargs: Forwarded to `BaseLumbarMTLModel` (e.g., `channels`, `dropout`).
        """
        self.branch_dropout = branch_dropout
        super().__init__(**kwargs)

    @property
    def architecture_description(self) -> str:
        return "Sagittal=AttentionUnet | Axial=AttentionUnet"

    def _build_sag_branch(self) -> HookedUNetBranch:
        return build_attention_unet_branch(
            in_channels=2,
            out_channels=self.num_sag_classes * 2,
            channels=self.channels,
            strides=self.strides,
            dropout=self.branch_dropout,
        )

    def _build_ax_branch(self) -> HookedUNetBranch:
        return build_attention_unet_branch(
            in_channels=1,
            out_channels=self.num_ax_classes,
            channels=self.channels,
            strides=self.strides,
            dropout=self.branch_dropout,
        )
