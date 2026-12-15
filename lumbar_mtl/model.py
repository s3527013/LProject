"""
MONAI 2D U-Net Multi-View, Multi-Task Architecture.

Combines dual MONAI 2D residual U-Net branches:
    1. Sagittal U-Net (`[T1, T2]` -> `2 * num_sag_classes` channels) for sagittal
       region segmentation (`LDB`, `Normal IVD`, `SS`) and sagittal centroid extraction.
    2. Shared Axial U-Net (`T2` -> `num_ax_classes` channels) for 4-class axial
       anatomical segmentation (`IVD`, `Posterior Element`, `Thecal Sac`, `AAP`)
       and per-structure normalized `(y, x)` centroid localization.
    3. Cross-View Pathology Classification Head fusing region-guided axial features,
       global sagittal context, level embeddings, and all 4 axial structure centroids
       to predict logits for `herniation`, `lss`, and `bulge` per spinal level.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import UNet as MonaiUNet

from .config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS, TARGETS

class MONAIUNetBranch(nn.Module):
    """Wraps MONAI's 2D `UNet` to return both segmentation logits and bottleneck features."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        strides: tuple[int, ...] = (2, 2, 2),
        num_res_units: int = 2,
    ) -> None:
        """Initialize the MONAI 2D U-Net branch and attach a bottleneck forward hook.

        Args:
            in_channels: Number of input image channels.
            out_channels: Number of output segmentation mask channels.
            channels: Feature channel progression across U-Net encoder/decoder stages.
            strides: Downsampling strides between U-Net stages.
            num_res_units: Number of residual convolutional blocks per stage.
        """
        super().__init__()
        self.unet = MonaiUNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            strides=strides,
            num_res_units=num_res_units,
            norm="BATCH",
        )
        self.bottleneck_dim = channels[-1]
        self._bottleneck_feat: torch.Tensor | None = None

        # Walk down MONAI's nested Sequential(down, SkipConnection, up) blocks
        # until reaching the innermost bottleneck ResidualUnit (channels[-1] features)
        node = self.unet.model
        while (
            isinstance(node, nn.Sequential)
            and len(node) >= 2
            and hasattr(node[1], "submodule")
        ):
            node = node[1].submodule
        node.register_forward_hook(self._save_bottleneck)

    def _save_bottleneck(self, _module: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        """Forward hook capturing the deepest spatial feature map prior to upsampling."""
        self._bottleneck_feat = out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass through the MONAI 2D U-Net.

        Args:
            x: Input image tensor of shape `(B, in_channels, H, W)`.

        Returns:
            Tuple of `(seg_logits, bottleneck_features)`.
        """
        seg_logits = self.unet(x)
        assert self._bottleneck_feat is not None, "Bottleneck hook did not fire."
        return seg_logits, self._bottleneck_feat

class SoftArgmax2D(nn.Module):
    """Differentiable 2D spatial centroid extractor returning normalized `(y, x)` in `[0, 1]`."""

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Compute expected normalized spatial coordinates via 2D spatial softmax.

        Args:
            logits: Spatial activation map of shape `(B, C, H, W)`.

        Returns:
            Coordinate tensor of shape `(B, C, 2)` ordered as `(y, x)`.
        """
        b, c, h, w = logits.shape
        probs = F.softmax(logits.view(b, c, -1), dim=-1).view(b, c, h, w)

        ys = torch.linspace(0.0, 1.0, h, device=logits.device, dtype=logits.dtype)
        xs = torch.linspace(0.0, 1.0, w, device=logits.device, dtype=logits.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        exp_y = (probs * grid_y).sum(dim=(-2, -1))
        exp_x = (probs * grid_x).sum(dim=(-2, -1))
        return torch.stack([exp_y, exp_x], dim=-1)

class LumbarSpineMONAIMTLModel(nn.Module):
    """MONAI 2D U-Net Multi-Task Model for Multi-Structure Segmentation, Localization & Pathology."""

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        num_sag_classes: int = len(CANONICAL_CLASSES),
        num_ax_classes: int = len(AXIAL_CLASSES),
        num_levels: int = len(LEVELS),
        num_targets: int = len(TARGETS),
    ) -> None:
        """Initialize sagittal/axial U-Net encoders, locators, and pathology classifier.

        Args:
            channels: Channel progression passed to both MONAI 2D U-Net branches.
            num_sag_classes: Number of sagittal anatomical/pathology classes (default: 3).
            num_ax_classes: Number of axial anatomical classes (default: 4 — IVD,
                Posterior Element, Thecal Sac, AAP).
            num_levels: Number of axial spinal levels per patient (default: 3).
            num_targets: Number of binary pathology predictions per level (default: 3).
        """
        super().__init__()
        self.num_sag_classes = num_sag_classes
        self.num_ax_classes = num_ax_classes
        self.num_levels = num_levels
        strides = tuple(2 for _ in range(len(channels) - 1))

        # 1. Sagittal U-Net: [T1, T2] (2 ch) -> 2 * num_sag_classes masks (3 T1 + 3 T2 = 6 ch)
        self.sag_unet = MONAIUNetBranch(
            in_channels=2,
            out_channels=num_sag_classes * 2,
            channels=channels,
            strides=strides,
        )

        # 2. Axial U-Net: shared across L3-L4, L4-L5, L5-S1 -> 4 anatomical region masks per slice
        self.ax_unet = MONAIUNetBranch(
            in_channels=1,
            out_channels=num_ax_classes,
            channels=channels,
            strides=strides,
        )

        # 3. Spatial Localization Heads
        self.soft_argmax = SoftArgmax2D()
        self.sag_locator = SoftArgmax2D()

        # 4. Cross-View Pathology Classifier (per spinal level)
        # Input features: axial pooled (D) + sagittal global (D) + level embed (32) + 4x2 coords (8)
        feat_dim = channels[-1]
        coord_dim = num_ax_classes * 2
        self.level_embed = nn.Embedding(num_levels, 32)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * 2 + 32 + coord_dim, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_targets),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Execute multi-view forward pass across sagittal and axial inputs.

        Args:
            batch: Dictionary containing `sag_t1_img`, `sag_t2_img`, and `ax_imgs`.

        Returns:
            Dictionary containing:
                - `sag_t1_logits`: `(B, 3, H_sag, W_sag)`
                - `sag_t2_logits`: `(B, 3, H_sag, W_sag)`
                - `sag_region_coords`: `(B, 3, 2)` normalized `(y, x)` per sagittal class
                - `ax_logits`: `(B, 3_levels, 4_regions, H_ax, W_ax)`
                - `ax_coords`: `(B, 3_levels, 4_regions, 2)` normalized `(y, x)` per axial region
                - `pathology_logits`: `(B, 3_levels, 3_targets)` logits for `[herniation, lss, bulge]`
        """
        n_sag = self.num_sag_classes
        n_ax = self.num_ax_classes

        # --- A. Sagittal Branch ---
        sag_in = torch.cat([batch["sag_t1_img"], batch["sag_t2_img"]], dim=1)
        sag_logits, sag_bottleneck = self.sag_unet(sag_in)

        sag_t1_logits = sag_logits[:, :n_sag]                  # (B, 3, H_sag, W_sag)
        sag_t2_logits = sag_logits[:, n_sag:]                  # (B, 3, H_sag, W_sag)
        sag_global = F.adaptive_avg_pool2d(sag_bottleneck, 1).flatten(1)
        sag_region_coords = self.sag_locator(sag_t2_logits)    # (B, 3, 2)

        # --- B. Axial Branch (All 3 levels x 4 anatomical regions) ---
        ax_imgs = batch["ax_imgs"]  # (B, 3, 1, H_ax, W_ax)
        b, l, c, h, w = ax_imgs.shape
        ax_flat = ax_imgs.view(b * l, c, h, w)

        ax_logits_flat, ax_bottleneck = self.ax_unet(ax_flat)
        ax_logits = ax_logits_flat.view(b, l, n_ax, h, w)               # (B, 3, 4, H_ax, W_ax)
        ax_coords = self.soft_argmax(ax_logits_flat).view(b, l, n_ax, 2)  # (B, 3, 4, 2)

        # Region-guided spatial pooling across all 4 predicted anatomical structures
        attn_weights = F.interpolate(
            torch.sigmoid(ax_logits_flat),
            size=ax_bottleneck.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )  # (B*L, 4, H_b, W_b)
        combined_attn = attn_weights.max(dim=1, keepdim=True).values
        ax_pooled = (ax_bottleneck * (1.0 + combined_attn)).mean(dim=(-2, -1)).view(b, l, -1)

        # --- C. Per-Level Pathology Fusion & Classification ---
        level_ids = torch.arange(l, device=ax_imgs.device).unsqueeze(0).expand(b, l)
        lvl_emb = self.level_embed(level_ids)                  # (B, 3, 32)
        sag_ctx = sag_global.unsqueeze(1).expand(b, l, -1)     # (B, 3, D)
        ax_coords_flat = ax_coords.view(b, l, n_ax * 2)        # (B, 3, 8)

        fused = torch.cat([ax_pooled, sag_ctx, lvl_emb, ax_coords_flat], dim=-1)
        pathology_logits = self.classifier(fused)              # (B, 3, 3)

        return {
            "sag_t1_logits": sag_t1_logits,
            "sag_t2_logits": sag_t2_logits,
            "sag_region_coords": sag_region_coords,
            "ax_logits": ax_logits,
            "ax_coords": ax_coords,
            "pathology_logits": pathology_logits,
        }
