"""
MONAI 2D U-Net Multi-View, Multi-Task Architecture.

Combines dual MONAI 2D residual U-Net branches (sagittal `[T1, T2]` and shared
axial `T2`) with differentiable 2D Soft-Argmax centroid localization and a
cross-view pathology classification head predicting herniation, LSS, and bulge
per spinal level.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import UNet as MonaiUNet

from .config import CANONICAL_CLASSES, LEVELS, TARGETS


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
        # until reaching the innermost bottleneck ResidualUnit (256 channels)
        node = self.unet.model
        while isinstance(node, nn.Sequential) and len(node) >= 2 and hasattr(node[1], "submodule"):
            node = node[1].submodule
        node.register_forward_hook(self._save_bottleneck)

    def _save_bottleneck(self, _module: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        self._bottleneck_feat = out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seg_logits = self.unet(x)
        assert self._bottleneck_feat is not None, "Bottleneck hook did not fire."
        return seg_logits, self._bottleneck_feat

class SoftArgmax2D(nn.Module):
    """Differentiable 2D spatial centroid extractor returning normalized `(y, x)` in `[0, 1]`."""

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        b, c, h, w = logits.shape
        probs = F.softmax(logits.view(b, c, -1), dim=-1).view(b, c, h, w)

        ys = torch.linspace(0.0, 1.0, h, device=logits.device, dtype=logits.dtype)
        xs = torch.linspace(0.0, 1.0, w, device=logits.device, dtype=logits.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        exp_y = (probs * grid_y).sum(dim=(-2, -1))
        exp_x = (probs * grid_x).sum(dim=(-2, -1))
        return torch.stack([exp_y, exp_x], dim=-1)


class LumbarSpineMONAIMTLModel(nn.Module):
    """MONAI 2D U-Net Multi-Task Model for Region Segmentation, Localization & Pathology."""

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        num_sag_classes: int = len(CANONICAL_CLASSES),
        num_levels: int = len(LEVELS),
        num_targets: int = len(TARGETS),
    ) -> None:
        super().__init__()
        self.num_sag_classes = num_sag_classes
        strides = tuple(2 for _ in range(len(channels) - 1))

        # 1. Sagittal U-Net: [T1, T2] (2 ch) -> 2 * num_sag_classes masks (3 T1 + 3 T2 = 6 ch)
        self.sag_unet = MONAIUNetBranch(
            in_channels=2,
            out_channels=num_sag_classes * 2,
            channels=channels,
            strides=strides,
        )

        # 2. Axial U-Net: shared across L3-L4, L4-L5, L5-S1 -> 1 region mask per slice
        self.ax_unet = MONAIUNetBranch(
            in_channels=1,
            out_channels=1,
            channels=channels,
            strides=strides,
        )

        # 3. Spatial Localization Heads
        self.soft_argmax = SoftArgmax2D()
        self.sag_locator = SoftArgmax2D()

        # 4. Cross-View Pathology Classifier (per spinal level)
        feat_dim = channels[-1]
        self.level_embed = nn.Embedding(num_levels, 32)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * 2 + 32 + 2, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_targets),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        n_cls = self.num_sag_classes

        # --- A. Sagittal Branch ---
        sag_in = torch.cat([batch["sag_t1_img"], batch["sag_t2_img"]], dim=1)
        sag_logits, sag_bottleneck = self.sag_unet(sag_in)

        sag_t1_logits = sag_logits[:, :n_cls]          # (B, 3, H_sag, W_sag)
        sag_t2_logits = sag_logits[:, n_cls:]          # (B, 3, H_sag, W_sag)
        sag_global = F.adaptive_avg_pool2d(sag_bottleneck, 1).flatten(1)
        sag_region_coords = self.sag_locator(sag_t2_logits)  # (B, 3, 2)

        # --- B. Axial Branch (All 3 levels processed in parallel) ---
        ax_imgs = batch["ax_imgs"]  # (B, 3, 1, H_ax, W_ax)
        b, l, c, h, w = ax_imgs.shape
        ax_flat = ax_imgs.view(b * l, c, h, w)

        ax_logits_flat, ax_bottleneck = self.ax_unet(ax_flat)
        ax_logits = ax_logits_flat.view(b, l, 1, h, w)
        ax_coords = self.soft_argmax(ax_logits_flat).view(b, l, 2)

        attn_weights = F.interpolate(
            torch.sigmoid(ax_logits_flat),
            size=ax_bottleneck.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        ax_pooled = (ax_bottleneck * (1.0 + attn_weights)).mean(dim=(-2, -1)).view(b, l, -1)

        # --- C. Per-Level Pathology Fusion & Classification ---
        level_ids = torch.arange(l, device=ax_imgs.device).unsqueeze(0).expand(b, l)
        lvl_emb = self.level_embed(level_ids)
        sag_ctx = sag_global.unsqueeze(1).expand(b, l, -1)

        fused = torch.cat([ax_pooled, sag_ctx, lvl_emb, ax_coords], dim=-1)
        pathology_logits = self.classifier(fused)

        return {
            "sag_t1_logits": sag_t1_logits,
            "sag_t2_logits": sag_t2_logits,
            "sag_region_coords": sag_region_coords,
            "ax_logits": ax_logits,
            "ax_coords": ax_coords,
            "pathology_logits": pathology_logits,
        }
