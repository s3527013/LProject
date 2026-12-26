"""
Base Multi-View, Multi-Task Architecture Interface for Lumbar Spine MRI.

Defines the abstract contract (`BaseLumbarMTLModel`), differentiable spatial
localization (`SoftArgmax2D`), and reusable bottleneck-hooking wrapper
(`HookedUNetBranch`) shared across all model backends.
"""

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS, TARGETS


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


class HookedUNetBranch(nn.Module):
    """Wraps a 2D encoder-decoder network to return both segmentation logits and bottleneck features."""

    def __init__(self, network: nn.Module, bottleneck_channels: int) -> None:
        """Attach a forward hook to the deepest `Conv2d` layer matching `bottleneck_channels`.

        Args:
            network: Instantiated 2D segmentation backbone (e.g., MONAI `UNet` or `AttentionUnet`).
            bottleneck_channels: Expected output channel dimension of the deepest encoder stage.
        """
        super().__init__()
        self.network = network
        self.bottleneck_dim = bottleneck_channels
        self._bottleneck_feat: torch.Tensor | None = None

        bottleneck_mod = None
        for mod in self.network.modules():
            if isinstance(mod, nn.Conv2d) and mod.out_channels == bottleneck_channels:
                bottleneck_mod = mod

        if bottleneck_mod is None:
            raise ValueError(
                f"Could not locate a bottleneck Conv2d with {bottleneck_channels} out_channels "
                f"in {network.__class__.__name__}."
            )

        bottleneck_mod.register_forward_hook(self._save_bottleneck)

    def _save_bottleneck(self, _module: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        """Capture the deepest spatial feature map prior to decoder upsampling."""
        self._bottleneck_feat = out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass and return `(seg_logits, bottleneck_features)`."""
        self._bottleneck_feat = None
        seg_logits = self.network(x)
        if self._bottleneck_feat is None:
            raise RuntimeError(
                f"Bottleneck forward hook did not fire for {self.network.__class__.__name__}."
            )
        return seg_logits, self._bottleneck_feat


class BaseLumbarMTLModel(nn.Module, ABC):
    """Abstract base class for all Lumbar Spine Multi-View, Multi-Task architectures.

    Subclasses implement `_build_sag_branch()` and `_build_ax_branch()`, each returning
    a module whose forward pass maps an image tensor to `(seg_logits, bottleneck_features)`.
    """

    BACKEND_NAME: str = "base"

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        num_sag_classes: int = len(CANONICAL_CLASSES),
        num_ax_classes: int = len(AXIAL_CLASSES),
        num_levels: int = len(LEVELS),
        num_targets: int = len(TARGETS),
        dropout: float = 0.25,
    ) -> None:
        """Initialize shared localization heads, level embeddings, and cross-view fusion classifier.

        Args:
            channels: Feature channel progression across encoder/decoder stages.
            num_sag_classes: Number of sagittal anatomical/pathology classes (default: 3).
            num_ax_classes: Number of axial anatomical classes (default: 4).
            num_levels: Number of axial spinal levels per patient (default: 3).
            num_targets: Number of binary pathology predictions per level (default: 3).
            dropout: Dropout probability in the cross-view pathology classification head.
        """
        super().__init__()
        self.channels = tuple(channels)
        self.strides = tuple(2 for _ in range(len(self.channels) - 1))
        self.num_sag_classes = num_sag_classes
        self.num_ax_classes = num_ax_classes
        self.num_levels = num_levels
        self.num_targets = num_targets

        # 1. Backend-specific Sagittal & Axial Encoder-Decoder Branches
        self.sag_unet: nn.Module = self._build_sag_branch()
        self.ax_unet: nn.Module = self._build_ax_branch()

        # 2. Differentiable Spatial Localization Heads
        self.soft_argmax = SoftArgmax2D()
        self.sag_locator = SoftArgmax2D()

        # 3. Cross-View Pathology Classifier (per spinal level)
        # Fuses: axial pooled (D) + sagittal global (D) + level embed (32) + 4x2 coords (8)
        feat_dim = self.channels[-1]
        coord_dim = num_ax_classes * 2
        self.level_embed = nn.Embedding(num_levels, 32)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * 2 + 32 + coord_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_targets),
        )

    @property
    @abstractmethod
    def architecture_description(self) -> str:
        """Concise human-readable description of the sagittal and axial architectures."""

    @abstractmethod
    def _build_sag_branch(self) -> nn.Module:
        """Construct the sagittal branch (`in_channels=2`, `out_channels=2 * num_sag_classes`).

        Returns:
            Module returning `(seg_logits, bottleneck_features)` where `bottleneck_features`
            has `self.channels[-1]` channels.
        """

    @abstractmethod
    def _build_ax_branch(self) -> nn.Module:
        """Construct the axial branch (`in_channels=1`, `out_channels=num_ax_classes`).

        Returns:
            Module returning `(seg_logits, bottleneck_features)` where `bottleneck_features`
            has `self.channels[-1]` channels.
        """

    def get_model_info(self) -> dict[str, Any]:
        """Return lightweight architecture metadata and parameter counts for experiment logging."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "backend": self.BACKEND_NAME,
            "class_name": self.__class__.__name__,
            "architecture": self.architecture_description,
            "channels": self.channels,
            "total_params": total_params,
            "trainable_params": trainable_params,
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Execute multi-view forward pass across sagittal and axial inputs.

        Args:
            batch: Dictionary containing:
                - `sag_t1_img`: `(B, 1, H_sag, W_sag)`
                - `sag_t2_img`: `(B, 1, H_sag, W_sag)`
                - `ax_imgs`: `(B, num_levels, 1, H_ax, W_ax)`

        Returns:
            Dictionary containing:
                - `sag_t1_logits`: `(B, num_sag_classes, H_sag, W_sag)`
                - `sag_t2_logits`: `(B, num_sag_classes, H_sag, W_sag)`
                - `sag_region_coords`: `(B, num_sag_classes, 2)` normalized `(y, x)`
                - `ax_logits`: `(B, num_levels, num_ax_classes, H_ax, W_ax)`
                - `ax_coords`: `(B, num_levels, num_ax_classes, 2)` normalized `(y, x)`
                - `pathology_logits`: `(B, num_levels, num_targets)`
        """
        n_sag = self.num_sag_classes
        n_ax = self.num_ax_classes

        # --- A. Sagittal Branch ---
        sag_in = torch.cat([batch["sag_t1_img"], batch["sag_t2_img"]], dim=1)
        sag_logits, sag_bottleneck = self.sag_unet(sag_in)

        sag_t1_logits = sag_logits[:, :n_sag]
        sag_t2_logits = sag_logits[:, n_sag:]
        sag_global = F.adaptive_avg_pool2d(sag_bottleneck, 1).flatten(1)
        sag_region_coords = self.sag_locator(sag_t2_logits)

        # --- B. Axial Branch (All levels x anatomical regions) ---
        ax_imgs = batch["ax_imgs"]
        b, l, c, h, w = ax_imgs.shape
        ax_flat = ax_imgs.view(b * l, c, h, w)

        ax_logits_flat, ax_bottleneck = self.ax_unet(ax_flat)
        ax_logits = ax_logits_flat.view(b, l, n_ax, h, w)
        ax_coords = self.soft_argmax(ax_logits_flat).view(b, l, n_ax, 2)

        # Region-guided spatial pooling across predicted anatomical structures
        attn_weights = F.interpolate(
            torch.sigmoid(ax_logits_flat),
            size=ax_bottleneck.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        combined_attn = attn_weights.max(dim=1, keepdim=True).values
        ax_pooled = (ax_bottleneck * (1.0 + combined_attn)).mean(dim=(-2, -1)).view(b, l, -1)

        # --- C. Per-Level Pathology Fusion & Classification ---
        level_ids = torch.arange(l, device=ax_imgs.device).unsqueeze(0).expand(b, l)
        lvl_emb = self.level_embed(level_ids)
        sag_ctx = sag_global.unsqueeze(1).expand(b, l, -1)
        ax_coords_flat = ax_coords.view(b, l, n_ax * 2)

        fused = torch.cat([ax_pooled, sag_ctx, lvl_emb, ax_coords_flat], dim=-1)
        pathology_logits = self.classifier(fused)

        return {
            "sag_t1_logits": sag_t1_logits,
            "sag_t2_logits": sag_t2_logits,
            "sag_region_coords": sag_region_coords,
            "ax_logits": ax_logits,
            "ax_coords": ax_coords,
            "pathology_logits": pathology_logits,
        }
