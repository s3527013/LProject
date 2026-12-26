"""
Annotation-Masked Multi-Task Loss Function for 4-Class Axial & 3-Class Sagittal MTL.

Combines:
    1. Masked BCE + Soft Dice loss for sagittal (T1/T2, 3 classes) and axial
       (3 levels x 4 anatomical regions: IVD, Posterior Element, Thecal Sac, AAP).
    2. Masked Smooth L1 loss for per-structure axial region centroid localization
       across `(B, 3_levels, 4_regions, 2)`.
    3. Class-imbalance-weighted (`pos_weight`) BCE loss for pathology classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LumbarSpineMTLLoss(nn.Module):
    """Multi-task objective with missing-annotation masking and class weighting."""

    def __init__(
        self,
        pos_weight: torch.Tensor | None = None,
        seg_weight: float = 1.0,
        coord_weight: float = 0.5,
        cls_weight: float = 1.0,
    ) -> None:
        """Initialize task weights and optional positive class weights.

        Args:
            pos_weight: Tensor of shape `(num_targets,)` weighting positive pathology examples.
            seg_weight: Scalar multiplier for combined segmentation loss.
            coord_weight: Scalar multiplier for centroid localization loss.
            cls_weight: Scalar multiplier for multi-label pathology classification loss.
        """
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)
        self.seg_weight = seg_weight
        self.coord_weight = coord_weight
        self.cls_weight = cls_weight

    @staticmethod
    def _masked_seg_loss(
        logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute BCE + Soft Dice loss averaged strictly over annotated channels.

        Args:
            logits: Predicted segmentation logits of shape `(N, C, H, W)`.
            targets: Ground-truth binary masks of shape `(N, C, H, W)`.
            valid_mask: Boolean tensor of shape `(N, C)` indicating valid ground truth.

        Returns:
            Scalar loss tensor (zero-valued with valid gradient graph if no masks exist).
        """
        if not valid_mask.any():
            return logits.sum() * 0.0

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(dim=(-2, -1))
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(-2, -1))
        denom = probs.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1))
        dice = 1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)

        return (bce + dice)[valid_mask].mean()

    def forward(
        self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute weighted multi-task loss and detached component metrics.

        Args:
            preds: Output dictionary from a `BaseLumbarMTLModel` subclass.
            batch: Ground-truth batch dictionary from `LumbarSpineStudyDataset`.

        Returns:
            Tuple of `(total_loss_tensor, metrics_dict)`.
        """
        # 1. Sagittal T1 & T2 Segmentation Losses: (B, 3_classes, H, W)
        loss_sag_t1 = self._masked_seg_loss(
            preds["sag_t1_logits"], batch["sag_t1_mask"], batch["sag_t1_has_mask"]
        )
        loss_sag_t2 = self._masked_seg_loss(
            preds["sag_t2_logits"], batch["sag_t2_mask"], batch["sag_t2_has_mask"]
        )

        # 2. Axial 4-Class Segmentation Loss: flatten (B, 3_levels, 4_regions, H, W) -> (B*3, 4, H, W)
        b, l, c_ax, h, w = preds["ax_logits"].shape
        ax_logits_flat = preds["ax_logits"].view(b * l, c_ax, h, w)
        ax_masks_flat = batch["ax_masks"].view(b * l, c_ax, h, w)
        ax_valid_flat = batch["ax_has_mask"].view(b * l, c_ax)

        loss_ax = self._masked_seg_loss(ax_logits_flat, ax_masks_flat, ax_valid_flat)
        seg_loss = loss_sag_t1 + loss_sag_t2 + loss_ax

        # 3. Axial Per-Structure Centroid Localization Loss: (B, 3_levels, 4_regions, 2)
        gt_probs = ax_masks_flat / (ax_masks_flat.sum(dim=(-2, -1), keepdim=True) + 1e-6)
        ys = torch.linspace(0.0, 1.0, h, device=ax_masks_flat.device, dtype=ax_masks_flat.dtype)
        xs = torch.linspace(0.0, 1.0, w, device=ax_masks_flat.device, dtype=ax_masks_flat.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        gt_coords = torch.stack(
            [(gt_probs * gy).sum(dim=(-2, -1)), (gt_probs * gx).sum(dim=(-2, -1))], dim=-1
        ).view(b, l, c_ax, 2)

        valid_ax = batch["ax_has_mask"]  # (B, 3_levels, 4_regions)
        coord_loss = (
            F.smooth_l1_loss(preds["ax_coords"][valid_ax], gt_coords[valid_ax])
            if valid_ax.any()
            else preds["ax_coords"].sum() * 0.0
        )

        # 4. Class-Weighted Pathology Classification Loss: (B, 3_levels, 3_targets)
        cls_loss = F.binary_cross_entropy_with_logits(
            preds["pathology_logits"],
            batch["labels"],
            pos_weight=self.pos_weight,
        )

        total_loss = (
            self.seg_weight * seg_loss
            + self.coord_weight * coord_loss
            + self.cls_weight * cls_loss
        )
        return total_loss, {
            "loss_total": float(total_loss.item()),
            "loss_seg": float(seg_loss.item()),
            "loss_coord": float(coord_loss.item()),
            "loss_cls": float(cls_loss.item()),
        }
