"""
Evaluation Metrics and Validation Threshold Calibration for Lumbar Spine MTL.

Computes:
    - Mean multi-task and component losses.
    - Non-empty axial segmentation Dice similarity coefficient.
    - Per-class sagittal T1 and T2 Dice scores (`LDB`, `Normal IVD`, `SS`).
    - Normalized Euclidean centroid localization error.
    - Validation-set F1 threshold calibration and held-out per-pathology AUROC/F1.
"""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import CANONICAL_CLASSES, TARGETS


def _compute_channel_dice(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> list[list[float]]:
    """Compute per-channel Dice scores for annotated, non-empty foreground masks.

    Args:
        probs: Predicted probability map of shape `(B, C, H, W)`.
        targets: Binary ground-truth mask of shape `(B, C, H, W)`.
        valid_mask: Boolean availability tensor of shape `(B, C)`.

    Returns:
        List of length `C`, where element `c` is a list of scalar Dice values
        collected across valid, non-empty batch samples for channel `c`.
    """
    b, c, _, _ = probs.shape
    preds_bin = (probs > 0.5).float()
    per_channel: list[list[float]] = [[] for _ in range(c)]

    for b_idx in range(b):
        for c_idx in range(c):
            if not valid_mask[b_idx, c_idx]:
                continue
            gt_sum = float(targets[b_idx, c_idx].sum().item())
            # Skip completely empty masks so background-only slices don't skew Dice
            if gt_sum == 0.0:
                continue
            pred_sum = float(preds_bin[b_idx, c_idx].sum().item())
            inter = float((preds_bin[b_idx, c_idx] * targets[b_idx, c_idx]).sum().item())
            dice = (2.0 * inter + 1e-5) / (pred_sum + gt_sum + 1e-5)
            per_channel[c_idx].append(dice)

    return per_channel


def find_optimal_f1_thresholds(
    targets_np: np.ndarray,
    probs_np: np.ndarray,
    grid: np.ndarray | None = None,
) -> dict[str, float]:
    """Find per-pathology probability thresholds maximizing F1 on validation predictions.

    Args:
        targets_np: Ground-truth binary array of shape `(N, num_targets)`.
        probs_np: Predicted probability array of shape `(N, num_targets)`.
        grid: Optional 1D array of candidate thresholds to evaluate.

    Returns:
        Dictionary mapping each target name in `TARGETS` to its optimal threshold.
    """
    grid = grid if grid is not None else np.linspace(0.10, 0.95, 86)
    best_thresholds: dict[str, float] = {}

    for t_idx, target_name in enumerate(TARGETS):
        y_true = targets_np[:, t_idx]
        y_prob = probs_np[:, t_idx]

        best_t = 0.50
        best_f1 = -1.0
        for th in grid:
            score = float(f1_score(y_true, (y_prob >= th).astype(np.float32), zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_t = float(th)

        best_thresholds[target_name] = round(best_t, 4)

    return best_thresholds


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    thresholds: dict[str, float] | None = None,
    tune_thresholds: bool = False,
) -> dict[str, float]:
    """Run deterministic evaluation across a DataLoader.

    Args:
        model: `LumbarSpineMONAIMTLModel` instance.
        loader: Validation or test `DataLoader`.
        criterion: Multi-task loss module (`LumbarSpineMTLLoss`).
        device: Torch compute device.
        thresholds: Optional dict of `{target_name: threshold}` applied when computing
            binary F1 and accuracy. Defaults to `0.50` per target unless `tune_thresholds=True`.
        tune_thresholds: When `True`, sweeps thresholds on this split to maximize F1 per
            pathology and records `thresh_<target>` in the returned metrics dictionary.

    Returns:
        Dictionary of scalar evaluation metrics, per-class sagittal Dice scores,
        calibrated thresholds, and per-pathology AUROC/F1 values.
    """
    model.eval()
    totals = {"loss_total": 0.0, "loss_seg": 0.0, "loss_coord": 0.0, "loss_cls": 0.0}
    n_batches = 0

    n_sag_cls = len(CANONICAL_CLASSES)
    sag_t1_dice_lists: list[list[float]] = [[] for _ in range(n_sag_cls)]
    sag_t2_dice_lists: list[list[float]] = [[] for _ in range(n_sag_cls)]
    ax_dice_scores: list[float] = []
    coord_errors: list[float] = []

    all_probs: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for batch in loader:
        batch_gpu = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        outputs = model(batch_gpu)
        _, stats = criterion(outputs, batch_gpu)

        for k in totals:
            totals[k] += stats[k]
        n_batches += 1

        # 1. Per-Class Sagittal T1 & T2 Dice Scores
        t1_batch_dice = _compute_channel_dice(
            torch.sigmoid(outputs["sag_t1_logits"]),
            batch_gpu["sag_t1_mask"],
            batch_gpu["sag_t1_has_mask"],
        )
        t2_batch_dice = _compute_channel_dice(
            torch.sigmoid(outputs["sag_t2_logits"]),
            batch_gpu["sag_t2_mask"],
            batch_gpu["sag_t2_has_mask"],
        )
        for c_idx in range(n_sag_cls):
            sag_t1_dice_lists[c_idx].extend(t1_batch_dice[c_idx])
            sag_t2_dice_lists[c_idx].extend(t2_batch_dice[c_idx])

        # 2. Axial Non-Empty Dice Score & Centroid Euclidean Error
        valid_ax = batch_gpu["ax_has_mask"]
        if valid_ax.any():
            pred_ax = (torch.sigmoid(outputs["ax_logits"]).squeeze(2) > 0.5).float()
            gt_ax = batch_gpu["ax_masks"].squeeze(2)

            # Filter for annotated levels with actual foreground pixels
            non_empty_ax = valid_ax & (gt_ax.sum(dim=(-2, -1)) > 0)
            if non_empty_ax.any():
                inter = (pred_ax * gt_ax).sum(dim=(-2, -1))
                denom = pred_ax.sum(dim=(-2, -1)) + gt_ax.sum(dim=(-2, -1))
                ax_dice_scores.append(
                    ((2.0 * inter + 1e-5) / (denom + 1e-5))[non_empty_ax].mean().item()
                )

            b, l, _, h, w = batch_gpu["ax_masks"].shape
            gt_flat = batch_gpu["ax_masks"].view(b * l, h, w)
            gt_probs = gt_flat / (gt_flat.sum(dim=(-2, -1), keepdim=True) + 1e-6)
            ys = torch.linspace(0.0, 1.0, h, device=device)
            xs = torch.linspace(0.0, 1.0, w, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            gt_coords = torch.stack(
                [(gt_probs * gy).sum(dim=(-2, -1)), (gt_probs * gx).sum(dim=(-2, -1))], dim=-1
            ).view(b, l, 2)

            coord_errors.append(
                torch.norm(outputs["ax_coords"] - gt_coords, dim=-1)[valid_ax].mean().item()
            )

        # 3. Collect Pathology Probabilities & Ground-Truth Labels
        all_probs.append(torch.sigmoid(outputs["pathology_logits"]).cpu())
        all_targets.append(batch["labels"])

    metrics: dict[str, float] = {k: v / max(n_batches, 1) for k, v in totals.items()}
    metrics["ax_dice"] = float(np.mean(ax_dice_scores)) if ax_dice_scores else 0.0
    metrics["coord_dist"] = float(np.mean(coord_errors)) if coord_errors else 0.0

    # Aggregate Sagittal Per-Class Dice Scores
    sag_all_means: list[float] = []
    for c_idx, cls_name in enumerate(CANONICAL_CLASSES):
        slug = cls_name.lower().replace(" ", "_")
        t1_mean = float(np.mean(sag_t1_dice_lists[c_idx])) if sag_t1_dice_lists[c_idx] else float("nan")
        t2_mean = float(np.mean(sag_t2_dice_lists[c_idx])) if sag_t2_dice_lists[c_idx] else float("nan")
        metrics[f"sag_t1_dice_{slug}"] = t1_mean
        metrics[f"sag_t2_dice_{slug}"] = t2_mean
        if not np.isnan(t1_mean):
            sag_all_means.append(t1_mean)
        if not np.isnan(t2_mean):
            sag_all_means.append(t2_mean)

    metrics["sag_macro_dice"] = float(np.mean(sag_all_means)) if sag_all_means else 0.0

    # Flatten across patients and spinal levels -> shape: (N * 3, 3)
    probs_np = torch.cat(all_probs, dim=0).reshape(-1, len(TARGETS)).numpy()
    targets_np = torch.cat(all_targets, dim=0).reshape(-1, len(TARGETS)).numpy()

    # Determine thresholds (either tune on validation or apply provided/default thresholds)
    if tune_thresholds:
        active_thresholds = find_optimal_f1_thresholds(targets_np, probs_np)
    else:
        active_thresholds = {t: 0.50 for t in TARGETS}
        if thresholds is not None:
            active_thresholds.update(thresholds)

    preds_np = np.zeros_like(probs_np, dtype=np.float32)
    for t_idx, target_name in enumerate(TARGETS):
        th = active_thresholds[target_name]
        metrics[f"thresh_{target_name}"] = th
        preds_np[:, t_idx] = (probs_np[:, t_idx] >= th).astype(np.float32)

    metrics["cls_acc"] = float((preds_np == targets_np).mean())

    # 4. Per-Pathology AUROC & F1 Breakdown
    auroc_list: list[float] = []
    f1_list: list[float] = []
    for t_idx, target_name in enumerate(TARGETS):
        y_true = targets_np[:, t_idx]
        y_prob = probs_np[:, t_idx]
        y_pred = preds_np[:, t_idx]

        if len(np.unique(y_true)) > 1:
            auroc = float(roc_auc_score(y_true, y_prob))
            auroc_list.append(auroc)
        else:
            auroc = float("nan")

        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        f1_list.append(f1)

        metrics[f"auroc_{target_name}"] = auroc
        metrics[f"f1_{target_name}"] = f1

    metrics["macro_auroc"] = float(np.mean(auroc_list)) if auroc_list else float("nan")
    metrics["macro_f1"] = float(np.mean(f1_list))
    return metrics
