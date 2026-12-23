"""
Evaluation Metrics and Per-Level Validation Threshold Calibration for Lumbar Spine MTL.

Computes:
    - Mean multi-task and component losses.
    - Per-region axial segmentation Dice scores (`IVD`, `Posterior Element`,
      `Thecal Sac`, `AAP`) and macro axial Dice (`ax_dice`).
    - Per-class sagittal T1 and T2 Dice scores (`LDB`, `Normal IVD`, `SS`).
    - Normalized Euclidean centroid localization error across valid axial regions.
    - Validation-set 9-way F1 threshold calibration across `(LEVELS x TARGETS)`
      and held-out per-pathology AUROC/F1 metrics.
"""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pathlib import Path
from typing import Sequence


from .config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS, TARGETS

ThresholdMap = dict[str, dict[str, float]]

def _default_thresholds(default_val: float = 0.50) -> ThresholdMap:
    """Return a `{level: {target: default_val}}` dictionary for all 9 combinations."""
    return {lvl: {t: default_val for t in TARGETS} for lvl in LEVELS}

def _normalize_thresholds(
    thresholds: ThresholdMap | dict[str, float] | None,
) -> ThresholdMap:
    """Normalize either a nested `{level: {target: float}}` or flat `{target: float}` dict."""
    resolved = _default_thresholds(0.50)
    if thresholds is None:
        return resolved

    # Support legacy flat dict `{target: float}` by broadcasting across all levels
    if any(k in TARGETS for k in thresholds):
        for lvl in LEVELS:
            for t in TARGETS:
                if t in thresholds and isinstance(thresholds[t], (int, float)):
                    resolved[lvl][t] = float(thresholds[t])
        return resolved

    for lvl in LEVELS:
        lvl_dict = thresholds.get(lvl)
        if isinstance(lvl_dict, dict):
            for t in TARGETS:
                if t in lvl_dict:
                    resolved[lvl][t] = float(lvl_dict[t])
    return resolved

def _compute_channel_dice(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> list[list[float]]:
    """Compute per-channel Dice scores for annotated, non-empty foreground masks.

    Args:
        probs: Predicted probability map of shape `(N, C, H, W)`.
        targets: Binary ground-truth mask of shape `(N, C, H, W)`.
        valid_mask: Boolean availability tensor of shape `(N, C)`.

    Returns:
        List of length `C`, where element `c` is a list of scalar Dice values
        collected across valid, non-empty samples for channel `c`.
    """
    n, c, _, _ = probs.shape
    preds_bin = (probs > 0.5).float()
    per_channel: list[list[float]] = [[] for _ in range(c)]

    for n_idx in range(n):
        for c_idx in range(c):
            if not valid_mask[n_idx, c_idx]:
                continue
            gt_sum = float(targets[n_idx, c_idx].sum().item())
            if gt_sum == 0.0:
                continue
            pred_sum = float(preds_bin[n_idx, c_idx].sum().item())
            inter = float((preds_bin[n_idx, c_idx] * targets[n_idx, c_idx]).sum().item())
            dice = (2.0 * inter + 1e-5) / (pred_sum + gt_sum + 1e-5)
            per_channel[c_idx].append(dice)

    return per_channel

def _best_threshold_1d(y_true: np.ndarray, y_prob: np.ndarray, grid: np.ndarray) -> float:
    """Find the threshold on `grid` maximizing F1 for a 1D binary label vector."""
    best_t = 0.50
    best_f1 = -1.0
    for th in grid:
        score = float(f1_score(y_true, (y_prob >= th).astype(np.float32), zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = float(th)
    return round(best_t, 4)

def find_optimal_f1_thresholds(
    targets_3d: np.ndarray,
    probs_3d: np.ndarray,
    grid: np.ndarray | None = None,
) -> ThresholdMap:
    """Find optimal F1 thresholds for each `(spinal_level, pathology)` pair (9 total).

    Falls back to the pathology's pooled threshold across all spinal levels if a
    specific `(level, pathology)` validation slice has zero positive examples.

    Args:
        targets_3d: Ground-truth binary array of shape `(N_patients, 3_levels, 3_targets)`.
        probs_3d: Predicted probability array of shape `(N_patients, 3_levels, 3_targets)`.
        grid: Optional 1D array of candidate thresholds to evaluate.

    Returns:
        Nested dictionary `{level: {target: optimal_threshold}}`.
    """
    grid = grid if grid is not None else np.linspace(0.10, 0.95, 86)

    # 1. Compute pooled fallback threshold per pathology across all levels
    pooled_fallback: dict[str, float] = {}
    for t_idx, target_name in enumerate(TARGETS):
        y_true_all = targets_3d[:, :, t_idx].reshape(-1)
        y_prob_all = probs_3d[:, :, t_idx].reshape(-1)
        pooled_fallback[target_name] = (
            _best_threshold_1d(y_true_all, y_prob_all, grid)
            if y_true_all.sum() > 0
            else 0.50
        )

    # 2. Tune level-specific thresholds for each (level, target) cell
    best_thresholds: ThresholdMap = {lvl: {} for lvl in LEVELS}
    for l_idx, lvl in enumerate(LEVELS):
        for t_idx, target_name in enumerate(TARGETS):
            y_true_l = targets_3d[:, l_idx, t_idx]
            y_prob_l = probs_3d[:, l_idx, t_idx]

            if y_true_l.sum() > 0:
                best_thresholds[lvl][target_name] = _best_threshold_1d(y_true_l, y_prob_l, grid)
            else:
                best_thresholds[lvl][target_name] = pooled_fallback[target_name]

    return best_thresholds

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    thresholds: ThresholdMap | dict[str, float] | None = None,
    tune_thresholds: bool = False,
) -> tuple[dict[str, float], ThresholdMap]:
    """Run deterministic evaluation across a DataLoader.

    Args:
        model: `LumbarSpineMONAIMTLModel` instance.
        loader: Validation or test `DataLoader`.
        criterion: Multi-task loss module (`LumbarSpineMTLLoss`).
        device: Torch compute device.
        thresholds: Optional nested `{level: {target: float}}` (or flat `{target: float}`)
            probability cutoffs. Ignored when `tune_thresholds=True`.
        tune_thresholds: When `True`, calibrates 9 per-`(level, target)` thresholds on this
            split to maximize F1.

    Returns:
        Tuple of `(metrics_dict, active_threshold_map)`.
    """
    model.eval()
    totals = {"loss_total": 0.0, "loss_seg": 0.0, "loss_coord": 0.0, "loss_cls": 0.0}
    n_batches = 0

    n_sag_cls = len(CANONICAL_CLASSES)
    n_ax_cls = len(AXIAL_CLASSES)
    sag_t1_dice_lists: list[list[float]] = [[] for _ in range(n_sag_cls)]
    sag_t2_dice_lists: list[list[float]] = [[] for _ in range(n_sag_cls)]
    ax_dice_lists: list[list[float]] = [[] for _ in range(n_ax_cls)]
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

        # 2. Per-Region Axial Dice Scores & Centroid Euclidean Error: (B, 3_levels, 4_regions, H, W)
        b, l, c_ax, h, w = batch_gpu["ax_masks"].shape
        ax_probs_flat = torch.sigmoid(outputs["ax_logits"]).view(b * l, c_ax, h, w)
        ax_masks_flat = batch_gpu["ax_masks"].view(b * l, c_ax, h, w)
        ax_valid_flat = batch_gpu["ax_has_mask"].view(b * l, c_ax)

        ax_batch_dice = _compute_channel_dice(ax_probs_flat, ax_masks_flat, ax_valid_flat)
        for c_idx in range(n_ax_cls):
            ax_dice_lists[c_idx].extend(ax_batch_dice[c_idx])

        valid_ax = batch_gpu["ax_has_mask"]  # (B, 3_levels, 4_regions)
        if valid_ax.any():
            gt_probs = ax_masks_flat / (ax_masks_flat.sum(dim=(-2, -1), keepdim=True) + 1e-6)
            ys = torch.linspace(0.0, 1.0, h, device=device, dtype=ax_masks_flat.dtype)
            xs = torch.linspace(0.0, 1.0, w, device=device, dtype=ax_masks_flat.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            gt_coords = torch.stack(
                [(gt_probs * gy).sum(dim=(-2, -1)), (gt_probs * gx).sum(dim=(-2, -1))], dim=-1
            ).view(b, l, c_ax, 2)

            coord_errors.append(
                torch.norm(outputs["ax_coords"] - gt_coords, dim=-1)[valid_ax].mean().item()
            )

        # 3. Collect Pathology Probabilities & Ground-Truth Labels: (B, 3, 3)
        all_probs.append(torch.sigmoid(outputs["pathology_logits"]).cpu())
        all_targets.append(batch["labels"])

    metrics: dict[str, float] = {k: v / max(n_batches, 1) for k, v in totals.items()}
    metrics["coord_dist"] = float(np.mean(coord_errors)) if coord_errors else 0.0

    # Aggregate Axial Per-Region Dice Scores
    ax_all_means: list[float] = []
    for c_idx, cls_name in enumerate(AXIAL_CLASSES):
        slug = cls_name.lower().replace(" ", "_")
        reg_mean = float(np.mean(ax_dice_lists[c_idx])) if ax_dice_lists[c_idx] else float("nan")
        metrics[f"ax_dice_{slug}"] = reg_mean
        if not np.isnan(reg_mean):
            ax_all_means.append(reg_mean)
    metrics["ax_dice"] = float(np.mean(ax_all_means)) if ax_all_means else 0.0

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

    # Keep 3D shape (N_patients, 3_levels, 3_targets) to apply per-level thresholds
    probs_3d = torch.cat(all_probs, dim=0).numpy()
    targets_3d = torch.cat(all_targets, dim=0).numpy()

    if tune_thresholds:
        active_thresholds = find_optimal_f1_thresholds(targets_3d, probs_3d)
    else:
        active_thresholds = _normalize_thresholds(thresholds)

    # Apply the 9 level-specific thresholds
    preds_3d = np.zeros_like(probs_3d, dtype=np.float32)
    for l_idx, lvl in enumerate(LEVELS):
        for t_idx, target_name in enumerate(TARGETS):
            th = active_thresholds[lvl][target_name]
            metrics[f"thresh_{lvl}_{target_name}"] = th
            preds_3d[:, l_idx, t_idx] = (probs_3d[:, l_idx, t_idx] >= th).astype(np.float32)

    probs_flat = probs_3d.reshape(-1, len(TARGETS))
    targets_flat = targets_3d.reshape(-1, len(TARGETS))
    preds_flat = preds_3d.reshape(-1, len(TARGETS))

    metrics["cls_acc"] = float((preds_flat == targets_flat).mean())

    # 4. Per-Pathology AUROC & F1 Breakdown (evaluated across all levels with calibrated cutoffs)
    auroc_list: list[float] = []
    f1_list: list[float] = []
    for t_idx, target_name in enumerate(TARGETS):
        y_true = targets_flat[:, t_idx]
        y_prob = probs_flat[:, t_idx]
        y_pred = preds_flat[:, t_idx]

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
    return metrics, active_thresholds

@torch.no_grad()
def bootstrap_test_comparison(
    ckpt_paths: dict[str, Path | str],
    test_loader: DataLoader,
    device: torch.device | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Compute patient-level 95% bootstrap confidence intervals across saved model checkpoints.

    Args:
        ckpt_paths: Mapping of `{variant_label: path_to_pt_checkpoint}`.
        test_loader: Held-out patient `DataLoader` (must have `shuffle=False`).
        device: Compute device (`cuda` or `cpu`).
        n_boot: Number of patient-level bootstrap resamples (default: 1000).
        seed: Random seed for reproducible resampling.

    Returns:
        Nested dictionary `{variant_label: {metric_name: (mean, ci_low, ci_high)}}`.
    """
    from .model import LumbarSpineMONAIMTLModel

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)

    # Pre-extract ground-truth arrays once in patient order
    gt_sag_t1, gt_sag_t1_valid = [], []
    gt_sag_t2, gt_sag_t2_valid = [], []
    gt_ax_masks, gt_ax_valid = [], []
    gt_labels = []

    for batch in test_loader:
        gt_sag_t1.append(batch["sag_t1_mask"])
        gt_sag_t1_valid.append(batch["sag_t1_has_mask"])
        gt_sag_t2.append(batch["sag_t2_mask"])
        gt_sag_t2_valid.append(batch["sag_t2_has_mask"])
        gt_ax_masks.append(batch["ax_masks"])
        gt_ax_valid.append(batch["ax_has_mask"])
        gt_labels.append(batch["labels"])

    sag_t1_gt = torch.cat(gt_sag_t1, dim=0)
    sag_t1_val = torch.cat(gt_sag_t1_valid, dim=0)
    sag_t2_gt = torch.cat(gt_sag_t2, dim=0)
    sag_t2_val = torch.cat(gt_sag_t2_valid, dim=0)
    ax_gt = torch.cat(gt_ax_masks, dim=0)
    ax_val = torch.cat(gt_ax_valid, dim=0)
    labels_3d = torch.cat(gt_labels, dim=0).numpy()

    n_patients, n_levels, n_ax_cls, h_ax, w_ax = ax_gt.shape
    n_sag_cls = len(CANONICAL_CLASSES)
    n_targets = len(TARGETS)

    # Precompute per-patient Dice & centroid distance vectors so bootstrapping is instantaneous
    ys = torch.linspace(0.0, 1.0, h_ax, dtype=ax_gt.dtype)
    xs = torch.linspace(0.0, 1.0, w_ax, dtype=ax_gt.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gt_ax_probs = ax_gt / (ax_gt.sum(dim=(-2, -1), keepdim=True) + 1e-6)
    gt_coords = torch.stack(
        [(gt_ax_probs * gy).sum(dim=(-2, -1)), (gt_ax_probs * gx).sum(dim=(-2, -1))],
        dim=-1,
    )  # (N, L, 4, 2)

    boot_indices = rng.integers(0, n_patients, size=(n_boot, n_patients))
    summary: dict[str, dict[str, tuple[float, float, float]]] = {}

    for label, ckpt_path in ckpt_paths.items():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        arch = ckpt.get("arch_config", {})
        model = LumbarSpineMONAIMTLModel(
            channels=tuple(arch.get("unet_channels", (32, 64, 128, 256))),
            sag_attention=arch.get("sag_attention", False),
            ax_attention=arch.get("ax_attention", True),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        th_map = _normalize_thresholds(ckpt.get("best_thresholds"))

        p_sag_t1, p_sag_t2, p_ax, p_coords, p_cls = [], [], [], [], []
        for batch in test_loader:
            batch_gpu = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            out = model(batch_gpu)
            p_sag_t1.append((torch.sigmoid(out["sag_t1_logits"]) > 0.5).float().cpu())
            p_sag_t2.append((torch.sigmoid(out["sag_t2_logits"]) > 0.5).float().cpu())
            p_ax.append((torch.sigmoid(out["ax_logits"]) > 0.5).float().cpu())
            p_coords.append(out["ax_coords"].cpu())
            p_cls.append(torch.sigmoid(out["pathology_logits"]).cpu())

        pred_t1 = torch.cat(p_sag_t1, dim=0)
        pred_t2 = torch.cat(p_sag_t2, dim=0)
        pred_ax = torch.cat(p_ax, dim=0)
        pred_coords = torch.cat(p_coords, dim=0)
        probs_3d = torch.cat(p_cls, dim=0).numpy()

        # Per-patient segmentation & localization scores: (N_patients,)
        pat_sag_dice = np.full(n_patients, np.nan)
        pat_ax_dice = np.full(n_patients, np.nan)
        pat_aap_dice = np.full(n_patients, np.nan)
        pat_coord_err = np.full(n_patients, np.nan)
        aap_idx = AXIAL_CLASSES.index("AAP")

        for i in range(n_patients):
            s_vals = []
            for c_idx in range(n_sag_cls):
                if sag_t1_val[i, c_idx] and sag_t1_gt[i, c_idx].sum() > 0:
                    inter = (pred_t1[i, c_idx] * sag_t1_gt[i, c_idx]).sum().item()
                    denom = pred_t1[i, c_idx].sum().item() + sag_t1_gt[i, c_idx].sum().item()
                    s_vals.append((2.0 * inter + 1e-5) / (denom + 1e-5))
                if sag_t2_val[i, c_idx] and sag_t2_gt[i, c_idx].sum() > 0:
                    inter = (pred_t2[i, c_idx] * sag_t2_gt[i, c_idx]).sum().item()
                    denom = pred_t2[i, c_idx].sum().item() + sag_t2_gt[i, c_idx].sum().item()
                    s_vals.append((2.0 * inter + 1e-5) / (denom + 1e-5))
            if s_vals:
                pat_sag_dice[i] = float(np.mean(s_vals))

            a_vals, aap_vals = [], []
            for l_idx in range(n_levels):
                for c_idx in range(n_ax_cls):
                    if ax_val[i, l_idx, c_idx] and ax_gt[i, l_idx, c_idx].sum() > 0:
                        inter = (pred_ax[i, l_idx, c_idx] * ax_gt[i, l_idx, c_idx]).sum().item()
                        denom = (
                            pred_ax[i, l_idx, c_idx].sum().item()
                            + ax_gt[i, l_idx, c_idx].sum().item()
                        )
                        d_val = (2.0 * inter + 1e-5) / (denom + 1e-5)
                        a_vals.append(d_val)
                        if c_idx == aap_idx:
                            aap_vals.append(d_val)
            if a_vals:
                pat_ax_dice[i] = float(np.mean(a_vals))
            if aap_vals:
                pat_aap_dice[i] = float(np.mean(aap_vals))

            if ax_val[i].any():
                pat_coord_err[i] = float(
                    torch.norm(pred_coords[i] - gt_coords[i], dim=-1)[ax_val[i]].mean().item()
                )

        # Pre-threshold binary predictions using saved 9-way cutoffs
        preds_3d = np.zeros_like(probs_3d, dtype=np.float32)
        for l_idx, lvl in enumerate(LEVELS):
            for t_idx, target_name in enumerate(TARGETS):
                preds_3d[:, l_idx, t_idx] = (
                    probs_3d[:, l_idx, t_idx] >= th_map[lvl][target_name]
                ).astype(np.float32)

        metric_samples: dict[str, list[float]] = {
            "sag_macro_dice": [],
            "ax_dice": [],
            "ax_dice_aap": [],
            "coord_dist": [],
            "macro_auroc": [],
            "macro_f1": [],
            **{f"f1_{t}": [] for t in TARGETS},
            **{f"auroc_{t}": [] for t in TARGETS},
        }

        for b_idx in boot_indices:
            metric_samples["sag_macro_dice"].append(float(np.nanmean(pat_sag_dice[b_idx])))
            metric_samples["ax_dice"].append(float(np.nanmean(pat_ax_dice[b_idx])))
            metric_samples["ax_dice_aap"].append(float(np.nanmean(pat_aap_dice[b_idx])))
            metric_samples["coord_dist"].append(float(np.nanmean(pat_coord_err[b_idx])))

            y_true_b = labels_3d[b_idx].reshape(-1, n_targets)
            y_prob_b = probs_3d[b_idx].reshape(-1, n_targets)
            y_pred_b = preds_3d[b_idx].reshape(-1, n_targets)

            aurocs, f1s = [], []
            for t_idx, t_name in enumerate(TARGETS):
                yt, yp, yd = y_true_b[:, t_idx], y_prob_b[:, t_idx], y_pred_b[:, t_idx]
                f1_val = float(f1_score(yt, yd, zero_division=0))
                f1s.append(f1_val)
                metric_samples[f"f1_{t_name}"].append(f1_val)

                if len(np.unique(yt)) > 1:
                    auc_val = float(roc_auc_score(yt, yp))
                    aurocs.append(auc_val)
                    metric_samples[f"auroc_{t_name}"].append(auc_val)

            metric_samples["macro_auroc"].append(float(np.mean(aurocs)) if aurocs else float("nan"))
            metric_samples["macro_f1"].append(float(np.mean(f1s)))

        summary[label] = {}
        for m_name, vals in metric_samples.items():
            arr = np.asarray(vals, dtype=float)
            valid = arr[~np.isnan(arr)]
            if len(valid) > 0:
                mean_v = float(np.mean(valid))
                lo, hi = np.percentile(valid, [2.5, 97.5])
                summary[label][m_name] = (round(mean_v, 4), round(float(lo), 4), round(float(hi), 4))
            else:
                summary[label][m_name] = (float("nan"), float("nan"), float("nan"))

    # Pretty-print paper-ready table with 95% CIs
    key_cols = ["sag_macro_dice", "ax_dice", "ax_dice_aap", "coord_dist", "macro_auroc", "macro_f1"]
    header = f"{'Variant':<22} | " + " | ".join(f"{c:<22}" for c in key_cols)
    print(f"\n=== Patient-Level Bootstrap 95% Confidence Intervals (n_boot={n_boot}, N={n_patients}) ===")
    print(header)
    print("-" * len(header))
    for label, stats in summary.items():
        row_cells = []
        for c in key_cols:
            m_v, lo, hi = stats[c]
            row_cells.append(f"{m_v:.3f} [{lo:.3f}, {hi:.3f}]")
        print(f"{label:<22} | " + " | ".join(f"{cell:<22}" for cell in row_cells))

    return summary
