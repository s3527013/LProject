"""
Inference, Multi-Region Visualization, Diagnostic Curves, and Export Utilities.

Provides:
    - `load_trained_model`: Restores `LumbarSpineMONAIMTLModel` and 9-way level-calibrated
      decision thresholds from a saved `.pt` checkpoint.
    - `predict_and_plot_patient`: Runs single-patient inference, prints per-level
      pathology probabilities and structure centroids, and renders sagittal + color-coded
      4-class axial overlays (`IVD`, `Posterior Element`, `Thecal Sac`, `AAP`).
    - `plot_test_diagnostics`: Evaluates a test dataset and plots Confusion Matrices,
      ROC curves, and Precision-Recall curves with per-spinal-level breakdowns.
    - `export_predictions`: Runs batch inference and writes nested JSON and flat CSV reports.
"""

import csv
import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader, Dataset

from .config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS, TARGETS, TrainConfig
from .dataset import LumbarSpineStudyDataset
from .metrics import ThresholdMap, _normalize_thresholds
from .model import LumbarSpineMONAIMTLModel

# Color palette matching your ground-truth visualization:
# 0: IVD (Blue), 1: Posterior Element (Green), 2: Thecal Sac (Red), 3: AAP (Orange)
AXIAL_CLASS_COLORS: tuple[tuple[float, float, float], ...] = (
    (0.12, 0.47, 0.71),  # IVD
    (0.20, 0.63, 0.17),  # Posterior Element
    (0.89, 0.10, 0.11),  # Thecal Sac
    (1.00, 0.50, 0.00),  # AAP
)

def render_axial_multiclass_overlay(
    gray_img: np.ndarray,
    region_probs: np.ndarray,
    region_coords: np.ndarray | None = None,
    prob_thresh: float = 0.50,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend 4-channel axial region probabilities onto a grayscale MRI slice.

    Args:
        gray_img: 2D grayscale array of shape `(H, W)` normalized to `[0, 1]`.
        region_probs: 3D probability array of shape `(4, H, W)` for `AXIAL_CLASSES`.
        region_coords: Optional `(4, 2)` normalized `(y, x)` coordinates (unused in blend,
            plotted separately on the matplotlib axes).
        prob_thresh: Probability threshold for displaying a predicted region mask.
        alpha: Overlay opacity in `[0, 1]`.

    Returns:
        RGB image array of shape `(H, W, 3)` clipped to `[0, 1]`.
    """
    rgb = np.repeat(gray_img[..., None], 3, axis=-1).astype(np.float32)
    for c_idx in range(len(AXIAL_CLASSES)):
        mask = region_probs[c_idx] >= prob_thresh
        if np.any(mask):
            color = AXIAL_CLASS_COLORS[c_idx]
            for ch in range(3):
                rgb[..., ch] = np.where(
                    mask,
                    (1.0 - alpha) * rgb[..., ch] + alpha * color[ch],
                    rgb[..., ch],
                )
    return np.clip(rgb, 0.0, 1.0)

def load_trained_model(
    ckpt_path: Path | str,
    cfg: TrainConfig | None = None,
    device: torch.device | None = None,
) -> tuple[LumbarSpineMONAIMTLModel, ThresholdMap]:
    """Instantiate `LumbarSpineMONAIMTLModel` and load checkpoint weights + 9-way thresholds."""
    cfg = cfg or TrainConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch_config", {})

    model = LumbarSpineMONAIMTLModel(
        channels=tuple(arch.get("unet_channels", cfg.unet_channels)),
        sag_attention=arch.get("sag_attention", getattr(cfg, "sag_attention", False)),
        ax_attention=arch.get("ax_attention", getattr(cfg, "ax_attention", True)),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    thresholds = _normalize_thresholds(ckpt.get("best_thresholds"))
    return model, thresholds


@torch.no_grad()
def predict_and_plot_patient(
    model: LumbarSpineMONAIMTLModel,
    dataset: LumbarSpineStudyDataset,
    idx: int = 0,
    thresholds: ThresholdMap | dict[str, float] | None = None,
    device: torch.device | None = None,
    save_fig_path: Path | str | None = None,
) -> dict:
    """Run inference on a single patient study and render color-coded multi-region overlays."""
    device = device or next(model.parameters()).device
    th_map = _normalize_thresholds(thresholds)
    model.eval()

    sample = dataset[idx]
    batch = {
        k: v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else [v]
        for k, v in sample.items()
    }

    out = model(batch)
    probs = torch.sigmoid(out["pathology_logits"])[0].cpu()        # (3_levels, 3_targets)
    sag_t2_masks = torch.sigmoid(out["sag_t2_logits"])[0].cpu()    # (3_sag_cls, H, W)
    ax_masks = torch.sigmoid(out["ax_logits"])[0].cpu()            # (3_levels, 4_ax_cls, H, W)
    ax_coords = out["ax_coords"][0].cpu()                          # (3_levels, 4_ax_cls, 2)

    print(f"=== Patient {sample['patient_id']} Predictions ===")
    for l_idx, lvl in enumerate(LEVELS):
        pred_parts = []
        for t_i, t in enumerate(TARGETS):
            p = float(probs[l_idx, t_i])
            th = th_map[lvl][t]
            pred_bin = int(p >= th)
            gt_bin = int(sample["labels"][l_idx, t_i])
            pred_parts.append(f"{t}={p:.2f} (th={th:.2f}) [pred={pred_bin}, gt={gt_bin}]")

        ivd_y, ivd_x = ax_coords[l_idx, 0].tolist()
        sac_y, sac_x = ax_coords[l_idx, 2].tolist()
        print(
            f"  {lvl} | IVD=({ivd_y:.2f}, {ivd_x:.2f}), Sac=({sac_y:.2f}, {sac_x:.2f}) | "
            f"{', '.join(pred_parts)}"
        )

    n_cols = max(len(CANONICAL_CLASSES), len(LEVELS))
    fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 8.5))
    sag_img = sample["sag_t2_img"][0].numpy()

    # Top row: Sagittal T2 + 3 predicted sagittal classes
    for c_idx, cls_name in enumerate(CANONICAL_CLASSES):
        ax = axes[0, c_idx]
        ax.imshow(sag_img, cmap="gray")
        ax.imshow(sag_t2_masks[c_idx].numpy(), cmap="jet", alpha=0.4, vmin=0, vmax=1)
        ax.set_title(f"Sag T2: {cls_name}")
        ax.axis("off")

    # Bottom row: 3 Axial levels with color-coded 4-structure overlays + centroids
    h_ax, w_ax = sample["ax_imgs"].shape[-2:]
    for l_idx, lvl in enumerate(LEVELS):
        ax = axes[1, l_idx]
        overlay_rgb = render_axial_multiclass_overlay(
            gray_img=sample["ax_imgs"][l_idx, 0].numpy(),
            region_probs=ax_masks[l_idx].numpy(),
        )
        ax.imshow(overlay_rgb)

        for c_idx in range(len(AXIAL_CLASSES)):
            if (ax_masks[l_idx, c_idx].numpy() >= 0.50).any():
                cy = ax_coords[l_idx, c_idx, 0].item() * h_ax
                cx = ax_coords[l_idx, c_idx, 1].item() * w_ax
                ax.scatter(
                    [cx],
                    [cy],
                    color=AXIAL_CLASS_COLORS[c_idx],
                    edgecolors="white",
                    s=55,
                    marker="o",
                    linewidths=1.2,
                )

        ax.set_title(f"Axial {lvl} (4 Regions)")
        ax.axis("off")

    legend_patches = [
        mpatches.Patch(color=AXIAL_CLASS_COLORS[i], label=AXIAL_CLASSES[i])
        for i in range(len(AXIAL_CLASSES))
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=len(AXIAL_CLASSES),
        framealpha=0.95,
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    if save_fig_path is not None:
        out_fig = Path(save_fig_path)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_fig, dpi=150)
    plt.show()

    return {
        "patient_id": sample["patient_id"],
        "pathology_probs": probs.numpy(),
        "ax_coords": ax_coords.numpy(),
    }

@torch.no_grad()
def plot_test_diagnostics(
    model: LumbarSpineMONAIMTLModel,
    dataset: Dataset,
    thresholds: ThresholdMap | dict[str, float] | None = None,
    batch_size: int = 8,
    device: torch.device | None = None,
    save_fig_path: Path | str | None = None,
) -> dict:
    """Plot Confusion Matrices, ROC Curves, and Precision-Recall Curves with per-level breakdown."""
    device = device or next(model.parameters()).device
    th_map = _normalize_thresholds(thresholds)
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_probs: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for batch in loader:
        batch_gpu = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        out = model(batch_gpu)
        all_probs.append(torch.sigmoid(out["pathology_logits"]).cpu())
        all_targets.append(batch["labels"])

    probs_3d = torch.cat(all_probs, dim=0).numpy()     # (N_patients, 3_levels, 3_targets)
    targets_3d = torch.cat(all_targets, dim=0).numpy()

    preds_3d = np.zeros_like(probs_3d, dtype=int)
    for l_idx, lvl in enumerate(LEVELS):
        for t_idx, target_name in enumerate(TARGETS):
            preds_3d[:, l_idx, t_idx] = (
                probs_3d[:, l_idx, t_idx] >= th_map[lvl][target_name]
            ).astype(int)

    probs_flat = probs_3d.reshape(-1, len(TARGETS))
    targets_flat = targets_3d.reshape(-1, len(TARGETS)).astype(int)
    preds_flat = preds_3d.reshape(-1, len(TARGETS))

    n_targets = len(TARGETS)
    fig, axes = plt.subplots(3, n_targets, figsize=(5.5 * n_targets, 14))
    fig.suptitle(
        "Held-Out Test Diagnostics: 9-Way Level-Calibrated Thresholds",
        fontsize=14,
        y=0.995,
    )

    level_colors = {"L3-L4": "#ff7f0e", "L4-L5": "#9467bd", "L5-S1": "#8c564b"}
    summary: dict[str, dict] = {"overall": {}, "by_level": {lvl: {} for lvl in LEVELS}}

    print("\n=== Per-Spinal-Level Test Performance Breakdown ===")
    header = (
        f"{'Level':<7} | {'Pathology':<11} | {'Thresh':<6} | {'Pos/N':<7} | "
        f"{'AUROC':<6} | {'PR-AUC':<6} | {'F1':<6} | {'Prec':<6} | {'Rec':<6} | {'TP/FP/FN/TN'}"
    )
    print(header)
    print("-" * len(header))

    for t_idx, target_name in enumerate(TARGETS):
        y_true = targets_flat[:, t_idx]
        y_prob = probs_flat[:, t_idx]
        y_pred = preds_flat[:, t_idx]

        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        has_both = len(np.unique(y_true)) > 1

        # --- Row 0: Overall Confusion Matrix ---
        ax_cm = axes[0, t_idx]
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Neg (0)", "Pos (1)"])
        disp.plot(ax=ax_cm, cmap="Blues", colorbar=False, values_format="d")
        ax_cm.set_title(f"{target_name.upper()} — Overall CM (F1={f1:.3f})")

        # --- Row 1: Overall + Per-Level ROC Curves ---
        ax_roc = axes[1, t_idx]
        if has_both:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auroc = float(roc_auc_score(y_true, y_prob))
            ax_roc.plot(fpr, tpr, lw=2.5, color="#1f77b4", label=f"All Levels (AUC={auroc:.3f})")
        else:
            auroc = float("nan")

        for l_idx, lvl in enumerate(LEVELS):
            y_true_l = targets_3d[:, l_idx, t_idx].astype(int)
            y_prob_l = probs_3d[:, l_idx, t_idx]
            th_l = th_map[lvl][target_name]
            if len(np.unique(y_true_l)) > 1:
                fpr_l, tpr_l, roc_th_l = roc_curve(y_true_l, y_prob_l)
                auc_l = float(roc_auc_score(y_true_l, y_prob_l))
                ax_roc.plot(
                    fpr_l,
                    tpr_l,
                    lw=1.3,
                    linestyle="--",
                    alpha=0.85,
                    color=level_colors[lvl],
                    label=f"{lvl} (AUC={auc_l:.3f}, th={th_l:.2f})",
                )
                op_idx = int(np.argmin(np.abs(roc_th_l - th_l)))
                ax_roc.scatter(
                    [fpr_l[op_idx]],
                    [tpr_l[op_idx]],
                    color=level_colors[lvl],
                    s=40,
                    zorder=5,
                )

        ax_roc.plot([0, 1], [0, 1], linestyle=":", color="gray", lw=1)
        ax_roc.set_xlim([0.0, 1.0])
        ax_roc.set_ylim([0.0, 1.05])
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.set_title(f"{target_name.upper()} — ROC by Spinal Level")
        ax_roc.legend(loc="lower right", fontsize=8)
        ax_roc.grid(alpha=0.25)

        # --- Row 2: Overall + Per-Level Precision-Recall Curves ---
        ax_pr = axes[2, t_idx]
        prevalence = float(y_true.mean())
        if has_both:
            prec, rec, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = float(average_precision_score(y_true, y_prob))
            ax_pr.plot(rec, prec, lw=2.5, color="#2ca02c", label=f"All Levels (AP={pr_auc:.3f})")
        else:
            pr_auc = float("nan")

        for l_idx, lvl in enumerate(LEVELS):
            y_true_l = targets_3d[:, l_idx, t_idx].astype(int)
            y_prob_l = probs_3d[:, l_idx, t_idx]
            th_l = th_map[lvl][target_name]
            if len(np.unique(y_true_l)) > 1:
                prec_l, rec_l, pr_th_l = precision_recall_curve(y_true_l, y_prob_l)
                ap_l = float(average_precision_score(y_true_l, y_prob_l))
                ax_pr.plot(
                    rec_l,
                    prec_l,
                    lw=1.3,
                    linestyle="--",
                    alpha=0.85,
                    color=level_colors[lvl],
                    label=f"{lvl} (AP={ap_l:.3f})",
                )
                if len(pr_th_l) > 0:
                    op_pr = int(np.argmin(np.abs(pr_th_l - th_l)))
                    ax_pr.scatter(
                        [rec_l[op_pr]],
                        [prec_l[op_pr]],
                        color=level_colors[lvl],
                        s=40,
                        zorder=5,
                    )

        ax_pr.axhline(prevalence, linestyle=":", color="gray", lw=1, label=f"Prev ({prevalence:.2f})")
        ax_pr.set_xlim([0.0, 1.0])
        ax_pr.set_ylim([0.0, 1.05])
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"{target_name.upper()} — PR by Spinal Level")
        ax_pr.legend(loc="upper right", fontsize=8)
        ax_pr.grid(alpha=0.25)

        summary["overall"][target_name] = {
            "thresholds_by_level": {lvl: th_map[lvl][target_name] for lvl in LEVELS},
            "auroc": round(auroc, 4),
            "pr_auc": round(pr_auc, 4),
            "f1": round(f1, 4),
        }

        for l_idx, lvl in enumerate(LEVELS):
            y_true_l = targets_3d[:, l_idx, t_idx].astype(int)
            y_prob_l = probs_3d[:, l_idx, t_idx]
            y_pred_l = preds_3d[:, l_idx, t_idx]
            th_l = th_map[lvl][target_name]

            has_both_l = len(np.unique(y_true_l)) > 1
            auc_l = float(roc_auc_score(y_true_l, y_prob_l)) if has_both_l else float("nan")
            ap_l = float(average_precision_score(y_true_l, y_prob_l)) if has_both_l else float("nan")
            f1_l = float(f1_score(y_true_l, y_pred_l, zero_division=0))
            prec_l = float(precision_score(y_true_l, y_pred_l, zero_division=0))
            rec_l = float(recall_score(y_true_l, y_pred_l, zero_division=0))

            tn, fp, fn, tp = confusion_matrix(y_true_l, y_pred_l, labels=[0, 1]).ravel()
            pos_cnt = int(y_true_l.sum())
            tot_cnt = len(y_true_l)

            summary["by_level"][lvl][target_name] = {
                "threshold": th_l,
                "positives": pos_cnt,
                "total": tot_cnt,
                "auroc": round(auc_l, 4),
                "pr_auc": round(ap_l, 4),
                "f1": round(f1_l, 4),
                "precision": round(prec_l, 4),
                "recall": round(rec_l, 4),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }

            auc_str = f"{auc_l:.3f}" if not np.isnan(auc_l) else "  N/A"
            ap_str = f"{ap_l:.3f}" if not np.isnan(ap_l) else "  N/A"
            print(
                f"{lvl:<7} | {target_name:<11} | {th_l:<6.2f} | {pos_cnt:>2}/{tot_cnt:<4} | "
                f"{auc_str:<6} | {ap_str:<6} | {f1_l:<6.3f} | {prec_l:<6.3f} | "
                f"{rec_l:<6.3f} | {tp}/{fp}/{fn}/{tn}"
            )

    plt.tight_layout()
    if save_fig_path is not None:
        out_fig = Path(save_fig_path)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_fig, dpi=150)
        print(f"\nSaved test diagnostics figure to {out_fig.as_posix()}")
    plt.show()

    return summary


@torch.no_grad()
def export_predictions(
    model: LumbarSpineMONAIMTLModel,
    dataset: Dataset,
    out_json: Path | str,
    out_csv: Path | str | None = None,
    thresholds: ThresholdMap | dict[str, float] | None = None,
    batch_size: int = 8,
    device: torch.device | None = None,
) -> list[dict]:
    """Run batch inference and export probabilities, 9-way calls, and 4-structure centroids."""
    device = device or next(model.parameters()).device
    th_map = _normalize_thresholds(thresholds)
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    records: list[dict] = []

    for batch in loader:
        batch_gpu = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        out = model(batch_gpu)
        probs = torch.sigmoid(out["pathology_logits"]).cpu()   # (B, 3, 3)
        ax_coords = out["ax_coords"].cpu()                     # (B, 3, 4, 2)
        sag_coords = out["sag_region_coords"].cpu()            # (B, 3, 2)

        for b_idx, pid in enumerate(batch["patient_id"]):
            rec = {
                "patient_id": pid,
                "sag_region_coords": {
                    cls_name: {
                        "y": round(float(sag_coords[b_idx, c_idx, 0]), 4),
                        "x": round(float(sag_coords[b_idx, c_idx, 1]), 4),
                    }
                    for c_idx, cls_name in enumerate(CANONICAL_CLASSES)
                },
                "levels": {},
            }
            for l_idx, lvl in enumerate(LEVELS):
                lvl_probs = {
                    t: round(float(probs[b_idx, l_idx, t_idx]), 4)
                    for t_idx, t in enumerate(TARGETS)
                }
                lvl_preds = {
                    t: int(lvl_probs[t] >= th_map[lvl][t])
                    for t in TARGETS
                }
                rec["levels"][lvl] = {
                    "axial_region_coords": {
                        reg_name: {
                            "y": round(float(ax_coords[b_idx, l_idx, r_idx, 0]), 4),
                            "x": round(float(ax_coords[b_idx, l_idx, r_idx, 1]), 4),
                        }
                        for r_idx, reg_name in enumerate(AXIAL_CLASSES)
                    },
                    "probs": lvl_probs,
                    "preds": lvl_preds,
                }
            records.append(rec)

    json_path = Path(out_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(records, indent=2))
    print(f"Wrote {len(records)} patient predictions to {json_path.as_posix()}")

    if out_csv is not None:
        csv_path = Path(out_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        coord_cols = [
            f"{reg.lower().replace(' ', '_')}_{axis}"
            for reg in AXIAL_CLASSES
            for axis in ("y", "x")
        ]
        prob_cols = [f"{t}_prob" for t in TARGETS]
        pred_cols = [f"{t}_pred" for t in TARGETS]
        fieldnames = ["patient_id", "disc_level", *coord_cols, *prob_cols, *pred_cols]

        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                for lvl, info in rec["levels"].items():
                    row = {
                        "patient_id": rec["patient_id"],
                        "disc_level": lvl,
                        **{f"{t}_prob": info["probs"][t] for t in TARGETS},
                        **{f"{t}_pred": info["preds"][t] for t in TARGETS},
                    }
                    for reg in AXIAL_CLASSES:
                        slug = reg.lower().replace(" ", "_")
                        row[f"{slug}_y"] = info["axial_region_coords"][reg]["y"]
                        row[f"{slug}_x"] = info["axial_region_coords"][reg]["x"]
                    writer.writerow(row)
        print(f"Wrote flattened CSV predictions to {csv_path.as_posix()}")

    return records
