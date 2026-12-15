"""
Inference, Visualization, Diagnostic Curves, and Prediction Export Utilities.

Provides:
    - `load_trained_model`: Restores a `LumbarSpineMONAIMTLModel` and calibrated
      decision thresholds from a saved `.pt` checkpoint.
    - `predict_and_plot_patient`: Runs single-patient inference, prints per-level
      pathology probabilities and coordinates, and renders sagittal/axial overlays.
    - `plot_test_diagnostics`: Evaluates a dataset/test subset and plots per-pathology
      Confusion Matrices, ROC curves (AUROC), and Precision-Recall curves (PR-AUC).
    - `export_predictions`: Runs batch inference across a dataset or subset and
      writes structured JSON and flat CSV reports.
"""

import csv
import json
from pathlib import Path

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

from .config import CANONICAL_CLASSES, LEVELS, TARGETS, TrainConfig
from .dataset import LumbarSpineStudyDataset
from .model import LumbarSpineMONAIMTLModel


def load_trained_model(
    ckpt_path: Path | str,
    cfg: TrainConfig | None = None,
    device: torch.device | None = None,
) -> tuple[LumbarSpineMONAIMTLModel, dict[str, float]]:
    """Instantiate `LumbarSpineMONAIMTLModel` and load checkpoint weights + thresholds.

    Args:
        ckpt_path: Filesystem path to the `.pt` checkpoint file.
        cfg: Optional `TrainConfig` specifying `unet_channels`.
        device: Target compute device; auto-selects CUDA if available when `None`.

    Returns:
        Tuple of `(model, best_thresholds)` where `best_thresholds` defaults to
        `0.50` per pathology if not present in the checkpoint.
    """
    cfg = cfg or TrainConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LumbarSpineMONAIMTLModel(channels=cfg.unet_channels).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    thresholds = ckpt.get("best_thresholds", {t: 0.50 for t in TARGETS})
    return model, thresholds


@torch.no_grad()
def predict_and_plot_patient(
    model: LumbarSpineMONAIMTLModel,
    dataset: LumbarSpineStudyDataset,
    idx: int = 0,
    thresholds: dict[str, float] | None = None,
    device: torch.device | None = None,
    save_fig_path: Path | str | None = None,
) -> dict:
    """Run inference on a single patient study and visualize predicted masks & positions.

    Args:
        model: Trained `LumbarSpineMONAIMTLModel`.
        dataset: `LumbarSpineStudyDataset` instance.
        idx: Index of the patient study in `dataset`.
        thresholds: Optional dict of per-pathology probability cutoffs.
        device: Compute device; inferred from `model` parameters if `None`.
        save_fig_path: Optional path to save the figure instead of only displaying it.

    Returns:
        Dictionary containing `patient_id`, `pathology_probs`, and `ax_coords`.
    """
    device = device or next(model.parameters()).device
    thresholds = thresholds or {t: 0.50 for t in TARGETS}
    model.eval()

    sample = dataset[idx]
    batch = {
        k: v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else [v]
        for k, v in sample.items()
    }

    out = model(batch)
    probs = torch.sigmoid(out["pathology_logits"])[0].cpu()  # (3, 3)
    sag_t2_masks = torch.sigmoid(out["sag_t2_logits"])[0].cpu()  # (3, H, W)
    ax_masks = torch.sigmoid(out["ax_logits"])[0].cpu()  # (3, 1, H, W)
    ax_coords = out["ax_coords"][0].cpu()  # (3, 2) -> (y, x)

    print(f"=== Patient {sample['patient_id']} Predictions ===")
    for l_idx, lvl in enumerate(LEVELS):
        pred_parts = []
        for t_i, t in enumerate(TARGETS):
            p = float(probs[l_idx, t_i])
            pred_bin = int(p >= thresholds.get(t, 0.50))
            gt_bin = int(sample["labels"][l_idx, t_i])
            pred_parts.append(f"{t}={p:.2f} [pred={pred_bin}, gt={gt_bin}]")
        y_norm, x_norm = ax_coords[l_idx].tolist()
        print(f"  {lvl} | pos=({y_norm:.2f}, {x_norm:.2f}) | {', '.join(pred_parts)}")

    n_cols = max(len(CANONICAL_CLASSES), len(LEVELS))
    fig, axes = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))
    sag_img = sample["sag_t2_img"][0].numpy()

    for c_idx, cls_name in enumerate(CANONICAL_CLASSES):
        ax = axes[0, c_idx]
        ax.imshow(sag_img, cmap="gray")
        ax.imshow(sag_t2_masks[c_idx].numpy(), cmap="jet", alpha=0.4, vmin=0, vmax=1)
        ax.set_title(f"Sag T2: {cls_name}")
        ax.axis("off")

    h_ax, w_ax = sample["ax_imgs"].shape[-2:]
    for l_idx, lvl in enumerate(LEVELS):
        ax = axes[1, l_idx]
        ax.imshow(sample["ax_imgs"][l_idx, 0].numpy(), cmap="gray")
        ax.imshow(ax_masks[l_idx, 0].numpy(), cmap="autumn", alpha=0.4, vmin=0, vmax=1)
        cy = ax_coords[l_idx, 0].item() * h_ax
        cx = ax_coords[l_idx, 1].item() * w_ax
        ax.scatter(
            [cx], [cy], c="cyan", s=60, marker="x", linewidths=2, label="Pred Pos"
        )
        ax.set_title(f"Axial {lvl}")
        ax.axis("off")

    plt.tight_layout()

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
    thresholds: dict[str, float] | None = None,
    batch_size: int = 8,
    device: torch.device | None = None,
    save_fig_path: Path | str | None = None,
) -> dict:
    """Plot Confusion Matrices, ROC Curves, and Precision-Recall Curves with per-level breakdown.

    Evaluates the model across all patients and spinal levels in `dataset`, prints a
    per-spinal-level (`L3-L4`, `L4-L5`, `L5-S1`) performance table, and renders a
    3-row x 3-column diagnostic figure:
        - Row 1: Overall Confusion Matrices at the calibrated decision thresholds.
        - Row 2: Overall ROC Curves overlaid with per-spinal-level (`L3-L4`, `L4-L5`, `L5-S1`) curves.
        - Row 3: Overall Precision-Recall Curves overlaid with per-spinal-level curves.

    Args:
        model: Trained `LumbarSpineMONAIMTLModel`.
        dataset: Held-out test `Subset` or `LumbarSpineStudyDataset`.
        thresholds: Optional dict of `{target_name: threshold}` (defaults to `0.50`).
        batch_size: Evaluation batch size.
        device: Compute device; inferred from `model` parameters if `None`.
        save_fig_path: Optional path to save the figure at 150 DPI.

    Returns:
        Nested dictionary containing `"overall"` and `"by_level"` metric breakdowns.
    """
    device = device or next(model.parameters()).device
    thresholds = thresholds or {t: 0.50 for t in TARGETS}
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

    # Keep 3D structure: (N_patients, 3_levels, 3_targets)
    probs_3d = torch.cat(all_probs, dim=0).numpy()
    targets_3d = torch.cat(all_targets, dim=0).numpy()

    # Flattened across patients and levels: (N_patients * 3, 3)
    probs_flat = probs_3d.reshape(-1, len(TARGETS))
    targets_flat = targets_3d.reshape(-1, len(TARGETS))

    n_targets = len(TARGETS)
    fig, axes = plt.subplots(3, n_targets, figsize=(5.5 * n_targets, 14))
    fig.suptitle(
        "Held-Out Test Diagnostics: Overall & Per-Spinal-Level Breakdown",
        fontsize=14,
        y=0.995,
    )

    level_colors = {"L3-L4": "#ff7f0e", "L4-L5": "#9467bd", "L5-S1": "#8c564b"}
    summary: dict[str, dict] = {"overall": {}, "by_level": {lvl: {} for lvl in LEVELS}}

    print("\n=== Per-Spinal-Level Test Performance Breakdown ===")
    header = (
        f"{'Level':<7} | {'Pathology':<11} | {'Pos/N':<7} | {'AUROC':<6} | "
        f"{'PR-AUC':<6} | {'F1':<6} | {'Prec':<6} | {'Rec':<6} | {'TP/FP/FN/TN'}"
    )
    print(header)
    print("-" * len(header))

    for t_idx, target_name in enumerate(TARGETS):
        y_true = targets_flat[:, t_idx].astype(int)
        y_prob = probs_flat[:, t_idx]
        th = float(thresholds.get(target_name, 0.50))
        y_pred = (y_prob >= th).astype(int)

        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        has_both = len(np.unique(y_true)) > 1

        # --- Row 0: Overall Confusion Matrix ---
        ax_cm = axes[0, t_idx]
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=["Neg (0)", "Pos (1)"]
        )
        disp.plot(ax=ax_cm, cmap="Blues", colorbar=False, values_format="d")
        ax_cm.set_title(
            f"{target_name.upper()} — Overall CM (th={th:.2f}, F1={f1:.3f})"
        )

        # --- Row 1: Overall + Per-Level ROC Curves ---
        ax_roc = axes[1, t_idx]
        if has_both:
            fpr, tpr, roc_th = roc_curve(y_true, y_prob)
            auroc = float(roc_auc_score(y_true, y_prob))
            ax_roc.plot(
                fpr, tpr, lw=2.5, color="#1f77b4", label=f"All Levels (AUC={auroc:.3f})"
            )

            op_idx = int(np.argmin(np.abs(roc_th - th)))
            ax_roc.scatter(
                [fpr[op_idx]],
                [tpr[op_idx]],
                color="#d62728",
                s=65,
                zorder=6,
                label=f"Op Point (th={th:.2f})",
            )
        else:
            auroc = float("nan")

        # Overlay per-level ROC curves
        for l_idx, lvl in enumerate(LEVELS):
            y_true_l = targets_3d[:, l_idx, t_idx].astype(int)
            y_prob_l = probs_3d[:, l_idx, t_idx]
            if len(np.unique(y_true_l)) > 1:
                fpr_l, tpr_l, _ = roc_curve(y_true_l, y_prob_l)
                auc_l = float(roc_auc_score(y_true_l, y_prob_l))
                ax_roc.plot(
                    fpr_l,
                    tpr_l,
                    lw=1.3,
                    linestyle="--",
                    alpha=0.85,
                    color=level_colors[lvl],
                    label=f"{lvl} (AUC={auc_l:.3f})",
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
            prec, rec, pr_th = precision_recall_curve(y_true, y_prob)
            pr_auc = float(average_precision_score(y_true, y_prob))
            ax_pr.plot(
                rec,
                prec,
                lw=2.5,
                color="#2ca02c",
                label=f"All Levels (AP={pr_auc:.3f})",
            )

            if len(pr_th) > 0:
                op_pr_idx = int(np.argmin(np.abs(pr_th - th)))
                ax_pr.scatter(
                    [rec[op_pr_idx]],
                    [prec[op_pr_idx]],
                    color="#d62728",
                    s=65,
                    zorder=6,
                    label=f"Op Point (th={th:.2f})",
                )
        else:
            pr_auc = float("nan")

        # Overlay per-level PR curves
        for l_idx, lvl in enumerate(LEVELS):
            y_true_l = targets_3d[:, l_idx, t_idx].astype(int)
            y_prob_l = probs_3d[:, l_idx, t_idx]
            if len(np.unique(y_true_l)) > 1:
                prec_l, rec_l, _ = precision_recall_curve(y_true_l, y_prob_l)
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

        ax_pr.axhline(
            prevalence,
            linestyle=":",
            color="gray",
            lw=1,
            label=f"Prev ({prevalence:.2f})",
        )
        ax_pr.set_xlim([0.0, 1.0])
        ax_pr.set_ylim([0.0, 1.05])
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"{target_name.upper()} — PR by Spinal Level")
        ax_pr.legend(loc="upper right", fontsize=8)
        ax_pr.grid(alpha=0.25)

        summary["overall"][target_name] = {
            "threshold": th,
            "auroc": round(auroc, 4),
            "pr_auc": round(pr_auc, 4),
            "f1": round(f1, 4),
        }

        # --- Compute & Print Per-Spinal-Level Metrics Table ---
        for l_idx, lvl in enumerate(LEVELS):
            y_true_l = targets_3d[:, l_idx, t_idx].astype(int)
            y_prob_l = probs_3d[:, l_idx, t_idx]
            y_pred_l = (y_prob_l >= th).astype(int)

            has_both_l = len(np.unique(y_true_l)) > 1
            auc_l = (
                float(roc_auc_score(y_true_l, y_prob_l)) if has_both_l else float("nan")
            )
            ap_l = (
                float(average_precision_score(y_true_l, y_prob_l))
                if has_both_l
                else float("nan")
            )
            f1_l = float(f1_score(y_true_l, y_pred_l, zero_division=0))
            prec_l = float(precision_score(y_true_l, y_pred_l, zero_division=0))
            rec_l = float(recall_score(y_true_l, y_pred_l, zero_division=0))

            tn, fp, fn, tp = confusion_matrix(y_true_l, y_pred_l, labels=[0, 1]).ravel()
            pos_cnt = int(y_true_l.sum())
            tot_cnt = len(y_true_l)

            summary["by_level"][lvl][target_name] = {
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
                f"{lvl:<7} | {target_name:<11} | {pos_cnt:>2}/{tot_cnt:<4} | "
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
    thresholds: dict[str, float] | None = None,
    batch_size: int = 8,
    device: torch.device | None = None,
) -> list[dict]:
    """Run batch inference across a dataset and export probabilities + calibrated binary calls."""
    device = device or next(model.parameters()).device
    thresholds = thresholds or {t: 0.50 for t in TARGETS}
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    records: list[dict] = []

    for batch in loader:
        batch_gpu = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        out = model(batch_gpu)
        probs = torch.sigmoid(out["pathology_logits"]).cpu()
        ax_coords = out["ax_coords"].cpu()
        sag_coords = out["sag_region_coords"].cpu()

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
                    t: int(lvl_probs[t] >= thresholds.get(t, 0.50)) for t in TARGETS
                }
                rec["levels"][lvl] = {
                    "pred_pos": {
                        "y": round(float(ax_coords[b_idx, l_idx, 0]), 4),
                        "x": round(float(ax_coords[b_idx, l_idx, 1]), 4),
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
        prob_cols = [f"{t}_prob" for t in TARGETS]
        pred_cols = [f"{t}_pred" for t in TARGETS]
        fieldnames = [
            "patient_id",
            "disc_level",
            "pred_y",
            "pred_x",
            *prob_cols,
            *pred_cols,
        ]

        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                for lvl, info in rec["levels"].items():
                    writer.writerow(
                        {
                            "patient_id": rec["patient_id"],
                            "disc_level": lvl,
                            "pred_y": info["pred_pos"]["y"],
                            "pred_x": info["pred_pos"]["x"],
                            **{f"{t}_prob": info["probs"][t] for t in TARGETS},
                            **{f"{t}_pred": info["preds"][t] for t in TARGETS},
                        }
                    )
        print(f"Wrote flattened CSV predictions to {csv_path.as_posix()}")

    return records
