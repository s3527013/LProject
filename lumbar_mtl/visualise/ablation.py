"""
Ablation Visualizations:
    1. `plot_imbalance_ablation`: Balanced (`use_imbalance_handling=True`) vs. Unbalanced Baseline.
    2. `plot_architecture_ablation`: Multi-variant comparison across Residual UNet,
       AttentionUnet, and Hybrid MTL checkpoints (learning curves, ROC/PR curves,
       and held-out metrics with optional 95% bootstrap confidence intervals).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader, Subset

from ..config import LEVELS, TARGETS
from ..dataset import LumbarSpineStudyDataset, split_patients
from ..infer import load_trained_model


@torch.no_grad()
def _collect_split_probs(
    ckpt_path: Path | str,
    dataset: Subset,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run inference on `dataset` and return `(y_true, y_prob, thresholds)` of shape `(N, 3_levels, 3_targets)`."""
    model, thresholds = load_trained_model(ckpt_path)
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_probs: list[np.ndarray] = []
    all_trues: list[np.ndarray] = []

    for batch in loader:
        batch_gpu = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        out = model(batch_gpu)
        logits = next(
            (out[k] for k in ("cls_logits", "cls", "logits", "pathology_logits") if k in out),
            None,
        )
        if logits is None:
            raise KeyError(
                f"Classification logits not found in model output. Keys: {list(out.keys())}"
            )
        probs = torch.sigmoid(logits).cpu().numpy()
        labels_tensor = next(
            (batch[k] for k in ("cls_labels", "labels", "cls_targets", "targets") if k in batch),
            None,
        )
        if labels_tensor is None:
            raise KeyError(f"Classification labels not found in batch. Keys: {list(batch.keys())}")
        trues = labels_tensor.cpu().numpy()
        all_probs.append(probs)
        all_trues.append(trues)

    return np.concatenate(all_trues, axis=0), np.concatenate(all_probs, axis=0), thresholds


def plot_imbalance_ablation(
    balanced_ckpt_path: Path | str,
    unbalanced_ckpt_path: Path | str,
    studies_json: Path | str,
    img_root: Path | str,
    sag_mask_root: Path | str,
    ax_mask_root: Path | str,
    seed: int = 42,
    batch_size: int = 8,
    save_fig_path: Path | str | None = None,
) -> None:
    """Compare Balanced vs. Unbalanced models on the held-out test set (ROC, PR, F1, and Probability Shift)."""
    full_ds = LumbarSpineStudyDataset(studies_json, img_root, sag_mask_root, ax_mask_root)
    _, _, test_idx = split_patients(studies_json, seed=seed)
    test_ds = Subset(full_ds, test_idx)

    y_true, p_bal, th_bal = _collect_split_probs(balanced_ckpt_path, test_ds, batch_size=batch_size)
    _, p_unbal, th_unbal = _collect_split_probs(
        unbalanced_ckpt_path, test_ds, batch_size=batch_size
    )

    # Build calibrated binary predictions using each model's 9 validation-tuned thresholds
    pred_bal = np.zeros_like(p_bal, dtype=int)
    pred_unbal = np.zeros_like(p_unbal, dtype=int)
    for l_i, lvl in enumerate(LEVELS):
        for t_i, t in enumerate(TARGETS):
            pred_bal[:, l_i, t_i] = (p_bal[:, l_i, t_i] >= th_bal[lvl][t]).astype(int)
            pred_unbal[:, l_i, t_i] = (p_unbal[:, l_i, t_i] >= th_unbal[lvl][t]).astype(int)

    # 3 rows (herniation, lss, bulge) x 3 columns (ROC Curve, PR Curve, Positive-Class Probability Boxplot)
    fig, axes = plt.subplots(len(TARGETS), 3, figsize=(17, 13.5))
    fig.suptitle(
        "Class-Imbalance Ablation on Held-Out Test Split: Balanced (Sampler + pos_weight) vs. Unbalanced Baseline",
        fontsize=14,
        fontweight="bold",
        y=0.992,
    )

    col_bal = "#1f77b4"
    col_unbal = "#d62728"

    for t_i, t in enumerate(TARGETS):
        yt = y_true[:, :, t_i].ravel()
        pb = p_bal[:, :, t_i].ravel()
        pu = p_unbal[:, :, t_i].ravel()

        yb_hat = pred_bal[:, :, t_i].ravel()
        yu_hat = pred_unbal[:, :, t_i].ravel()

        def _f1(y_g: np.ndarray, y_p: np.ndarray) -> float:
            tp = float(((y_g == 1) & (y_p == 1)).sum())
            fp = float(((y_g == 0) & (y_p == 1)).sum())
            fn = float(((y_g == 1) & (y_p == 0)).sum())
            return (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)

        f1_b = _f1(yt, yb_hat)
        f1_u = _f1(yt, yu_hat)

        # Column 0: ROC Curve
        ax_roc = axes[t_i, 0]
        fpr_b, tpr_b, _ = roc_curve(yt, pb)
        fpr_u, tpr_u, _ = roc_curve(yt, pu)
        auc_b = roc_auc_score(yt, pb)
        auc_u = roc_auc_score(yt, pu)

        ax_roc.plot(fpr_b, tpr_b, color=col_bal, lw=2.2, label=f"Balanced (AUROC={auc_b:.3f})")
        ax_roc.plot(
            fpr_u,
            tpr_u,
            color=col_unbal,
            lw=2.0,
            linestyle="--",
            label=f"Unbalanced (AUROC={auc_u:.3f})",
        )
        ax_roc.plot([0, 1], [0, 1], color="#888888", lw=1, linestyle=":")
        ax_roc.set_title(
            f"{t.upper()} — ROC Curve (ΔAUC = {auc_b - auc_u:+.3f})", fontweight="bold"
        )
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right", fontsize=9)
        ax_roc.grid(alpha=0.25)

        # Column 1: Precision-Recall Curve + Calibrated F1 Callout
        ax_pr = axes[t_i, 1]
        prec_b, rec_b, _ = precision_recall_curve(yt, pb)
        prec_u, rec_u, _ = precision_recall_curve(yt, pu)
        ap_b = average_precision_score(yt, pb)
        ap_u = average_precision_score(yt, pu)
        prev = float(yt.mean())

        ax_pr.plot(
            rec_b, prec_b, color=col_bal, lw=2.2, label=f"Balanced (AP={ap_b:.3f} | F1={f1_b:.3f})"
        )
        ax_pr.plot(
            rec_u,
            prec_u,
            color=col_unbal,
            lw=2.0,
            linestyle="--",
            label=f"Unbalanced (AP={ap_u:.3f} | F1={f1_u:.3f})",
        )
        ax_pr.axhline(
            prev, color="#888888", lw=1, linestyle=":", label=f"Baseline Prevalence ({prev:.1%})"
        )
        ax_pr.set_title(
            f"{t.upper()} — Precision-Recall (ΔF1 = {f1_b - f1_u:+.3f})", fontweight="bold"
        )
        ax_pr.set_xlabel("Recall (Sensitivity)")
        ax_pr.set_ylabel("Precision (PPV)")
        ax_pr.set_xlim(0.0, 1.02)
        ax_pr.set_ylim(0.0, 1.05)
        ax_pr.legend(loc="upper right", fontsize=8.5)
        ax_pr.grid(alpha=0.25)

        # Column 2: Predicted Probability Separation (True Positives vs. True Negatives)
        ax_box = axes[t_i, 2]
        box_data = [
            pu[yt == 0],
            pb[yt == 0],
            pu[yt == 1],
            pb[yt == 1],
        ]
        bp = ax_box.boxplot(
            box_data,
            tick_labels=["Neg\n(Unbal)", "Neg\n(Bal)", "Pos\n(Unbal)", "Pos\n(Bal)"],
            widths=0.48,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "white", "linewidth": 1.6},
        )

        box_colors = [col_unbal, col_bal, col_unbal, col_bal]
        for patch, c in zip(bp["boxes"], box_colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.85)

        ax_box.set_title(f"{t.upper()} — Predicted Probability Separation", fontweight="bold")
        ax_box.set_ylabel("Predicted Probability")
        ax_box.set_ylim(-0.03, 1.05)
        ax_box.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_fig_path is not None:
        out_p = Path(save_fig_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_p, dpi=150)
        print(f"Saved Balanced vs. Unbalanced ablation plot to {out_p.as_posix()}")
    plt.show()


def plot_architecture_ablation(
    ckpt_paths: dict[str, Path | str],
    studies_json: Path | str | None = None,
    img_root: Path | str | None = None,
    sag_mask_root: Path | str | None = None,
    ax_mask_root: Path | str | None = None,
    ci_summary: dict[str, dict[str, tuple[float, float, float]]] | None = None,
    seed: int = 42,
    batch_size: int = 8,
    save_fig_path: Path | str | None = None,
) -> None:
    """Compare architecture variants (`UNet`, `AttentionUnet`, `Hybrid`) across learning curves and test metrics.

    Args:
        ckpt_paths: Ordered mapping of `{display_label: path_to_pt_checkpoint}`.
        studies_json: Optional path to `studies.json` (if provided with image roots, also plots
            overlaid held-out Macro ROC & Precision-Recall curves across all variants).
        img_root: Optional root directory for MRI slices.
        sag_mask_root: Optional root directory for sagittal masks.
        ax_mask_root: Optional root directory for axial masks.
        ci_summary: Optional output from `bootstrap_test_comparison()` to plot 95% CI error bars.
        seed: Patient split seed matching training (default: 42).
        batch_size: Inference batch size when evaluating ROC/PR curves.
        save_fig_path: Optional output path for saving the figure at 150 DPI.
    """
    loaded: dict[str, dict] = {
        label: torch.load(path, map_location="cpu", weights_only=False)
        for label, path in ckpt_paths.items()
    }
    labels = list(loaded.keys())
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    has_dataset = all(
        p is not None for p in (studies_json, img_root, sag_mask_root, ax_mask_root)
    )
    n_rows = 3 if has_dataset else 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(15.5, 5.2 * n_rows))
    fig.suptitle(
        "Architecture Ablation on Held-Out Test Split: Residual UNet vs. AttentionUnet vs. Hybrid MTL",
        fontsize=14,
        fontweight="bold",
        y=0.992,
    )

    # --- Row 0, Col 0: Validation Axial Dice Learning Curve ---
    ax_dice = axes[0, 0]
    for idx, (label, ckpt) in enumerate(loaded.items()):
        hist = ckpt.get("history", [])
        if hist:
            ax_dice.plot(
                [h["epoch"] for h in hist],
                [h["val_ax_dice"] for h in hist],
                lw=2.1,
                color=colors[idx],
                label=label,
            )
    ax_dice.set_title("Validation Axial Macro Dice Progression", fontweight="bold")
    ax_dice.set_xlabel("Epoch")
    ax_dice.set_ylabel("Axial Macro Dice")
    ax_dice.legend(loc="lower right", fontsize=9)
    ax_dice.grid(alpha=0.25)

    # --- Row 0, Col 1: Validation Macro AUROC Learning Curve ---
    ax_auc = axes[0, 1]
    for idx, (label, ckpt) in enumerate(loaded.items()):
        hist = ckpt.get("history", [])
        if hist:
            ax_auc.plot(
                [h["epoch"] for h in hist],
                [h["val_macro_auroc"] for h in hist],
                lw=2.1,
                color=colors[idx],
                label=label,
            )
    ax_auc.set_title("Validation Macro AUROC Progression", fontweight="bold")
    ax_auc.set_xlabel("Epoch")
    ax_auc.set_ylabel("Macro AUROC")
    ax_auc.legend(loc="lower right", fontsize=9)
    ax_auc.grid(alpha=0.25)

    # --- Row 1, Col 0: Held-Out Multi-Task Summary Bars ---
    ax_bar = axes[1, 0]
    summary_specs = [
        ("sag_macro_dice", "Sag Dice"),
        ("ax_dice", "Ax Dice"),
        ("ax_dice_aap", "AAP Dice"),
        ("macro_auroc", "Macro AUROC"),
        ("macro_f1", "Macro F1"),
    ]
    x = np.arange(len(summary_specs))
    width = 0.78 / max(len(labels), 1)

    for idx, label in enumerate(labels):
        tm = loaded[label].get("test_metrics", {})
        means, lo_errs, hi_errs = [], [], []
        for m_key, _ in summary_specs:
            if ci_summary and label in ci_summary and m_key in ci_summary[label]:
                m_v, lo, hi = ci_summary[label][m_key]
                means.append(m_v)
                lo_errs.append(max(0.0, m_v - lo))
                hi_errs.append(max(0.0, hi - m_v))
            else:
                means.append(float(tm.get(m_key, 0.0)))
                lo_errs.append(0.0)
                hi_errs.append(0.0)

        offset = (idx - (len(labels) - 1) / 2.0) * width
        yerr = [lo_errs, hi_errs] if ci_summary else None
        bars = ax_bar.bar(
            x + offset,
            means,
            width=width * 0.92,
            color=colors[idx],
            alpha=0.88,
            label=label,
            yerr=yerr,
            capsize=3,
        )
        for bar, val in zip(bars, means):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([s[1] for s in summary_specs])
    ax_bar.set_ylim(0.0, 1.15)
    ax_bar.set_ylabel("Score")
    ax_bar.set_title(
        "Held-Out Multi-Task Performance" + (" (95% Bootstrap CI)" if ci_summary else ""),
        fontweight="bold",
    )
    ax_bar.legend(loc="lower right", fontsize=8.5)
    ax_bar.grid(axis="y", alpha=0.25)

    # --- Row 1, Col 1: Per-Pathology Calibrated F1 Breakdown ---
    ax_f1 = axes[1, 1]
    path_specs = [
        ("f1_herniation", "Herniation F1"),
        ("f1_lss", "LSS F1"),
        ("f1_bulge", "Bulge F1"),
    ]
    x_p = np.arange(len(path_specs))
    for idx, label in enumerate(labels):
        tm = loaded[label].get("test_metrics", {})
        means, lo_errs, hi_errs = [], [], []
        for m_key, _ in path_specs:
            if ci_summary and label in ci_summary and m_key in ci_summary[label]:
                m_v, lo, hi = ci_summary[label][m_key]
                means.append(m_v)
                lo_errs.append(max(0.0, m_v - lo))
                hi_errs.append(max(0.0, hi - m_v))
            else:
                means.append(float(tm.get(m_key, 0.0)))
                lo_errs.append(0.0)
                hi_errs.append(0.0)

        offset = (idx - (len(labels) - 1) / 2.0) * width
        yerr = [lo_errs, hi_errs] if ci_summary else None
        bars = ax_f1.bar(
            x_p + offset,
            means,
            width=width * 0.92,
            color=colors[idx],
            alpha=0.88,
            label=label,
            yerr=yerr,
            capsize=3,
        )
        for bar, val in zip(bars, means):
            ax_f1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax_f1.set_xticks(x_p)
    ax_f1.set_xticklabels([s[1] for s in path_specs])
    ax_f1.set_ylim(0.0, 1.10)
    ax_f1.set_ylabel("Calibrated F1 Score")
    ax_f1.set_title("Per-Pathology Held-Out F1 Breakdown", fontweight="bold")
    ax_f1.legend(loc="upper left", fontsize=8.5)
    ax_f1.grid(axis="y", alpha=0.25)

    # --- Optional Row 2: Overlaid Pooled ROC & Precision-Recall Curves on Test Split ---
    if has_dataset:
        full_ds = LumbarSpineStudyDataset(
            studies_json, img_root, sag_mask_root, ax_mask_root  # type: ignore[arg-type]
        )
        _, _, test_idx = split_patients(studies_json, seed=seed)  # type: ignore[arg-type]
        test_ds = Subset(full_ds, test_idx)

        ax_roc_all = axes[2, 0]
        ax_pr_all = axes[2, 1]
        y_true_ref: np.ndarray | None = None

        for idx, (label, ckpt_path) in enumerate(ckpt_paths.items()):
            yt_3d, yp_3d, th_map = _collect_split_probs(
                ckpt_path, test_ds, batch_size=batch_size
            )
            y_true_ref = yt_3d
            yt_flat = yt_3d.ravel()
            yp_flat = yp_3d.ravel()

            preds_3d = np.zeros_like(yp_3d, dtype=int)
            for l_i, lvl in enumerate(LEVELS):
                for t_i, t in enumerate(TARGETS):
                    preds_3d[:, l_i, t_i] = (yp_3d[:, l_i, t_i] >= th_map[lvl][t]).astype(int)

            macro_auc = float(
                np.mean(
                    [roc_auc_score(yt_3d[:, :, i].ravel(), yp_3d[:, :, i].ravel()) for i in range(len(TARGETS))]
                )
            )
            macro_f1 = float(
                np.mean(
                    [
                        f1_score(yt_3d[:, :, i].ravel(), preds_3d[:, :, i].ravel(), zero_division=0)
                        for i in range(len(TARGETS))
                    ]
                )
            )

            fpr, tpr, _ = roc_curve(yt_flat, yp_flat)
            ax_roc_all.plot(
                fpr,
                tpr,
                color=colors[idx],
                lw=2.1,
                label=f"{label} (Macro AUC={macro_auc:.3f})",
            )

            prec, rec, _ = precision_recall_curve(yt_flat, yp_flat)
            ap = average_precision_score(yt_flat, yp_flat)
            ax_pr_all.plot(
                rec,
                prec,
                color=colors[idx],
                lw=2.1,
                label=f"{label} (AP={ap:.3f} | Macro F1={macro_f1:.3f})",
            )

        ax_roc_all.plot([0, 1], [0, 1], color="#888888", lw=1, linestyle=":")
        ax_roc_all.set_title("Pooled Held-Out ROC Curve Across All Variants", fontweight="bold")
        ax_roc_all.set_xlabel("False Positive Rate")
        ax_roc_all.set_ylabel("True Positive Rate")
        ax_roc_all.legend(loc="lower right", fontsize=8.5)
        ax_roc_all.grid(alpha=0.25)

        if y_true_ref is not None:
            prev = float(y_true_ref.mean())
            ax_pr_all.axhline(
                prev, color="#888888", lw=1, linestyle=":", label=f"Prevalence ({prev:.1%})"
            )
        ax_pr_all.set_title(
            "Pooled Held-Out Precision-Recall Curve Across All Variants", fontweight="bold"
        )
        ax_pr_all.set_xlabel("Recall (Sensitivity)")
        ax_pr_all.set_ylabel("Precision (PPV)")
        ax_pr_all.set_xlim(0.0, 1.02)
        ax_pr_all.set_ylim(0.0, 1.05)
        ax_pr_all.legend(loc="upper right", fontsize=8.5)
        ax_pr_all.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_fig_path is not None:
        out_p = Path(save_fig_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_p, dpi=150)
        print(f"Saved Architecture Ablation plot to {out_p.as_posix()}")
    plt.show()
