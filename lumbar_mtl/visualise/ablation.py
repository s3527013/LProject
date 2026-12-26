"""
Ablation Visualizations:
    1. `plot_imbalance_ablation`: Balanced (`use_imbalance_handling=True`) vs. Unbalanced Baseline.
    2. `plot_architecture_ablation`: Multi-variant comparison across Residual UNet,
       AttentionUnet, and Hybrid MTL models (learning curves, ROC/PR curves,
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
from ..train import ExperimentResult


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
        all_probs.append(torch.sigmoid(out["pathology_logits"]).cpu().numpy())
        all_trues.append(batch["labels"].cpu().numpy())

    return np.concatenate(all_trues, axis=0), np.concatenate(all_probs, axis=0), thresholds


def plot_imbalance_ablation(
    balanced_variants: dict[str, Path | str | ExperimentResult],
    unbalanced_variants: dict[str, Path | str | ExperimentResult],
    studies_json: Path | str,
    img_root: Path | str,
    sag_mask_root: Path | str,
    ax_mask_root: Path | str,
    seed: int = 42,
    batch_size: int = 8,
    save_fig_path: Path | str | None = None,
) -> None:
    """Compare Balanced vs. Unbalanced models across all architecture variants on the held-out test set.

    Args:
        balanced_variants: Mapping `{label: ckpt_path_or_ExperimentResult}` for balanced runs.
        unbalanced_variants: Mapping `{label: ckpt_path_or_ExperimentResult}` for unbalanced runs
            (keys must match `balanced_variants`).
        studies_json: Path to `studies.json`.
        img_root: Root directory for MRI slices.
        sag_mask_root: Root directory for sagittal masks.
        ax_mask_root: Root directory for axial masks.
        seed: Patient split seed matching training (default: 42).
        batch_size: Inference batch size.
        save_fig_path: Optional output path for saving the figure at 150 DPI.
    """
    full_ds = LumbarSpineStudyDataset(studies_json, img_root, sag_mask_root, ax_mask_root)
    _, _, test_idx = split_patients(studies_json, seed=seed)
    test_ds = Subset(full_ds, test_idx)

    def _resolve_ckpt(item: Path | str | ExperimentResult) -> Path | str:
        if isinstance(item, ExperimentResult):
            if not item.ckpt_path:
                raise ValueError(f"ExperimentResult '{item.exp_name}' has no saved ckpt_path.")
            return item.ckpt_path
        return item

    labels = list(balanced_variants.keys())
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    # Collect held-out probabilities & calibrated predictions for every variant
    bal_preds_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    unbal_preds_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    y_true_ref: np.ndarray | None = None

    for label in labels:
        yt, p_bal, th_bal = _collect_split_probs(
            _resolve_ckpt(balanced_variants[label]), test_ds, batch_size=batch_size
        )
        _, p_unbal, th_unbal = _collect_split_probs(
            _resolve_ckpt(unbalanced_variants[label]), test_ds, batch_size=batch_size
        )
        y_true_ref = yt

        pred_bal = np.zeros_like(p_bal, dtype=int)
        pred_unbal = np.zeros_like(p_unbal, dtype=int)
        for l_i, lvl in enumerate(LEVELS):
            for t_i, t in enumerate(TARGETS):
                pred_bal[:, l_i, t_i] = (p_bal[:, l_i, t_i] >= th_bal[lvl][t]).astype(int)
                pred_unbal[:, l_i, t_i] = (p_unbal[:, l_i, t_i] >= th_unbal[lvl][t]).astype(int)

        bal_preds_map[label] = (p_bal, pred_bal)
        unbal_preds_map[label] = (p_unbal, pred_unbal)

    assert y_true_ref is not None

    # 3 rows (herniation, lss, bulge) x 3 columns (ROC Overlay, PR Overlay, Paired F1 Bar Comparison)
    fig, axes = plt.subplots(len(TARGETS), 3, figsize=(18, 14))
    fig.suptitle(
        "Multi-Architecture Class-Imbalance Ablation on Held-Out Test Split: Balanced (Solid) vs. Unbalanced (Dashed)",
        fontsize=14,
        fontweight="bold",
        y=0.992,
    )

    x_arch = np.arange(len(labels))
    bar_w = 0.36

    for t_i, t in enumerate(TARGETS):
        yt = y_true_ref[:, :, t_i].ravel()
        prev = float(yt.mean())

        ax_roc = axes[t_i, 0]
        ax_pr = axes[t_i, 1]
        ax_f1 = axes[t_i, 2]

        f1_bal_list: list[float] = []
        f1_unbal_list: list[float] = []

        for idx, label in enumerate(labels):
            c = colors[idx]
            p_bal, pred_bal = bal_preds_map[label]
            p_unbal, pred_unbal = unbal_preds_map[label]

            pb = p_bal[:, :, t_i].ravel()
            pu = p_unbal[:, :, t_i].ravel()
            yb_hat = pred_bal[:, :, t_i].ravel()
            yu_hat = pred_unbal[:, :, t_i].ravel()

            f1_b = float(f1_score(yt, yb_hat, zero_division=0))
            f1_u = float(f1_score(yt, yu_hat, zero_division=0))
            f1_bal_list.append(f1_b)
            f1_unbal_list.append(f1_u)

            # Col 0: ROC Curve (Balanced = solid, Unbalanced = dashed)
            fpr_b, tpr_b, _ = roc_curve(yt, pb)
            fpr_u, tpr_u, _ = roc_curve(yt, pu)
            auc_b = roc_auc_score(yt, pb)
            auc_u = roc_auc_score(yt, pu)

            ax_roc.plot(fpr_b, tpr_b, color=c, lw=2.0, label=f"{label} Bal (AUC={auc_b:.3f})")
            ax_roc.plot(
                fpr_u, tpr_u, color=c, lw=1.4, linestyle="--", alpha=0.75,
                label=f"{label} Unbal (AUC={auc_u:.3f})",
            )

            # Col 1: Precision-Recall Curve
            prec_b, rec_b, _ = precision_recall_curve(yt, pb)
            prec_u, rec_u, _ = precision_recall_curve(yt, pu)
            ap_b = average_precision_score(yt, pb)
            ap_u = average_precision_score(yt, pu)

            ax_pr.plot(rec_b, prec_b, color=c, lw=2.0, label=f"{label} Bal (AP={ap_b:.3f})")
            ax_pr.plot(
                rec_u, rec_u * 0 + prec_u, color=c, lw=1.4, linestyle="--", alpha=0.75,
                label=f"{label} Unbal (AP={ap_u:.3f})",
            )

        # Format Col 0 (ROC)
        ax_roc.plot([0, 1], [0, 1], color="#888888", lw=1, linestyle=":")
        ax_roc.set_title(f"{t.upper()} — ROC Across Architectures", fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right", fontsize=7.2, ncol=2)
        ax_roc.grid(alpha=0.25)

        # Format Col 1 (PR)
        ax_pr.axhline(prev, color="#888888", lw=1, linestyle=":", label=f"Prevalence ({prev:.1%})")
        ax_pr.set_title(f"{t.upper()} — Precision-Recall Across Architectures", fontweight="bold")
        ax_pr.set_xlabel("Recall (Sensitivity)")
        ax_pr.set_ylabel("Precision (PPV)")
        ax_pr.set_xlim(0.0, 1.02)
        ax_pr.set_ylim(0.0, 1.05)
        ax_pr.legend(loc="upper right", fontsize=7.2, ncol=2)
        ax_pr.grid(alpha=0.25)

        # Col 2: Paired Grouped Bar Chart (Calibrated F1: Balanced vs. Unbalanced per Architecture)
        bars_u = ax_f1.bar(
            x_arch - bar_w / 2, f1_unbal_list, width=bar_w, color="#d62728", alpha=0.82, label="Unbalanced"
        )
        bars_b = ax_f1.bar(
            x_arch + bar_w / 2, f1_bal_list, width=bar_w, color="#1f77b4", alpha=0.90, label="Balanced"
        )
        for bar, val in zip(bars_u, f1_unbal_list):
            ax_f1.text(
                bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8,
            )
        for bar, val, delta in zip(bars_b, f1_bal_list, np.array(f1_bal_list) - np.array(f1_unbal_list)):
            ax_f1.text(
                bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}\n({delta:+.2f})",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            )

        short_labels = [lbl.split(". ", 1)[-1].split(" (")[0] for lbl in labels]
        ax_f1.set_xticks(x_arch)
        ax_f1.set_xticklabels(short_labels, rotation=12, ha="right")
        ax_f1.set_ylim(0.0, 1.15)
        ax_f1.set_ylabel("Calibrated Test F1 Score")
        ax_f1.set_title(f"{t.upper()} — Calibrated F1 Gain (Bal vs. Unbal)", fontweight="bold")
        ax_f1.legend(loc="upper right", fontsize=8.5)
        ax_f1.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_fig_path is not None:
        out_p = Path(save_fig_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_p, dpi=150)
        print(f"Saved Multi-Architecture Imbalance Ablation plot to {out_p.as_posix()}")
    plt.show()


def plot_architecture_ablation(
    variants: dict[str, Path | str | ExperimentResult],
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
        variants: Ordered mapping of `{display_label: checkpoint_path_or_ExperimentResult}`.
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
    loaded: dict[str, dict] = {}
    resolved_paths: dict[str, Path | str] = {}

    for label, item in variants.items():
        if isinstance(item, ExperimentResult):
            loaded[label] = {
                "history": item.history,
                "test_metrics": item.test_metrics,
            }
            if item.ckpt_path:
                resolved_paths[label] = item.ckpt_path
        else:
            loaded[label] = torch.load(item, map_location="cpu", weights_only=False)
            resolved_paths[label] = item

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

        for idx, (label, ckpt_path) in enumerate(resolved_paths.items()):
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
                    [
                        roc_auc_score(yt_3d[:, :, i].ravel(), yp_3d[:, :, i].ravel())
                        for i in range(len(TARGETS))
                    ]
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
