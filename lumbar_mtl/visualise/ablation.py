"""
Ablation Visualization: Balanced (`use_imbalance_handling=True`) vs. Unbalanced Baseline.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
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
            raise KeyError(f"Classification logits not found in model output. Keys: {list(out.keys())}")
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
    _, p_unbal, th_unbal = _collect_split_probs(unbalanced_ckpt_path, test_ds, batch_size=batch_size)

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
        ax_roc.plot(fpr_u, tpr_u, color=col_unbal, lw=2.0, linestyle="--", label=f"Unbalanced (AUROC={auc_u:.3f})")
        ax_roc.plot([0, 1], [0, 1], color="#888888", lw=1, linestyle=":")
        ax_roc.set_title(f"{t.upper()} — ROC Curve (ΔAUC = {auc_b - auc_u:+.3f})", fontweight="bold")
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

        ax_pr.plot(rec_b, prec_b, color=col_bal, lw=2.2, label=f"Balanced (AP={ap_b:.3f} | F1={f1_b:.3f})")
        ax_pr.plot(rec_u, prec_u, color=col_unbal, lw=2.0, linestyle="--", label=f"Unbalanced (AP={ap_u:.3f} | F1={f1_u:.3f})")
        ax_pr.axhline(prev, color="#888888", lw=1, linestyle=":", label=f"Baseline Prevalence ({prev:.1%})")
        ax_pr.set_title(f"{t.upper()} — Precision-Recall (ΔF1 = {f1_b - f1_u:+.3f})", fontweight="bold")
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
