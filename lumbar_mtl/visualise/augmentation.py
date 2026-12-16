"""
Data Augmentation Alignment, Multi-Pass Products & Epoch Distribution Visualizations.
"""

import copy
import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS, TARGETS
from ..dataset import (
    LumbarSpineStudyDataset,
    LumbarSyncAugment,
    build_imbalance_sampler_and_weights,
    split_patients,
)
from ..infer import AXIAL_CLASS_COLORS, render_axial_multiclass_overlay
from .common import SAG_CLASS_COLORS, overlay_sagittal_masks


def visualize_augmentation_alignment(
    dataset: LumbarSpineStudyDataset,
    idx: int = 0,
    seed: int = 42,
) -> None:
    """Plot original vs. augmented sagittal and 4-class axial images with mask overlays."""
    orig_transform = dataset.transform
    dataset.transform = None
    clean_sample = dataset[idx]
    dataset.transform = orig_transform

    torch.manual_seed(seed)
    augmenter = LumbarSyncAugment(p_intensity=1.0, p_flip_ax=1.0)
    aug_sample = augmenter(copy.deepcopy(clean_sample))

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    pid = clean_sample["patient_id"]
    fig.suptitle(
        f"Patient {pid} — Original (Top) vs. Synchronized Augmentation (Bottom)\n"
        f"Sagittal: LDB=Red, Normal IVD=Green, SS=Blue | "
        f"Axial: IVD=Blue, PostElem=Green, ThecalSac=Red, AAP=Orange",
        fontsize=12,
    )

    for row_idx, (title_prefix, samp) in enumerate([("Orig", clean_sample), ("Aug", aug_sample)]):
        axes[row_idx, 0].imshow(
            overlay_sagittal_masks(samp["sag_t1_img"], samp["sag_t1_mask"], samp["sag_t1_has_mask"])
        )
        axes[row_idx, 0].set_title(f"{title_prefix}: Sag T1")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(
            overlay_sagittal_masks(samp["sag_t2_img"], samp["sag_t2_mask"], samp["sag_t2_has_mask"])
        )
        axes[row_idx, 1].set_title(f"{title_prefix}: Sag T2")
        axes[row_idx, 1].axis("off")

        for l_idx, lvl in enumerate(LEVELS):
            ax_rgb = render_axial_multiclass_overlay(
                gray_img=samp["ax_imgs"][l_idx, 0].numpy(),
                region_probs=samp["ax_masks"][l_idx].numpy(),
            )
            axes[row_idx, 2 + l_idx].imshow(ax_rgb)
            axes[row_idx, 2 + l_idx].set_title(f"{title_prefix}: Axial {lvl}")
            axes[row_idx, 2 + l_idx].axis("off")

    plt.tight_layout()
    plt.show()


def visualize_augmentation_products(
    dataset: LumbarSpineStudyDataset,
    idx: int = 0,
    n_passes: int = 3,
    seed: int = 100,
    save_fig_path: Path | str | None = None,
) -> None:
    """Plot an original patient study against `n_passes` stochastic `LumbarSyncAugment` outputs."""
    orig_transform = dataset.transform
    dataset.transform = None
    clean_sample = dataset[idx]
    dataset.transform = orig_transform

    torch.manual_seed(seed)
    augmenter = LumbarSyncAugment(
        max_rot_deg=10.0,
        max_translate=0.05,
        scale_range=(0.95, 1.05),
        p_flip_ax=0.5,
        p_intensity=0.85,
    )
    samples = [("Original (Un-augmented)", clean_sample)]
    for p_i in range(1, n_passes + 1):
        aug = augmenter(copy.deepcopy(clean_sample))
        samples.append((f"Augmentation Product #{p_i}", aug))

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 5, figsize=(19, 3.6 * n_rows))
    pid = clean_sample["patient_id"]
    fig.suptitle(
        f"Data Augmentation Products — Patient {pid} (Original vs. {n_passes} Stochastic Passes)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    for r_idx, (row_label, samp) in enumerate(samples):
        axes[r_idx, 0].imshow(samp["sag_t2_img"][0].numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        axes[r_idx, 0].set_title(f"{row_label}\nRaw Sag T2 (Intensity/Affine)", fontsize=9.5)
        axes[r_idx, 0].axis("off")

        axes[r_idx, 1].imshow(
            overlay_sagittal_masks(samp["sag_t2_img"], samp["sag_t2_mask"], samp["sag_t2_has_mask"])
        )
        axes[r_idx, 1].set_title("Sag T2 + Masks (LDB / IVD / SS)", fontsize=9.5)
        axes[r_idx, 1].axis("off")

        for l_idx, lvl in enumerate(LEVELS):
            ax_rgb = render_axial_multiclass_overlay(
                gray_img=samp["ax_imgs"][l_idx, 0].numpy(),
                region_probs=samp["ax_masks"][l_idx].numpy(),
            )
            axes[r_idx, 2 + l_idx].imshow(ax_rgb)
            axes[r_idx, 2 + l_idx].set_title(f"Axial {lvl} (4 Regions)", fontsize=9.5)
            axes[r_idx, 2 + l_idx].axis("off")

    sag_handles = [
        mpatches.Patch(color=SAG_CLASS_COLORS[i], label=f"Sag: {CANONICAL_CLASSES[i]}")
        for i in range(len(CANONICAL_CLASSES))
    ]
    ax_handles = [
        mpatches.Patch(color=AXIAL_CLASS_COLORS[i], label=f"Ax: {AXIAL_CLASSES[i]}")
        for i in range(len(AXIAL_CLASSES))
    ]
    fig.legend(
        handles=sag_handles + ax_handles,
        loc="lower center",
        ncol=7,
        fontsize=9.5,
        framealpha=0.95,
    )

    plt.tight_layout(rect=[0, 0.035, 1, 0.975])
    if save_fig_path is not None:
        out_p = Path(save_fig_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_p, dpi=150)
        print(f"Saved augmentation products grid to {out_p.as_posix()}")
    plt.show()


def visualize_augmented_distribution(
    studies_json: Path | str,
    img_root: Path | str,
    sag_mask_root: Path | str,
    ax_mask_root: Path | str,
    oversample_power: float = 0.5,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    save_fig_path: Path | str | None = None,
) -> None:
    """Compare raw training split against one full epoch of WeightedRandomSampler + LumbarSyncAugment."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    studies = json.loads(Path(studies_json).read_text())
    train_idx, _, _ = split_patients(
        studies_json, train_frac=train_frac, val_frac=val_frac, seed=seed
    )
    n_train_pts = len(train_idx)
    n_train_levels = n_train_pts * len(LEVELS)

    raw_labels_3d = np.array(
        [
            [[int(studies[idx]["labels"][lvl][t] > 0.5) for t in TARGETS] for lvl in LEVELS]
            for idx in train_idx
        ],
        dtype=int,
    )

    sampler, _ = build_imbalance_sampler_and_weights(
        studies_json, train_idx, oversample_power=oversample_power
    )

    sampled_local_idxs = list(sampler)
    sampled_global_idxs = [train_idx[i] for i in sampled_local_idxs]

    aug_labels_3d = np.array(
        [
            [[int(studies[idx]["labels"][lvl][t] > 0.5) for t in TARGETS] for lvl in LEVELS]
            for idx in sampled_global_idxs
        ],
        dtype=int,
    )

    raw_ds = Subset(
        LumbarSpineStudyDataset(studies_json, img_root, sag_mask_root, ax_mask_root, transform=None),
        train_idx,
    )
    aug_ds = Subset(
        LumbarSpineStudyDataset(
            studies_json, img_root, sag_mask_root, ax_mask_root, transform=LumbarSyncAugment()
        ),
        train_idx,
    )

    n_inspect = min(120, n_train_pts)
    raw_loader = DataLoader(Subset(raw_ds, list(range(n_inspect))), batch_size=16, shuffle=False)
    aug_loader = DataLoader(aug_ds, batch_size=16, sampler=sampler)

    raw_intensities: list[np.ndarray] = []
    aug_intensities: list[np.ndarray] = []
    raw_ax_areas: dict[str, list[float]] = {reg: [] for reg in AXIAL_CLASSES}
    aug_ax_areas: dict[str, list[float]] = {reg: [] for reg in AXIAL_CLASSES}

    for batch in raw_loader:
        raw_intensities.append(batch["sag_t2_img"].numpy().ravel()[::16])
        msks = batch["ax_masks"].numpy()
        has_m = batch["ax_has_mask"].numpy()
        for r_idx, reg in enumerate(AXIAL_CLASSES):
            valid = has_m[:, :, r_idx]
            if valid.any():
                pcts = 100.0 * msks[:, :, r_idx][valid].mean(axis=(-2, -1))
                raw_ax_areas[reg].extend(pcts.tolist())

    seen = 0
    for batch in aug_loader:
        aug_intensities.append(batch["sag_t2_img"].numpy().ravel()[::16])
        msks = batch["ax_masks"].numpy()
        has_m = batch["ax_has_mask"].numpy()
        for r_idx, reg in enumerate(AXIAL_CLASSES):
            valid = has_m[:, :, r_idx]
            if valid.any():
                pcts = 100.0 * msks[:, :, r_idx][valid].mean(axis=(-2, -1))
                aug_ax_areas[reg].extend(pcts.tolist())
        seen += batch["sag_t2_img"].shape[0]
        if seen >= n_inspect:
            break

    raw_int_arr = np.concatenate(raw_intensities)
    aug_int_arr = np.concatenate(aug_intensities)

    print(f"\n=== Training Set Class Balance: Raw vs. Augmented Epoch ({n_train_levels} Disc Levels) ===")
    hdr = f"{'Pathology':<12} | {'Raw Pos (%)':<18} | {'Augmented Epoch Pos (%)':<24} | {'Gain Factor'}"
    print(hdr)
    print("-" * len(hdr))
    for t_i, t in enumerate(TARGETS):
        raw_c = int(raw_labels_3d[:, :, t_i].sum())
        aug_c = int(aug_labels_3d[:, :, t_i].sum())
        raw_pct = 100.0 * raw_c / n_train_levels
        aug_pct = 100.0 * aug_c / n_train_levels
        gain = aug_c / max(raw_c, 1)
        print(
            f"{t:<12} | {raw_c:>3}/{n_train_levels} ({raw_pct:4.1f}%) | "
            f"{aug_c:>3}/{n_train_levels} ({aug_pct:4.1f}%)       | {gain:.2f}x"
        )

    fig, axes = plt.subplots(3, 2, figsize=(16, 16))
    fig.suptitle(
        f"Augmented Training Epoch Distribution (n={n_train_pts} Patients, oversample_power={oversample_power})",
        fontsize=14,
        fontweight="bold",
        y=0.992,
    )

    # Panel 1: Minority Oversampling Effect
    ax1 = axes[0, 0]
    x = np.arange(len(TARGETS))
    w = 0.35
    raw_counts = [int(raw_labels_3d[:, :, i].sum()) for i in range(len(TARGETS))]
    aug_counts = [int(aug_labels_3d[:, :, i].sum()) for i in range(len(TARGETS))]

    b1 = ax1.bar(x - w / 2, raw_counts, w, label="Raw Train Split", color="#7f7f7f", alpha=0.85)
    b2 = ax1.bar(x + w / 2, aug_counts, w, label="Augmented Epoch (Sampled)", color="#1f77b4", alpha=0.9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 3,
                f"{int(h)}\n({100 * h / n_train_levels:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.upper() for t in TARGETS], fontsize=11)
    ax1.set_ylabel("Positive Disc Count per Epoch")
    ax1.set_title("1. Minority Pathology Oversampling Effect (Raw vs. Augmented)")
    ax1.set_ylim(0, max(max(raw_counts), max(aug_counts)) * 1.25)
    ax1.legend(framealpha=0.9)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Per-Level Positive Rate Shift
    ax2 = axes[0, 1]
    x_lvl = np.arange(len(LEVELS))
    width_t = 0.25
    colors_t = ["#d62728", "#9467bd", "#1f77b4"]
    for t_i, t in enumerate(TARGETS):
        aug_rates = [100.0 * aug_labels_3d[:, l_i, t_i].mean() for l_i in range(len(LEVELS))]
        bars = ax2.bar(
            x_lvl + (t_i - 1) * width_t,
            aug_rates,
            width_t,
            label=f"Aug {t.upper()}",
            color=colors_t[t_i],
        )
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.6,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax2.set_xticks(x_lvl)
    ax2.set_xticklabels(LEVELS, fontsize=11)
    ax2.set_ylabel("Effective Epoch Positive Rate (%)")
    ax2.set_title("2. Augmented Epoch Positive Rate by Spinal Level")
    ax2.set_ylim(0, max(100.0 * aug_labels_3d.mean(axis=0).max() * 1.28, 10))
    ax2.legend(framealpha=0.9)
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: Co-Occurrence Distribution Shift
    ax3 = axes[1, 0]

    def _combo_series(lbl_3d: np.ndarray) -> dict[str, float]:
        flat = lbl_3d.reshape(-1, len(TARGETS))
        counts: dict[str, int] = {}
        for row in flat:
            active = [TARGETS[i].upper() for i, v in enumerate(row) if v == 1]
            name = " + ".join(active) if active else "Normal (None)"
            counts[name] = counts.get(name, 0) + 1
        return {k: 100.0 * v / len(flat) for k, v in counts.items()}

    raw_combos = _combo_series(raw_labels_3d)
    aug_combos = _combo_series(aug_labels_3d)
    all_combo_names = sorted(raw_combos.keys(), key=lambda k: raw_combos[k], reverse=True)

    y_c = np.arange(len(all_combo_names))
    h_c = 0.36
    ax3.barh(
        y_c - h_c / 2,
        [raw_combos.get(k, 0.0) for k in all_combo_names],
        h_c,
        label="Raw Train (%)",
        color="#7f7f7f",
    )
    ax3.barh(
        y_c + h_c / 2,
        [aug_combos.get(k, 0.0) for k in all_combo_names],
        h_c,
        label="Augmented Epoch (%)",
        color="#2ca02c",
    )
    ax3.set_yticks(y_c)
    ax3.set_yticklabels(all_combo_names, fontsize=9)
    ax3.invert_yaxis()
    ax3.set_xlabel("Share of Training Discs (%)")
    ax3.set_title("3. Pathology Co-Occurrence Shift (Normal Reduced, Rare Boosted)")
    ax3.legend(loc="lower right", framealpha=0.9)
    ax3.grid(axis="x", alpha=0.25)

    # Panel 4: Patient Draw Multiplicity per Epoch
    ax4 = axes[1, 1]
    draw_counts = np.bincount(sampled_local_idxs, minlength=n_train_pts)
    max_draws = int(draw_counts.max())
    bins = np.arange(0, max_draws + 2) - 0.5
    counts_hist, _, patches = ax4.hist(
        draw_counts, bins=bins, color="#9467bd", edgecolor="white", alpha=0.88
    )
    for cnt, patch in zip(counts_hist, patches):
        if cnt > 0:
            ax4.text(
                patch.get_x() + patch.get_width() / 2,
                cnt + 1.5,
                f"{int(cnt)}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax4.set_xticks(range(0, max_draws + 1))
    ax4.set_xlabel("Draws per Epoch (Each Draw Gets Unique Random Augmentation)")
    ax4.set_ylabel("Number of Training Patients")
    ax4.set_title("4. Patient Draw Multiplicity per Epoch (Unique Variants)")
    ax4.set_ylim(0, max(counts_hist) * 1.18)
    ax4.grid(axis="y", alpha=0.25)

    # Panel 5: MRI Pixel Intensity Distribution
    ax5 = axes[2, 0]
    ax5.hist(
        raw_int_arr,
        bins=50,
        range=(0.0, 1.0),
        density=True,
        alpha=0.55,
        color="#7f7f7f",
        label="Raw MRI Intensity",
    )
    ax5.hist(
        aug_int_arr,
        bins=50,
        range=(0.0, 1.0),
        density=True,
        alpha=0.55,
        color="#ff7f0e",
        label="Augmented (Gamma 0.85–1.15 + Noise)",
    )
    ax5.set_xlabel("Normalized Pixel Intensity [0, 1]")
    ax5.set_ylabel("Probability Density")
    ax5.set_title("5. Image Intensity Distribution Shift (Domain Regularization)")
    ax5.legend(framealpha=0.9)
    ax5.grid(alpha=0.25)

    # Panel 6: Post-Affine Axial 4-Structure Area Preservation
    ax6 = axes[2, 1]
    x_reg = np.arange(len(AXIAL_CLASSES))
    w_reg = 0.34
    bp_raw = ax6.boxplot(
        [raw_ax_areas[r] for r in AXIAL_CLASSES],
        positions=x_reg - w_reg / 2,
        widths=w_reg * 0.82,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.5},
    )
    bp_aug = ax6.boxplot(
        [aug_ax_areas[r] for r in AXIAL_CLASSES],
        positions=x_reg + w_reg / 2,
        widths=w_reg * 0.82,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.5},
    )
    for patch in bp_raw["boxes"]:
        patch.set_facecolor("#7f7f7f")
        patch.set_alpha(0.85)
    for r_idx, patch in enumerate(bp_aug["boxes"]):
        patch.set_facecolor(AXIAL_CLASS_COLORS[r_idx])
        patch.set_alpha(0.9)

    ax6.plot([], [], color="#7f7f7f", linewidth=6, label="Raw Mask Area (%)")
    ax6.plot([], [], color="#1f77b4", linewidth=6, label="Post-Augmentation Mask Area (%)")
    ax6.set_xticks(x_reg)
    ax6.set_xticklabels(AXIAL_CLASSES, fontsize=10)
    ax6.set_ylabel("Foreground Area (% of Slice)")
    ax6.set_title("6. Axial 4-Structure Area Preservation After Affine/Zoom")
    ax6.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax6.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_fig_path is not None:
        out_p = Path(save_fig_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_p, dpi=150)
        print(f"\nSaved augmented distribution dashboard to {out_p.as_posix()}")
    plt.show()
