"""
Exploratory Data Analysis (EDA) & Mask Pixel-Area Dashboard (`visualize_data_distribution`).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ..config import (
    AXIAL_CLASSES,
    AXIAL_PIXEL_VALUES,
    CANONICAL_CLASSES,
    LEVELS,
    SAG_SEQUENCES,
    TARGETS,
)
from ..dataset import split_patients
from ..infer import AXIAL_CLASS_COLORS
from .common import SAG_CLASS_COLORS

def visualize_data_distribution(
    studies_json: Path | str,
    ax_mask_root: Path | str,
    sag_mask_root: Path | str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    save_fig_path: Path | str | None = None,
) -> None:
    """Summarize and plot pathology distributions, split balance, coverage, and mask pixel areas."""
    studies = json.loads(Path(studies_json).read_text())
    ax_root = Path(ax_mask_root)
    sag_root = Path(sag_mask_root)

    n_patients = len(studies)
    n_total_levels = n_patients * len(LEVELS)

    labels_3d = np.array(
        [[[int(s["labels"][lvl][t] > 0.5) for t in TARGETS] for lvl in LEVELS] for s in studies],
        dtype=int,
    )

    train_idx, val_idx, test_idx = split_patients(
        studies_json, train_frac=train_frac, val_frac=val_frac, seed=seed
    )
    splits = {"Train": train_idx, "Val": val_idx, "Test": test_idx}

    # Scan Axial 4-Structure Pixel-Area Ratios (% of slice pixels) per Level
    ax_area_pcts: dict[str, dict[str, list[float]]] = {
        lvl: {reg: [] for reg in AXIAL_CLASSES} for lvl in LEVELS
    }
    ax_presence_counts: dict[str, dict[str, int]] = {
        lvl: {reg: 0 for reg in AXIAL_CLASSES} for lvl in LEVELS
    }

    for s in studies:
        for lvl in LEVELS:
            rel_mask = s["ax_by_level"][lvl]["mask"]
            if rel_mask is None:
                continue
            mask_path = ax_root / rel_mask
            if not mask_path.is_file():
                continue
            with Image.open(mask_path) as img:
                arr = np.asarray(img.convert("L"), dtype=np.uint8)
            total_px = float(arr.size)
            for reg_name, pix_val in zip(AXIAL_CLASSES, AXIAL_PIXEL_VALUES):
                fg_px = float((arr == pix_val).sum())
                ax_area_pcts[lvl][reg_name].append(100.0 * fg_px / total_px)
                if fg_px > 0:
                    ax_presence_counts[lvl][reg_name] += 1

    # Scan Sagittal 3-Class Pixel-Area Ratios (% of slice pixels) across T1 & T2
    sag_area_pcts: dict[str, list[float]] = {cls_name: [] for cls_name in CANONICAL_CLASSES}
    for s in studies:
        for seq in SAG_SEQUENCES:
            seq_dict = s["sag_masks_by_seq"].get(seq, {})
            for cls_name in CANONICAL_CLASSES:
                rel_sag = seq_dict.get(cls_name)
                if rel_sag is None:
                    continue
                sag_path = sag_root / rel_sag
                if not sag_path.is_file():
                    continue
                with Image.open(sag_path) as img:
                    arr = np.asarray(img.convert("L"), dtype=np.uint8)
                fg_px = float((arr > 0).sum())
                if fg_px > 0:
                    sag_area_pcts[cls_name].append(100.0 * fg_px / float(arr.size))

    # Print Clinical Label Summary
    print(f"\n=== Clinical Label Summary ({n_patients} Patients | {n_total_levels} Total Disc Levels) ===")
    header = f"{'Pathology':<12} | {'L3-L4':<13} | {'L4-L5':<13} | {'L5-S1':<13} | {'Total Pos (%)':<18}"
    print(header)
    print("-" * len(header))
    for t_i, t in enumerate(TARGETS):
        lvl_strs = []
        for l_i in range(len(LEVELS)):
            c = int(labels_3d[:, l_i, t_i].sum())
            lvl_strs.append(f"{c:>3} ({100 * c / n_patients:4.1f}%)")
        tot_c = int(labels_3d[:, :, t_i].sum())
        tot_str = f"{tot_c:>3}/{n_total_levels} ({100 * tot_c / n_total_levels:4.1f}%)"
        print(f"{t:<12} | {' | '.join(lvl_strs)} | {tot_str}")

    # Print Axial 4-Structure Pixel-Area Summary
    print("\n=== Axial 4-Structure Foreground Area (% of Slice Pixels) ===")
    ax_hdr = f"{'Structure':<18} | {'PixVal':<6} | {'Mean % ± SD':<16} | {'Median % (IQR)':<18} | {'Present Slices'}"
    print(ax_hdr)
    print("-" * len(ax_hdr))
    for reg_name, pix_val in zip(AXIAL_CLASSES, AXIAL_PIXEL_VALUES):
        all_vals = np.array([v for lvl in LEVELS for v in ax_area_pcts[lvl][reg_name]])
        non_zero = all_vals[all_vals > 0]
        tot_present = sum(ax_presence_counts[lvl][reg_name] for lvl in LEVELS)
        if non_zero.size > 0:
            q25, med, q75 = np.percentile(non_zero, [25, 50, 75])
            mean_sd = f"{non_zero.mean():5.2f}% ± {non_zero.std():4.2f}%"
            med_iqr = f"{med:5.2f}% ({q25:4.2f}-{q75:4.2f})"
        else:
            mean_sd, med_iqr = "N/A", "N/A"
        print(f"{reg_name:<18} | {pix_val:<6} | {mean_sd:<16} | {med_iqr:<18} | {tot_present}/{n_total_levels}")

    # Build 3x2 Visual Dashboard
    fig, axes = plt.subplots(3, 2, figsize=(16, 16))
    fig.suptitle(
        f"Lumbar Spine MRI Cohort & Segmentation Area Distribution ({n_patients} Patients, {n_total_levels} Levels)",
        fontsize=14,
        fontweight="bold",
        y=0.992,
    )

    colors_targets = ["#d62728", "#9467bd", "#1f77b4"]
    width = 0.25

    # Panel 1: Pathology Prevalence by Spinal Level
    ax1 = axes[0, 0]
    x = np.arange(len(LEVELS))
    for t_i, t in enumerate(TARGETS):
        counts = [int(labels_3d[:, l_i, t_i].sum()) for l_i in range(len(LEVELS))]
        bars = ax1.bar(x + (t_i - 1) * width, counts, width, label=t.upper(), color=colors_targets[t_i])
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{int(h)}", ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(LEVELS, fontsize=11)
    ax1.set_ylabel("Positive Disc Count")
    ax1.set_title("1. Pathology Prevalence by Spinal Level")
    ax1.set_ylim(0, max(labels_3d.sum(axis=0).max() * 1.18, 10))
    ax1.legend(framealpha=0.9)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Split Stratification
    ax2 = axes[0, 1]
    x_sp = np.arange(len(splits))
    for t_i, t in enumerate(TARGETS):
        rates = [100.0 * labels_3d[idxs, :, t_i].mean() if len(idxs) > 0 else 0.0 for idxs in splits.values()]
        bars = ax2.bar(x_sp + (t_i - 1) * width, rates, width, label=t.upper(), color=colors_targets[t_i])
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x_sp)
    ax2.set_xticklabels([f"{k}\n(n={len(v)} pts)" for k, v in splits.items()], fontsize=10)
    ax2.set_ylabel("Positive Rate Across Levels (%)")
    ax2.set_title("2. Class Balance Across Patient-Disjoint Splits")
    ax2.set_ylim(0, max(100.0 * labels_3d.mean(axis=(0, 1)).max() * 1.35, 10))
    ax2.legend(framealpha=0.9)
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: Disc-Level Pathology Co-Occurrence Combinations
    ax3 = axes[1, 0]
    flat_labels = labels_3d.reshape(-1, len(TARGETS))
    combo_counts: dict[str, int] = {}
    for row in flat_labels:
        active = [TARGETS[i].upper() for i, val in enumerate(row) if val == 1]
        combo_name = " + ".join(active) if active else "Normal (None)"
        combo_counts[combo_name] = combo_counts.get(combo_name, 0) + 1

    sorted_combos = sorted(combo_counts.items(), key=lambda kv: kv[1], reverse=True)
    combo_names = [kv[0] for kv in sorted_combos]
    combo_vals = [kv[1] for kv in sorted_combos]

    y_pos = np.arange(len(combo_names))
    bars3 = ax3.barh(y_pos, combo_vals, color="#2ca02c", alpha=0.85)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(combo_names, fontsize=9.5)
    ax3.invert_yaxis()
    ax3.set_xlabel("Number of Disc Levels")
    ax3.set_title("3. Disc-Level Pathology Co-Occurrence")
    ax3.set_xlim(0, max(combo_vals) * 1.18)
    for bar in bars3:
        w = bar.get_width()
        ax3.text(
            w + 5,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w)} ({100 * w / n_total_levels:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax3.grid(axis="x", alpha=0.25)

    # Panel 4: Segmentation Mask Annotation Coverage
    ax4 = axes[1, 1]
    cov_labels: list[str] = []
    cov_pcts: list[float] = []
    for seq in SAG_SEQUENCES:
        short_seq = "Sag T1" if "T1" in seq else "Sag T2"
        for cls_name in CANONICAL_CLASSES:
            present = sum(1 for s in studies if s["sag_masks_by_seq"].get(seq, {}).get(cls_name) is not None)
            cov_labels.append(f"{short_seq}: {cls_name}")
            cov_pcts.append(100.0 * present / n_patients)
    for lvl in LEVELS:
        present = sum(1 for s in studies if s["ax_by_level"][lvl]["mask"] is not None)
        cov_labels.append(f"Axial: {lvl}")
        cov_pcts.append(100.0 * present / n_patients)

    y_cov = np.arange(len(cov_labels))
    bars4 = ax4.barh(y_cov, cov_pcts, color="#17becf", alpha=0.88)
    ax4.set_yticks(y_cov)
    ax4.set_yticklabels(cov_labels, fontsize=9.5)
    ax4.invert_yaxis()
    ax4.set_xlabel("Patient Coverage (%)")
    ax4.set_title("4. Segmentation Mask Annotation Coverage")
    ax4.set_xlim(0, 115)
    for bar in bars4:
        w = bar.get_width()
        ax4.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5)
    ax4.grid(axis="x", alpha=0.25)

    # Panel 5: Axial 4-Structure Foreground Pixel-Area Distributions by Level
    ax5 = axes[2, 0]
    n_reg = len(AXIAL_CLASSES)
    box_width = 0.18
    x_lvls = np.arange(len(LEVELS))
    for r_idx, reg_name in enumerate(AXIAL_CLASSES):
        data_per_lvl = [[v for v in ax_area_pcts[lvl][reg_name] if v > 0] for lvl in LEVELS]
        positions = x_lvls + (r_idx - (n_reg - 1) / 2.0) * box_width
        bp = ax5.boxplot(
            data_per_lvl,
            positions=positions,
            widths=box_width * 0.82,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "white", "linewidth": 1.5},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(AXIAL_CLASS_COLORS[r_idx])
            patch.set_alpha(0.88)
        ax5.plot([], [], color=AXIAL_CLASS_COLORS[r_idx], linewidth=6, label=reg_name)

    ax5.set_xticks(x_lvls)
    ax5.set_xticklabels(LEVELS, fontsize=11)
    ax5.set_ylabel("Foreground Area (% of Axial Slice)")
    ax5.set_title("5. Axial 4-Structure Pixel-Area Distribution by Level")
    ax5.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax5.grid(axis="y", alpha=0.25)

    # Panel 6: Sagittal 3-Class Foreground Pixel-Area Distribution
    ax6 = axes[2, 1]
    sag_box_data = [sag_area_pcts[c] for c in CANONICAL_CLASSES]
    bp_sag = ax6.boxplot(
        sag_box_data,
        labels=[f"{c}\n(n={len(sag_area_pcts[c])})" for c in CANONICAL_CLASSES],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.8},
    )
    for patch, col in zip(bp_sag["boxes"], SAG_CLASS_COLORS):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    ax6.set_ylabel("Foreground Area (% of Sagittal Slice)")
    ax6.set_title("6. Sagittal 3-Class Pixel-Area Distribution (T1 & T2)")
    ax6.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_fig_path is not None:
        out_fig = Path(save_fig_path)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_fig, dpi=150)
        print(f"\nSaved data distribution dashboard to {out_fig.as_posix()}")
    plt.show()
