# %% [markdown]
# # Multi-View, Multi-Task Lumbar Spine MRI Analysis & Local LLM Reporting
#
# This notebook executes the complete `lumbar_mtl` workflow across **L3-L4**, **L4-L5**, and **L5-S1**:
# 1. **Data Preparation & Mask Auditing**: Scans sagittal (`LDB`, `Normal IVD`, `SS`) and 4-class axial (`50: IVD`, `100: Posterior Element`, `150: Thecal Sac`, `200: AAP`) masks, audits missing annotations, and builds `studies.json`.
# 2. **Exploratory Data & Pixel-Area Analysis**: Visualizes pathology prevalence by disc level, patient-disjoint split stratification, pathology co-occurrence, mask coverage, and foreground pixel-area distributions.
# 3. **Synchronized Augmentation Verification**: Confirms geometric alignment across sagittal T1/T2 and 4-channel axial slices/masks under random affine and flip transforms.
# 4. **MONAI 2D U-Net Multi-Task Training**: Trains the dual-branch segmentation, `SoftArgmax2D` localization, and cross-view pathology classifier, then calibrates **9 per-`(level, pathology)` F1 thresholds** on the validation set.
# 5. **Held-Out Test Diagnostics & `llama-cpp-python` Reporting**: Generates Confusion Matrices, ROC/PR curves, an automated engineering audit report, and plain-English findings for unseen MRI scans.

# %% [markdown]
# ## 1. Environment Setup, Imports & Canonical Paths

# %%
import copy
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import polars as pl
import torch
from torch.utils.data import DataLoader, Subset

from llm_download import ensure_local_model
from lumbar_mtl import (
    AXIAL_CLASS_COLORS,
    AXIAL_CLASSES,
    AXIAL_PIXEL_VALUES,
    CANONICAL_CLASSES,
    LEVELS,
    SAG_SEQUENCES,
    TARGETS,
    LlamaCppReporter,
    LumbarProductionPipeline,
    LumbarSpineMTLLoss,
    LumbarSpineStudyDataset,
    LumbarSyncAugment,
    TrainConfig,
    audit_missing_sagittal_masks,
    build_studies_json,
    evaluate,
    export_predictions,
    load_trained_model,
    plot_test_diagnostics,
    predict_and_plot_patient,
    render_axial_multiclass_overlay,
    scan_sagittal_masks,
    split_patients,
    train_monai_mtl,
)

# Root workspace and input/output data paths
ROOT_PATH = Path(".")
PATIENT_RE = re.compile(r"^\d{4}$")

MRI_ROOT = ROOT_PATH / "01_MRI_Data"
SLICE_MAP_CSV = ROOT_PATH / "data" / "data_labels" / "SlicesNumbers.csv"
SOURCE_LABELS_CSV = ROOT_PATH / "data" / "data_labels" / "labels.csv"
EXTRACTION_ROOT = ROOT_PATH / "data" / "prepared" / "mri"
EXTRACTION_MANIFEST = EXTRACTION_ROOT / "manifest.csv"
VALID_SAMPLES_CSV = ROOT_PATH / "data" / "data_labels" / "valid_samples_manifest.csv"

# Segmentation mask roots and manifests
AX_MASK_ROOT = ROOT_PATH / "ax_mask"
MASK_MANIFEST_CSV = ROOT_PATH / "data" / "mask_manifest.csv"

SAG_MASK_ROOT = ROOT_PATH / "sag_masks"
SAG_MISSING_CSV = ROOT_PATH / "data" / "missing_sag_masks.csv"

# Compiled cohort manifest and best model checkpoint output
STUDIES_JSON = ROOT_PATH / "data" / "studies.json"
CKPT_PATH = ROOT_PATH / "checkpoints" / "lumbar_monai_mtl_best.pt"

# %% [markdown]
# ## 2. Data Preparation & Sagittal Mask Inventory
#
# Recursively inventories sagittal masks (normalizing `X1` sequence codes to `T2`), audits missing `(patient, sequence, class)` entries into `missing_sag_masks.csv`, and compiles the patient-indexed `studies.json` dataset.

# %%
# Scan all sagittal mask PNGs and keep primary annotations (excluding secondary variants)
sag_all = scan_sagittal_masks(SAG_MASK_ROOT)
sag_primary = sag_all.filter(pl.col("variant").is_null())

# Audit missing sagittal masks against the extracted MRI series manifest
audit_missing_sagittal_masks(sag_primary, EXTRACTION_MANIFEST, SAG_MISSING_CSV)

# Merge MRI paths, clinical ground truth, axial masks, and sagittal masks into studies.json
build_studies_json(
    EXTRACTION_MANIFEST,
    SOURCE_LABELS_CSV,
    MASK_MANIFEST_CSV,
    sag_primary,
    STUDIES_JSON,
)

# %% [markdown]
# ## 3. Cohort Distribution, Split Stratification & Mask Pixel-Area Analysis
#
# Inspects the compiled cohort across six dimensions:
# 1. **Pathology Prevalence by Spinal Level** (`L3-L4`, `L4-L5`, `L5-S1`).
# 2. **Patient-Disjoint Split Balance** (`Train`, `Val`, `Test` positive rates).
# 3. **Disc-Level Co-Occurrence** (single vs. overlapping pathologies).
# 4. **Annotation Coverage** (% of patients with valid sagittal/axial masks).
# 5. **Axial 4-Structure Pixel Areas** (`IVD`, `Posterior Element`, `Thecal Sac`, `AAP`).
# 6. **Sagittal 3-Class Pixel Areas** (`LDB`, `Normal IVD`, `SS`).

# %%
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

    # Assemble binary label tensor of shape (n_patients, 3_levels, 3_targets)
    labels_3d = np.array(
        [[[int(s["labels"][lvl][t] > 0.5) for t in TARGETS] for lvl in LEVELS] for s in studies],
        dtype=int,
    )

    # Reconstruct patient-disjoint train/val/test partitions
    train_idx, val_idx, test_idx = split_patients(
        studies_json, train_frac=train_frac, val_frac=val_frac, seed=seed
    )
    splits = {"Train": train_idx, "Val": val_idx, "Test": test_idx}

    # Measure foreground pixel percentages for each of the 4 axial structures per spinal level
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

    # Measure foreground pixel percentages for each of the 3 sagittal classes across T1 & T2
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

    # Print clinical pathology prevalence table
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

    # Print 4-structure axial foreground pixel area table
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

    # Render 3x2 visual dashboard
    fig, axes = plt.subplots(3, 2, figsize=(16, 16))
    fig.suptitle(
        f"Lumbar Spine MRI Cohort & Segmentation Area Distribution ({n_patients} Patients, {n_total_levels} Levels)",
        fontsize=14,
        fontweight="bold",
        y=0.992,
    )

    colors_targets = ["#d62728", "#9467bd", "#1f77b4"]  # herniation, lss, bulge
    width = 0.25

    # Panel 1: Pathology counts by spinal level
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

    # Panel 2: Split stratification across Train / Val / Test
    ax2 = axes[0, 1]
    x_sp = np.arange(len(splits))
    for t_i, t in enumerate(TARGETS):
        rates = [100.0 * labels_3d[indexes, :, t_i].mean() if len(indexes) > 0 else 0.0 for indexes in splits.values()]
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

    # Panel 3: Disc-level pathology co-occurrence combinations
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
        ax3.text(w + 5, bar.get_y() + bar.get_height() / 2, f"{int(w)} ({100 * w / n_total_levels:.1f}%)", va="center", fontsize=8.5)
    ax3.grid(axis="x", alpha=0.25)

    # Panel 4: Segmentation mask annotation coverage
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

    # Panel 5: Axial 4-structure foreground pixel-area distributions by level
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

    # Panel 6: Sagittal 3-class foreground pixel-area distribution
    ax6 = axes[2, 1]
    sag_box_data = [sag_area_pcts[c] for c in CANONICAL_CLASSES]
    sag_box_colors = ["#e41a1c", "#4daf4a", "#377eb8"]
    bp_sag = ax6.boxplot(
        sag_box_data,
        labels=[f"{c}\n(n={len(sag_area_pcts[c])})" for c in CANONICAL_CLASSES],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.8},
    )
    for patch, col in zip(bp_sag["boxes"], sag_box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    ax6.set_ylabel("Foreground Area (% of Sagittal Slice)")
    ax6.set_title("6. Sagittal 3-Class Pixel-Area Distribution (T1 & T2)")
    ax6.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    if save_fig_path is not None:
        out_fig = Path(save_fig_path)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_fig, dpi=150)
        print(f"\nSaved data distribution dashboard to {out_fig.as_posix()}")
    plt.show()


visualize_data_distribution(
    studies_json=STUDIES_JSON,
    ax_mask_root=AX_MASK_ROOT,
    sag_mask_root=SAG_MASK_ROOT,
    train_frac=0.70,
    val_frac=0.15,
    seed=42,
    save_fig_path=ROOT_PATH / "data" / "data_distribution.png",
)

# %% [markdown]
# ## 4. Synchronized Multi-View Augmentation Check
#
# Verifies that `LumbarSyncAugment` applies identical random geometric transformations across paired images and masks:
# - **Sagittal T1 & T2**: Shared rotation, translation, and zoom with nearest-neighbor mask interpolation.
# - **Axial L3-L4, L4-L5, L5-S1**: Shared horizontal flip, rotation, translation, and zoom across all 4 anatomical channels (`IVD`, `Posterior Element`, `Thecal Sac`, `AAP`).

# %%
def visualize_augmentation_alignment(
    dataset: LumbarSpineStudyDataset,
    idx: int = 0,
    seed: int = 42,
) -> None:
    """Plot original vs. augmented sagittal and 4-class axial images with mask overlays."""
    # Fetch an un-augmented sample
    orig_transform = dataset.transform
    dataset.transform = None
    clean_sample = dataset[idx]
    dataset.transform = orig_transform

    # Apply deterministic synchronized augmentation on a deep copy
    torch.manual_seed(seed)
    augmenter = LumbarSyncAugment(p_intensity=1.0, p_flip_ax=1.0)
    aug_sample = augmenter(copy.deepcopy(clean_sample))

    sag_colors = [(1.0, 0.2, 0.2), (0.2, 0.9, 0.2), (0.2, 0.6, 1.0)]

    def _overlay_sag_masks(
        img: torch.Tensor, masks: torch.Tensor, has_mask: torch.Tensor
    ) -> np.ndarray:
        rgb = np.repeat(img[0].numpy()[..., None], 3, axis=-1)
        for c_i in range(len(CANONICAL_CLASSES)):
            if has_mask[c_i]:
                m = masks[c_i].numpy() > 0.5
                for ch in range(3):
                    rgb[..., ch] = np.where(
                        m, 0.55 * rgb[..., ch] + 0.45 * sag_colors[c_i][ch], rgb[..., ch]
                    )
        return np.clip(rgb, 0.0, 1.0)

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
            _overlay_sag_masks(samp["sag_t1_img"], samp["sag_t1_mask"], samp["sag_t1_has_mask"])
        )
        axes[row_idx, 0].set_title(f"{title_prefix}: Sag T1")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(
            _overlay_sag_masks(samp["sag_t2_img"], samp["sag_t2_mask"], samp["sag_t2_has_mask"])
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


ds_check = LumbarSpineStudyDataset(STUDIES_JSON, EXTRACTION_ROOT, SAG_MASK_ROOT, AX_MASK_ROOT)
visualize_augmentation_alignment(ds_check, idx=0, seed=42)
# %% [markdown]
# ## 5. Train MONAI 2D U-Net Multi-Task Model & Tune 9 Per-Level Thresholds
#
# Trains the dual-branch residual U-Net architecture with `WeightedRandomSampler` oversampling and `pos_weight` BCE loss, checkpoints the lowest validation loss weights, and calibrates **9 decision thresholds** (`3 levels × 3 pathologies`) on the validation split.

# %%
cfg = TrainConfig(
    studies_json=STUDIES_JSON,
    img_root=EXTRACTION_ROOT,
    sag_mask_root=SAG_MASK_ROOT,
    ax_mask_root=AX_MASK_ROOT,
    ckpt_path=CKPT_PATH,
    epochs=30,
    batch_size=8,
)
model = train_monai_mtl(cfg)

# %% [markdown]
# ## 6. Held-Out Test Evaluation, Multi-Region Overlays & Diagnostic Curves
#
# Evaluates the best checkpoint on the patient-disjoint held-out test split using the 9 validation-calibrated thresholds, plots a sample patient's 4-structure axial segmentation overlays, renders the 3×3 Confusion Matrix / ROC / Precision-Recall grid, and exports `test_predictions.json` and `test_predictions.csv`.

# %%
# Load best model weights and 9 level-calibrated thresholds
mtl_model, best_thresholds = load_trained_model(CKPT_PATH)
device = next(mtl_model.parameters()).device

# Reconstruct held-out test split
full_ds = LumbarSpineStudyDataset(STUDIES_JSON, EXTRACTION_ROOT, SAG_MASK_ROOT, AX_MASK_ROOT)
_, _, test_idx = split_patients(STUDIES_JSON, seed=cfg.seed)
test_ds = Subset(full_ds, test_idx)
test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

# Visualize single test patient predictions (sagittal masks + 4-class axial overlays)
predict_and_plot_patient(mtl_model, full_ds, idx=test_idx[0], thresholds=best_thresholds)

# Compute full scalar test metrics & plot 3x3 diagnostic curves with per-level table
test_m, _ = evaluate(
    mtl_model,
    test_loader,
    LumbarSpineMTLLoss().to(device),
    device,
    thresholds=best_thresholds,
)
diag_summary = plot_test_diagnostics(
    mtl_model,
    test_ds,
    thresholds=best_thresholds,
    save_fig_path=ROOT_PATH / "data" / "test_diagnostics.png",
)

# Export calibrated test predictions to JSON and flat CSV
export_predictions(
    mtl_model,
    test_ds,
    out_json=ROOT_PATH / "data" / "test_predictions.json",
    out_csv=ROOT_PATH / "data" / "test_predictions.csv",
    thresholds=best_thresholds,
)

# %% [markdown]
# ## 7. Local `llama-cpp-python` Pipeline Audit & Unseen Scan Production Pipeline
#
# Uses a local `.gguf` language model via `llama-cpp-python` to:
# 1. **Audit the Pipeline (`generate_pipeline_audit`)**: Produce an objective engineering review of segmentation Dice, centroid errors, and per-level pathology performance (`pipeline_audit_report.md`).
# 2. **Run Production Inference (`LumbarProductionPipeline`)**: Process an unseen patient's raw MRI slices end-to-end without `studies.json` and save `findings.json`, `report.txt`, and `overlay.png`.

# %%
LOCAL_LLM_PATH = ensure_local_model()

# 7A. Generate engineering & clinical-research audit from held-out test metrics
reporter = LlamaCppReporter(
    gguf_path=LOCAL_LLM_PATH,
    n_ctx=4096,
    n_gpu_layers=-1,
)
audit_report = reporter.generate_pipeline_audit(
    test_metrics=test_m,
    diag_summary=diag_summary,
    save_report_path=ROOT_PATH / "data" / "pipeline_audit_report.md",
)
print("=== PIPELINE AUDIT REPORT ===")
print(audit_report)

# Free temporary reporter VRAM before initializing the unified production service
del reporter
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 7B. Production inference & plain-English user report on an unseen MRI scan
prod_pipeline = LumbarProductionPipeline(
    mtl_ckpt_path=CKPT_PATH,
    gguf_path=LOCAL_LLM_PATH,
    cfg=cfg,
    n_gpu_layers=-1,
)

prod_result = prod_pipeline.predict_scan(
    patient_id="UNSEEN_0999",
    sag_t1_path=EXTRACTION_ROOT / "T1_TSE_SAG" / "0001_SC.png",
    sag_t2_path=EXTRACTION_ROOT / "T2_TSE_SAG" / "0001_SC.png",
    ax_paths={
        "L3-L4": EXTRACTION_ROOT / "T2_TSE_TRA" / "0001_D3.png",
        "L4-L5": EXTRACTION_ROOT / "T2_TSE_TRA" / "0001_D4.png",
        "L5-S1": EXTRACTION_ROOT / "T2_TSE_TRA" / "0001_D5.png",
    },
    out_dir=ROOT_PATH / "outputs" / "UNSEEN_0999",
)
print("\n=== UNSEEN SCAN FINDINGS ===")
print(prod_result["report"])
