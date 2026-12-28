# `lumbar_mtl.visualise` — EDA, Augmentation, Ablation & Clinical Visualization Subpackage

`lumbar_mtl.visualise` provides publication-ready diagnostic dashboards across every phase of the lumbar spine MRI pipeline—from raw cohort class balance and augmentation integrity to multi-architecture statistical comparisons and clinician-facing visual report cards.

> Parent package documentation: **[`../README.md`](../README.md)**
>
> The cohort cleaning, augmentation checks, and model evaluation sequence is illustrated in the [model development process diagram](../../docs/model-development-process.svg).

---

## Module Breakdown

| Module | Exported Functions & Constants | Purpose |
| :--- | :--- | :--- |
| **`common.py`** | `SAG_CLASS_COLORS`, `AFFECTED_STRUCTURE_COLORS`, `PATHOLOGY_TO_STRUCTURES`, `overlay_sagittal_masks` | Shared anatomical color palettes, pathology-to-structure mappings (`herniation`/`bulge` → `IVD` + `Thecal Sac`, `lss` → `Thecal Sac`), and alpha-blended mask rendering helpers. |
| **`eda.py`** | `visualize_data_distribution` | Renders a 6-panel cohort dashboard showing pathology prevalence by spinal level, multi-label co-occurrence frequencies, train/val/test split balance, and foreground pixel-area distributions across all sagittal and axial masks. |
| **`augmentation.py`** | `visualize_augmentation_alignment`, `visualize_augmentation_products`, `visualize_augmented_distribution` | Verifies pixel-accurate geometric alignment between transformed MRI slices and masks, displays multi-pass stochastic outputs, and quantifies epoch-level minority oversampling gains under `WeightedRandomSampler`. |
| **`ablation.py`** | `plot_architecture_ablation`, `plot_imbalance_ablation` | Compares model backends (`ResidualUNetMTL`, `AttentionUNetMTL`, `HybridUNetMTL`, `ReverseHybridUNetMTL`) and training regimes (`Balanced` vs. `Unbalanced`) across learning curves, overlaid ROC/PR curves, paired calibrated F1 bar charts, and **95% bootstrap CI error bars**. Accepts either `ExperimentResult` objects or `.pt` checkpoint paths. |
| **`clinical.py`** | `visualize_affected_findings` | Generates a high-contrast dark-mode clinical report card that highlights **only** positive spinal levels and their affected anatomical structures while dimming normal/unaffected levels. |

---

## Quick Usage Example

```python
from lumbar_mtl import bootstrap_test_comparison
from lumbar_mtl.visualise import plot_architecture_ablation, plot_imbalance_ablation

ckpts = {
    "1. Residual UNet": "checkpoints/1_baseline_unet.pt",
    "2. AttentionUnet": "checkpoints/2_full_attention.pt",
    "3. Hybrid (Proposed)": "checkpoints/3_hybrid_ax_attn.pt",
    "4. Reverse Hybrid": "checkpoints/4_hybrid_sag_attn.pt",
}

unbal_ckpts = {
    "1. Residual UNet": "checkpoints/1_baseline_unet_no_imbalance.pt",
    "2. AttentionUnet": "checkpoints/2_full_attention_no_imbalance.pt",
    "3. Hybrid (Proposed)": "checkpoints/3_hybrid_ax_attn_no_imbalance.pt",
    "4. Reverse Hybrid": "checkpoints/4_hybrid_sag_attn_no_imbalance.pt",
}

ci_summary = bootstrap_test_comparison(ckpts, test_loader, n_boot=1000)

# Accepts either checkpoint paths or in-memory `ExperimentResult` objects from `train()`
plot_architecture_ablation(
    variants=ckpts,
    studies_json="data/pipeline_data/studies.json",
    img_root="data/prepared/mri",
    sag_mask_root="sag_masks",
    ax_mask_root="ax_mask",
    ci_summary=ci_summary,
    save_fig_path="data/pipeline_data/figures/architecture_ablation.png",
)

plot_imbalance_ablation(
    balanced_variants=ckpts,
    unbalanced_variants=unbal_ckpts,
    studies_json="data/pipeline_data/studies.json",
    img_root="data/prepared/mri",
    sag_mask_root="sag_masks",
    ax_mask_root="ax_mask",
    save_fig_path="data/pipeline_data/figures/imbalance_ablation.png",
)
```
