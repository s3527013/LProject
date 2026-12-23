# `lumbar_mtl` — Multi-View, Multi-Task Lumbar Spine MRI Vision & Production Package

`lumbar_mtl` is the core PyTorch + MONAI vision package for joint anatomical segmentation, differentiable 2D landmark localization, cross-view pathology classification, statistical evaluation, and production screening across **L3-L4**, **L4-L5**, and **L5-S1**.

> * For visualization, EDA, and ablation plotting utilities, see **[`visualise/README.md`](visualise/README.md)**.
> * For offline GGUF model downloading and LLM audit/report generation, see **[`../local_llm/README.md`](../local_llm/README.md)**.

---

## Module Breakdown

| Module | Key Classes & Functions | Responsibility |
| :--- | :--- | :--- |
| **`config.py`** | `TrainConfig`, `LEVELS`, `TARGETS`, `CANONICAL_CLASSES`, `AXIAL_CLASSES`, `AXIAL_PIXEL_VALUES` | Defines anatomical label constants, pixel encodings, dataset paths, loss weights, and architecture flags (`sag_attention`, `ax_attention`). |
| **`prepare.py`** | `scan_sagittal_masks`, `audit_missing_sagittal_masks`, `build_studies_json` | Inventories sagittal/axial segmentation masks, audits missing annotations against `manifest.csv`, and compiles the unified `studies.json` manifest. |
| **`dataset.py`** | `LumbarSpineStudyDataset`, `LumbarSyncAugment`, `split_patients`, `build_imbalance_sampler_and_weights` | Loads paired T1/T2 sagittal + 3-level axial slices, applies synchronized affine/flip/gamma/noise augmentations, creates patient-disjoint splits, and builds inverse-frequency `WeightedRandomSampler` + `pos_weight`. |
| **`model.py`** | `LumbarSpineMONAIMTLModel`, `MONAIUNetBranch`, `SoftArgmax2D` | Implements the configurable multi-view network (Residual `UNet` or `AttentionUnet` per view), extracts bottleneck features via dynamic `nn.Conv2d` hooks, computes normalized `(y, x)` centroids via 2D spatial softmax, and fuses cross-view representations for per-level pathology logits. |
| **`losses.py`** | `LumbarSpineMTLLoss` | Computes annotation-masked BCE + Soft Dice segmentation loss, masked Smooth L1 centroid localization loss, and class-weighted BCE classification loss. |
| **`metrics.py`** | `evaluate`, `find_optimal_f1_thresholds`, `bootstrap_test_comparison`, `ThresholdMap` | Computes per-structure Dice scores, normalized Euclidean centroid error, 9-way `(level × pathology)` F1 threshold calibration, and 1,000-resample patient-level **95% bootstrap confidence intervals**. |
| **`train.py`** | `train_monai_mtl` | Executes mixed-precision (`torch.amp`) training with CosineAnnealingLR, saves the best validation checkpoint along with `arch_config`, `test_metrics`, and `.history.json`, calibrates thresholds on `val_loader`, and evaluates `test_loader`. |
| **`infer.py`** | `load_trained_model`, `predict_and_plot_patient`, `plot_test_diagnostics`, `export_predictions`, `render_axial_multiclass_overlay` | Auto-restores any saved architecture variant from `arch_config`, renders 4-class axial overlays, plots 3×3 Confusion Matrix / ROC / PR curves, and exports JSON/CSV predictions. |
| **`production.py`** | `LumbarProductionPipeline` | Single-entry-point deployment service combining `load_trained_model` with `LlamaCppReporter` (`local_llm`) to process unseen MRI slices or patient folders into `findings.json`, `report.txt`, and `overlay.png`. |

---

## Hybrid Architecture Design (`model.py`)

Empirically, residual skip connections and attention-gated decoder skip connections excel on different views:
* **Sagittal Branch (`sag_attention=False` — Residual `UNet`):** Preserves subtle T1/T2 intensity gradients (disc desiccation, dark nuclear signal loss, canal narrowing) into the global sagittal context vector, maximizing pathology **AUROC (~0.90)**.
* **Axial Branch (`ax_attention=True` — `AttentionUnet`):** Uses decoder attention gates to suppress paraspinal fat/muscle background and sharpen small anatomical boundaries (raising **AAP Dice from `0.62` → `0.77`**, overall **Axial Dice to `0.89+`**, and cutting centroid error in half to **`0.0073`**).
* **Region-Guided Spatial Pooling:** Multiplies the axial bottleneck feature map by `(1.0 + max_mask_prob)` so the classifier attends directly to the segmented `IVD`, `Posterior Element`, `Thecal Sac`, and `AAP` while retaining residual background gradients.

---

## Quick Usage Example

```python
from lumbar_mtl import (
    TrainConfig,
    train_monai_mtl,
    bootstrap_test_comparison,
    LumbarProductionPipeline,
)

# 1. Train the Hybrid model (Residual UNet sagittal + AttentionUnet axial)
cfg = TrainConfig(
    exp_name="3_hybrid_ax_attn",
    sag_attention=False,
    ax_attention=True,
    ckpt_path="checkpoints/3_hybrid_ax_attn.pt",
    epochs=30,
    batch_size=8,
)
model = train_monai_mtl(cfg)

# 2. Run unseen patient screening with local GGUF reporting
pipeline = LumbarProductionPipeline(
    mtl_ckpt_path="checkpoints/3_hybrid_ax_attn.pt",
    gguf_path="llama_models/google_medgemma-4b-it-Q4_K_M.gguf",
    cfg=cfg,
)
result = pipeline.predict_from_patient_dir("path/to/unseen_patient", out_dir="outputs/patient_01")
print(result["report"])