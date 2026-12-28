# `lumbar_mtl` — Multi-View, Multi-Task Lumbar Spine MRI Vision & Production Package

`lumbar_mtl` is the core PyTorch + MONAI vision package for joint anatomical segmentation, differentiable 2D landmark localization, cross-view pathology classification, statistical evaluation, and production screening across **L3-L4**, **L4-L5**, and **L5-S1**.

> * For modular model architectures and extension guides, see **[`models/README.md`](models/README.md)**.
> * For visualization, EDA, and ablation plotting utilities, see **[`visualise/README.md`](visualise/README.md)**.
> * For offline GGUF model downloading and LLM audit/report generation, see **[`../local_llm/README.md`](../local_llm/README.md)**.
> * For the data-cleaning-to-inference workflow, see the [pipeline data-flow diagram](../docs/pipeline-data-flow.svg) and [model development process diagram](../docs/model-development-process.svg).

---

## Module & Subpackage Breakdown

| Module / Subpackage | Key Classes & Functions | Responsibility |
| :--- | :--- | :--- |
| **`config.py`** | `TrainConfig`, `LEVELS`, `TARGETS`, `CANONICAL_CLASSES`, `AXIAL_CLASSES`, `AXIAL_PIXEL_VALUES` | Defines anatomical label constants, pixel encodings, dataset paths, training hyperparameters, and loss weights. |
| **`prepare.py`** | `scan_sagittal_masks`, `audit_missing_sagittal_masks`, `build_studies_json` | Inventories sagittal/axial segmentation masks, audits missing annotations against `manifest.csv`, and compiles the unified `studies.json` manifest. |
| **`dataset.py`** | `LumbarSpineStudyDataset`, `LumbarSyncAugment`, `split_patients`, `build_imbalance_sampler_and_weights` | Loads paired T1/T2 sagittal + 3-level axial slices, applies synchronized affine/flip/gamma/noise augmentations, creates patient-disjoint splits, and builds inverse-frequency `WeightedRandomSampler` + `pos_weight`. |
| **`models/`** | `BaseLumbarMTLModel`, `ResidualUNetMTL`, `AttentionUNetMTL`, `HybridUNetMTL`, `ReverseHybridUNetMTL`, `MODEL_REGISTRY`, `build_model` | Modular subpackage implementing each multi-view backend (`unet`, `attention`, `hybrid`, `reverse_hybrid`), bottleneck `nn.Conv2d` hooks (`HookedUNetBranch`), 2D soft-argmax landmark extraction (`SoftArgmax2D`), and cross-view fusion. |
| **`losses.py`** | `LumbarSpineMTLLoss` | Computes annotation-masked BCE + Soft Dice segmentation loss, masked Smooth L1 centroid localization loss, and class-weighted BCE classification loss. |
| **`metrics.py`** | `evaluate`, `find_optimal_f1_thresholds`, `bootstrap_test_comparison`, `ThresholdMap` | Computes per-structure Dice scores, normalized Euclidean centroid error, 9-way `(level × pathology)` F1 threshold calibration, and 1,000-resample patient-level **95% bootstrap confidence intervals**. |
| **`train.py`** | `train`, `ExperimentResult`, `summarize_task_winners` | Decoupled training engine executing mixed-precision (`torch.amp`) training with `CosineAnnealingLR`, checkpointing, 9-way validation threshold calibration, test evaluation, and per-task winner analysis. |
| **`infer.py`** | `load_trained_model`, `predict_and_plot_patient`, `plot_test_diagnostics`, `export_predictions`, `render_axial_multiclass_overlay` | Auto-instantiates any saved `BaseLumbarMTLModel` subclass from `arch_config["backend"]`, renders 4-class axial overlays, plots 3×3 Confusion Matrix / ROC / PR curves, and exports JSON/CSV predictions. |
| **`production.py`** | `LumbarProductionPipeline` | Single-entry-point deployment service combining `load_trained_model` with `LlamaCppReporter` (`local_llm`) to process unseen MRI slices or patient folders into `findings.json`, `report.txt`, and `overlay.png`. |

---

## Modular Multi-View Architecture Design (`models/`)

The branch pairings below are design hypotheses tested by the repository's ablation, not guaranteed performance rankings:
* **Sagittal Branch (`ResidualUNetMTL` / `HybridUNetMTL` — Residual `UNet`):** Residual blocks are intended to preserve image-intensity context for pathology classification.
* **Axial Branch (`AttentionUNetMTL` / `HybridUNetMTL` — `AttentionUnet`):** Attention-gated skips are intended to focus decoder features on anatomical boundaries.
* **Hybrid and reverse-hybrid variants:** Swap which view uses attention to test whether branch choice has view-specific effects.
* **Region-Guided Spatial Pooling:** Multiplies the axial bottleneck feature map by `(1.0 + max_mask_prob)` so the classifier attends directly to the segmented `IVD`, `Posterior Element`, `Thecal Sac`, and `AAP` while retaining residual background gradients.

Scores vary by checkpoint, split, and experiment. See the [model card](../MODEL_CARD.md) for evaluation caveats and use the saved comparison tables/checkpoint metrics for any quantitative claim.

---

## Quick Usage Example

```python
from lumbar_mtl import (
    HybridUNetMTL,
    LumbarProductionPipeline,
    TrainConfig,
    summarize_task_winners,
    train,
)
from lumbar_mtl.models import AttentionUNetMTL, ResidualUNetMTL

# 1. Instantiate models directly and run decoupled training
cfg = TrainConfig(
    exp_name="3_hybrid_ax_attn",
    ckpt_path="checkpoints/3_hybrid_ax_attn.pt",
    epochs=30,
    batch_size=8,
)
hybrid_result = train(HybridUNetMTL(channels=(32, 64, 128, 256)), cfg)

# 2. Compare per-task winners across trained ExperimentResult objects
unet_result = train(ResidualUNetMTL(), TrainConfig(ckpt_path="checkpoints/unet.pt"))
attn_result = train(AttentionUNetMTL(), TrainConfig(ckpt_path="checkpoints/attn.pt"))
winners = summarize_task_winners([unet_result, attn_result, hybrid_result])
print("Best axial segmentation backend:", winners["ax_macro_dice"])

# 3. Run unseen patient screening with local GGUF reporting
pipeline = LumbarProductionPipeline(
    mtl_ckpt_path="checkpoints/3_hybrid_ax_attn.pt",
    gguf_path="llama_models/google_medgemma-4b-it-Q4_K_M.gguf",
    cfg=cfg,
)
result = pipeline.predict_from_patient_dir("path/to/unseen_patient", out_dir="outputs/patient_01")
print(result["report"])
```
