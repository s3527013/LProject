# System Architecture & End-to-End Pipeline Guide (`ARCHITECTURE_AND_PIPELINE.md`)

This document provides a technical walkthrough of the **Multi-View, Multi-Task Lumbar Spine MRI Analysis & Clinical Text Classification** repository—covering data preparation, offline NLP label extraction, the modular **`lumbar_mtl.models`** multi-view vision architectures, multi-task loss formulation, 9-way threshold calibration, statistical bootstrap evaluation, and grounded local LLM reporting.

> **Package Reference Guides:**
> * [`lumbar_mtl/README.md`](lumbar_mtl/README.md) — Core vision, loss, metrics, training & production inference package
> * [`lumbar_mtl/models/README.md`](lumbar_mtl/models/README.md) — Modular model backends (`BaseLumbarMTLModel`, `ResidualUNetMTL`, `AttentionUNetMTL`, `HybridUNetMTL`, `ReverseHybridUNetMTL`)
> * [`lumbar_mtl/visualise/README.md`](lumbar_mtl/visualise/README.md) — EDA, augmentation, ablation & clinical report card visualizations
> * [`local_llm/README.md`](local_llm/README.md) — Local GGUF model caching & `LlamaCppReporter` audit/clinical reporting engine
> * [`lumbar_nlp/README.md`](lumbar_nlp/README.md) — Offline grammar-constrained MedGemma-4B-IT radiologist note classification

---

## 1. End-to-End Pipeline Overview

The workflow is organized into **five numbered Jupyter notebooks** (`00` for standalone inference on pre-trained checkpoints, and `01` → `04` for full end-to-end data prep, NLP extraction, training, and evaluation) backed by four modular Python packages:

```text
[01_data_download.ipynb]
       │  Downloads raw MRI archives, ax_mask/, sag_masks/, RadiologistsReport.xlsx
       ▼
[02_run_extraction.ipynb]          (lumbar_nlp: MedGemma-4B-IT GGUF)
       │  Extracts binary labels (PRESENT / ABSENT) per disorder & level from clinical notes
       ▼
[03_dataset_label_prep.ipynb]
       │  Extracts PNG slices, compiles manifests & prepares training data
       ▼
[04_lumbar_mri_multitask_llm_training.ipynb]
       │  • Compiles data/pipeline_data/studies.json & runs EDA / augmentation checks
       │  • Runs 8-run ablation: 4 model backends × (Balanced vs. Unbalanced) via train(model, cfg)
       │  • Extracts per-task winners (summarize_task_winners) & 1,000-resample 95% bootstrap CIs
       │  • Selects winning checkpoint -> generates audit & architecture comparison reports
       │  • Screens unseen scans & runs sample-efficiency scaling (N = 60 -> 412 patients)
       ▼
[00_predict_studies.ipynb]         (Standalone Inference & Multi-Architecture Comparison)
       │  • Auto-discovers all trained checkpoints + sample-scaled models with a shared GGUF LLM
       │  • Screens unseen patient scans & compares against ground-truth clinician notes
       ▼
  results / inference_results
       ├── findings.json               (Calibrated calls, probabilities, confidence tiers, coords)
       ├── report.txt                  (Grounded plain-English screening summary)
       ├── clinician_notes.txt         (Ground-truth radiologist notes for side-by-side review)
       ├── overlay.png                 (Sagittal T2 masks + 4-class color-coded axial structures)
       ├── affected_areas_report.png   (Dark-mode clinical card highlighting positive levels only)
       └── model_comparison.json       (Side-by-side multi-architecture diff on unseen scans)
```

---

## 2. Modular Multi-View Vision Architecture (`lumbar_mtl/models/`)

Rather than a monolithic model file, architectures live in a dedicated **`lumbar_mtl.models`** subpackage built around an abstract base class (`BaseLumbarMTLModel`) and reusable bottleneck-hooking wrappers (`HookedUNetBranch`):

```text
lumbar_mtl/models/
├── __init__.py       # MODEL_REGISTRY & build_model(backend, **kwargs) factory
├── base.py           # BaseLumbarMTLModel (ABC), HookedUNetBranch, SoftArgmax2D
├── unet.py           # ResidualUNetMTL ("unet" backend)
├── attention.py      # AttentionUNetMTL ("attention" backend)
└── hybrid.py         # HybridUNetMTL ("hybrid") & ReverseHybridUNetMTL ("reverse_hybrid")
```

Every `BaseLumbarMTLModel` subclass processes **5 paired 2D MRI slices per patient study** (`2` mid-sagittal views + `3` disc-level axial views) through dual MONAI backbones, differentiable spatial locators, and a cross-view fusion classifier.

### Architectural Dataflow

```text
  Sagittal T1 (1×H×W) ──┐
                        ├─► Concat (2×H×W) ──► [Sagittal Branch: UNet / AttentionUnet]
  Sagittal T2 (1×H×W) ──┘                          │
                                                   ├─► Sagittal Seg Logits (B, 6, H, W)
                                                   │     └─► SoftArgmax2D ──► sag_region_coords (B, 3, 2)
                                                   └─► Global Avg Pool ─────► sag_global (B, 256) ──┐
                                                                                                    │
  Axial T2 L3-L4 (1×H×W) ─┐                                                                         │
  Axial T2 L4-L5 (1×H×W) ─┼─► Shared [Axial Branch: AttentionUnet / UNet]                           │
  Axial T2 L5-S1 (1×H×W) ─┘      │                                                                  │
                                 ├─► Axial Seg Logits (B, 3, 4, H, W)                               │
                                 │     ├─► SoftArgmax2D ──────────────────► ax_coords (B, 3, 4, 2) ─┤
                                 │     └─► Max Sigmoid Spatial Attention ──┐                        │
                                 └─► Bottleneck Features (B×3, 256, H/8, W/8)                       │
                                           └─► Residual Gate (1 + Attn) ──► ax_pooled (B, 3, 256) ──┤
                                                                                                    │
  Spinal Level IDs ───────────────► nn.Embedding(3, 32) ────────► lvl_emb (B, 3, 32) ───────────────┤
                                                                                                    ▼
                                                                             Concat (B, 3, 552) ──► MLP Classifier
                                                                                                    │
                                                                                                    ▼
                                                                             pathology_logits (B, 3, 3)
```

---

## 3. Multi-Task Objective & Class-Imbalance Strategy (`losses.py` & `dataset.py`)

### Annotation-Masked Multi-Task Loss (`LumbarSpineMTLLoss`)
Because clinical MRI cohorts frequently contain partial segmentation annotations across sequences or slices, every spatial loss term is masked strictly over valid annotations (`sag_t1_has_mask`, `sag_t2_has_mask`, `ax_has_mask`):

$$\mathcal{L}_{\text{total}} = w_{\text{seg}} \left(\mathcal{L}_{\text{seg}}^{\text{Sag-T1}} + \mathcal{L}_{\text{seg}}^{\text{Sag-T2}} + \mathcal{L}_{\text{seg}}^{\text{Ax}}\right) + w_{\text{coord}} \,\mathcal{L}_{\text{SmoothL1}}(\hat{\mathbf{c}}_{\text{ax}}, \mathbf{c}_{\text{ax}}) + w_{\text{cls}} \,\mathcal{L}_{\text{BCE-weighted}}(\hat{\mathbf{y}}, \mathbf{y})$$

* **Segmentation Loss ($\mathcal{L}_{\text{seg}}$):** Sum of pixel-wise Binary Cross-Entropy with Logits and Soft Dice loss averaged over annotated channels.
* **Centroid Localization Loss ($\mathcal{L}_{\text{coord}}$):** Smooth L1 loss comparing `SoftArgmax2D` predicted `(y, x)` coordinates against the ground-truth mask center of mass across all 4 axial structures (`IVD`, `Posterior Element`, `Thecal Sac`, `AAP`).
* **Classification Loss ($\mathcal{L}_{\text{cls}}$):** Multi-label BCE with per-pathology `pos_weight` (`use_imbalance_handling=True`) to counter positive-class rarity (especially `herniation` and `lss`).

### Patient-Disjoint Splitting & Synchronized Augmentation (`dataset.py`)
* **Strict Patient-Level Split (`split_patients`):** Splits by unique `patient_id` (`seed=42`) so all 3 spinal levels of a patient remain exclusively in `train`, `val`, or `test`—eliminating anatomical data leakage.
* **Synchronized Multi-View Augmentation (`LumbarSyncAugment`):** Applies independent affine transforms (rotation `±10°`, translation `±5%`, zoom `0.95–1.05×`), axial horizontal flips, gamma contrast jitter (`0.85–1.15`), and Gaussian noise identically to both MRI slices and their corresponding binary masks.

---

## 4. Decoupled Training, Calibration & 8-Run Ablation (`train.py` & `metrics.py`)

### Decoupled Trainer Interface (`ExperimentResult = train(model, cfg)`)
Training orchestration is separated from `BaseLumbarMTLModel` definitions. Calling `train(model, cfg)` executes mixed-precision (`AMP`) training, selects the lowest-validation-loss checkpoint, tunes 9 per-level thresholds, evaluates the held-out test set, and returns a structured **`ExperimentResult`** containing `.model`, `.test_metrics`, `.thresholds`, `.history`, and `.to_task_row()`.

### 9-Way Level-Calibrated Thresholds (`find_optimal_f1_thresholds`)
Because pathology prevalence and visual presentation vary across lumbar levels (`L3-L4`, `L4-L5`, `L5-S1`), applying a uniform `0.50` cutoff under-predicts rare findings. `train()` sweeps candidate thresholds (`0.10` to `0.95`) on `val_loader` to find **9 optimal F1 cutoffs** (`3 levels × 3 pathologies`), persisted inside the `.pt` checkpoint under `best_thresholds`.

### 8-Run Ablation Matrix (4 Model Backends × Imbalance Handling) & Bootstrap CIs
Each architecture class is evaluated under both **Balanced** (`WeightedRandomSampler` + `pos_weight`) and **Unbalanced** (`use_imbalance_handling=False`) training regimes on the exact same held-out test split:

| Registry Key | Model Class | Sagittal Backbone | Axial Backbone | Design Hypothesis |
| :--- | :--- | :--- | :--- | :--- |
| `"unet"` | `ResidualUNetMTL` | Residual `UNet` | Residual `UNet` | Baseline intensity preservation across both views |
| `"attention"` | `AttentionUNetMTL` | `AttentionUnet` | `AttentionUnet` | Gated decoder skip connections across both views |
| `"hybrid"` | `HybridUNetMTL` | Residual `UNet` | `AttentionUnet` | **Proposed Hybrid:** Combines sharp axial anatomical gating with sagittal intensity preservation |
| `"reverse_hybrid"` | `ReverseHybridUNetMTL` | `AttentionUnet` | Residual `UNet` | Reverse ablation isolating which view benefits from attention gates |

* **Per-Task Winner Insights (`summarize_task_winners`):** Ranks backends across individual tasks (`sag_macro_dice`, `ax_macro_dice`, `centroid_l2_error`, `pathology_macro_auroc`, `pathology_macro_f1`, and per-pathology AUROC/F1).
* **Patient-Level Bootstrap (`bootstrap_test_comparison`):** Resamples held-out test patients with replacement (`n_boot=1000`) to preserve within-patient correlations across spinal levels and compute **95% confidence intervals** (`[2.5%, 97.5%]`).
* **Self-Describing Checkpoints:** Every `.pt` file stores `exp_name`, `arch_config` (`backend`, `class_name`, `channels`, `total_params`, `trainable_params`, `use_imbalance_handling`), `best_thresholds`, `val_tuned_metrics`, `test_metrics`, and per-epoch `history` (mirrored to `.history.json`).

---

## 5. Production Inference & Grounded Local LLM Reporting (`production.py` & `local_llm/`)

### Unified Production Service (`lumbar_mtl.production.LumbarProductionPipeline`)
1. **Automatic Backend Instantiation:** Calls `load_trained_model()`, which reads `arch_config["backend"]` from the `.pt` checkpoint and instantiates the matching `BaseLumbarMTLModel` subclass via `build_model()` alongside its 9 calibrated thresholds.
2. **Deterministic JSON Grounding (`enrich_patient_prediction`):** Converts raw logits and normalized `(y, x)` coordinates (`ax_coords` and `sag_region_coords`) into a structured payload containing:
   - Per-level `POSITIVE` / `NEGATIVE` calls against the 9 calibrated thresholds.
   - Margin-based confidence tiers (`high` for margin `≥ 0.25`, `moderate` for `≥ 0.10`, `borderline` for `< 0.10`).
   - Anatomical zone descriptors (`central intervertebral disc space`, `posterior neural arch`, `central spinal canal / dural sac`, `anterior paraspinal soft tissue`).
3. **Offline LLM Report Generation (`LlamaCppReporter` in `local_llm/reporter.py`):**
   - Runs locally via `llama-cpp-python` (`temperature=0.1`) with strict system prompts prohibiting hallucinated values or clinical prescriptions.
   - Generates three standardized Markdown reports:
     * **Patient Screening Report (`report.txt`):** Level-by-level summary grounded strictly in `findings.json`.
     * **Pipeline Validation Audit (`pipeline_audit_report.md`):** Engineering breakdown of segmentation Dice, AUROC/PR-AUC, and per-level false positive/negative rates.
     * **Architecture Comparison Report (`architecture_comparison_report.md`):** Comparative synthesis of all trained model backends, per-task winners (`task_winners`), and 95% bootstrap CIs.
