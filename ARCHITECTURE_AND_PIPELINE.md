# System Architecture & End-to-End Pipeline Guide (`ARCHITECTURE_AND_PIPELINE.md`)

This document provides a technical walkthrough of the **Multi-View, Multi-Task Lumbar Spine MRI Analysis & Clinical Text Classification** repository—covering data preparation, offline NLP label extraction, the **Hybrid MONAI 2D U-Net / AttentionUnet** vision architecture, multi-task loss formulation, 9-way threshold calibration, statistical bootstrap evaluation, and grounded local LLM reporting.

> **Package Reference Guides:**
> * [`lumbar_mtl/README.md`](lumbar_mtl/README.md) — Core vision, loss, metrics, training & production inference package
> * [`lumbar_mtl/visualise/README.md`](lumbar_mtl/visualise/README.md) — EDA, augmentation, ablation & clinical report card visualizations
> * [`local_llm/README.md`](local_llm/README.md) — Local GGUF model caching & `LlamaCppReporter` audit/clinical reporting engine
> * [`lumbar_nlp/README.md`](lumbar_nlp/README.md) — Offline grammar-constrained MedGemma-4B-IT radiologist note classification

---

## 1. End-to-End Pipeline Overview

The workflow is organized into **five sequential Jupyter notebooks** backed by four modular Python packages:

```text
[1. data_download.ipynb]
       │  Downloads raw MRI archives, ax_mask/, sag_masks/, RadiologistsReport.xlsx
       ▼
[2. dataset_label_prep.ipynb]  ──(Optional)──► [2b. run_lumber_classification.ipynb]
       │  Extracts PNG slices & manifests             (lumbar_nlp: MedGemma-4B-IT GGUF)
       ▼                                              Extracts binary labels from notes
[3. lumbar_mri_multitask_llm_reporting.ipynb]
       │  • Compiles data/pipeline_data/studies.json & runs EDA / augmentation checks
       │  • Trains 4 architecture variants + imbalance baseline (seed=42)
       │  • Computes 9-way F1 thresholds & 1,000-resample 95% bootstrap CIs
       │  • Selects winning checkpoint -> generates audit & architecture comparison reports
       ▼
[4. lumbar_inference_comparison.ipynb]
       │  • Loads all saved checkpoints alongside a shared GGUF LLM instance
       │  • Screens unseen patient scans & compares against ground-truth clinician notes
       ▼
  outputs / results / inference_results
       ├── findings.json               (Calibrated calls, probabilities, confidence tiers, coords)
       ├── report.txt                  (Grounded plain-English screening summary)
       ├── overlay.png                 (Sagittal T2 masks + 4-class color-coded axial structures)
       ├── affected_areas_report.png   (Dark-mode clinical card highlighting positive levels only)
       └── model_comparison.json       (Side-by-side multi-architecture diff on unseen scans)
---

### Section 2: Multi-View Hybrid Vision Architecture

```markdown
---

## 2. Multi-View Hybrid Vision Architecture (`lumbar_mtl/model.py`)

`LumbarSpineMONAIMTLModel` processes **5 paired 2D MRI slices per patient study** (`2` mid-sagittal views + `3` disc-level axial views) through dual MONAI backbones, differentiable spatial locators, and a cross-view fusion classifier.

### Architectural Diagram

```text
  Sagittal T1 (1×H×W) ──┐
                        ├─► Concat (2×H×W) ──► [Sagittal Branch: Residual UNet]
  Sagittal T2 (1×H×W) ──┘                          │
                                                   ├─► Sagittal Seg Logits (B, 6, H, W)
                                                   │     └─► SoftArgmax2D ──► sag_region_coords (B, 3, 2)
                                                   └─► Global Avg Pool ─────► sag_global (B, 256) ──┐
                                                                                                    │
  Axial T2 L3-L4 (1×H×W) ─┐                                                                         │
  Axial T2 L4-L5 (1×H×W) ─┼─► Shared [Axial Branch: AttentionUnet]                                  │
  Axial T2 L5-S1 (1×H×W) ─┘      │                                                                  │
                                 ├─► Axial Seg Logits (B, 3, 4, H, W)                               │
                                 │     ├─► SoftArgmax2D ──────────────────► ax_coords (B, 3, 4, 2) ─┤
                                 │     └─► Max Sigmoid Spatial Attention ──┐                        │
                                 └─► Bottleneck Features (B×3, 256, H/8, W/8)                       │
                                           └─► Residual Gate (1 + Attn) ──► ax_pooled (B, 3, 256) ──┤
                                                                                                    │
  Spinal Level IDs ───────────────► nn.Embedding(3, 32) ────────► lvl_emb (B, 3, 32) ─────┤
                                                                                                    ▼
                                                                             Concat (B, 3, 552) ──► MLP Classifier
                                                                                                    │
                                                                                                    ▼
                                                                                                    ---

### Section 3: Multi-Task Objective & Class-Imbalance Strategy

```markdown
---

## 3. Multi-Task Objective & Class-Imbalance Strategy (`losses.py` & `dataset.py`)

### Annotation-Masked Multi-Task Loss (`LumbarSpineMTLLoss`)
Because clinical MRI cohorts frequently contain partial segmentation annotations across sequences or slices, every spatial loss term is masked strictly over valid annotations (`sag_t1_has_mask`, `sag_t2_has_mask`, `ax_has_mask`):

$$\mathcal{L}_{\text{total}} = w_{\text{seg}} \left(\mathcal{L}_{\text{seg}}^{\text{Sag-T1}} + \mathcal{L}_{\text{seg}}^{\text{Sag-T2}} + \mathcal{L}_{\text{seg}}^{\text{Ax}}\right) + w_{\text{coord}} \,\mathcal{L}_{\text{SmoothL1}}(\hat{\mathbf{c}}_{\text{ax}}, \mathbf{c}_{\text{ax}}) + w_{\text{cls}} \,\mathcal{L}_{\text{BCE-weighted}}(\hat{\mathbf{y}}, \mathbf{y})$$

* **Segmentation Loss ($\mathcal{L}_{\text{seg}}$):** Sum of pixel-wise Binary Cross-Entropy with Logits and Soft Dice loss averaged over annotated channels.
* **Centroid Localization Loss ($\mathcal{L}_{\text{coord}}$):** Smooth L1 loss comparing `SoftArgmax2D` predicted `(y, x)` coordinates against the ground-truth mask center of mass across all 4 axial structures.
* **Classification Loss ($\mathcal{L}_{\text{cls}}$):** Multi-label BCE with per-pathology `pos_weight` to counter severe positive-class rarity (especially `herniation` and `lss`).

### Patient-Disjoint Splitting & Synchronized Augmentation (`dataset.py`)
* **Strict Patient-Level Split (`split_patients`):** Splits by unique `patient_id` (`seed=42`) so all 3 spinal levels of a patient remain exclusively in `train`, `val`, or `test`—eliminating anatomical data leakage.
* **Synchronized Multi-View Augmentation (`LumbarSyncAugment`):** Applies independent affine transforms (rotation `±10°`, translation `±5%`, zoom `0.95–1.05×`), axial horizontal flips, gamma contrast jitter (`0.85–1.15`), and Gaussian noise identically to both MRI slices and their corresponding binary masks.
---

## 4. Evaluation, Calibration & Statistical Ablation (`metrics.py` & `train.py`)

### 9-Way Level-Calibrated Thresholds (`find_optimal_f1_thresholds`)
Because pathology prevalence and visual presentation vary across lumbar levels (`L5-S1` vs. `L3-L4`), applying a uniform `0.50` cutoff under-predicts rare findings. After selecting the lowest-validation-loss checkpoint, `train_monai_mtl` sweeps candidate thresholds (`0.10` to `0.95`) on `val_loader` to find **9 optimal F1 cutoffs** (`3 levels × 3 pathologies`), stored inside the `.pt` checkpoint under `best_thresholds`.

### 4-Variant Architecture Ablation & Bootstrap CIs (`bootstrap_test_comparison`)
To build an empirical case for the hybrid architecture on the exact same held-out test patients:

| Experiment Key | Sagittal Backbone | Axial Backbone | Hypothesis Evaluated |
| :--- | :--- | :--- | :--- |
| `1_baseline_unet` | Residual `UNet` | Residual `UNet` | Baseline intensity preservation across both views |
| `2_full_attention` | `AttentionUnet` | `AttentionUnet` | Effect of gating both views (sharp axial masks vs. compressed sagittal context) |
| `3_hybrid_ax_attn` | Residual `UNet` | `AttentionUnet` | **Proposed Hybrid:** Combines high axial Dice/localization with high sagittal AUROC |
| `4_hybrid_sag_attn` | `AttentionUnet` | Residual `UNet` | Reverse ablation isolating which view benefits from attention gates |

* **Patient-Level Bootstrap (`bootstrap_test_comparison`):** Resamples held-out test patients with replacement (`n_boot=1000`) to preserve within-patient correlations across spinal levels and compute **95% confidence intervals** (`[2.5%, 97.5%]`) for `sag_macro_dice`, `ax_dice`, `ax_dice_aap`, `coord_dist`, `macro_auroc`, and `macro_f1`.
* **Self-Describing Checkpoints:** Every `.pt` file stores `exp_name`, `arch_config` (`unet_channels`, `sag_attention`, `ax_attention`, `use_imbalance_handling`), `best_thresholds`, `val_tuned_metrics`, `test_metrics`, and per-epoch `history` (mirrored to `.history.json`).
---

## 5. Production Inference & Grounded Local LLM Reporting (`production.py` & `local_llm/`)

### Unified Production Service (`lumbar_mtl.production.LumbarProductionPipeline`)
1. **Automatic Checkpoint Architecture Restoration:** Calls `load_trained_model()`, which reads `arch_config` from the `.pt` file and instantiates the exact matching `sag_attention` / `ax_attention` model without manual flags.
2. **Deterministic JSON Grounding (`enrich_patient_prediction`):** Converts raw logits and normalized `(y, x)` coordinates into a structured payload containing:
   - Per-level `POSITIVE` / `NEGATIVE` calls against the 9 calibrated thresholds.
   - Margin-based confidence tiers (`high`, `moderate`, `borderline` within `±0.05` of threshold).
   - Anatomical zone descriptors (`anterior/posterior/central-AP`, `left/right/midline`) for each segmented structure.
3. **Offline LLM Report Generation (`LlamaCppReporter` in `local_llm/reporter.py`):**
   - Runs locally via `llama-cpp-python` (`temperature=0.1`) with strict system prompts prohibiting hallucinated values or clinical prescriptions.
   - Generates three standardized Markdown reports:
     * **Patient Screening Report (`report.txt`):** Plain-English summary for clinicians/researchers highlighting borderline calls.
     * **Pipeline Validation Audit (`pipeline_audit_report.md`):** Engineering breakdown of segmentation Dice, AUROC/PR-AUC, and per-level false positive/negative rates.
     * **Architecture Comparison Report (`architecture_comparison_report.md`):** Comparative synthesis of all trained model variants and their 95% bootstrap CIs.
