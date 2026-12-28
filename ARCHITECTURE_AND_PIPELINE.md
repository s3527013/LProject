# System Architecture & End-to-End Pipeline Guide (`ARCHITECTURE_AND_PIPELINE.md`)

This document provides a technical walkthrough of the **Multi-View, Multi-Task Lumbar Spine MRI Analysis & Clinical Text Classification** repository—covering data preparation, offline NLP label extraction, the modular **`lumbar_mtl.models`** multi-view vision architectures, multi-task loss formulation, 9-way threshold calibration, statistical bootstrap evaluation, and grounded local LLM reporting.

Use this guide to understand the system, reproduce it, or add a new model or output stage. It describes the repository's actual notebook-and-package split: notebooks orchestrate experiments, while `lumbar_mtl`, `lumbar_nlp`, `local_llm`, and `lumbar_mtl.visualise` contain reusable implementation.

> **Package Reference Guides:**
> * [`lumbar_mtl/README.md`](lumbar_mtl/README.md) — Core vision, loss, metrics, training & production inference package
> * [`lumbar_mtl/models/README.md`](lumbar_mtl/models/README.md) — Modular model backends (`BaseLumbarMTLModel`, `ResidualUNetMTL`, `AttentionUNetMTL`, `HybridUNetMTL`, `ReverseHybridUNetMTL`)
> * [`lumbar_mtl/visualise/README.md`](lumbar_mtl/visualise/README.md) — EDA, augmentation, ablation & clinical report card visualizations
> * [`local_llm/README.md`](local_llm/README.md) — Local GGUF model caching & `LlamaCppReporter` audit/clinical reporting engine
> * [`lumbar_nlp/README.md`](lumbar_nlp/README.md) — Offline grammar-constrained MedGemma-4B-IT radiologist note classification
> * [`MODEL_CARD.md`](MODEL_CARD.md) — Intended use, data provenance, result interpretation, and limitations
> * [`docs/pipeline-data-flow.svg`](docs/pipeline-data-flow.svg) and [`docs/model-development-process.svg`](docs/model-development-process.svg) — Visual summaries of the data flow and model-building lifecycle

---

## 1. End-to-End Pipeline Overview

The workflow is organized into **five numbered Jupyter notebooks** (`00` for standalone inference on pre-trained checkpoints, and `01` → `04` for full end-to-end data prep, NLP extraction, training, and evaluation) backed by four modular Python packages:

![Data-flow diagram of the complete MRI and clinical-label pipeline](docs/pipeline-data-flow.svg)

![Model development process from data cleaning through trained checkpoint and inference](docs/model-development-process.svg)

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

### Notebook Execution Map

| Notebook | Purpose | Required inputs | Main outputs |
| :--- | :--- | :--- | :--- |
| [`01_data_download.ipynb`](01_data_download.ipynb) | Download and extract the source data | Network access and the configured dataset IDs/URLs | `ax_mask/`, `sag_masks/`, `MRI_Data/`, and `data/RadiologistsReport.xlsx` |
| [`02_run_extraction.ipynb`](02_run_extraction.ipynb) | Convert free-text radiologist reports into 9 binary fields | `data/RadiologistsReport.xlsx` and a local MedGemma GGUF model | `data/lumbar_spine_classification.xlsx`, `.json`, and checkpointed extraction progress |
| [`03_dataset_label_prep.ipynb`](03_dataset_label_prep.ipynb) | Convert DICOM/MRI sources and segmentation archives into model-ready PNG slices | Downloaded MRI data, axial masks, sagittal masks, and classification JSON/Excel | `data/prepared/mri/`, `manifest.csv`, `mask_manifest.csv`, `labels.csv`, and `studies.json` |
| [`04_lumbar_mri_multitask_llm_training.ipynb`](04_lumbar_mri_multitask_llm_training.ipynb) | Train, compare, calibrate, evaluate, scale, and report on all architecture variants | Prepared `studies.json`, paired MRI slices, and local GGUF reporters | `.pt` checkpoints, histories, threshold maps, plots, audit Markdown, and unseen-patient reports |
| [`00_predict_studies.ipynb`](00_predict_studies.ipynb) | Standalone inference with existing checkpoints | Prepared MRI images, clinician reports, and at least one `.pt` checkpoint | `inference_results/UNSEEN_<patient>/` artifacts and cross-model benchmark reports |

For a full rebuild, run notebooks `01` → `02` → `03` → `04`. Notebook `00` is for inference only and does not retrain models.

### High-Level Data Flow

```text
Radiologist report Excel
        │
        ├── 02_run_extraction ──► 9 binary pathology fields
        │                          3 levels × 3 pathologies
        │
Downloaded MRI archive + segmentation masks
        │
        ├── 03_dataset_label_prep ──► 5 MRI slices per study
        │                              T1 sagittal, T2 sagittal,
        │                              axial L3-L4/L4-L5/L5-S1
        │                              + segmentation masks
        │
        └── MRI/model labels ──► studies.json ──► LumbarSpineStudyDataset
                                                     │
                                                     ▼
                                             train / val / test split
                                             patient-disjoint, seed 42
                                                     │
                                                     ▼
                                      4 architectures × 2 imbalance modes
                                                     │
                                                     ▼
                              9-way threshold tuning + held-out evaluation
                                                     │
                                                     ▼
                              checkpoint + JSON findings + local LLM report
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

### How the overall candidate is ranked

Notebook `04` compares four backends under both imbalance regimes, but its final overall ranking considers the **four balanced runs**. It computes:

```text
composite = 0.35 × axial macro Dice
          + 0.15 × sagittal macro Dice
          + 0.25 × pathology macro AUROC
          + 0.25 × pathology macro F1
```

This is a project-specific ranking heuristic, not a clinically validated utility function. It does not include centroid error or per-pathology costs, and another weighting or operating point may choose another backend. Inspect per-task metrics and class-specific F1 alongside the composite score rather than treating the overall rank as universally best.

**Test-set selection caveat:** the notebook calculates that ranking from held-out test metrics and selects the top balanced backend. The test patients are therefore held out from gradient training and threshold calibration, but they are reused for architecture selection. The resulting winner's test score and bootstrap interval are exploratory comparisons, not a fully untouched final estimate; the bootstrap does not correct for selecting a winner from the same test cohort. Keep an independent external cohort or use nested model selection for a less biased final estimate.

---

## 5. Production Inference & Grounded Local LLM Reporting (`production.py` & `local_llm/`)

### Unified Production Service (`lumbar_mtl.production.LumbarProductionPipeline`)
1. **Automatic Backend Instantiation:** Calls `load_trained_model()`, which reads `arch_config["backend"]` from the `.pt` checkpoint and instantiates the matching `BaseLumbarMTLModel` subclass via `build_model()` alongside its 9 calibrated thresholds.
2. **Deterministic JSON Grounding (`enrich_patient_prediction`):** Converts raw logits and normalized `(y, x)` coordinates (`ax_coords` and `sag_region_coords`) into a structured payload containing:
   - Per-level `POSITIVE` / `NEGATIVE` calls against the 9 calibrated thresholds.
   - Probability-to-threshold margin tiers (`high` for absolute margin `≥ 0.25`, `moderate` for `≥ 0.10`, `borderline` for `< 0.10`). These are heuristic distance bands, not calibrated probabilities, prediction intervals, or measures of model uncertainty.
   - Anatomical zone descriptors (`central intervertebral disc space`, `posterior neural arch`, `central spinal canal / dural sac`, `anterior paraspinal soft tissue`).
3. **Offline LLM Report Generation (`LlamaCppReporter` in `local_llm/reporter.py`):**
   - Runs locally via `llama-cpp-python` (`temperature=0.1`) with strict system prompts prohibiting hallucinated values or clinical prescriptions.
   - Generates three standardized Markdown reports:
     * **Patient Screening Report (`report.txt`):** Level-by-level summary grounded strictly in `findings.json`.
     * **Pipeline Validation Audit (`pipeline_audit_report.md`):** Engineering breakdown of segmentation Dice, AUROC/PR-AUC, and per-level false positive/negative rates.
     * **Architecture Comparison Report (`architecture_comparison_report.md`):** Comparative synthesis of all trained model backends, per-task winners (`task_winners`), and 95% bootstrap CIs.

---

## 6. Artifact and Data Contracts

### Dataset Fields

Each study in `data/pipeline_data/studies.json` represents one patient and must provide or resolve:

* `patient_id`: Stable patient identifier used for disjoint splitting.
* T1 sagittal, T2 sagittal, and 3 axial T2 image paths.
* Optional sagittal and axial segmentation masks.
* The 9 binary pathology values: 3 spinal levels × disc herniation, disc bulge, and lumbar spinal stenosis.

The dataset separates sample rows by patient with `split_patients(..., train_frac=0.80, val_frac=0.10, seed=42)`. An entire patient is assigned to exactly one partition, preventing slice-level leakage. The current full cohort is 515 patients; the standard split is 412 train, 51 validation, and 52 test patients.

### Label and annotation provenance

The pathology targets are extracted from radiologist text by the separate `lumbar_nlp` package; they are not labels independently adjudicated from the MRI by this vision model. The extraction prompt maps findings not mentioned, uncertain, or ruled out to `ABSENT`. This means a missing mention can become a negative target, so label noise and documentation-style bias are possible. Review extraction errors and audit a sample of the generated labels against the source reports before training or interpreting metrics.

Segmentation masks have a separate annotation-availability signal. The loss ignores unavailable mask channels rather than treating missing masks as confirmed background. In the axial loader, a class channel with no foreground pixels is marked unavailable; segmentation Dice summaries also omit unavailable channels and annotated samples with empty foreground. Therefore, a Dice score describes performance on the evaluated non-empty annotated masks, not every image or every possible negative case.

MRI images are loaded as grayscale, resized bilinearly, and scaled to `[0, 1]`; segmentation masks use nearest-neighbor resizing to preserve class IDs. Axial masks are decoded using the expected pixel values `50`, `100`, `150`, and `200`. Confirm sequence identity, patient IDs, and mask encodings in the manifests when adapting the pipeline to another source.

### Checkpoint Contract

A trained `.pt` checkpoint is self-describing. It stores:

* `exp_name` and `arch_config`, including the model backend and imbalance setting.
* `best_thresholds` for all 9 `(level, pathology)` combinations.
* Validation-tuned and held-out test metrics.
* Training history and model state.

When loading a checkpoint, `lumbar_mtl.infer.load_trained_model()` reads `arch_config["backend"]` and recreates the matching architecture automatically. Therefore, checkpoint names are convenient labels, but the stored backend configuration is authoritative.

### Prediction Contract

`LumbarProductionPipeline.predict_scan()` and `predict_from_patient_dir()` return:

* A structured in-memory findings dictionary.
* A grounded text report.
* `findings.json`, `report.txt`, and `overlay.png` when `out_dir` is supplied.

Notebook `00` additionally writes `clinician_notes.txt`, `paired_evaluation.json`, `affected_areas_report.png`, and `model_comparison.json` for side-by-side review. These artifacts are kept under `inference_results/` rather than mixing with the training notebook's `results/` directory.

---

## 7. Standalone Inference Workflow

Notebook `00_predict_studies.ipynb` is useful when checkpoints and prepared images already exist:

1. It discovers model checkpoints under `checkpoints/`, including the baseline, attention, both hybrid variants, the no-imbalance variant, and sample-scaled checkpoints.
2. It initializes the primary hybrid checkpoint with a local GGUF reporter, then shares that reporter across remaining vision model variants to reduce memory use.
3. It resolves a scan ID into T1 sagittal, T2 sagittal, L3-L4 axial, L4-L5 axial, and L5-S1 axial PNG paths.
4. Each vision checkpoint is loaded and applied to the same images.
5. Calibrated 9-way thresholds produce level/pathology calls.
6. `findings.json`, segmentation/coordinate visualizations, and a grounded local-LLM report are written.
7. Results are optionally paired with clinician notes for per-case qualitative comparison.
8. All loaded checkpoints can be summarized in `cross_model_benchmark.json` and a grouped bar chart.

The standalone notebook does not create or tune thresholds. It only loads thresholds already stored in each checkpoint.

---

## 8. Reading predictions and reports

* A pathology `probability` is the model's sigmoid output. The `threshold` is an F1-selected decision cutoff for that level/pathology pair; it is not a clinical guideline or a guarantee that the reported probability is calibrated.
* `POSITIVE` means the output probability is greater than or equal to that checkpoint's threshold. Check both fields and the checkpoint identity when comparing predictions across models.
* A confidence tier is computed only from `abs(probability - threshold)`. A large margin says the score is far from the decision boundary; it does not mean the model is clinically certain.
* Centroid coordinates are normalized `(y, x)` locations. Overlays help inspect segmentation/localization but do not validate anatomy or establish disease.
* Structured findings and saved metrics are the machine-readable record. Local LLM prose is a generated summary and may omit or misstate details; verify every numerical or clinical-sounding statement against the JSON, checkpoint metrics, and source report.
* `clinician_notes.txt` and paired evaluation files are comparison material, not proof of correctness or an independent adjudication.

---

## 9. Reproducibility, limitations, and next validation steps

* Use Python 3.12 and the CUDA or CPU requirements file that matches the host.
* Keep GGUF weights under `llama_models/`; the system is designed to run without online LLM calls after model download.
* Preserve patient identifiers in the 4-digit padded form used by the notebooks (`0001`, `0233`, and similar).
* Do not split the cohort by MRI slice or file name: all records for a patient must stay together.
* Run validation threshold calibration only on validation data, never on test data.
* Bootstrap intervals resample patients from this test cohort; they quantify resampling variation within that cohort, not external-site generalization, and they do not remove test-set selection bias.
* The sample-efficiency experiment reuses the same validation/test patient sets across training-size runs, so those points are paired comparisons rather than independent replications.
* This is a research pipeline using a limited, source-specific cohort and automated report-derived labels. No external prospective validation, clinical calibration, or workflow-impact study is established by these experiments.
* Before any clinical evaluation, validate on a locked external cohort, review label quality with qualified radiologists, measure calibration and clinically relevant sensitivity/specificity at a predeclared operating point, and assess failure modes across scanners, protocols, and patient subgroups.
* Model output, text summaries, and overlays are not diagnoses or treatment recommendations. Require qualified radiologist review; do not use them as the sole basis for care.

For a concise statement of intended use, limitations, and evaluation scope, see [`MODEL_CARD.md`](MODEL_CARD.md).

---

## 10. Extending the Pipeline

To add a new vision architecture:

1. Subclass `BaseLumbarMTLModel` and implement the multi-view output keys used by the existing dataset/loss/metrics code.
2. Register it in `lumbar_mtl/models/__init__.py` and give it a stable `BACKEND_NAME`.
3. Train it through `train(model, cfg)` so checkpoint metadata and result reporting remain consistent.
4. Add it to any architecture comparison or `00_predict_studies.ipynb` checkpoint map that should include it.

To add a new output or report:

1. Prefer structured JSON as the source of truth.
2. Pass that structure into `LlamaCppReporter` only for summarization.
3. Save machine-readable artifacts and human-readable reports separately.
4. Do not include fabricated values or clinical recommendations in the grounding prompt.
