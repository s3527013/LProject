# Architecture & End-to-End Pipeline Guide

This document explains in detail what happens inside each notebook and package module in the **`lumbar_mtl`** project, from raw data download to model training, evaluation, and local LLM clinical reporting.

---

## 1. Notebook Execution Stages

### Stage 1: `data_download.ipynb` (Data Acquisition & Extraction)
* **Purpose:** Automates the retrieval and unpacking of all raw imaging and annotation archives into the local project workspace.
* **What Happens Inside:**
  1. **Axial Masks (`ax_mask.zip` → `ax_mask/`):** Downloads and extracts **1,545** axial segmentation PNGs (`L1_XXXX_D3.png`, `L1_XXXX_D4.png`, `L1_XXXX_D5.png`) with streaming progress bars.
  2. **Sagittal Masks (`sag_masks.zip` → `sag_masks/`):** Downloads and extracts **2,700** T1 and T2 sagittal segmentation masks organized by pathology class folders (e.g., `Lumbar Disc Bulge (LDB)`).
  3. **Source MRI Dataset:** Downloads the primary lumbar spine MRI dataset archive from AWS S3 and extracts the raw patient studies.

---

### Stage 2: `dataset_label_prep.ipynb` (Image Standardization & Label Extraction)
* **Purpose:** Transforms raw extracted MRI volumes/files and clinical spreadsheets into standardized 2D PNG slices and structured manifests ready for multi-view training.
* **What Happens Inside:**
  1. **Slice Extraction & Normalization:** Extracts mid-sagittal slices (`T1_TSE_SAG/*_SC.png`, `T2_TSE_SAG/*_SC.png`) and level-specific axial slices (`T2_TSE_TRA/*_D3.png` for L3-L4, `*_D4.png` for L4-L5, `*_D5.png` for L5-S1).
  2. **Manifest Generation:** Indexes all extracted MRI slices into `data/prepared/mri/manifest.csv` and all axial segmentation masks into `data/mask_manifest.csv`.
  3. **Clinical Label Formatting:** Cleans and aligns patient-level pathology annotations (`Herniation`, `Bulge`, `LSS` across `L3-L4`, `L4-L5`, `L5-S1`) into `data/data_labels/labels.csv`.

---

### Stage 3: `lumbar_mri_multitask_llm_reporting.ipynb` (Training, Auditing & Prediction)
* **Purpose:** Executes the full machine learning lifecycle, diagnostic visualization suite, ablation study, and local LLM reporting pipeline.
* **What Happens Inside:**
  1. **Cohort Compilation & EDA (`Section 2`):**
     - Scans `sag_masks/` (`scan_sagittal_masks`), logs missing annotations to `data/missing_sag_masks.csv` (`audit_missing_sagittal_masks`), and compiles `data/studies.json` (`build_studies_json`).
     - Renders `data/data_distribution.png` (`visualize_data_distribution`), a 6-panel dashboard showing split counts, pathology prevalence per level, and foreground pixel-area distributions.
  2. **Augmentation Verification (`Section 3`):**
     - Verifies geometric alignment between images and masks (`visualize_augmentation_alignment`).
     - Previews stochastic intensity and affine transformations (`visualize_augmentation_products` → `data/augmentation_products.png`).
     - Compares raw split class frequencies against a weighted training epoch (`visualize_augmented_distribution` → `data/augmented_distribution.png`).
  3. **Multi-Task Training & Imbalance Ablation (`Section 4`):**
     - Trains the primary model (`checkpoints/lumbar_monai_mtl_best.pt`) using `WeightedRandomSampler` (`oversample_power=0.5`) and `pos_weight` BCE loss, calibrating **9 per-`(level, pathology)` F1 thresholds** on the validation set.
     - Trains an identical baseline (`checkpoints/lumbar_monai_mtl_no_imbalance.pt`) with `use_imbalance_handling=False` and compares AUROC, F1, Dice, ROC, PR, and probability separation (`plot_imbalance_ablation` → `data/imbalance_ablation.png`).
  4. **Held-Out Test Evaluation & LLM Engineering Audit (`Section 5`):**
     - Evaluates the calibrated model on the patient-disjoint test split (`evaluate`), exports `test_predictions.json` and `test_predictions.csv`, and plots 3×3 Confusion Matrix, ROC, and PR curves (`plot_test_diagnostics` → `data/test_diagnostics.png`).
     - Auto-provisions the local `.gguf` LLM (`ensure_local_model()`) and generates an automated technical audit (`LlamaCppReporter.generate_pipeline_audit` → `data/pipeline_audit_report.md`).
  5. **Production Unseen-Scan Inference & Clinical Cards (`Section 6`):**
     - Initializes `LumbarProductionPipeline` to process unseen patient scans without `studies.json`.
     - Saves `findings.json`, `overlay.png`, `report.txt`, and renders `affected_areas_report.png` (`visualize_affected_findings`), spotlighting **only** positive spinal levels and affected anatomical structures.

---

## 2. Package Modules Breakdown

### `lumbar_mtl/` Core Modules
| Module | Responsibility |
| :--- | :--- |
| **`config.py`** | Defines canonical spinal levels (`L3-L4`, `L4-L5`, `L5-S1`), pathology targets (`herniation`, `lss`, `bulge`), axial pixel label mappings (`50`, `100`, `150`, `200`), and `TrainConfig`. |
| **`prepare.py`** | Inventories sagittal masks (including `_X1` variant recovery), audits missing mask coverage, and builds the unified `studies.json` cohort manifest. |
| **`dataset.py`** | Implements `LumbarSpineStudyDataset`, patient-disjoint train/val/test splitting (`split_patients`), and synchronized spatial/intensity augmentations (`LumbarSyncAugment`). |
| **`model.py`** | Defines `MONAIUNetBranch`, differentiable 2D centroid extraction (`SoftArgmax2D`), and `LumbarSpineMONAIMTLModel` (cross-view feature + coordinate + level-embedding fusion). |
| **`losses.py`** | Computes `LumbarSpineMTLLoss`, combining annotation-masked BCE+Dice segmentation loss, Smooth L1 centroid localization loss, and `pos_weight`-scaled multi-label classification BCE. |
| **`metrics.py`** | Computes per-structure Dice scores, normalized centroid errors, AUROC/F1 metrics, and optimizes 9 level-specific decision thresholds on the validation split. |
| **`train.py`** | Runs the end-to-end training loop with `WeightedRandomSampler`, validation threshold calibration, and best-checkpoint serialization. |
| **`infer.py`** | Generates color-coded 4-region overlays (`predict_and_plot_patient`), 3×3 diagnostic curve grids (`plot_test_diagnostics`), and JSON/CSV prediction exports. |

### `lumbar_mtl/visualise/` Subpackage
| Module | Responsibility |
| :--- | :--- |
| **`eda.py`** | Generates the 6-panel cohort distribution and anatomical pixel-area dashboard (`visualize_data_distribution`). |
| **`augmentation.py`** | Provides geometric mask alignment verification, stochastic pass grids, and pre/post-sampling class-balance comparisons. |
| **`ablation.py`** | Renders side-by-side ROC, Precision-Recall, and probability separation plots comparing balanced vs. unweighted training (`plot_imbalance_ablation`). |
| **`clinical.py`** | Builds targeted clinical report cards (`visualize_affected_findings`) highlighting only positive levels and affected structures for unseen scans. |

### `local_llm/` Package
| Component | Responsibility |
| :--- | :--- |
| **`ensure_local_model()`** | Checks local cache/disk for the configured `.gguf` model weights and downloads them automatically if missing. |
| **`LlamaCppReporter`** | Wraps `llama-cpp-python` for in-process GPU/CPU inference to generate engineering pipeline audits and structured clinical scan reports. |
| **`LumbarProductionPipeline`** | End-to-end inference service taking raw T1/T2 sagittal and D3/D4/D5 axial image paths to produce `findings.json`, `overlay.png`, and `report.txt`. |

---

*This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.*
