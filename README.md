# `lumbar_mtl` & `lumbar_nlp` — Multi-View, Multi-Task Lumbar Spine MRI Analysis & Clinical Text Classification

A modular PyTorch + MONAI deep learning and clinical NLP repository for automated lumbar spine MRI analysis across **L3-L4**, **L4-L5**, and **L5-S1**.

The repository integrates three cohesive packages:
1. **Multi-Task Hybrid MRI Vision & Production Service ([`lumbar_mtl`](lumbar_mtl/README.md)):** Jointly performs anatomical/pathology segmentation, differentiable 2D centroid localization, and cross-view pathology classification using a configurable **Hybrid MONAI 2D Architecture** (Residual `UNet` on sagittal T1/T2 + `AttentionUnet` with gated skip connections on axial T2), followed by 9-way threshold calibration, patient-level bootstrap confidence intervals, and end-to-end production screening (`LumbarProductionPipeline`).
2. **Visualization & Ablation Subpackage ([`lumbar_mtl.visualise`](lumbar_mtl/visualise/README.md)):** Renders cohort pixel-area EDA dashboards, synchronized augmentation verification grids, architecture & class-imbalance ablation comparisons, and dark-mode affected-regions clinical report cards.
3. **Offline Local LLM Reporting & Audit Engine ([`local_llm`](local_llm/README.md)):** Manages Hugging Face GGUF weight caching and offline `llama-cpp-python` generation for patient-level screening summaries, pipeline validation audits, and multi-architecture comparative reports.
4. **Offline Radiologist Report NLP Extraction ([`lumbar_nlp`](lumbar_nlp/README.md)):** Extracts structured binary ground-truth labels (`PRESENT` / `ABSENT`) for **Disc Herniation**, **Disc Bulge**, and **Lumbar Spinal Stenosis** across **L3-L4**, **L4-L5**, and **L5-S1** directly from clinician notes using grammar-constrained local **MedGemma-4B-IT** (`run_lumber_classification.ipynb`).

---

## Package Documentation Index

| Package | Path | README | Primary Role |
| :--- | :--- | :--- | :--- |
| **`lumbar_mtl`** | `lumbar_mtl/` | **[`lumbar_mtl/README.md`](lumbar_mtl/README.md)** | Hybrid MONAI 2D U-Net / AttentionUnet MTL model, masked losses, 9-way calibration, bootstrap CIs & production pipeline |
| **`lumbar_mtl.visualise`** | `lumbar_mtl/visualise/` | **[`lumbar_mtl/visualise/README.md`](lumbar_mtl/visualise/README.md)** | Cohort EDA, augmentation verification, architecture/imbalance ablations & clinical report cards |
| **`local_llm`** | `local_llm/` | **[`local_llm/README.md`](local_llm/README.md)** | GGUF model downloader & offline `LlamaCppReporter` for patient findings, pipeline audits & architecture comparisons |
| **`lumbar_nlp`** | `lumbar_nlp/` | **[`lumbar_nlp/README.md`](lumbar_nlp/README.md)** | Grammar-constrained MedGemma-4B-IT extraction of binary labels from `RadiologistsReport.xlsx` |

> See **[`ARCHITECTURE_AND_PIPELINE.md`](ARCHITECTURE_AND_PIPELINE.md)** for an end-to-end architectural walkthrough of all notebooks and modules.

---

## Core Capabilities

1. **Configurable Multi-View Hybrid Architecture (`lumbar_mtl.model`)**
   - **Sagittal Branch (`T1 + T2`):** Uses a residual 2D `UNet` (`sag_attention=False`) to preserve subtle disc-desiccation and canal-narrowing intensity textures across 3 sagittal classes (`LDB`, `Normal IVD`, `SS`).
   - **Axial Branch (`L3-L4`, `L4-L5`, `L5-S1`):** Uses a 2D `AttentionUnet` (`ax_attention=True`) with decoder skip-connection attention gates to segment 4 structures (`IVD`, `Posterior Element`, `Thecal Sac`, `AAP`) with sharp boundaries and sub-pixel centroid accuracy.
   - **Controlled 2×2 Ablation Support:** Toggle `sag_attention` and `ax_attention` in `TrainConfig` to compare `1_baseline_unet`, `2_full_attention`, `3_hybrid_ax_attn`, and `4_hybrid_sag_attn` on identical patient-disjoint splits.
2. **Differentiable 2D Centroid Localization (`SoftArgmax2D`)**
   - Extracts normalized `(y, x) ∈ [0, 1]` coordinates for every sagittal class and every axial anatomical structure without non-differentiable argmax bottlenecks.
3. **Cross-View Multi-Label Pathology Classification**
   - Fuses structure-guided axial features, global sagittal context, spinal-level embeddings, and 4-structure axial coordinates to predict **`herniation`**, **`lss`** (Lumbar Spinal Stenosis), and **`bulge`** at each spinal level.
4. **9-Way Level-Calibrated Threshold Tuning & Patient-Level Bootstrap CIs**
   - Calibrates 9 F1-optimal decision thresholds (`3 spinal levels × 3 pathologies`) on the validation split and computes 1,000-resample patient-level **95% bootstrap confidence intervals** (`bootstrap_test_comparison`) on held-out test patients.
5. **Unified Production Inference & Grounded Local LLM Reporting**
   - `LumbarProductionPipeline` (`lumbar_mtl.production`) auto-detects checkpoint architecture metadata (`arch_config`), screens unseen patient scans, pairs predictions with ground-truth clinician notes, and generates grounded Markdown reports via `LlamaCppReporter` (`local_llm`).

---

## Project Structure

```text
project_root/
├── data_download.ipynb                       # Step 1: Download & extract raw MRI scans, masks & notes
├── dataset_label_prep.ipynb                  # Step 2: Preprocess MRI slices, extract manifests & prepare labels
├── run_lumber_classification.ipynb           # Step 2b (Optional): Classify radiologists' notes via lumbar_nlp
├── lumbar_mri_multitask_llm_reporting.ipynb  # Step 3: Architecture ablation, evaluation, audit & production run
├── lumbar_inference_comparison.ipynb         # Step 4: Standalone multi-architecture inference & comparison
├── ARCHITECTURE_AND_PIPELINE.md              # Detailed technical guide explaining every notebook & module
├── lumbar_mtl/                               # Core PyTorch + MONAI multi-task vision & production package
│   ├── README.md                             # Dedicated lumbar_mtl documentation
│   ├── __init__.py
│   ├── config.py
│   ├── prepare.py
│   ├── dataset.py
│   ├── model.py
│   ├── losses.py
│   ├── metrics.py
│   ├── train.py
│   ├── infer.py
│   ├── production.py
│   └── visualise/                            # Visualization & ablation subpackage
│       ├── README.md                         # Dedicated lumbar_mtl.visualise documentation
│       ├── __init__.py
│       ├── common.py
│       ├── eda.py
│       ├── augmentation.py
│       ├── ablation.py
│       └── clinical.py
├── local_llm/                                # GGUF downloader & LlamaCppReporter audit/reporting package
│   ├── README.md                             # Dedicated local_llm documentation
│   ├── __init__.py
│   ├── download.py
│   └── reporter.py
├── lumbar_nlp/                               # Offline MedGemma-4B-IT GGUF clinical text classification package
│   ├── README.md                             # Dedicated lumbar_nlp documentation
│   ├── __init__.py
│   ├── config.py
│   ├── schemas.py
│   ├── engine.py
│   └── pipeline.py
├── requirements-cuda.txt                     # Pinned CUDA dependencies
└── requirements-cpu.txt                      # Pinned CPU-only dependencies


---

## Installation

> **Prerequisites:** Python **3.12** (`==3.12.*`) is recommended to use pre-built `llama-cpp-python` CUDA wheels on Windows without needing a local C++ compiler (`nmake` / Visual Studio Build Tools).

### Option A: Using `pip` with `requirements-*.txt` (Recommended)

1. **Create and activate a Python 3.12 virtual environment:**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies for your hardware:**
   * **Automatic detection (Windows PowerShell):**
     ```powershell
     if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { pip install -r requirements-cuda.txt } else { pip install -r requirements-cpu.txt }
     ```
   * **Manual selection:**
     ```bash
     # With NVIDIA GPU (CUDA)
     pip install -r requirements-cuda.txt

     # CPU-only fallback
     pip install -r requirements-cpu.txt
     ```

3. **Verify GPU acceleration:**
   ```bash
   python -c "import torch, llama_cpp; print('Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available()); print('Llama GPU offload:', llama_cpp.llama_supports_gpu_offload())"
   ```

### Option B: Using `uv`

* **From `requirements-*.txt`:**
  ```powershell
  uv venv --python 3.12
  uv pip install --index-strategy unsafe-best-match -r requirements-cuda.txt
  ```

* **From `pyproject.toml` extras:**
  ```powershell
  python -m uv python install 3.12
  python -m uv python pin 3.12
  python -m uv sync --extra cuda   # Or: --extra cpu
  ```
---

## Quickstart Workflow

Follow the Jupyter notebooks in order. Each notebook contains inline markdown instructions and runnable cells for its stage of the pipeline:

### Step 1: Download & Extract Raw Data
Open and run **[`data_download.ipynb`](01_data_download.ipynb)**:
```bash
jupyter notebook data_download.ipynb
```
* Downloads and extracts the axial segmentation masks (`ax_mask/`), sagittal segmentation masks (`sag_masks/`), source lumbar spine MRI archive, and `RadiologistsReport.xlsx`.

---

### Step 2: Preprocess MRI Scans & Prepare Labels
Open and run **[`dataset_label_prep.ipynb`](dataset_label_prep.ipynb)** (and optionally **[`run_lumber_classification.ipynb`](run_lumber_classification.ipynb)**):
```bash
jupyter notebook dataset_label_prep.ipynb
```
* Converts and organizes raw MRI scans into `data/prepared/mri/` (`T1_TSE_SAG/`, `T2_TSE_SAG/`, `T2_TSE_TRA/`), generates `manifest.csv` and `data/mask_manifest.csv`, and prepares `data/data_labels/labels.csv`.
* **NLP Report Extraction ([`lumbar_nlp/README.md`](lumbar_nlp/README.md)):** Run **[`run_lumber_classification.ipynb`](run_lumber_classification.ipynb)** to extract structured `PRESENT`/`ABSENT` labels per spinal level (`L3-L4`, `L4-L5`, `L5-S1`) from `data/RadiologistsReport.xlsx` into `data/lumbar_spine_classification.xlsx` and `.json` using local `MedGemma-4B-IT`.

---

### Step 3: Train, Evaluate & Run Predictions
Open and run **[`lumbar_mri_multitask_llm_reporting.ipynb`](lumbar_mri_multitask_llm_reporting.ipynb)**:
```bash
jupyter notebook lumbar_mri_multitask_llm_reporting.ipynb
```
* Compiles `data/studies.json` and renders cohort EDA & augmentation verification plots (`lumbar_mtl.visualise`).
* Trains the MONAI 2D U-Net multi-task model (`checkpoints/lumbar_monai_mtl_best.pt`), calibrates 9 per-`(level, pathology)` F1 thresholds, and runs the class-imbalance ablation study.
* Evaluates the held-out test split and generates an automated LLM engineering audit (`data/pipeline_audit_report.md`).
* Runs end-to-end production inference on unseen patient scans (`LumbarProductionPipeline`), saving `findings.json`, `overlay.png`, `affected_areas_report.png`, and `report.txt`.

---

## Expected Directory Layout

```text
project_root/
├── data_download.ipynb
├── dataset_label_prep.ipynb
├── run_lumber_classification.ipynb
├── lumbar_mri_multitask_llm_reporting.ipynb
├── ARCHITECTURE_AND_PIPELINE.md
├── lumbar_nlp/                        # Offline MedGemma-4B-IT report classification package
│   └── README.md
├── ax_mask/                           # 4-class axial mask PNGs (labels: 50, 100, 150, 200)
├── sag_masks/                         # Sagittal masks (LDB/, Normal IVD/, SS/)
├── data/
│   ├── RadiologistsReport.xlsx        # Raw clinical notes from radiologists
│   ├── lumbar_spine_classification.xlsx # Extracted binary pathology labels (via lumbar_nlp)
│   ├── lumbar_spine_classification.json # Checkpointed JSON extractions (via lumbar_nlp)
│   ├── data_labels/
│   │   └── labels.csv                 # Clinical ground truth (Herniation, Bulge, LSS)
│   ├── prepared/mri/
│   │   ├── manifest.csv               # Extracted MRI slice manifest
│   │   ├── T1_TSE_SAG/                # Mid-sagittal T1 PNGs (*_SC.png)
│   │   ├── T2_TSE_SAG/                # Mid-sagittal T2 PNGs (*_SC.png)
│   │   └── T2_TSE_TRA/                # Axial T2 PNGs (*_D3.png, *_D4.png, *_D5.png)
│   ├── mask_manifest.csv              # Axial mask manifest
│   └── studies.json                   # Compiled patient cohort manifest
├── llama_models/                      # Cached local GGUF model weights (MedGemma-4B-IT)
├── checkpoints/                       # Saved model checkpoints & calibrated thresholds
└── outputs/                           # Per-patient production reports, overlays & JSON findings
```

---

## Citations & Acknowledgements

### Datasets
This project builds upon the following open-access datasets on Mendeley Data:

1. **Lumbar Spine MRI Dataset:**
   > Sudirman, Sud; Al Kafri, Ala; Natalia, Friska; Meidia, Hira; Afriliana, Nunik; Al-Rashdan, Wasfi; Bashtawi, Mohammad; Al-Jumaily, Mohammed (2019), “Lumbar Spine MRI Dataset”, Mendeley Data, V2, doi: [10.17632/k57fr854j2.2](https://doi.org)

2. **Label Image Ground Truth Data:**
   > Sudirman, Sud; Al Kafri, Ala; Natalia, Friska; Meidia, Hira; Afriliana, Nunik; Al-Rashdan, Wasfi; Bashtawi, Mohammad; Al-Jumaily, Mohammed (2019), “Label Image Ground Truth Data for Lumbar Spine MRI Dataset”, Mendeley Data, V2, doi: [10.17632/zbf6b4pttk.2](https://doi.org)

3. **Radiologists Notes:**
   > Sudirman, Sud; Al Kafri, Ala; Natalia, Friska; Meidia, Hira; Afriliana, Nunik; Al-Rashdan, Wasfi; Bashtawi, Mohammad; Al-Jumaily, Mohammed (2019), “Radiologists Notes for Lumbar Spine MRI Dataset”, Mendeley Data, V2, doi: [10.17632/s6bgczr8s2.2](https://doi.org)

4. **LSS MRI AISSLab Dataset:**
   > Abdulmahmod, Osamah; Kwon, Hyunwook; Habib, Afnan; Raza, Mukhlis; Han, Inbo; Kaplan, Metin; Ertuğrul, Bilal; Bütün, Ertan; Gu, Yeong Hyeon; Al-antari, Mugahed A (2026), “LSS MRI AISSLab Dataset: Medical Spine Sagittal MRI Dataset for Segmentation and Foraminal Stenosis detection”, Mendeley Data, V4, doi: [10.17632/rgb77xm3jf.4](https://doi.org)


### Citations & Model Acknowledgements

This project uses quantized GGUF releases of Google's **MedGemma-4B-IT** (`bartowski/google_medgemma-4b-it-GGUF`) and Meta's **Llama 3.2 1B Instruct** (`bartowski/Llama-3.2-1B-Instruct-GGUF`) [0.1.5]:

**MedGemma-4B-IT (`bartowski/google_medgemma-4b-it-GGUF`):**
```bibtex
@article{sellergren2025medgemma,
  title={MedGemma Technical Report},
  author={Sellergren, Andrew and Kazemzadeh, Sahar and Jaroensri, Tiam and Kiraly, Atilla and Traverse, Madeleine and Kohlberger, Timo and Xu, Shawn and Jamil, Fayaz and Hughes, Cían and Lau, Charles and others},
  journal={arXiv preprint arXiv:2507.05201},
  year={2025}
}

@misc{bartowski2025medgemma4b_gguf,
  title={google\_medgemma-4b-it-GGUF},
  author={bartowski},
  year={2025},
  howpublished\(={\url{https://huggingface.co}} \)}
```

**Llama 3.2 1B Instruct (`bartowski/Llama-3.2-1B-Instruct-GGUF`):**
```bibtex
@article{grattafiori2024llama3,
  title={The Llama 3 Herd of Models},
  author={Grattafiori, Aaron and Dubey, Abhimanyu and Jauhri, Abhinav and Pandey, Abhinav and Kadian, Abhishek and Al-Dahle, Ahmad and Letman, Aiesha and Mathur, Akhil and Schelten, Alan and Vaughan, Alex and others},
  journal={arXiv preprint arXiv:2407.21783},
  year={2024}
}

@misc{bartowski2024llama32_1b_gguf,
  title={Llama-3.2-1B-Instruct-GGUF},
  author={bartowski},
  year={2024},
  howpublished\(={\url{https://huggingface.co}} \)}
```

---

## Further Documentation

* **[`lumbar_nlp/README.md`](lumbar_nlp/README.md)** — Detailed reference for the offline MedGemma-4B-IT clinical text classification package (`AppConfig`, `LocalLLMEngine`, `ClinicalExtractionPipeline`).
* **[`ARCHITECTURE_AND_PIPELINE.md`](ARCHITECTURE_AND_PIPELINE.md)** — Complete technical breakdown of the multi-task vision architecture, training pipeline, and reporting modules.

---

*This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.*
