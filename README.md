# `lumbar_mtl` & `lumbar_nlp` — Multi-View, Multi-Task Lumbar Spine MRI Analysis & Clinical Text Classification

A modular PyTorch + MONAI deep learning and clinical NLP repository for automated lumbar spine MRI analysis across **L3-L4**, **L4-L5**, and **L5-S1**.

The repository integrates four cohesive packages:
1. **Multi-Task Hybrid MRI Vision & Production Service ([`lumbar_mtl`](lumbar_mtl/README.md)):** Jointly performs anatomical/pathology segmentation, differentiable 2D centroid localization, and cross-view pathology classification using modular multi-view architectures in **[`lumbar_mtl.models`](lumbar_mtl/models/README.md)** (`ResidualUNetMTL`, `AttentionUNetMTL`, `HybridUNetMTL`, `ReverseHybridUNetMTL`), followed by decoupled training (`ExperimentResult = train(model, cfg)`), 9-way threshold calibration, patient-level bootstrap confidence intervals, and end-to-end production screening (`LumbarProductionPipeline`).
2. **Visualization & Ablation Subpackage ([`lumbar_mtl.visualise`](lumbar_mtl/visualise/README.md)):** Renders cohort pixel-area EDA dashboards, synchronized augmentation verification grids, multi-architecture & class-imbalance ablation comparisons, and dark-mode affected-regions clinical report cards.
3. **Offline Local LLM Reporting & Audit Engine ([`local_llm`](local_llm/README.md)):** Manages Hugging Face GGUF weight caching and offline `llama-cpp-python` generation for patient-level screening summaries, pipeline validation audits, and multi-architecture comparative reports.
4. **Offline Radiologist Report NLP Extraction ([`lumbar_nlp`](lumbar_nlp/README.md)):** Extracts structured binary ground-truth labels (`PRESENT` / `ABSENT`) for **Disc Herniation**, **Disc Bulge**, and **Lumbar Spinal Stenosis** across **L3-L4**, **L4-L5**, and **L5-S1** directly from clinician notes using grammar-constrained local **MedGemma-4B-IT** (`02_run_extraction.ipynb`).

---

## Package Documentation Index

| Package | Path | README | Primary Role |
| :--- | :--- | :--- | :--- |
| **`lumbar_mtl`** | `lumbar_mtl/` | **[`lumbar_mtl/README.md`](lumbar_mtl/README.md)** | Core vision pipeline, masked losses, 9-way calibration, bootstrap CIs & production service |
| **`lumbar_mtl.models`** | `lumbar_mtl/models/` | **[`lumbar_mtl/models/README.md`](lumbar_mtl/models/README.md)** | Modular model backends (`BaseLumbarMTLModel`, `ResidualUNetMTL`, `AttentionUNetMTL`, `HybridUNetMTL`, `ReverseHybridUNetMTL`) |
| **`lumbar_mtl.visualise`** | `lumbar_mtl/visualise/` | **[`lumbar_mtl/visualise/README.md`](lumbar_mtl/visualise/README.md)** | Cohort EDA, augmentation verification, architecture/imbalance ablations & clinical report cards |
| **`local_llm`** | `local_llm/` | **[`local_llm/README.md`](local_llm/README.md)** | GGUF model downloader & offline `LlamaCppReporter` for patient findings, pipeline audits & architecture comparisons |
| **`lumbar_nlp`** | `lumbar_nlp/` | **[`lumbar_nlp/README.md`](lumbar_nlp/README.md)** | Grammar-constrained MedGemma-4B-IT extraction of binary labels from `RadiologistsReport.xlsx` |

> See **[`ARCHITECTURE_AND_PIPELINE.md`](ARCHITECTURE_AND_PIPELINE.md)** for an end-to-end architectural walkthrough of all notebooks and modules.

---

## Pipeline Diagrams

These diagrams summarize the data flow and the steps used to build, evaluate, and apply the multi-task model:

![Data-flow diagram showing report and MRI inputs, cleaning, cohort assembly, training, calibration, and inference outputs](docs/pipeline-data-flow.svg)

![Model development process from dataset cleaning and preparation through architecture comparison, training, evaluation, and screening](docs/model-development-process.svg)

For the detailed notebook-by-notebook explanation and artifact contracts, see **[`ARCHITECTURE_AND_PIPELINE.md`](ARCHITECTURE_AND_PIPELINE.md)**.

---

## Core Capabilities

1. **Modular Multi-View Vision Architectures (`lumbar_mtl.models`)**
   - **`ResidualUNetMTL` (`"unet"`):** Residual 2D `UNet` across both sagittal (`[T1, T2]`) and axial (`T2`) views.
   - **`AttentionUNetMTL` (`"attention"`):** 2D `AttentionUnet` with gated decoder skip connections across both views.
   - **`HybridUNetMTL` (`"hybrid"` — Proposed):** Residual 2D `UNet` on sagittal views (preserving subtle disc-desiccation and canal-narrowing intensity textures) paired with `AttentionUnet` on axial views (sharpening `IVD`, `Posterior Element`, `Thecal Sac`, and `AAP` masks).
   - **`ReverseHybridUNetMTL` (`"reverse_hybrid"`):** `AttentionUnet` sagittal + Residual `UNet` axial for controlled 2×2 view ablation.
2. **Decoupled Training & Per-Task Winner Insights (`lumbar_mtl.train`)**
   - Separates model architecture from optimization (`result = train(model, cfg) -> ExperimentResult`) and ranks backends across individual tasks via `summarize_task_winners()`.
3. **Differentiable 2D Centroid Localization (`SoftArgmax2D`)**
   - Extracts normalized `(y, x) ∈ [0, 1]` coordinates for every sagittal class (`sag_region_coords`) and every axial anatomical structure (`ax_coords`) without non-differentiable argmax bottlenecks.
4. **9-Way Level-Calibrated Threshold Tuning & Patient-Level Bootstrap CIs**
   - Calibrates 9 F1-optimal decision thresholds (`3 spinal levels × 3 pathologies`) on the validation split and computes 1,000-resample patient-level **95% bootstrap confidence intervals** (`bootstrap_test_comparison`) on held-out test patients.
5. **Unified Production Inference & Grounded Local LLM Reporting**
   - `LumbarProductionPipeline` (`lumbar_mtl.production`) auto-instantiates any saved `BaseLumbarMTLModel` subclass from `arch_config["backend"]`, screens unseen patient scans, pairs predictions with ground-truth clinician notes, and generates grounded Markdown reports via `LlamaCppReporter` (`local_llm`).

---

## Project Structure

```text
project_root/
├── 00_predict_studies.ipynb                      # Inference: Run predictions using already-trained checkpoints
├── 01_data_download.ipynb                        # Step 1: Download & extract raw MRI scans, masks & notes
├── 02_run_extraction.ipynb                       # Step 2: Classify clinical notes into binary labels via lumbar_nlp
├── 03_dataset_label_prep.ipynb                   # Step 3: Preprocess MRI slices, extract manifests & prepare training data
├── 04_lumbar_mri_multitask_llm_training.ipynb    # Step 4: Full training pipeline, 8-run ablation, scaling & LLM audit
├── ARCHITECTURE_AND_PIPELINE.md                  # Detailed technical guide explaining every notebook & module
├── MODEL_CARD.md                                  # Intended use, data provenance, evaluation caveats & limitations
├── docs/                                          # Pipeline data-flow and model-development diagrams (SVG)
├── lumbar_mtl/                                   # Core PyTorch + MONAI multi-task vision & production package
│   ├── README.md                                 # Dedicated lumbar_mtl documentation
│   ├── __init__.py
│   ├── config.py
│   ├── prepare.py
│   ├── dataset.py
│   ├── losses.py
│   ├── metrics.py
│   ├── train.py
│   ├── infer.py
│   ├── production.py
│   ├── models/                                   # Modular multi-view model architectures
│   │   ├── README.md                             # Dedicated lumbar_mtl.models documentation
│   │   ├── __init__.py
│   │   ├── base.py                               # BaseLumbarMTLModel, HookedUNetBranch, SoftArgmax2D
│   │   ├── unet.py                               # ResidualUNetMTL
│   │   ├── attention.py                          # AttentionUNetMTL
│   │   └── hybrid.py                             # HybridUNetMTL & ReverseHybridUNetMTL
│   └── visualise/                                # Visualization & ablation subpackage
│       ├── README.md                             # Dedicated lumbar_mtl.visualise documentation
│       ├── __init__.py
│       ├── common.py
│       ├── eda.py
│       ├── augmentation.py
│       ├── ablation.py
│       └── clinical.py
├── local_llm/                                    # GGUF downloader & LlamaCppReporter audit/reporting package
│   ├── README.md                                 # Dedicated local_llm documentation
│   ├── __init__.py
│   ├── download.py
│   └── reporter.py
├── lumbar_nlp/                                   # Offline MedGemma-4B-IT GGUF clinical text classification package
│   ├── README.md                             # Dedicated lumbar_nlp documentation
│   ├── __init__.py
│   ├── config.py
│   ├── schemas.py
│   ├── engine.py
│   └── pipeline.py
├── requirements-cuda.txt                         # Pinned CUDA dependencies
└── requirements-cpu.txt                          # Pinned CPU-only dependencies
```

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

### Immediate Inference (Using Pre-Trained Checkpoints)
If you already have trained model checkpoints inside `checkpoints/`, open and run **[`00_predict_studies.ipynb`](00_predict_studies.ipynb)**:
```bash
jupyter notebook 00_predict_studies.ipynb
```
* Auto-discovers all saved model checkpoints (`1_baseline_unet.pt`, `2_full_attention.pt`, `3_hybrid_ax_attn.pt`, `4_hybrid_sag_attn.pt`, `lumbar_mtl_n*.pt`) alongside a shared GGUF LLM instance.
* Screens patient studies, pairs predictions with ground-truth clinician notes, renders affected-regions report cards, and saves side-by-side architecture comparisons inside `inference_results/`.

---

### Full End-to-End Training & Evaluation Pipeline (`01` → `04`)

To reproduce the dataset preparation, clinical NLP extraction, model training, and evaluation from scratch, run notebooks `01` through `04` in order:

#### Step 1: Download & Extract Training Data
Open and run **[`01_data_download.ipynb`](01_data_download.ipynb)**:
```bash
jupyter notebook 01_data_download.ipynb
```
* Downloads and extracts the axial segmentation masks (`ax_mask/`), sagittal segmentation masks (`sag_masks/`), source lumbar spine MRI archive, and `RadiologistsReport.xlsx`.

#### Step 2: Extract Binary Labels from Clinical Notes (`lumbar_nlp`)
Open and run **[`02_run_extraction.ipynb`](02_run_extraction.ipynb)**:
```bash
jupyter notebook 02_run_extraction.ipynb
```
* Uses local grammar-constrained **MedGemma-4B-IT** ([`lumbar_nlp/README.md`](lumbar_nlp/README.md)) to classify `data/RadiologistsReport.xlsx` into binary categories (`PRESENT` / `ABSENT`) for each disorder (**Disc Herniation**, **Disc Bulge**, **Lumbar Spinal Stenosis**) across **L3-L4**, **L4-L5**, and **L5-S1**, exporting `data/lumbar_spine_classification.xlsx` and `.json`.

#### Step 3: Preprocess MRI Scans & Prepare Training Data
Open and run **[`03_dataset_label_prep.ipynb`](03_dataset_label_prep.ipynb)**:
```bash
jupyter notebook 03_dataset_label_prep.ipynb
```
* Converts and organizes raw MRI scans into `data/prepared/mri/` (`T1_TSE_SAG/`, `T2_TSE_SAG/`, `T2_TSE_TRA/`), generates `manifest.csv` and `data/pipeline_data/mask_manifest.csv`, and compiles `data/data_labels/labels.csv` for training.

#### Step 4: Run the Multi-Task Training & Evaluation Pipeline
Open and run **[`04_lumbar_mri_multitask_llm_training.ipynb`](04_lumbar_mri_multitask_llm_training.ipynb)**:
```bash
jupyter notebook 04_lumbar_mri_multitask_llm_training.ipynb
```
* Compiles `data/pipeline_data/studies.json` and renders cohort EDA & augmentation verification plots (`lumbar_mtl.visualise`).
* Runs the **8-run ablation matrix** (`4 model backends × Balanced vs. Unbalanced`) via `train(model, cfg)`, calibrates 9 per-`(level, pathology)` F1 thresholds, computes 95% bootstrap confidence intervals, and selects the best backend.
* Evaluates the held-out test split and generates automated LLM engineering audits (`data/pipeline_data/pipeline_audit_report.md` and `architecture_comparison_report.md`).
* Runs sample-efficiency scaling (`N = 60 -> 412`), screens unseen patient scans (`LumbarProductionPipeline`), and compares model reports against clinician notes (`results/`).

---

## Expected Directory Layout

```text
project_root/
├── 00_predict_studies.ipynb
├── 01_data_download.ipynb
├── 02_run_extraction.ipynb
├── 03_dataset_label_prep.ipynb
├── 04_lumbar_mri_multitask_llm_training.ipynb
├── ARCHITECTURE_AND_PIPELINE.md
├── lumbar_mtl/
│   ├── README.md
│   ├── models/
│   │   └── README.md
│   └── visualise/
│       └── README.md
├── local_llm/
│   └── README.md
├── lumbar_nlp/
│   └── README.md
├── ax_mask/                                  # 4-class axial mask PNGs (labels: 50, 100, 150, 200)
├── sag_masks/                                # Sagittal masks (LDB/, Normal IVD/, SS/)
├── data/
│   ├── RadiologistsReport.xlsx               # Raw clinical notes from radiologists
│   ├── RadiologistsReport.json               # Parsed clinician notes indexed by Patient ID
│   ├── lumbar_spine_classification.xlsx      # Extracted binary pathology labels (via 02_run_extraction.ipynb)
│   ├── lumbar_spine_classification.json      # Checkpointed JSON extractions (via 02_run_extraction.ipynb)
│   ├── data_labels/
│   │   └── labels.csv                        # Clinical ground truth (Herniation, Bulge, LSS)
│   ├── prepared/mri/
│   │   ├── T1_TSE_SAG/                       # Mid-sagittal T1 PNGs (*_SC.png)
│   │   ├── T2_TSE_SAG/                       # Mid-sagittal T2 PNGs (*_SC.png)
│   │   └── T2_TSE_TRA/                       # Axial T2 PNGs (*_D3.png, *_D4.png, *_D5.png)
│   └── pipeline_data/
│       ├── manifest.csv                      # Extracted MRI slice manifest
│       ├── mask_manifest.csv                 # Axial mask manifest
│       ├── studies.json                      # Compiled patient cohort manifest
│       └── figures/                          # Saved EDA, augmentation, ablation & diagnostic plots
├── llama_models/                             # Cached local GGUF model weights (MedGemma-4B-IT)
├── checkpoints/                              # Saved model checkpoints & calibrated thresholds
├── results/                                  # Unseen patient reports, overlays & paired evaluations (Step 4)
└── inference_results/                        # Multi-architecture side-by-side predictions (00_predict_studies)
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

### Model Acknowledgements

This project uses quantized GGUF releases of Google's **MedGemma-4B-IT** (`bartowski/google_medgemma-4b-it-GGUF`) and Meta's **Llama 3.2 1B Instruct** (`bartowski/Llama-3.2-1B-Instruct-GGUF`):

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
  howpublished={\url{https://huggingface.co}}
}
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
  howpublished={\url{https://huggingface.co}}
}
```

---

## Further Documentation

* **[`ARCHITECTURE_AND_PIPELINE.md`](ARCHITECTURE_AND_PIPELINE.md)** — Complete technical breakdown of the multi-task vision architecture, training pipeline, and reporting modules.
* **[`MODEL_CARD.md`](MODEL_CARD.md)** — Intended use, inputs/outputs, label provenance, evaluation caveats, risks, and validation needs.
* **[`lumbar_mtl/README.md`](lumbar_mtl/README.md)** & **[`lumbar_mtl/models/README.md`](lumbar_mtl/models/README.md)** — Core vision package and modular architecture extension guide.
* **[`lumbar_nlp/README.md`](lumbar_nlp/README.md)** — Detailed reference for the offline MedGemma-4B-IT clinical text classification package.

---

*This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.*
