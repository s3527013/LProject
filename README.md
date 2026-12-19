# `lumbar_mtl` — Multi-View, Multi-Task Lumbar Spine MRI Analysis & Local LLM Reporting

A modular PyTorch + MONAI deep learning package for automated lumbar spine MRI analysis across **L3-L4**, **L4-L5**, and **L5-S1**.

The system jointly performs three clinical vision tasks from multi-sequence sagittal (`T1_TSE_SAG`, `T2_TSE_SAG`) and multi-level axial (`T2_TSE_TRA`) scans, then translates structured model outputs into plain-English clinical and engineering reports using an in-process local `.gguf` LLM via **`llama-cpp-python`**.

> For a detailed technical breakdown of every notebook, module, loss function, and artifact in the repository, see **[ARCHITECTURE_AND_PIPELINE.md](ARCHITECTURE_AND_PIPELINE.md)**.

---

## Core Capabilities

1. **Multi-Structure Anatomical & Pathology Segmentation**
   - **Sagittal Branch (`T1 + T2`):** Segments 3 canonical sagittal classes (`LDB`, `Normal IVD`, `SS`) across both T1 and T2 sequences.
   - **Axial Branch (`L3-L4`, `L4-L5`, `L5-S1`):** Segments 4 anatomical structures per slice (`50: IVD`, `100: Posterior Element`, `150: Thecal Sac`, `200: AAP`).
2. **Differentiable 2D Centroid Localization (`SoftArgmax2D`)**
   - Extracts normalized `(y, x) ∈ [0, 1]` coordinates for every sagittal class and every axial anatomical structure without non-differentiable argmax bottlenecks.
3. **Cross-View Multi-Label Pathology Classification**
   - Fuses structure-guided axial features, global sagittal context, spinal-level embeddings, and 4-structure axial coordinates to predict **`herniation`**, **`lss`** (Lumbar Spinal Stenosis), and **`bulge`** at each level.
4. **9-Way Level-Calibrated Threshold Tuning & Diagnostics**
   - Automatically calibrates 9 decision thresholds (`3 spinal levels × 3 pathologies`) on the validation split to maximize F1 under severe class imbalance, and renders Confusion Matrices, ROC curves, and Precision-Recall curves broken down by spinal level.
5. **Visual Diagnostics, EDA & Clinical Reporting (`lumbar_mtl.visualise`)**
   - Provides cohort pixel-area dashboards, paired image/mask augmentation checks, class-imbalance ablation comparisons, and targeted clinical report cards highlighting **only** affected spinal levels and structures.
6. **Local `llama-cpp-python` Audit & Production Reporting (`local_llm`)**
   - Automatically provisions a local `.gguf` LLM (`ensure_local_model()`) to generate engineering pipeline audits and plain-English patient scan summaries without external API calls.

---

## Project Structure

```text
project_root/
├── data_download.ipynb                       # Step 1: Download & extract raw MRI scans and masks
├── dataset_label_prep.ipynb                  # Step 2: Preprocess MRI slices, extract manifests & prepare labels
├── lumbar_mri_multitask_llm_reporting.ipynb  # Step 3: Train, evaluate, audit & run production predictions
├── ARCHITECTURE_AND_PIPELINE.md              # Detailed guide explaining every notebook & module
├── lumbar_mtl/                               # Core PyTorch + MONAI multi-task package
│   ├── __init__.py
│   ├── config.py
│   ├── prepare.py
│   ├── dataset.py
│   ├── model.py
│   ├── losses.py
│   ├── metrics.py
│   ├── train.py
│   ├── infer.py
│   └── visualise/
│       ├── eda.py
│       ├── augmentation.py
│       ├── ablation.py
│       └── clinical.py
├── local_llm/                                # GGUF downloader, LlamaCppReporter & LumbarProductionPipeline
├── requirements-cuda.txt                     # Pinned CUDA 13.2 dependencies
└── requirements-cpu.txt                      # Pinned CPU-only dependencies
```

---

## Installation

> **Prerequisites:** Python **3.12** (`==3.12.*`) is required to use pre-built `llama-cpp-python` CUDA wheels on Windows without needing a local C++ compiler (`nmake` / Visual Studio Build Tools). Only `torch==2.14.1` and `torchvision==0.29.1` are required (`torchaudio` is omitted).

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
     # With NVIDIA GPU (CUDA 13.2)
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

## Quickstart Workflow (3 Notebooks)

Follow the three Jupyter notebooks in order. Each notebook contains inline markdown instructions and runnable cells for its stage of the pipeline:

### Step 1: Download & Extract Raw Data
Open and run **[`data_download.ipynb`](data_download.ipynb)**:
```bash
jupyter notebook data_download.ipynb
```
* Downloads and extracts the axial segmentation masks (`ax_mask/`), sagittal segmentation masks (`sag_masks/`), and the source lumbar spine MRI archive into your workspace.

---

### Step 2: Preprocess MRI Scans & Prepare Labels
Open and run **[`dataset_label_prep.ipynb`](dataset_label_prep.ipynb)**:
```bash
jupyter notebook dataset_label_prep.ipynb
```
* Converts and organizes raw MRI scans into `data/prepared/mri/` (`T1_TSE_SAG/`, `T2_TSE_SAG/`, `T2_TSE_TRA/`), generates `manifest.csv` and `data/mask_manifest.csv`, and prepares `data/data_labels/labels.csv`.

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
├── lumbar_mri_multitask_llm_reporting.ipynb
├── ARCHITECTURE_AND_PIPELINE.md
├── ax_mask/                           # 4-class axial mask PNGs (labels: 50, 100, 150, 200)
├── sag_masks/                         # Sagittal masks (LDB/, Normal IVD/, SS/)
├── data/
│   ├── data_labels/
│   │   └── labels.csv                 # Clinical ground truth (Herniation, Bulge, LSS)
│   ├── prepared/mri/
│   │   ├── manifest.csv               # Extracted MRI slice manifest
│   │   ├── T1_TSE_SAG/                # Mid-sagittal T1 PNGs (*_SC.png)
│   │   ├── T2_TSE_SAG/                # Mid-sagittal T2 PNGs (*_SC.png)
│   │   └── T2_TSE_TRA/                # Axial T2 PNGs (*_D3.png, *_D4.png, *_D5.png)
│   ├── mask_manifest.csv              # Axial mask manifest
│   └── studies.json                   # Compiled patient cohort manifest
├── models/                            # Local .gguf LLM weights (auto-provisioned)
├── checkpoints/                       # Saved model checkpoints & calibrated thresholds
└── outputs/                           # Per-patient production reports, overlays & JSON findings
```

---

## Dataset Citations & Acknowledgements

This project builds upon the following open-access datasets on Mendeley Data:

1. **Lumbar Spine MRI Dataset:**
   > Sudirman, Sud; Al Kafri, Ala; Natalia, Friska; Meidia, Hira; Afriliana, Nunik; Al-Rashdan, Wasfi; Bashtawi, Mohammad; Al-Jumaily, Mohammed (2019), “Lumbar Spine MRI Dataset”, Mendeley Data, V2, doi: [10.17632/k57fr854j2.2](https://doi.org/10.17632/k57fr854j2.2)

2. **Label Image Ground Truth Data:**
   > Sudirman, Sud; Al Kafri, Ala; Natalia, Friska; Meidia, Hira; Afriliana, Nunik; Al-Rashdan, Wasfi; Bashtawi, Mohammad; Al-Jumaily, Mohammed (2019), “Label Image Ground Truth Data for Lumbar Spine MRI Dataset”, Mendeley Data, V2, doi: [10.17632/zbf6b4pttk.2](https://doi.org/10.17632/zbf6b4pttk.2)

3. **Radiologists Notes:**
   > Sudirman, Sud; Al Kafri, Ala; Natalia, Friska; Meidia, Hira; Afriliana, Nunik; Al-Rashdan, Wasfi; Bashtawi, Mohammad; Al-Jumaily, Mohammed (2019), “Radiologists Notes for Lumbar Spine MRI Dataset”, Mendeley Data, V2, doi: [10.17632/s6bgczr8s2.2](https://doi.org/10.17632/s6bgczr8s2.2)

4. **LSS MRI AISSLab Dataset:**
   > Abdulmahmod, Osamah; Kwon, Hyunwook; Habib, Afnan; Raza, Mukhlis; Han, Inbo; Kaplan, Metin; Ertuğrul, Bilal; Bütün, Ertan; Gu, Yeong Hyeon; Al-antari, Mugahed A (2026), “LSS MRI AISSLab Dataset: Medical Spine Sagittal MRI Dataset for Segmentation and Foraminal Stenosis detection”, Mendeley Data, V4, doi: [10.17632/rgb77xm3jf.4](https://doi.org/10.17632/rgb77xm3jf.4)

---

## Further Documentation

See **[ARCHITECTURE_AND_PIPELINE.md](ARCHITECTURE_AND_PIPELINE.md)** for a complete explanation of what happens inside each notebook and Python module.

---

*This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.*
