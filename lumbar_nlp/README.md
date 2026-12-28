# `lumbar_nlp` Package Documentation

`lumbar_nlp` is an offline, GPU-accelerated clinical NLP package built on `llama-cpp-python` for binary classification (`PRESENT` / `ABSENT`) of lumbar spine MRI findings across intervertebral disc levels **L3-L4**, **L4-L5**, and **L5-S1**.

It uses Google's **MedGemma-4B-IT** (`google_medgemma-4b-it-Q4_K_M.gguf`) with JSON Schema grammar-constrained decoding and in-memory KV prefix caching to process radiology reports locally in an air-gapped environment.

In the complete workflow, this package produces the pathology labels that are joined to the prepared MRI cohort; see the [pipeline data-flow diagram](../docs/pipeline-data-flow.svg) and [notebook guide](../ARCHITECTURE_AND_PIPELINE.md).

---

## Package Modules

```text
lumbar_nlp/
├── __init__.py      # Public API exports
├── config.py        # AppConfig dataclass for paths, hardware offloading, and KV cache settings
├── schemas.py       # JSON Schema definition, status mappings, and native json.loads() parser
├── engine.py        # Local GGUF model discovery/downloader, offline lock, and LocalLLMEngine
├── pipeline.py      # Batch Excel processor, empty-note filter, progress tracker, and exporter
└── README.md        # Package reference
```

### Public Exports (`lumbar_nlp/__init__.py`)
- `AppConfig`: Central configuration dataclass for file paths, GPU layers, context window, and checkpoint intervals.
- `ensure_local_model`: Verifies or downloads `google_medgemma-4b-it-Q4_K_M.gguf` once into `llama_models/`, then sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `DO_NOT_TRACK=1`.
- `LocalLLMEngine`: Single-pass `llama-cpp-python` inference wrapper with native JSON Schema enforcement (`"P"` / `"A"`), Q8_0 KV-cache quantization, Flash Attention, and `LlamaRAMCache` prefix caching.
- `ClinicalExtractionPipeline`: End-to-end batch runner that validates `Patient ID`, drops blank/null clinician notes before inference, tracks progress with live ETA/throughput, and saves periodic checkpoints to `.json` and `.xlsx`.

---

## Target Pathologies & Output Columns

For each non-empty report row, `ClinicalExtractionPipeline.run()` emits `Patient ID` followed by 9 binary classification fields (`"PRESENT"` or `"ABSENT"`):

| Spinal Level | Disc Herniation | Disc Bulge | Lumbar Spinal Stenosis |
| :--- | :--- | :--- | :--- |
| **L3-L4** | `L3_L4_Disc_Herniation` | `L3_L4_Disc_Bulge` | `L3_L4_Lumbar_Spinal_Stenosis` |
| **L4-L5** | `L4_L5_Disc_Herniation` | `L4_L5_Disc_Bulge` | `L4_L5_Lumbar_Spinal_Stenosis` |
| **L5-S1** | `L5_S1_Disc_Herniation` | `L5_S1_Disc_Bulge` | `L5_S1_Lumbar_Spinal_Stenosis` |

### Clinical Classification Rules (`DEFAULT_SYSTEM_PROMPT`)
- **Disc Herniation (`H`):** Focal disc displacement (<25% circumference: focal protrusion, extrusion, sequestration, prolapse). Generalized/diffuse/annular bulges alone are classified as `ABSENT` unless accompanied by a superimposed focal protrusion/extrusion.
- **Disc Bulge (`B`):** Generalized outward disc extension (`disc bulge`, `annular bulge`, `diffuse bulge`, `circumferential bulge`, `broad-based bulge`).
- **Lumbar Spinal Stenosis (`S`):** Narrowing of the central vertebral canal (`central canal stenosis`, `spinal stenosis`). Isolated neural foraminal narrowing or mild ventral thecal sac indentation without central canal stenosis is classified as `ABSENT`.
- **Level Isolation:** Each level (`L3-L4`, `L4-L5`, `L5-S1`) is evaluated independently; findings at lower levels are never carried onto `L3-L4` unless explicitly stated or covered by an anatomical range (e.g., `L3-S1`).

---

## API Usage

See [`../02_run_extraction.ipynb`](../02_run_extraction.ipynb) for the notebook workflow, or import `lumbar_nlp` directly:

```python
from pathlib import Path
from lumbar_nlp import (
    AppConfig,
    ClinicalExtractionPipeline,
    LocalLLMEngine,
    ensure_local_model,
)

# 1. Verify/download local GGUF weights and enforce offline mode
model_path = ensure_local_model()

# 2. Configure paths and GPU parameters
config = AppConfig(
    input_excel_path=Path("data/RadiologistsReport.xlsx"),
    output_json_path=Path("data/lumbar_spine_classification.json"),
    output_excel_path=Path("data/lumbar_spine_classification.xlsx"),
    patient_id_column="Patient ID",
    text_column=None,      # Auto-detects first non-Patient-ID column when None
    model_path=model_path,
    n_gpu_layers=-1,       # -1 offloads all layers to GPU
    n_ctx=8192,
    n_batch=512,
    flash_attn=True,
    use_kv_cache=True,
    temperature=0.0,
    max_tokens=512,
    checkpoint_interval=10,
)

# 3. Initialize engine and run batch classification
engine = LocalLLMEngine(config=config)
pipeline = ClinicalExtractionPipeline(config=config, engine=engine)

# Run a 5-row smoke test or pass limit=None for the full dataset
results = pipeline.run(limit=5, show_progress=True)
```

---

## Model & Clinical Disclaimer

This package uses quantized weights derived from Google's **MedGemma-4B-IT** (`bartowski/google_medgemma-4b-it-GGUF`). MedGemma is intended as a research and developer foundation model; automated classifications must be validated against expert clinical review before use in diagnostic or patient-care workflows.

### Citation

If you use `lumbar_nlp` or MedGemma in your research, please cite the MedGemma Technical Report:

```bibtex
@article{sellergren2025medgemma,
  title={MedGemma Technical Report},
  author={Sellergren, Andrew and Kazemzadeh, Sahar and Jaroensri, Tiam and Kiraly, Atilla and Traverse, Madeleine and Kohlberger, Timo and Xu, Shawn and Jamil, Fayaz and Hughes, Cían and Lau, Charles and others},
  journal={arXiv preprint arXiv:2507.05201},
  year={2025}
}
```

---

*This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.*
