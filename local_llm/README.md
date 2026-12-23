# `local_llm` — Offline GGUF Model Management & Clinical/Engineering Reporting Package

`local_llm` wraps `huggingface_hub` and `llama-cpp-python` to provide zero-cloud, deterministic text generation for patient-level lumbar spine MRI screening summaries, held-out test validation audits, and multi-architecture ablation reports.

> * Combined with `lumbar_mtl` inside **`LumbarProductionPipeline`** ([`../lumbar_mtl/README.md`](../lumbar_mtl/README.md)).
> * For grammar-constrained batch extraction of binary labels from raw radiologist notes, see **[`../lumbar_nlp/README.md`](../lumbar_nlp/README.md)**.

---

## Module Breakdown

| Module | Key Classes & Functions | Responsibility |
| :--- | :--- | :--- |
| **`download.py`** | `ensure_local_model`, `DEFAULT_REPO_ID`, `DEFAULT_FILENAME`, `DEFAULT_MODEL_DIR` | Checks `llama_models/` for cached `.gguf` weights and downloads them from Hugging Face Hub on first run if missing. |
| **`reporter.py`** | `LlamaCppReporter`, `enrich_patient_prediction`, `predict_and_explain_unseen_scan` | Enriches raw model probabilities, calibrated thresholds, confidence tiers (`high`, `moderate`, `borderline`), and normalized `(y, x)` coordinates into grounded JSON payloads, then generates structured Markdown reports via `llama-cpp-python`. |

---

## Report Types Supported by `LlamaCppReporter`

1. **Patient Screening Report (`generate_patient_findings` / `predict_and_explain_unseen_scan`):**
   - Translates calibrated per-level (`L3-L4`, `L4-L5`, `L5-S1`) pathology calls and 4-structure axial coordinates into a 4-section plain-English summary strictly grounded in `PATIENT_FINDINGS_JSON` (`temperature=0.1`).
2. **Held-Out Pipeline Validation Audit (`generate_pipeline_audit`):**
   - Analyzes `test_metrics` and per-level confusion matrix/ROC/PR summaries to highlight strongest/weakest anatomical structures and spinal levels with elevated false positives or false negatives (`pipeline_audit_report.md`).
3. **Architecture Comparison Report (`generate_architecture_comparison_report`):**
   - Synthesizes the multi-architecture ranking table and patient-level **95% bootstrap confidence intervals** into a structured engineering justification comparing `Residual UNet`, `AttentionUnet`, and `Hybrid` backbones (`architecture_comparison_report.md`).

---

## Quick Usage Example

```python
from local_llm import LlamaCppReporter, ensure_local_model

gguf_path = ensure_local_model()
reporter = LlamaCppReporter(gguf_path=gguf_path, n_ctx=4096, n_gpu_layers=-1)

audit_md = reporter.generate_pipeline_audit(
    test_metrics=test_m,
    diag_summary=diag_summary,
    save_report_path="data/pipeline_data/pipeline_audit_report.md",
)