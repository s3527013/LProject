"""
In-Process `llama-cpp-python` Reporting Bridge for Pipeline Audits & Unseen MRI Scans.

Uses `llama_cpp.Llama` to load a local `.gguf` model once into memory and generate:
    1. Objective engineering & clinical-research audits of training/test metrics
       (including per-class sagittal Dice and per-structure axial Dice).
    2. Plain-English structured findings reports for unseen patient lumbar MRI scans
       using 4-structure axial localization (`IVD`, `Posterior Element`, `Thecal Sac`, `AAP`)
       and 9-way level-calibrated thresholds.
"""

import json
from pathlib import Path

from llama_cpp import Llama
import torch

from .config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS, TARGETS, TrainConfig
from .dataset import LumbarSpineStudyDataset
from .metrics import ThresholdMap, _normalize_thresholds
from .model import LumbarSpineMONAIMTLModel

SYSTEM_PROMPT = (
    "You are a precise medical imaging ML assistant. You only state facts explicitly "
    "present in the provided JSON payload. Never invent metrics, extra anatomical "
    "classes, clinical diagnoses, or treatment recommendations."
)

PIPELINE_AUDIT_PROMPT = """Analyze the JSON evaluation metrics below from our multi-view, multi-task lumbar spine MRI pipeline (MONAI 2D U-Net predicting sagittal region masks, 4-structure axial masks, normalized centroids, and binary probabilities for herniation, lumbar spinal stenosis [LSS], and disc bulge across L3-L4, L4-L5, and L5-S1).

Produce a concise, objective engineering report with these exact 4 sections:
1. Executive Summary: State the strongest and weakest parts of the model objectively.
2. Segmentation & Localization Quality:
   - Report ONLY the exact keys in `segmentation_and_localization`.
   - Sagittal classes are strictly `LDB`, `Normal IVD`, and `SS` (do NOT include `bulge`, `herniation`, or `lss` here).
   - Axial structures are strictly `IVD`, `Posterior Element`, `Thecal Sac`, and `AAP`.
   - Note that Dice > 0.70 is strong, 0.50–0.70 is moderate, and < 0.50 is weak.
3. Pathology Classification Performance:
   - Compare `overall` AUROC, PR-AUC, and calibrated F1 across `herniation`, `lss`, and `bulge`.
   - Explicitly flag any F1 < 0.50 as a weakness caused by false positives or class imbalance (never describe F1 < 0.40 as "high").
4. Spinal-Level Error Analysis:
   - Compare `by_level` (L3-L4, L4-L5, L5-S1) using exact integer counts (`positives`, `tp`, `fp`, `fn`, `tn`) alongside `auroc` and `f1`.
   - Identify which lumbar level has the highest false positives (`fp`) or false negatives (`fn`) and recommend concrete next steps.

Strict Rules:
- Copy every number verbatim from EVALUATION_JSON. Never invent metrics or extra classes.
- Use concise headings and bullet points.

EVALUATION_JSON:
{payload}
"""

PATIENT_FINDINGS_PROMPT = """Translate the structured JSON findings for an unseen lumbar spine MRI into a clear, plain-English summary.

Structure your response with these exact 4 sections:
1. Study Overview: Patient ID and overall screening status (`overall_screening_status`).
2. Level-by-Level Findings (L3-L4, L4-L5, L5-S1):
   - State whether Disc Herniation (`herniation`), Lumbar Spinal Stenosis (`lss`), and Disc Bulge (`bulge`) are POSITIVE or NEGATIVE, citing the exact `probability`, level-calibrated `threshold`, and `confidence`.
   - Report the localized axial positions of the 4 anatomical structures (`IVD`, `Posterior Element`, `Thecal Sac`, `AAP`) using `anatomical_zone` and `(y, x)` coordinates.
3. Sagittal Region Context: Note the detected sagittal region locations (`LDB`, `Normal IVD`, `SS`).
4. Research Notice: Conclude with a one-sentence notice that this output is from an unvalidated research model and requires radiologist review.

Strict Rules:
- Rely ONLY on the facts in PATIENT_PREDICTION_JSON.
- Do NOT recommend treatments or speculate beyond the provided values.
- Explicitly highlight any finding marked with `"confidence": "borderline"`.

PATIENT_PREDICTION_JSON:
{payload}
"""


def _describe_axial_position(y: float, x: float) -> str:
    """Convert normalized axial `(y, x)` coordinates in `[0, 1]` into anatomical orientation."""
    ap = "anterior" if y < 0.45 else ("posterior" if y > 0.55 else "central-AP")
    lr = "right" if x < 0.45 else ("left" if x > 0.55 else "midline")
    return f"{ap}, {lr}"


def enrich_patient_prediction(
    patient_record: dict,
    thresholds: ThresholdMap | dict[str, float] | None = None,
) -> dict:
    """Add human-readable anatomical zone descriptions and confidence tiers for LLM grounding."""
    th_map = _normalize_thresholds(thresholds)
    any_flagged = False

    enriched: dict = {
        "patient_id": patient_record["patient_id"],
        "sagittal_regions": patient_record.get("sag_region_coords", {}),
        "spinal_levels": {},
    }

    for lvl in LEVELS:
        lvl_data = patient_record["levels"][lvl]
        raw_ax_coords = lvl_data.get("axial_region_coords", {})

        axial_structures = {}
        for reg_name in AXIAL_CLASSES:
            reg_info = raw_ax_coords.get(reg_name, {})
            y = float(reg_info.get("y", 0.5))
            x = float(reg_info.get("x", 0.5))
            axial_structures[reg_name] = {
                "y": round(y, 4),
                "x": round(x, 4),
                "anatomical_zone": _describe_axial_position(y, x),
            }

        findings = {}
        for t in TARGETS:
            prob = float(lvl_data["probs"][t])
            th = float(th_map[lvl][t])
            is_pos = prob >= th
            if is_pos:
                any_flagged = True

            margin = abs(prob - th)
            confidence = (
                "borderline" if margin <= 0.05 else ("high" if margin >= 0.20 else "moderate")
            )

            findings[t] = {
                "status": "POSITIVE" if is_pos else "NEGATIVE",
                "probability": round(prob, 4),
                "threshold": round(th, 4),
                "confidence": confidence,
            }

        enriched["spinal_levels"][lvl] = {
            "axial_structures": axial_structures,
            "pathologies": findings,
        }

    enriched["overall_screening_status"] = (
        "ABNORMALITIES_DETECTED" if any_flagged else "NO_ABNORMALITIES_FLAGGED"
    )
    return enriched


class LlamaCppReporter:
    """Stateful `llama-cpp-python` wrapper keeping a `.gguf` model loaded across calls."""

    def __init__(
        self,
        gguf_path: Path | str,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        n_threads: int | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        verbose: bool = False,
    ) -> None:
        """Load the `.gguf` model into memory once via `llama_cpp.Llama`.

        Args:
            gguf_path: Path to the local `.gguf` model weights file.
            n_ctx: Context window token length (4096 is sufficient for full JSON reports).
            n_gpu_layers: Layers to offload to GPU (`-1` offloads all layers to CUDA/Metal).
            n_threads: CPU threads for prompt processing (defaults to `llama.cpp` auto-detect).
            temperature: Low sampling temperature (`0.1`) to prevent hallucinated numbers.
            max_tokens: Maximum response length in tokens.
            verbose: Whether to print `llama.cpp` C++ backend initialization logs.
        """
        model_file = Path(gguf_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {model_file.as_posix()}")

        llama_kwargs: dict = {
            "model_path": str(model_file),
            "n_ctx": n_ctx,
            "n_gpu_layers": n_gpu_layers,
            "verbose": verbose,
        }
        if n_threads is not None:
            llama_kwargs["n_threads"] = n_threads

        self.llm = Llama(**llama_kwargs)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _chat(self, user_prompt: str) -> str:
        """Execute a deterministic chat completion using the GGUF's embedded chat template."""
        response = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response["choices"][0]["message"]["content"].strip()

    def generate_pipeline_audit(
        self,
        test_metrics: dict,
        diag_summary: dict,
        save_report_path: Path | str | None = None,
    ) -> str:
        """Generate a human-readable engineering & evaluation audit from test metrics."""
        combined = {
            "segmentation_and_localization": {
                "sagittal_macro_dice": round(test_metrics.get("sag_macro_dice", 0.0), 4),
                "sagittal_per_class": {
                    cls: {
                        "t1_dice": round(
                            test_metrics.get(f"sag_t1_dice_{cls.lower().replace(' ', '_')}", 0.0),
                            4,
                        ),
                        "t2_dice": round(
                            test_metrics.get(f"sag_t2_dice_{cls.lower().replace(' ', '_')}", 0.0),
                            4,
                        ),
                    }
                    for cls in CANONICAL_CLASSES
                },
                "axial_macro_dice": round(test_metrics.get("ax_dice", 0.0), 4),
                "axial_per_structure_dice": {
                    reg: round(
                        test_metrics.get(f"ax_dice_{reg.lower().replace(' ', '_')}", 0.0),
                        4,
                    )
                    for reg in AXIAL_CLASSES
                },
                "centroid_l2_error": round(test_metrics.get("coord_dist", 0.0), 4),
            },
            "classification_summary": diag_summary,
        }
        prompt = PIPELINE_AUDIT_PROMPT.format(payload=json.dumps(combined, indent=2))
        report = self._chat(prompt)

        if save_report_path is not None:
            out_path = Path(save_report_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(report, encoding="utf-8")

        return report

    def generate_unseen_scan_report(
        self,
        patient_record: dict,
        thresholds: ThresholdMap | dict[str, float] | None = None,
        save_report_path: Path | str | None = None,
    ) -> str:
        """Generate a plain-English findings summary for a single patient prediction record."""
        enriched = enrich_patient_prediction(patient_record, thresholds)
        prompt = PATIENT_FINDINGS_PROMPT.format(payload=json.dumps(enriched, indent=2))
        report = self._chat(prompt)

        if save_report_path is not None:
            out_path = Path(save_report_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(report, encoding="utf-8")

        return report


@torch.no_grad()
def predict_and_explain_unseen_scan(
    mtl_model: LumbarSpineMONAIMTLModel,
    reporter: LlamaCppReporter,
    patient_id: str,
    sag_t1_path: Path | str,
    sag_t2_path: Path | str,
    ax_paths: dict[str, Path | str],
    thresholds: ThresholdMap | dict[str, float] | None = None,
    cfg: TrainConfig | None = None,
    device: torch.device | None = None,
) -> tuple[dict, str]:
    """End-to-end inference on raw unseen MRI slices + `llama-cpp-python` report.

    Args:
        mtl_model: Trained `LumbarSpineMONAIMTLModel` in `.eval()` mode.
        reporter: Initialized `LlamaCppReporter` wrapping a local `.gguf` model.
        patient_id: De-identified patient ID string for the report.
        sag_t1_path: Path to the patient's mid-sagittal T1 PNG slice.
        sag_t2_path: Path to the patient's mid-sagittal T2 PNG slice.
        ax_paths: Dict mapping `{"L3-L4": path, "L4-L5": path, "L5-S1": path}`.
        thresholds: 9-way level-calibrated decision thresholds.
        cfg: Optional `TrainConfig` specifying `sag_size` and `ax_size`.
        device: Compute device; inferred from `mtl_model` if `None`.

    Returns:
        Tuple of `(structured_prediction_dict, llm_human_readable_report)`.
    """
    cfg = cfg or TrainConfig()
    device = device or next(mtl_model.parameters()).device
    th_map = _normalize_thresholds(thresholds)
    mtl_model.eval()

    sag_t1 = (
        LumbarSpineStudyDataset._load_image(Path(sag_t1_path), cfg.sag_size)
        .unsqueeze(0)
        .to(device)
    )
    sag_t2 = (
        LumbarSpineStudyDataset._load_image(Path(sag_t2_path), cfg.sag_size)
        .unsqueeze(0)
        .to(device)
    )

    ax_tensors = [
        LumbarSpineStudyDataset._load_image(Path(ax_paths[lvl]), cfg.ax_size)
        for lvl in LEVELS
    ]
    ax_imgs = torch.stack(ax_tensors, dim=0).unsqueeze(0).to(device)  # (1, 3, 1, H, W)

    out = mtl_model({
        "sag_t1_img": sag_t1,
        "sag_t2_img": sag_t2,
        "ax_imgs": ax_imgs,
    })

    probs = torch.sigmoid(out["pathology_logits"])[0].cpu()        # (3_levels, 3_targets)
    ax_coords = out["ax_coords"][0].cpu()                          # (3_levels, 4_regions, 2)
    sag_coords = out["sag_region_coords"][0].cpu()                 # (3_sag_cls, 2)

    patient_record = {
        "patient_id": patient_id,
        "sag_region_coords": {
            cls_name: {
                "y": round(float(sag_coords[c_idx, 0]), 4),
                "x": round(float(sag_coords[c_idx, 1]), 4),
            }
            for c_idx, cls_name in enumerate(CANONICAL_CLASSES)
        },
        "levels": {},
    }

    for l_idx, lvl in enumerate(LEVELS):
        lvl_probs = {
            t: round(float(probs[l_idx, t_idx]), 4)
            for t_idx, t in enumerate(TARGETS)
        }
        lvl_preds = {
            t: int(lvl_probs[t] >= th_map[lvl][t])
            for t in TARGETS
        }
        patient_record["levels"][lvl] = {
            "axial_region_coords": {
                reg_name: {
                    "y": round(float(ax_coords[l_idx, r_idx, 0]), 4),
                    "x": round(float(ax_coords[l_idx, r_idx, 1]), 4),
                }
                for r_idx, reg_name in enumerate(AXIAL_CLASSES)
            },
            "probs": lvl_probs,
            "preds": lvl_preds,
        }

    report_text = reporter.generate_unseen_scan_report(patient_record, th_map)
    return patient_record, report_text
