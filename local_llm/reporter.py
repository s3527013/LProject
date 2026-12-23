"""
Local LLM Findings & Pipeline Audit Reporter via `llama-cpp-python`.
"""

import json
from pathlib import Path
import torch

from lumbar_mtl.config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS, TARGETS
from lumbar_mtl.dataset import LumbarSpineStudyDataset

_ANATOMICAL_ZONES: dict[str, str] = {
    "IVD": "central intervertebral disc space",
    "Posterior Element": "posterior neural arch / lamina & spinous process",
    "Thecal Sac": "central spinal canal / dural sac",
    "AAP": "anterior paraspinal / prevertebral soft tissue",
}

_PATHOLOGY_DISPLAY_NAMES: dict[str, str] = {
    "herniation": "Disc Herniation",
    "lss": "Lumbar Spinal Stenosis (LSS)",
    "bulge": "Disc Bulge",
}


def _confidence_tier(prob: float, threshold: float) -> str:
    """Classify margin between predicted probability and calibrated threshold."""
    margin = abs(prob - threshold)
    if margin >= 0.25:
        return "high"
    if margin >= 0.10:
        return "moderate"
    return "borderline"


def enrich_patient_prediction(
    patient_id: str,
    probs: torch.Tensor,
    thresholds: dict[str, dict[str, float]],
    ax_coords: torch.Tensor,
    sag_t2_coords: torch.Tensor | None = None,
) -> dict:
    """Build a structured JSON payload combining calibrated calls with anatomical coordinates."""
    probs_np = probs.detach().cpu().numpy()
    ax_np = ax_coords.detach().cpu().numpy()

    levels_payload: dict[str, dict] = {}
    any_positive = False

    for l_idx, lvl in enumerate(LEVELS):
        pathologies: dict[str, dict] = {}
        for t_idx, target_name in enumerate(TARGETS):
            p = float(probs_np[l_idx, t_idx])
            th = float(thresholds[lvl][target_name])
            is_pos = p >= th
            if is_pos:
                any_positive = True
            pathologies[target_name] = {
                "display_name": _PATHOLOGY_DISPLAY_NAMES.get(target_name, target_name),
                "probability": round(p, 4),
                "threshold": round(th, 4),
                "status": "POSITIVE" if is_pos else "NEGATIVE",
                "confidence": _confidence_tier(p, th),
            }

        structures: dict[str, dict] = {}
        for r_idx, reg_name in enumerate(AXIAL_CLASSES):
            y_norm = float(ax_np[l_idx, r_idx, 0])
            x_norm = float(ax_np[l_idx, r_idx, 1])
            structures[reg_name] = {
                "y": round(y_norm, 4),
                "x": round(x_norm, 4),
                "anatomical_zone": _ANATOMICAL_ZONES.get(reg_name, reg_name),
            }

        levels_payload[lvl] = {
            "pathologies": pathologies,
            "axial_structures": structures,
        }

    sag_payload: dict[str, dict] = {}
    if sag_t2_coords is not None:
        sag_np = sag_t2_coords.detach().cpu().numpy()
        for c_idx, cls_name in enumerate(CANONICAL_CLASSES):
            sag_payload[cls_name] = {
                "y": round(float(sag_np[c_idx, 0]), 4),
                "x": round(float(sag_np[c_idx, 1]), 4),
            }

    return {
        "patient_id": str(patient_id),
        "overall_screening_status": (
            "ABNORMALITIES_DETECTED" if any_positive else "NO_ABNORMALITIES_DETECTED"
        ),
        "spinal_levels": levels_payload,
        "sagittal_t2_landmarks": sag_payload,
    }


class LlamaCppReporter:
    """Offline clinical & engineering report generator powered by `llama-cpp-python`."""

    def __init__(
        self,
        gguf_path: Path | str,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        n_threads: int = 4,
        verbose: bool = False,
    ) -> None:
        from llama_cpp import Llama

        model_file = Path(gguf_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"GGUF model not found at: {model_file.resolve()}")

        self.gguf_path = model_file
        self.llm = Llama(
            model_path=str(model_file),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            verbose=verbose,
        )

    def _chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 900) -> str:
        response = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            top_p=0.9,
            max_tokens=max_tokens,
        )
        return response["choices"][0]["message"]["content"].strip()

    def generate_patient_findings(
        self,
        structured_findings: dict,
        save_report_path: Path | str | None = None,
    ) -> str:
        """Generate a level-by-level structured radiology-style screening report from model JSON."""
        system_prompt = (
            "You are a concise, precise radiology AI reporting assistant. "
            "Summarize the provided lumbar spine MRI model findings into a clean, structured report. "
            "Strictly report ONLY the numbers, statuses, and coordinates present in the JSON. "
            "Do NOT invent clinical history, symptoms, or treatment plans. "
            "Include a brief disclaimer that this output is generated by an unvalidated research model "
            "and requires review by a qualified radiologist."
        )
        user_prompt = (
            "Generate a structured lumbar spine MRI screening report with sections:\n"
            "1. **Screening Summary** (Patient ID & Overall Status)\n"
            "2. **Level-by-Level Findings** (L3-L4, L4-L5, L5-S1: list each pathology status, "
            "probability vs threshold, confidence tier, and relevant axial structure coordinates)\n"
            "3. **Sagittal View Context** (LDB, Normal IVD, SS coordinates)\n"
            "4. **Disclaimer**\n\n"
            f"Model Output JSON:\n```json\n{json.dumps(structured_findings, indent=2)}\n```"
        )
        report = self._chat(system_prompt, user_prompt, max_tokens=900)
        if save_report_path is not None:
            out_p = Path(save_report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(report, encoding="utf-8")
        return report

    def generate_pipeline_audit(
        self,
        test_metrics: dict[str, float],
        diag_summary: dict,
        save_report_path: Path | str | None = None,
    ) -> str:
        """Generate an engineering audit report summarizing segmentation, classification, and errors."""
        compact_metrics = {
            k: round(float(v), 4)
            for k, v in test_metrics.items()
            if isinstance(v, (int, float))
        }
        audit_payload = {
            "test_metrics": compact_metrics,
            "per_level_classification_breakdown": diag_summary,
        }
        system_prompt = (
            "You are a senior medical imaging ML engineer writing a concise model validation audit. "
            "Analyze the provided held-out test metrics and per-level breakdown accurately. "
            "Highlight strengths, weakest segmentation/pathology slices, and calibration behavior. "
            "Use exact numbers from the JSON only."
        )
        user_prompt = (
            "Write a structured Markdown engineering audit report covering:\n"
            "1. **Executive Summary** (strongest & weakest parts of the model)\n"
            "2. **Segmentation & Localization Quality** (Sagittal classes: LDB, Normal IVD, SS; "
            "Axial 4 structures: IVD, Posterior Element, Thecal Sac, AAP)\n"
            "3. **Pathology Classification Performance** (Overall AUROC, PR-AUC, Calibrated F1)\n"
            "4. **Spinal-Level Error Analysis** (identify which lumbar level has the highest false positives "
            "or false negatives and explain potential causes)\n\n"
            f"Evaluation Metrics JSON:\n```json\n{json.dumps(audit_payload, indent=2)}\n```"
        )
        report = self._chat(system_prompt, user_prompt, max_tokens=1100)
        if save_report_path is not None:
            out_p = Path(save_report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(report, encoding="utf-8")
        return report

    def generate_architecture_comparison_report(
        self,
        ranking_records: list[dict],
        ci_summary: dict[str, dict[str, tuple[float, float, float]]] | None = None,
        winner_label: str | None = None,
        save_report_path: Path | str | None = None,
    ) -> str:
        """Generate a comparative engineering report justifying the winning architecture variant."""
        formatted_cis = {}
        if ci_summary:
            for variant, metrics in ci_summary.items():
                formatted_cis[variant] = {
                    m_name: f"{vals[0]:.4f} (95% CI: [{vals[1]:.4f}, {vals[2]:.4f}])"
                    for m_name, vals in metrics.items()
                }

        payload = {
            "selected_best_model": winner_label,
            "architecture_ranking_table": ranking_records,
            "patient_level_bootstrap_95_ci": formatted_cis,
        }
        system_prompt = (
            "You are a senior medical imaging ML researcher writing an architecture ablation analysis. "
            "Compare the evaluated U-Net, AttentionUnet, and Hybrid multi-view variants using ONLY "
            "the exact metrics and 95% confidence intervals provided in the JSON. Explain clearly "
            "why the selected best model achieves the strongest balance between anatomical segmentation "
            "Dice, landmark localization error, and multi-label pathology AUROC/F1."
        )
        user_prompt = (
            "Write a structured Markdown Architecture Comparison Report with these 4 sections:\n"
            "1. **Selected Architecture & Executive Verdict** (state the winning variant, its composite score, "
            "and the core architectural reason it outperforms standalone Residual UNet and full AttentionUnet)\n"
            "2. **Segmentation & Landmark Localization Trade-Offs** (compare Sagittal Dice, Axial Dice, AAP Dice, "
            "and Centroid Error across variants)\n"
            "3. **Pathology Discrimination & Calibration** (compare Macro AUROC, Macro F1, and per-pathology F1 "
            "for Herniation, LSS, and Bulge)\n"
            "4. **Statistical Confidence & Deployment Recommendation** (reference the 95% bootstrap confidence "
            "intervals and confirm suitability for downstream clinical reporting)\n\n"
            f"Ablation Results JSON:\n```json\n{json.dumps(payload, indent=2)}\n```"
        )
        report = self._chat(system_prompt, user_prompt, max_tokens=1200)
        if save_report_path is not None:
            out_p = Path(save_report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(report, encoding="utf-8")
        return report


@torch.no_grad()
def predict_and_explain_unseen_scan(
    mtl_model: torch.nn.Module,
    thresholds: dict[str, dict[str, float]],
    reporter: LlamaCppReporter,
    patient_id: str,
    sag_t1_path: Path | str,
    sag_t2_path: Path | str,
    ax_paths: dict[str, Path | str],
    sag_size: tuple[int, int] = (256, 256),
    ax_size: tuple[int, int] = (256, 256),
    device: torch.device | str | None = None,
) -> tuple[dict, str]:
    """Run vision inference on unseen MRI PNGs and generate a local LLM findings report."""
    mtl_model.eval()
    dev = (
        torch.device(device)
        if device is not None
        else next(mtl_model.parameters()).device
    )

    sag_t1 = (
        LumbarSpineStudyDataset._load_image(Path(sag_t1_path), sag_size)
        .unsqueeze(0)
        .to(dev)
    )
    sag_t2 = (
        LumbarSpineStudyDataset._load_image(Path(sag_t2_path), sag_size)
        .unsqueeze(0)
        .to(dev)
    )

    ax_tensors = [
        LumbarSpineStudyDataset._load_image(Path(ax_paths[lvl]), ax_size)
        for lvl in LEVELS
    ]
    ax_imgs = torch.stack(ax_tensors, dim=0).unsqueeze(0).to(dev)

    out = mtl_model(
        {
            "sag_t1_img": sag_t1,
            "sag_t2_img": sag_t2,
            "ax_imgs": ax_imgs,
        }
    )

    logits = next(
        (
            out[k]
            for k in ("cls_logits", "cls", "logits", "pathology_logits")
            if k in out
        ),
        None,
    )
    if logits is None:
        raise KeyError(
            f"Expected classification logits in model output, got keys: {list(out.keys())}"
        )

    probs = torch.sigmoid(logits)[0]
    ax_coords = out["ax_coords"][0]
    sag_coords_tensor = next(
        (
            out[k]
            for k in ("sag_t2_coords", "sag_coords", "sagittal_coords", "sag_t1_coords")
            if k in out
        ),
        None,
    )
    sag_t2_coords = sag_coords_tensor[0] if sag_coords_tensor is not None else None

    structured_findings = enrich_patient_prediction(
        patient_id=patient_id,
        probs=probs,
        thresholds=thresholds,
        ax_coords=ax_coords,
        sag_t2_coords=sag_t2_coords,
    )
    report_text = reporter.generate_patient_findings(structured_findings)
    return structured_findings, report_text
