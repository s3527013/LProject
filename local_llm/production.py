"""
Unified Production Inference Service combining MONAI 2D U-Net MTL + Local GGUF LLM.
"""

import json
from pathlib import Path
import torch

from lumbar_mtl.config import TrainConfig
from lumbar_mtl.infer import load_trained_model
from .reporter import LlamaCppReporter, predict_and_explain_unseen_scan


class LumbarProductionPipeline:
    """Single-entry-point inference service for unseen lumbar spine MRI studies."""

    def __init__(
        self,
        mtl_ckpt_path: Path | str,
        gguf_path: Path | str,
        cfg: TrainConfig | None = None,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
    ) -> None:
        self.cfg = cfg or TrainConfig()
        self.mtl_model, self.thresholds = load_trained_model(mtl_ckpt_path)
        self.device = next(self.mtl_model.parameters()).device
        self.reporter = LlamaCppReporter(
            gguf_path=gguf_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
        )

    def predict_scan(
        self,
        patient_id: str,
        sag_t1_path: Path | str,
        sag_t2_path: Path | str,
        ax_paths: dict[str, Path | str],
        out_dir: Path | str | None = None,
    ) -> dict:
        """Screen an unseen patient study and optionally save JSON + text report artifacts."""
        findings, report = predict_and_explain_unseen_scan(
            mtl_model=self.mtl_model,
            thresholds=self.thresholds,
            reporter=self.reporter,
            patient_id=patient_id,
            sag_t1_path=sag_t1_path,
            sag_t2_path=sag_t2_path,
            ax_paths=ax_paths,
            sag_size=self.cfg.sag_size,
            ax_size=self.cfg.ax_size,
            device=self.device,
        )

        result = {
            "patient_id": str(patient_id),
            "findings": findings,
            "report": report,
        }

        if out_dir is not None:
            dest = Path(out_dir)
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
            (dest / "report.txt").write_text(report, encoding="utf-8")

        return result
