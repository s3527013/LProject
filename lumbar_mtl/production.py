"""
Unified Production Inference Service combining MONAI 2D MTL + Local GGUF LLM.

Single source of truth for deployment on unseen lumbar spine MRI studies:
    - Loads any saved `BaseLumbarMTLModel` checkpoint (`unet`, `attention`, or `hybrid`)
      via `load_trained_model` along with 9-way calibrated thresholds.
    - Delegates structured JSON enrichment and report generation to `LlamaCppReporter`
      (`local_llm.reporter`).
    - Saves `findings.json`, `report.txt`, and `overlay.png` when `out_dir` is provided.
"""

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import torch

from .config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS, TrainConfig
from .dataset import LumbarSpineStudyDataset
from .infer import AXIAL_CLASS_COLORS, load_trained_model, render_axial_multiclass_overlay
from .metrics import ThresholdMap
from .models import BaseLumbarMTLModel

_LEVEL_TO_DISC: dict[str, str] = {"L3-L4": "D3", "L4-L5": "D4", "L5-S1": "D5"}


class LumbarProductionPipeline:
    """Single-entry-point inference service for unseen lumbar spine MRI studies."""

    def __init__(
        self,
        mtl_ckpt_path: Path | str,
        gguf_path: Path | str,
        cfg: TrainConfig | None = None,
        device: torch.device | None = None,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
    ) -> None:
        from local_llm.reporter import LlamaCppReporter

        self.cfg = cfg or TrainConfig()
        ckpt_file = Path(mtl_ckpt_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"MTL checkpoint not found: {ckpt_file.as_posix()}")

        self.mtl_model: BaseLumbarMTLModel
        self.thresholds: ThresholdMap
        self.mtl_model, self.thresholds = load_trained_model(
            ckpt_file, cfg=self.cfg, device=device
        )
        self.exp_name: str = ckpt_file.stem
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
        """Screen an unseen patient study and optionally save JSON, text report, and overlay PNG."""
        from local_llm.reporter import predict_and_explain_unseen_scan

        missing_lvls = [lvl for lvl in LEVELS if lvl not in ax_paths]
        if missing_lvls:
            raise ValueError(f"Missing axial slice paths for levels: {missing_lvls}")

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
        findings["model_variant"] = self.exp_name
        findings["model_backend"] = self.mtl_model.BACKEND_NAME
        findings["model_architecture"] = self.mtl_model.architecture_description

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
            self._save_overlay_from_paths(
                sag_t1_path=sag_t1_path,
                sag_t2_path=sag_t2_path,
                ax_paths=ax_paths,
                out_path=dest / "overlay.png",
            )

        return result

    def predict_from_patient_dir(
        self,
        patient_dir: Path | str,
        patient_id: str | None = None,
        out_dir: Path | str | None = None,
    ) -> dict:
        """Auto-discover MRI slices inside a patient folder and run `predict_scan`."""
        p_dir = Path(patient_dir)
        if not p_dir.is_dir():
            raise FileNotFoundError(f"Patient directory not found: {p_dir.as_posix()}")

        pid = patient_id or p_dir.name

        def _find_one(patterns: list[str]) -> Path:
            for pat in patterns:
                matches = sorted(p_dir.rglob(pat))
                if matches:
                    return matches[0]
            raise FileNotFoundError(f"Could not locate file matching {patterns} in {p_dir}")

        sag_t1 = _find_one(["T1_TSE_SAG/*.png", "*T1*SAG*.png"])
        sag_t2 = _find_one(["T2_TSE_SAG/*.png", "*T2*SAG*.png"])
        ax_paths = {
            lvl: _find_one([f"T2_TSE_TRA/*{disc}.png", f"*TRA*{disc}.png", f"*{disc}.png"])
            for lvl, disc in _LEVEL_TO_DISC.items()
        }

        return self.predict_scan(
            patient_id=pid,
            sag_t1_path=sag_t1,
            sag_t2_path=sag_t2,
            ax_paths=ax_paths,
            out_dir=out_dir,
        )

    @torch.no_grad()
    def _save_overlay_from_paths(
        self,
        sag_t1_path: Path | str,
        sag_t2_path: Path | str,
        ax_paths: dict[str, Path | str],
        out_path: Path,
    ) -> None:
        """Render and save a 2x3 sagittal + 4-class axial segmentation overlay."""
        sag_t1 = (
            LumbarSpineStudyDataset._load_image(Path(sag_t1_path), self.cfg.sag_size)
            .unsqueeze(0)
            .to(self.device)
        )
        sag_t2 = (
            LumbarSpineStudyDataset._load_image(Path(sag_t2_path), self.cfg.sag_size)
            .unsqueeze(0)
            .to(self.device)
        )
        ax_imgs = (
            torch.stack(
                [
                    LumbarSpineStudyDataset._load_image(Path(ax_paths[lvl]), self.cfg.ax_size)
                    for lvl in LEVELS
                ],
                dim=0,
            )
            .unsqueeze(0)
            .to(self.device)
        )

        out = self.mtl_model({"sag_t1_img": sag_t1, "sag_t2_img": sag_t2, "ax_imgs": ax_imgs})
        sag_t2_masks = torch.sigmoid(out["sag_t2_logits"])[0].cpu().numpy()
        ax_masks = torch.sigmoid(out["ax_logits"])[0].cpu().numpy()
        ax_coords = out["ax_coords"][0].cpu().numpy()

        n_cols = max(len(CANONICAL_CLASSES), len(LEVELS))
        fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 8.5))

        sag_gray = sag_t2[0, 0].cpu().numpy()
        for c_idx, cls_name in enumerate(CANONICAL_CLASSES):
            ax = axes[0, c_idx]
            ax.imshow(sag_gray, cmap="gray")
            ax.imshow(sag_t2_masks[c_idx], cmap="jet", alpha=0.4, vmin=0, vmax=1)
            ax.set_title(f"Sag T2: {cls_name}")
            ax.axis("off")

        h_ax, w_ax = ax_imgs.shape[-2:]
        for l_idx, lvl in enumerate(LEVELS):
            ax = axes[1, l_idx]
            overlay_rgb = render_axial_multiclass_overlay(
                gray_img=ax_imgs[0, l_idx, 0].cpu().numpy(),
                region_probs=ax_masks[l_idx],
            )
            ax.imshow(overlay_rgb)
            for r_idx in range(len(AXIAL_CLASSES)):
                if (ax_masks[l_idx, r_idx] >= 0.50).any():
                    cy = ax_coords[l_idx, r_idx, 0] * h_ax
                    cx = ax_coords[l_idx, r_idx, 1] * w_ax
                    ax.scatter(
                        [cx],
                        [cy],
                        color=AXIAL_CLASS_COLORS[r_idx],
                        edgecolors="white",
                        s=55,
                        marker="o",
                        linewidths=1.2,
                    )
            ax.set_title(f"Axial {lvl} (4 Regions)")
            ax.axis("off")

        legend_patches = [
            mpatches.Patch(color=AXIAL_CLASS_COLORS[i], label=AXIAL_CLASSES[i])
            for i in range(len(AXIAL_CLASSES))
        ]
        fig.legend(
            handles=legend_patches,
            loc="lower center",
            ncol=len(AXIAL_CLASSES),
            framealpha=0.95,
            fontsize=10,
        )
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
