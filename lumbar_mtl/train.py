"""
End-to-End Training, 9-Way Per-Level Threshold Calibration, Checkpointing, and Evaluation Runner.

Decouples training orchestration from `BaseLumbarMTLModel` subclasses so any
architecture (`ResidualUNetMTL`, `AttentionUNetMTL`, `HybridUNetMTL`, etc.)
can be trained identically via `result = train(model, cfg)` and compared per task.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from .config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS, TARGETS, TrainConfig
from .dataset import (
    LumbarSpineStudyDataset,
    LumbarSyncAugment,
    build_imbalance_sampler_and_weights,
    split_patients,
)
from .losses import LumbarSpineMTLLoss
from .metrics import evaluate
from .models import BaseLumbarMTLModel


@dataclass
class ExperimentResult:
    """Structured output returned by `train(model, cfg)` for cross-backend task analysis."""

    exp_name: str
    backend: str
    architecture: str
    model: BaseLumbarMTLModel
    model_info: dict[str, Any]
    test_metrics: dict[str, Any]
    val_tuned_metrics: dict[str, Any]
    thresholds: dict[str, dict[str, float]]
    history: list[dict[str, Any]] = field(default_factory=list)
    ckpt_path: str | None = None

    def to_task_row(self) -> dict[str, Any]:
        """Flatten held-out test metrics across all MTL tasks into a single comparable record."""
        m = self.test_metrics
        row: dict[str, Any] = {
            "exp_name": self.exp_name,
            "backend": self.backend,
            "architecture": self.architecture,
            "trainable_params": self.model_info.get("trainable_params"),
            # Task 1: Sagittal Segmentation
            "sag_macro_dice": m["sag_macro_dice"],
            # Task 2: Axial Segmentation
            "ax_macro_dice": m["ax_dice"],
            # Task 3: Spatial Centroid Localization
            "centroid_l2_error": m["coord_dist"],
            # Task 4: Cross-View Pathology Classification
            "pathology_macro_auroc": m["macro_auroc"],
            "pathology_macro_f1": m["macro_f1"],
            "pathology_acc": m["cls_acc"],
        }

        # Per-class sagittal Dice
        for cls_name in CANONICAL_CLASSES:
            slug = cls_name.lower().replace(" ", "_")
            row[f"sag_t1_dice_{slug}"] = m[f"sag_t1_dice_{slug}"]
            row[f"sag_t2_dice_{slug}"] = m[f"sag_t2_dice_{slug}"]

        # Per-class axial Dice
        for reg_name in AXIAL_CLASSES:
            slug = reg_name.lower().replace(" ", "_")
            row[f"ax_dice_{slug}"] = m[f"ax_dice_{slug}"]

        # Per-pathology AUROC & F1
        for t in TARGETS:
            row[f"auroc_{t}"] = m[f"auroc_{t}"]
            row[f"f1_{t}"] = m[f"f1_{t}"]

        return row


def _build_dataloaders(
    cfg: TrainConfig, device: torch.device
) -> tuple[DataLoader, DataLoader, DataLoader, torch.Tensor | None]:
    """Construct train, validation, and held-out test DataLoaders plus optional `pos_weight`."""
    use_imbalance = getattr(cfg, "use_imbalance_handling", True)

    train_ds_full = LumbarSpineStudyDataset(
        studies_json=cfg.studies_json,
        img_root=cfg.img_root,
        sag_mask_root=cfg.sag_mask_root,
        ax_mask_root=cfg.ax_mask_root,
        sag_size=cfg.sag_size,
        ax_size=cfg.ax_size,
        transform=LumbarSyncAugment(),
    )
    eval_ds_full = LumbarSpineStudyDataset(
        studies_json=cfg.studies_json,
        img_root=cfg.img_root,
        sag_mask_root=cfg.sag_mask_root,
        ax_mask_root=cfg.ax_mask_root,
        sag_size=cfg.sag_size,
        ax_size=cfg.ax_size,
        transform=None,
    )

    train_idx, val_idx, test_idx = split_patients(
        cfg.studies_json,
        train_frac=cfg.train_frac,
        val_frac=cfg.val_frac,
        seed=cfg.seed,
    )

    if use_imbalance:
        train_sampler, pos_weight = build_imbalance_sampler_and_weights(
            cfg.studies_json, train_idx, oversample_power=cfg.oversample_power
        )
        train_loader = DataLoader(
            Subset(train_ds_full, train_idx),
            batch_size=cfg.batch_size,
            sampler=train_sampler,
            num_workers=cfg.num_workers,
        )
        loss_pos_weight = pos_weight.to(device)
    else:
        print("Class-imbalance handling DISABLED (uniform shuffle + unweighted BCE).")
        train_loader = DataLoader(
            Subset(train_ds_full, train_idx),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
        )
        loss_pos_weight = None

    val_loader = DataLoader(
        Subset(eval_ds_full, val_idx),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    test_loader = DataLoader(
        Subset(eval_ds_full, test_idx),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    return train_loader, val_loader, test_loader, loss_pos_weight


def train(
    model: BaseLumbarMTLModel,
    cfg: TrainConfig | None = None,
) -> ExperimentResult:
    """Train, validate, tune 9 per-level thresholds, checkpoint, and evaluate any `BaseLumbarMTLModel`.

    Args:
        model: Instantiated `BaseLumbarMTLModel` subclass (e.g., `AttentionUNetMTL()`).
        cfg: Optional `TrainConfig` instance; defaults to `TrainConfig()`.

    Returns:
        `ExperimentResult` containing the best-checkpointed `model`, per-task test metrics,
        calibrated thresholds, and full training history.
    """
    cfg = cfg or TrainConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_imbalance = getattr(cfg, "use_imbalance_handling", True)
    backend = model.BACKEND_NAME
    arch_desc = model.architecture_description
    exp_name = getattr(cfg, "exp_name", None) or backend

    print(
        f"Training MONAI MTL [{exp_name}] ({arch_desc}) on: {device} "
        f"(use_imbalance_handling={use_imbalance})"
    )

    train_loader, val_loader, test_loader, loss_pos_weight = _build_dataloaders(
        cfg, device
    )
    model = model.to(device)

    criterion = LumbarSpineMTLLoss(
        pos_weight=loss_pos_weight,
        seg_weight=cfg.seg_weight,
        coord_weight=cfg.coord_weight,
        cls_weight=cfg.cls_weight,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_file = Path(cfg.ckpt_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    model_info = model.get_model_info()
    arch_config = {
        **model_info,
        "use_imbalance_handling": use_imbalance,
    }

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            batch_gpu = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(batch_gpu)
                loss, _ = criterion(outputs, batch_gpu)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= max(len(train_loader), 1)
        m, _ = evaluate(model, val_loader, criterion, device, tune_thresholds=False)

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(m["loss_total"]),
                "val_sag_macro_dice": float(m["sag_macro_dice"]),
                "val_ax_dice": float(m["ax_dice"]),
                "val_macro_auroc": float(m["macro_auroc"]),
                "val_macro_f1": float(m["macro_f1"]),
            }
        )

        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"Train: {train_loss:.4f} | Val: {m['loss_total']:.4f} | "
            f"SagDice: {m['sag_macro_dice']:.3f} | AxDice: {m['ax_dice']:.3f} | "
            f"AUROC: {m['macro_auroc']:.3f} | F1@0.5: {m['macro_f1']:.3f}"
        )

        if m["loss_total"] < best_val_loss:
            best_val_loss = m["loss_total"]
            torch.save(
                {
                    "epoch": epoch,
                    "exp_name": exp_name,
                    "arch_config": arch_config,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": m,
                    "use_imbalance_handling": use_imbalance,
                },
                ckpt_file,
            )

    # Save full epoch history sidecar JSON
    history_path = ckpt_file.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # 1. Reload best checkpoint and calibrate 9 per-(level, pathology) thresholds on val_loader
    best_ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    val_tuned_m, tuned_thresholds = evaluate(
        model, val_loader, criterion, device, tune_thresholds=True
    )

    print("\n=== Validation-Calibrated Per-Level F1 Thresholds (9 Cutoffs) ===")
    header = f"{'Level':<8} | " + " | ".join(f"{t:<12}" for t in TARGETS)
    print(header)
    print("-" * len(header))
    for lvl in LEVELS:
        row_str = " | ".join(f"{tuned_thresholds[lvl][t]:<12.2f}" for t in TARGETS)
        print(f"{lvl:<8} | {row_str}")
    print(f"Validation Macro F1 (post-calibration): {val_tuned_m['macro_f1']:.4f}")

    # 2. Evaluate on held-out test set using the 9 validation-calibrated thresholds
    test_m, _ = evaluate(
        model, test_loader, criterion, device, thresholds=tuned_thresholds
    )

    # Persist calibrated thresholds, validation metrics, test metrics, and history in checkpoint
    best_ckpt.update(
        {
            "exp_name": exp_name,
            "arch_config": arch_config,
            "best_thresholds": tuned_thresholds,
            "val_tuned_metrics": val_tuned_m,
            "test_metrics": test_m,
            "history": history,
        }
    )
    torch.save(best_ckpt, ckpt_file)

    print(f"\n=== Held-Out Test Results [{exp_name}] ({arch_desc}) ===")
    print(f"  Sagittal Macro Dice:       {test_m['sag_macro_dice']:.4f}")
    for cls_name in CANONICAL_CLASSES:
        slug = cls_name.lower().replace(" ", "_")
        print(
            f"    {cls_name:<12} -> T1 Dice: {test_m[f'sag_t1_dice_{slug}']:.4f} | "
            f"T2 Dice: {test_m[f'sag_t2_dice_{slug}']:.4f}"
        )

    print(f"  Axial Macro Dice:          {test_m['ax_dice']:.4f}")
    for reg_name in AXIAL_CLASSES:
        slug = reg_name.lower().replace(" ", "_")
        print(f"    {reg_name:<18} -> Dice: {test_m[f'ax_dice_{slug}']:.4f}")

    print(f"  Centroid Error (Norm L2):  {test_m['coord_dist']:.4f}")
    print(f"  Calibrated Accuracy:       {test_m['cls_acc']:.4f}")
    print(
        f"  Macro AUROC / Macro F1:    {test_m['macro_auroc']:.4f} / {test_m['macro_f1']:.4f}"
    )
    print("\n  Per-Pathology Breakdown (Using 9 Level-Specific Thresholds):")
    for t in TARGETS:
        lvl_ths = ", ".join(f"{lvl}={tuned_thresholds[lvl][t]:.2f}" for lvl in LEVELS)
        print(
            f"    {t:<12} -> AUROC: {test_m[f'auroc_{t}']:.4f} | "
            f"F1: {test_m[f'f1_{t}']:.4f}  [{lvl_ths}]"
        )

    return ExperimentResult(
        exp_name=exp_name,
        backend=backend,
        architecture=arch_desc,
        model=model,
        model_info=model_info,
        test_metrics=test_m,
        val_tuned_metrics=val_tuned_m,
        thresholds=tuned_thresholds,
        history=history,
        ckpt_path=str(ckpt_file),
    )


def summarize_task_winners(
    results: list[ExperimentResult],
) -> dict[str, dict[str, Any]]:
    """Identify which model backend achieved the best performance on each core task.

    Args:
        results: List of `ExperimentResult` objects returned by `train()`.

    Returns:
        Dictionary mapping each task metric to the winning `backend`, `value`, and `all_scores`.
    """
    task_objectives: dict[str, str] = {
        "sag_macro_dice": "max",
        "ax_macro_dice": "max",
        "centroid_l2_error": "min",
        "pathology_macro_auroc": "max",
        "pathology_macro_f1": "max",
        **{f"auroc_{t}": "max" for t in TARGETS},
        **{f"f1_{t}": "max" for t in TARGETS},
    }

    rows = [r.to_task_row() for r in results]
    summary: dict[str, dict[str, Any]] = {}

    for metric, direction in task_objectives.items():
        scores = {row["backend"]: row[metric] for row in rows if metric in row}
        if not scores:
            continue
        winner = (
            max(scores, key=scores.get)
            if direction == "max"
            else min(scores, key=scores.get)
        )
        summary[metric] = {
            "best_backend": winner,
            "best_value": scores[winner],
            "all_scores": scores,
        }

    return summary
