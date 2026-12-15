"""
Inference, Visualization, and Prediction Export Utilities.
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset

from .config import CANONICAL_CLASSES, LEVELS, TARGETS, TrainConfig
from .dataset import LumbarSpineStudyDataset
from .model import LumbarSpineMONAIMTLModel


def load_trained_model(
    ckpt_path: Path | str,
    cfg: TrainConfig | None = None,
    device: torch.device | None = None,
) -> tuple[LumbarSpineMONAIMTLModel, dict[str, float]]:
    """Instantiate `LumbarSpineMONAIMTLModel` and load checkpoint weights + thresholds.

    Returns:
        Tuple of `(model, best_thresholds)` where `best_thresholds` defaults to
        `0.50` per pathology if not present in the checkpoint.
    """
    cfg = cfg or TrainConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LumbarSpineMONAIMTLModel(channels=cfg.unet_channels).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    thresholds = ckpt.get("best_thresholds", {t: 0.50 for t in TARGETS})
    return model, thresholds


@torch.no_grad()
def predict_and_plot_patient(
    model: LumbarSpineMONAIMTLModel,
    dataset: LumbarSpineStudyDataset,
    idx: int = 0,
    thresholds: dict[str, float] | None = None,
    device: torch.device | None = None,
    save_fig_path: Path | str | None = None,
) -> dict:
    """Run inference on a single patient study and visualize predicted masks & positions."""
    device = device or next(model.parameters()).device
    thresholds = thresholds or {t: 0.50 for t in TARGETS}
    model.eval()

    sample = dataset[idx]
    batch = {
        k: v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else [v]
        for k, v in sample.items()
    }

    out = model(batch)
    probs = torch.sigmoid(out["pathology_logits"])[0].cpu()        # (3, 3)
    sag_t2_masks = torch.sigmoid(out["sag_t2_logits"])[0].cpu()    # (3, H, W)
    ax_masks = torch.sigmoid(out["ax_logits"])[0].cpu()            # (3, 1, H, W)
    ax_coords = out["ax_coords"][0].cpu()                          # (3, 2) -> (y, x)

    print(f"=== Patient {sample['patient_id']} Predictions ===")
    for l_idx, lvl in enumerate(LEVELS):
        pred_parts = []
        for t_i, t in enumerate(TARGETS):
            p = float(probs[l_idx, t_i])
            pred_bin = int(p >= thresholds.get(t, 0.50))
            gt_bin = int(sample["labels"][l_idx, t_i])
            pred_parts.append(f"{t}={p:.2f} [pred={pred_bin}, gt={gt_bin}]")
        y_norm, x_norm = ax_coords[l_idx].tolist()
        print(f"  {lvl} | pos=({y_norm:.2f}, {x_norm:.2f}) | {', '.join(pred_parts)}")

    n_cols = max(len(CANONICAL_CLASSES), len(LEVELS))
    fig, axes = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))
    sag_img = sample["sag_t2_img"][0].numpy()

    for c_idx, cls_name in enumerate(CANONICAL_CLASSES):
        ax = axes[0, c_idx]
        ax.imshow(sag_img, cmap="gray")
        ax.imshow(sag_t2_masks[c_idx].numpy(), cmap="jet", alpha=0.4, vmin=0, vmax=1)
        ax.set_title(f"Sag T2: {cls_name}")
        ax.axis("off")

    h_ax, w_ax = sample["ax_imgs"].shape[-2:]
    for l_idx, lvl in enumerate(LEVELS):
        ax = axes[1, l_idx]
        ax.imshow(sample["ax_imgs"][l_idx, 0].numpy(), cmap="gray")
        ax.imshow(ax_masks[l_idx, 0].numpy(), cmap="autumn", alpha=0.4, vmin=0, vmax=1)
        cy = ax_coords[l_idx, 0].item() * h_ax
        cx = ax_coords[l_idx, 1].item() * w_ax
        ax.scatter([cx], [cy], c="cyan", s=60, marker="x", linewidths=2, label="Pred Pos")
        ax.set_title(f"Axial {lvl}")
        ax.axis("off")

    plt.tight_layout()

    if save_fig_path is not None:
        out_fig = Path(save_fig_path)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_fig, dpi=150)
    plt.show()

    return {
        "patient_id": sample["patient_id"],
        "pathology_probs": probs.numpy(),
        "ax_coords": ax_coords.numpy(),
    }


@torch.no_grad()
def export_predictions(
    model: LumbarSpineMONAIMTLModel,
    dataset: Dataset,
    out_json: Path | str,
    out_csv: Path | str | None = None,
    thresholds: dict[str, float] | None = None,
    batch_size: int = 8,
    device: torch.device | None = None,
) -> list[dict]:
    """Run batch inference across a dataset and export probabilities + calibrated binary calls."""
    device = device or next(model.parameters()).device
    thresholds = thresholds or {t: 0.50 for t in TARGETS}
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    records: list[dict] = []

    for batch in loader:
        batch_gpu = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        out = model(batch_gpu)
        probs = torch.sigmoid(out["pathology_logits"]).cpu()
        ax_coords = out["ax_coords"].cpu()
        sag_coords = out["sag_region_coords"].cpu()

        for b_idx, pid in enumerate(batch["patient_id"]):
            rec = {
                "patient_id": pid,
                "sag_region_coords": {
                    cls_name: {
                        "y": round(float(sag_coords[b_idx, c_idx, 0]), 4),
                        "x": round(float(sag_coords[b_idx, c_idx, 1]), 4),
                    }
                    for c_idx, cls_name in enumerate(CANONICAL_CLASSES)
                },
                "levels": {},
            }
            for l_idx, lvl in enumerate(LEVELS):
                lvl_probs = {
                    t: round(float(probs[b_idx, l_idx, t_idx]), 4)
                    for t_idx, t in enumerate(TARGETS)
                }
                lvl_preds = {
                    t: int(lvl_probs[t] >= thresholds.get(t, 0.50))
                    for t in TARGETS
                }
                rec["levels"][lvl] = {
                    "pred_pos": {
                        "y": round(float(ax_coords[b_idx, l_idx, 0]), 4),
                        "x": round(float(ax_coords[b_idx, l_idx, 1]), 4),
                    },
                    "probs": lvl_probs,
                    "preds": lvl_preds,
                }
            records.append(rec)

    json_path = Path(out_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(records, indent=2))
    print(f"Wrote {len(records)} patient predictions to {json_path.as_posix()}")

    if out_csv is not None:
        csv_path = Path(out_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        prob_cols = [f"{t}_prob" for t in TARGETS]
        pred_cols = [f"{t}_pred" for t in TARGETS]
        fieldnames = ["patient_id", "disc_level", "pred_y", "pred_x", *prob_cols, *pred_cols]

        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                for lvl, info in rec["levels"].items():
                    writer.writerow({
                        "patient_id": rec["patient_id"],
                        "disc_level": lvl,
                        "pred_y": info["pred_pos"]["y"],
                        "pred_x": info["pred_pos"]["x"],
                        **{f"{t}_prob": info["probs"][t] for t in TARGETS},
                        **{f"{t}_pred": info["preds"][t] for t in TARGETS},
                    })
        print(f"Wrote flattened CSV predictions to {csv_path.as_posix()}")

    return records
