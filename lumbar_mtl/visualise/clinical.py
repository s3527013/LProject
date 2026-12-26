"""
Targeted Clinical Findings Visualization (`visualize_affected_findings`).

Renders a focused report card highlighting ONLY positive spinal levels and
their affected anatomical structures (`IVD` / `Thecal Sac`), while dimming
unaffected/normal levels.
"""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..config import AXIAL_CLASSES, CANONICAL_CLASSES, LEVELS
from ..dataset import LumbarSpineStudyDataset
from .common import AFFECTED_STRUCTURE_COLORS, PATHOLOGY_TO_STRUCTURES

@torch.no_grad()
def visualize_affected_findings(
    prod_pipeline,
    prod_result: dict,
    sag_t1_path: Path | str,
    sag_t2_path: Path | str,
    ax_paths: dict[str, Path | str],
    save_fig_path: Path | str | None = None,
) -> None:
    """Visualize ONLY the affected spinal levels, affected structures, and flagged sagittal regions."""
    findings = prod_result["findings"]
    pid = prod_result["patient_id"]
    variant_tag = findings.get("model_variant", getattr(prod_pipeline, "exp_name", "MONAI MTL"))
    cfg = prod_pipeline.cfg
    device = prod_pipeline.device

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
    ax_imgs = torch.stack(ax_tensors, dim=0).unsqueeze(0).to(device)

    out = prod_pipeline.mtl_model({
        "sag_t1_img": sag_t1,
        "sag_t2_img": sag_t2,
        "ax_imgs": ax_imgs,
    })
    sag_t2_masks = torch.sigmoid(out["sag_t2_logits"])[0].cpu().numpy()
    ax_masks = torch.sigmoid(out["ax_logits"])[0].cpu().numpy()

    affected_levels: dict[str, list[tuple[str, dict]]] = {}
    all_positive_targets: set[str] = set()

    for lvl in LEVELS:
        lvl_paths = findings["spinal_levels"][lvl]["pathologies"]
        pos_items = [(t, info) for t, info in lvl_paths.items() if info["status"] == "POSITIVE"]
        if pos_items:
            affected_levels[lvl] = pos_items
            for t, _ in pos_items:
                all_positive_targets.add(t)

    fig = plt.figure(figsize=(15, 9.5), facecolor="#111418")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.15], hspace=0.28, wspace=0.18)

    status_color = "#ff5252" if affected_levels else "#4caf50"
    fig.suptitle(
        f"Affected Regions Report — Patient {pid} [{variant_tag}] | Status: {findings['overall_screening_status']}",
        fontsize=14,
        fontweight="bold",
        color=status_color,
        y=0.97,
    )

    # Top-Left: Sagittal T2 Affected Pathology Region Overlay
    ax_sag = fig.add_subplot(gs[0, 0])
    sag_gray = sag_t2[0, 0].cpu().numpy()
    sag_rgb = np.repeat(sag_gray[..., None], 3, axis=-1)

    active_sag_classes: list[str] = []
    if "bulge" in all_positive_targets or "herniation" in all_positive_targets:
        active_sag_classes.append("LDB")
    if "lss" in all_positive_targets:
        active_sag_classes.append("SS")

    sag_palette = {"LDB": (1.0, 0.55, 0.0), "SS": (0.95, 0.15, 0.15)}
    sag_patches = []
    for cls_name in active_sag_classes:
        c_idx = CANONICAL_CLASSES.index(cls_name)
        m = sag_t2_masks[c_idx] >= 0.50
        col = sag_palette[cls_name]
        for ch in range(3):
            sag_rgb[..., ch] = np.where(m, 0.45 * sag_rgb[..., ch] + 0.55 * col[ch], sag_rgb[..., ch])
        sag_patches.append(mpatches.Patch(color=col, label=f"Sagittal {cls_name}"))

    ax_sag.imshow(np.clip(sag_rgb, 0.0, 1.0))
    ax_sag.set_title("Sagittal T2 — Flagged Pathology Regions Only", color="white", fontsize=11, fontweight="bold")
    ax_sag.axis("off")
    if sag_patches:
        ax_sag.legend(handles=sag_patches, loc="lower right", fontsize=8.5, framealpha=0.85)

    # Top-Right: Structured Affected Findings Card
    ax_txt = fig.add_subplot(gs[0, 1:])
    ax_txt.set_facecolor("#1a1f26")
    ax_txt.set_xticks([])
    ax_txt.set_yticks([])
    for spine in ax_txt.spines.values():
        spine.set_edgecolor("#30363d")

    lines = [
        f"DETECTED ABNORMALITIES ({variant_tag.upper()} — CALIBRATED POSITIVE CALLS)",
        "=" * 64,
        "",
    ]
    if not affected_levels:
        lines.append("No spinal levels exceeded calibrated pathology thresholds.")
    else:
        for lvl, pos_items in affected_levels.items():
            lvl_info = findings["spinal_levels"][lvl]
            lines.append(f"▶ SPINAL LEVEL {lvl}:")
            for target_name, p_info in pos_items:
                affected_structs = PATHOLOGY_TO_STRUCTURES.get(target_name, ())
                lines.append(
                    f"   • {target_name.upper()}: POSITIVE  "
                    f"(prob={p_info['probability']:.2f} vs thresh={p_info['threshold']:.2f}, "
                    f"confidence={p_info['confidence']})"
                )
                for st in affected_structs:
                    st_data = lvl_info["axial_structures"][st]
                    lines.append(
                        f"     └─ Affected Structure [{st}]: {st_data['anatomical_zone']} "
                        f"(y={st_data['y']:.2f}, x={st_data['x']:.2f})"
                    )
            lines.append("")

    lines.append("UNAFFECTED LEVELS: " + ", ".join(l for l in LEVELS if l not in affected_levels))
    lines.append("\nNote: Research screening output only — requires radiologist verification.")

    ax_txt.text(
        0.03,
        0.93,
        "\n".join(lines),
        transform=ax_txt.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
        color="#e6edf3",
    )

    # Bottom Row: Axial Views Highlighting ONLY Affected Structures
    h_ax, w_ax = ax_imgs.shape[-2:]
    for l_idx, lvl in enumerate(LEVELS):
        ax = fig.add_subplot(gs[1, l_idx])
        gray = ax_imgs[0, l_idx, 0].cpu().numpy()

        if lvl not in affected_levels:
            dimmed = np.repeat((gray * 0.45)[..., None], 3, axis=-1)
            ax.imshow(np.clip(dimmed, 0.0, 1.0))
            ax.set_title(f"{lvl} — NORMAL (No Affected Areas)", color="#8b949e", fontsize=11)
            ax.text(
                0.5,
                0.5,
                "UNAFFECTED",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="#8b949e",
                fontsize=12,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#111418", alpha=0.75, edgecolor="#30363d"),
            )
            ax.axis("off")
            continue

        rgb = np.repeat(gray[..., None], 3, axis=-1)
        pos_items = affected_levels[lvl]
        structs_to_show: list[str] = []
        for target_name, _ in pos_items:
            for st in PATHOLOGY_TO_STRUCTURES.get(target_name, ()):
                if st not in structs_to_show:
                    structs_to_show.append(st)

        lvl_patches = []
        for st in structs_to_show:
            r_idx = AXIAL_CLASSES.index(st)
            mask_bin = ax_masks[l_idx, r_idx] >= 0.50
            col = AFFECTED_STRUCTURE_COLORS.get(st, (1.0, 0.5, 0.0))

            for ch in range(3):
                rgb[..., ch] = np.where(mask_bin, 0.42 * rgb[..., ch] + 0.58 * col[ch], rgb[..., ch])

            st_coords = findings["spinal_levels"][lvl]["axial_structures"][st]
            cy, cx = st_coords["y"] * h_ax, st_coords["x"] * w_ax
            ax.scatter([cx], [cy], color="white", edgecolors="black", s=70, marker="X", linewidths=1.2, zorder=5)
            lvl_patches.append(mpatches.Patch(color=col, label=f"Affected: {st}"))

        ax.imshow(np.clip(rgb, 0.0, 1.0))
        flagged_names = ", ".join(t.upper() for t, _ in pos_items)
        ax.set_title(f"{lvl} — AFFECTED ({flagged_names})", color="#ff7b72", fontsize=11, fontweight="bold")
        ax.legend(handles=lvl_patches, loc="lower right", fontsize=8.5, framealpha=0.88)
        ax.axis("off")

    if save_fig_path is not None:
        out_p = Path(save_fig_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_p, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
        print(f"Saved affected-areas visualization to {out_p.as_posix()}")

    plt.show()
