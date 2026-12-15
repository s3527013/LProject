# %%
import re
from pathlib import Path

import polars as pl

import copy
import matplotlib.pyplot as plt
import numpy as np
import torch


from lumbar_mtl import (
    CANONICAL_CLASSES,
    LEVELS,
    TARGETS,
    LumbarSpineStudyDataset,
    LumbarSyncAugment,
    TrainConfig,
    audit_missing_sagittal_masks,
    build_studies_json,
    export_predictions,
    predict_and_plot_patient,
    scan_sagittal_masks,
    train_monai_mtl,
    LlamaCppReporter,
    predict_and_explain_unseen_scan,
    load_trained_model,
    LumbarProductionPipeline
)
from process import extract_from_manifest
from llm_download import ensure_local_model

ROOT_PATH = Path(".")
PATIENT_RE = re.compile(r"^\d{4}$")

MRI_ROOT = ROOT_PATH / "01_MRI_Data"
SLICE_MAP_CSV = ROOT_PATH / "data" / "data_labels" / "SlicesNumbers.csv"
SOURCE_LABELS_CSV = ROOT_PATH / "data" / "data_labels" / "labels.csv"
EXTRACTION_ROOT = ROOT_PATH / "data" / "prepared" / "mri"
EXTRACTION_MANIFEST = EXTRACTION_ROOT / "manifest.csv"
VALID_SAMPLES_CSV = ROOT_PATH / "data" / "data_labels" / "valid_samples_manifest.csv"

AX_MASK_ROOT = ROOT_PATH / "ax_mask"
MASK_MANIFEST_CSV = ROOT_PATH / "data" / "mask_manifest.csv"

SAG_MASK_ROOT = ROOT_PATH / "sag_masks"
SAG_MISSING_CSV = ROOT_PATH / "data" / "missing_sag_masks.csv"

STUDIES_JSON = ROOT_PATH / "data" / "studies.json"

RUN_DICOM_EXTRACTION = True  # set False after first successful run
# %%

def visualize_augmentation_alignment(
    dataset: LumbarSpineStudyDataset,
    idx: int = 0,
    seed: int = 42,
) -> None:
    """Plot original vs. augmented sagittal and axial images with mask overlays."""
    # Fetch clean sample without transform
    orig_transform = dataset.transform
    dataset.transform = None
    clean_sample = dataset[idx]
    dataset.transform = orig_transform

    # Apply synchronized augmentation on a deep copy
    torch.manual_seed(seed)
    augmenter = LumbarSyncAugment(p_intensity=1.0, p_flip_ax=1.0)  # Force transforms to inspect clearly
    aug_sample = augmenter(copy.deepcopy(clean_sample))

    # Color map per sagittal class (LDB=Red, Normal IVD=Green, SS=Blue)
    cls_colors = [(1.0, 0.2, 0.2), (0.2, 0.9, 0.2), (0.2, 0.6, 1.0)]

    def _overlay_sag_masks(img: torch.Tensor, masks: torch.Tensor, has_mask: torch.Tensor) -> np.ndarray:
        rgb = np.repeat(img[0].numpy()[..., None], 3, axis=-1)
        for c_i in range(len(CANONICAL_CLASSES)):
            if has_mask[c_i]:
                m = masks[c_i].numpy() > 0.5
                for ch in range(3):
                    rgb[..., ch] = np.where(m, 0.55 * rgb[..., ch] + 0.45 * cls_colors[c_i][ch], rgb[..., ch])
        return np.clip(rgb, 0.0, 1.0)

    def _overlay_ax_mask(img: torch.Tensor, mask: torch.Tensor, has_mask: bool) -> np.ndarray:
        rgb = np.repeat(img[0].numpy()[..., None], 3, axis=-1)
        if has_mask:
            m = mask[0].numpy() > 0.5
            # Cyan tint on axial region mask
            rgb[..., 1] = np.where(m, 0.55 * rgb[..., 1] + 0.45 * 0.9, rgb[..., 1])
            rgb[..., 2] = np.where(m, 0.55 * rgb[..., 2] + 0.45 * 1.0, rgb[..., 2])
        return np.clip(rgb, 0.0, 1.0)

    # 2 rows (Original vs Augmented) x 5 columns (Sag T1, Sag T2, Ax L3-L4, Ax L4-L5, Ax L5-S1)
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    pid = clean_sample["patient_id"]
    fig.suptitle(
        f"Patient {pid} ﷿﷿﷿ Original (Top) vs. Synchronized Augmentation (Bottom)\n"
        f"Sagittal Overlays: LDB=Red, Normal IVD=Green, SS=Blue | Axial Overlay: Cyan",
        fontsize=12,
    )

    for row_idx, (title_prefix, samp) in enumerate([("Orig", clean_sample), ("Aug", aug_sample)]):
        # Col 0: Sagittal T1 + Masks
        axes[row_idx, 0].imshow(
            _overlay_sag_masks(samp["sag_t1_img"], samp["sag_t1_mask"], samp["sag_t1_has_mask"])
        )
        axes[row_idx, 0].set_title(f"{title_prefix}: Sag T1")
        axes[row_idx, 0].axis("off")

        # Col 1: Sagittal T2 + Masks
        axes[row_idx, 1].imshow(
            _overlay_sag_masks(samp["sag_t2_img"], samp["sag_t2_mask"], samp["sag_t2_has_mask"])
        )
        axes[row_idx, 1].set_title(f"{title_prefix}: Sag T2")
        axes[row_idx, 1].axis("off")

        # Cols 2-4: Axial Levels L3-L4, L4-L5, L5-S1 + Masks
        for l_idx, lvl in enumerate(LEVELS):
            axes[row_idx, 2 + l_idx].imshow(
                _overlay_ax_mask(
                    samp["ax_imgs"][l_idx],
                    samp["ax_masks"][l_idx],
                    bool(samp["ax_has_mask"][l_idx]),
                )
            )
            axes[row_idx, 2 + l_idx].set_title(f"{title_prefix}: Axial {lvl}")
            axes[row_idx, 2 + l_idx].axis("off")

    plt.tight_layout()
    plt.show()

# Run visualization on patient index 0
ds_check = LumbarSpineStudyDataset(STUDIES_JSON, EXTRACTION_ROOT, SAG_MASK_ROOT, AX_MASK_ROOT)
visualize_augmentation_alignment(ds_check, idx=0, seed=42)

# %%


# 1. Audit sagittal masks (LDB, Normal IVD, SS only) & compile studies.json
sag_all = scan_sagittal_masks(SAG_MASK_ROOT)
sag_primary = sag_all.filter(pl.col("variant").is_null())
audit_missing_sagittal_masks(sag_primary, EXTRACTION_MANIFEST, SAG_MISSING_CSV)
build_studies_json(
    EXTRACTION_MANIFEST,
    SOURCE_LABELS_CSV,
    MASK_MANIFEST_CSV,
    sag_primary,
    STUDIES_JSON,
)

# 2. Train MONAI 2D U-Net Multi-Task Model
cfg = TrainConfig(
    studies_json=STUDIES_JSON,
    img_root=EXTRACTION_ROOT,
    sag_mask_root=SAG_MASK_ROOT,
    ax_mask_root=AX_MASK_ROOT,
    ckpt_path=ROOT_PATH / "checkpoints" / "lumbar_monai_mtl_best.pt",
    epochs=30,
    batch_size=8,
)
model = train_monai_mtl(cfg)

# 3. Visualize single patient & export predictions
eval_ds = LumbarSpineStudyDataset(STUDIES_JSON, EXTRACTION_ROOT, SAG_MASK_ROOT, AX_MASK_ROOT)
predict_and_plot_patient(model, eval_ds, idx=0)
export_predictions(
    model,
    eval_ds,
    out_json=ROOT_PATH / "data" / "predictions.json",
    out_csv=ROOT_PATH / "data" / "predictions.csv",
)

# %%
from pathlib import Path
from lumbar_mtl.prepare import _SAG_FNAME_RE

unmatched = [
    p.relative_to(SAG_MASK_ROOT).as_posix()
    for p in SAG_MASK_ROOT.rglob("Sagittal_*_mask.png")
    if not _SAG_FNAME_RE.match(p.name)
]

print(f"Found {len(unmatched)} unmatched files:")
for f in sorted(unmatched):
    print(" ", f)

# %%
import polars as pl

x1_pids = ["0192", "0245", "0272", "0290", "0368", "0468", "0472", "0525"]
manifest = pl.read_csv(EXTRACTION_MANIFEST, infer_schema=False).with_columns(
    pl.col("patient_id").cast(pl.String).str.zfill(4)
)
print(
    manifest.filter(
        pl.col("patient_id").is_in(x1_pids) & pl.col("canonical_series").str.contains("_SAG")
    ).select("patient_id", "canonical_series", "filename")
)

# %%
### Usage on Your Held-Out Test Split
from torch.utils.data import Subset
from lumbar_mtl import LumbarSpineStudyDataset, split_patients,load_trained_model, plot_test_diagnostics

# 1. Load best checkpoint and validation-calibrated thresholds
model, best_thresholds = load_trained_model(ROOT_PATH / "checkpoints" / "lumbar_monai_mtl_best.pt")

# 2. Reconstruct the exact patient-disjoint held-out test subset
full_ds = LumbarSpineStudyDataset(STUDIES_JSON, EXTRACTION_ROOT, SAG_MASK_ROOT, AX_MASK_ROOT)
_, _, test_idx = split_patients(STUDIES_JSON, seed=42)
test_ds = Subset(full_ds, test_idx)

# 3. Render & save the 3x3 Confusion Matrix, ROC, and Precision-Recall diagnostic grid
diag_summary = plot_test_diagnostics(
    model,
    test_ds,
    thresholds=best_thresholds,
    save_fig_path=ROOT_PATH / "data" / "test_diagnostics.png",
)
print(diag_summary)
# %%
import torch
from torch.utils.data import DataLoader, Subset

from llm_download import ensure_local_model
from lumbar_mtl import (
    LumbarSpineMTLLoss,
    LumbarSpineStudyDataset,
    evaluate,
    split_patients,
)
from lumbar_mtl.infer import load_trained_model, plot_test_diagnostics
from lumbar_mtl.llm_reporter import LlamaCppReporter, predict_and_explain_unseen_scan

# 0. Ensure local GGUF model is downloaded and load trained MONAI MTL checkpoint
LOCAL_LLM_PATH = ensure_local_model()
mtl_model, best_thresholds = load_trained_model(
    ROOT_PATH / "checkpoints" / "lumbar_monai_mtl_best.pt"
)
device = next(mtl_model.parameters()).device

# 1. Reconstruct held-out test split and gather test_m + diag_summary
full_ds = LumbarSpineStudyDataset(STUDIES_JSON, EXTRACTION_ROOT, SAG_MASK_ROOT, AX_MASK_ROOT)
_, _, test_idx = split_patients(STUDIES_JSON, seed=42)
test_ds = Subset(full_ds, test_idx)
test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)

test_m = evaluate(
    mtl_model,
    test_loader,
    LumbarSpineMTLLoss().to(device),
    device,
    thresholds=best_thresholds,
)
diag_summary = plot_test_diagnostics(
    mtl_model,
    test_ds,
    thresholds=best_thresholds,
    save_fig_path=ROOT_PATH / "data" / "test_diagnostics.png",
)

# 2. Load your local GGUF LLM once into memory
reporter = LlamaCppReporter(
    gguf_path=LOCAL_LLM_PATH,
    n_ctx=4096,
    n_gpu_layers=-1,  # Offload all layers to GPU
)

# 3. Use Case 1: Generate human-readable audit of the training/test pipeline
audit_report = reporter.generate_pipeline_audit(test_m, diag_summary)
print("=== PIPELINE AUDIT REPORT ===")
print(audit_report)

# 4. Use Case 2: Production inference + plain-English findings on an unseen patient scan
pred_json, patient_report = predict_and_explain_unseen_scan(
    mtl_model=mtl_model,
    reporter=reporter,
    patient_id="UNSEEN_0999",
    sag_t1_path=EXTRACTION_ROOT / "T1_TSE_SAG" / "0001_SC.png",
    sag_t2_path=EXTRACTION_ROOT / "T2_TSE_SAG" / "0001_SC.png",
    ax_paths={
        "L3-L4": EXTRACTION_ROOT / "T2_TSE_TRA" / "0001_D3.png",
        "L4-L5": EXTRACTION_ROOT / "T2_TSE_TRA" / "0001_D4.png",
        "L5-S1": EXTRACTION_ROOT / "T2_TSE_TRA" / "0001_D5.png",
    },
    thresholds=best_thresholds,
)
print("\n=== UNSEEN SCAN FINDINGS ===")
print(patient_report)

# %%
# 1. Initialize once when your service/app starts
pipeline = LumbarProductionPipeline(
    mtl_ckpt_path=ROOT_PATH / "checkpoints" / "lumbar_monai_mtl_best.pt",
    gguf_path=ensure_local_model(),
    n_gpu_layers=-1,
)

# 2. Run on a brand-new patient scan (saves report.txt, findings.json, and overlay.png)
result = pipeline.predict_scan(
    patient_id="NEW_PATIENT_1042",
    sag_t1_path="path/to/unseen/T1_SAG.png",
    sag_t2_path="path/to/unseen/T2_SAG.png",
    ax_paths={
        "L3-L4": "path/to/unseen/AX_D3.png",
        "L4-L5": "path/to/unseen/AX_D4.png",
        "L5-S1": "path/to/unseen/AX_D5.png",
    },
    out_dir=ROOT_PATH / "outputs" / "NEW_PATIENT_1042",
)

# 3. Display plain-English report to the user
print(result["report"])