Lumbar Spine Multi-View MRI Dataset Pipeline

A data curation, auditing, and PyTorch dataset pipeline for multi-view lumbar spine MRI analysis. This workflow validates sagittal and axial segmentation masks, aligns multi-sequence MRI scans (T1_TSE_SAG, T2_TSE_SAG, T2_TSE_TRA) with clinical pathology labels across levels L3-L4, L4-L5, and L5-S1, and compiles a unified studies.json dataset ready for PyTorch training.
Research software only. This pipeline and dataset representation are intended for machine learning research and are not clinically validated for diagnostic or treatment decisions.

Pipeline Overview

The current workflow executes in three stages:
1. Sagittal Mask Inventory & Completeness Audit
	• Recursively scans mask directories for Sagittal_<patient_id>_<T1|T2>[_<variant>]_mask.png.
	• Normalizes parent directory names into four canonical classes: LDB (Lumbar Disc Bulge), Normal IVD, SS (Spinal Stenosis), and TDB.
	• Separates primary annotations from suffixed variants (e.g., _v2, _1).
	• Cross-joins discovered primary masks against the expected patient/sequence cohort to identify missing (patient_id, sequence, class) cells and exports a missing-mask audit report (sag_missing.csv).
2. Multi-View Study Consolidation (studies.json)
	• Merges extracted image manifests, axial mask manifests, sagittal mask inventories, and clinical ground-truth CSV labels.
	• Normalizes disc identifiers (D3, D4, D5) to anatomical spinal levels (L3-L4, L4-L5, L5-S1) and binarizes clinical targets (herniation, lss, bulge).
	• Enforces strict cohort completeness: retains only patients with complete axial imaging and ground-truth labels across all three target spinal levels, outputting a structured studies.json.
3. PyTorch Dataset Representation (LumbarSpineStudyDataset)
	• Loads studies.json into fixed-shape PyTorch tensors suitable for standard DataLoader batching.
	• Stacks 4-channel sagittal masks (LDB, Normal IVD, SS, TDB) for both T1 and T2 sequences, alongside 3-level axial images and masks.
	• Generates boolean availability flags (sag_t1_has_mask, sag_t2_has_mask, ax_has_mask) so training loops can safely mask out missing annotations without penalizing model predictions.

Data Schema (studies.json)

Each entry in studies.json represents one complete patient study:
json
{
  "patient_id": "0001",
  "sag_img": "T2_TSE_SAG/0001_SC.png",
  "sag_imgs": [
    "T2_TSE_SAG/0001_SC.png",
    "T1_TSE_SAG/0001_SC.png"
  ],
  "sag_masks_by_seq": {
    "T1_TSE_SAG": {
      "LDB": "Lumbar Disc Bulge (LDB)/Sagittal_0001_T1_mask.png",
      "Normal IVD": "Normal IVD/Sagittal_0001_T1_mask.png",
      "SS": "Spinal Stenosis (SS)/Sagittal_0001_T1_mask.png"
    },
    "T2_TSE_SAG": {
      "LDB": "Lumbar Disc Bulge (LDB)/Sagittal_0001_T2_mask.png",
      "Normal IVD": "Normal IVD/Sagittal_0001_T2_mask.png",
      "SS": "Spinal Stenosis (SS)/Sagittal_0001_T2_mask.png"
    }
  },
  "ax_by_level": {
    "L3-L4": { "img": "T2_TSE_TRA/0001_D3.png", "mask": "L1_0001_D3.png" },
    "L4-L5": { "img": "T2_TSE_TRA/0001_D4.png", "mask": "L1_0001_D4.png" },
    "L5-S1": { "img": "T2_TSE_TRA/0001_D5.png", "mask": "L1_0001_D5.png" }
  },
  "labels": {
    "L3-L4": { "herniation": 0.0, "lss": 0.0, "bulge": 0.0 },
    "L4-L5": { "herniation": 0.0, "lss": 0.0, "bulge": 1.0 },
    "L5-S1": { "herniation": 0.0, "lss": 0.0, "bulge": 0.0 }
  }
}
Use code with caution.

PyTorch Dataset Tensor Outputs

LumbarSpineStudyDataset returns a dictionary per patient with the following tensor shapes (given sag_size=(H_sag, W_sag) and ax_size=(H_ax, W_ax)):

Key	Shape	Dtype	Description
patient_id
	str	str	Zero-padded 4-digit patient identifier
sag_t1_img
	(1, H_sag, W_sag)	float32	Normalized grayscale mid-sagittal T1 slice [0, 1]
sag_t2_img
	(1, H_sag, W_sag)	float32	Normalized grayscale mid-sagittal T2 slice [0, 1]
sag_t1_mask
	(4, H_sag, W_sag)	float32	Binary masks ordered as (LDB, Normal IVD, SS, TDB)
sag_t2_mask
	(4, H_sag, W_sag)	float32	Binary masks ordered as (LDB, Normal IVD, SS, TDB)
sag_t1_has_mask
	(4,)	bool	Indicates whether each T1 sagittal class mask exists
sag_t2_has_mask
	(4,)	bool	Indicates whether each T2 sagittal class mask exists
ax_imgs
	(3, 1, H_ax, W_ax)	float32	Axial T2 slices ordered as (L3-L4, L4-L5, L5-S1)
ax_masks
	(3, 1, H_ax, W_ax)	float32	Binary axial segmentation masks per spinal level
ax_has_mask
	(3,)	bool	Indicates whether each axial level mask exists
labels
	(3, 3)	float32	Binary targets [L3-L4, L4-L5, L5-S1] × [herniation, lss, bulge]


Usage

python
from torch.utils.data import DataLoader

# 1. Audit sagittal masks and build studies.json via the notebook pipeline
#    -> Produces sag_missing.csv and studies.json

# 2. Load compiled studies into PyTorch
dataset = LumbarSpineStudyDataset(
    studies_json="data/studies.json",
    img_root="data/prepared/mri",
    sag_mask_root="data/masks/sagittal",
    ax_mask_root="data/masks/axial",
    sag_size=(256, 256),
    ax_size=(256, 256),
)

loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=4)
batch = next(iter(loader))
Use code with caution.

Next Steps

• Patient-Disjoint Splitting: Partition studies.json into train/validation/test splits grouped strictly by patient_id.
• Spatial Augmentations: Add synchronized transforms (flips, affine rotations, intensity jitter) applied jointly across images and segmentation masks.
• Model & Loss Integration: Connect LumbarSpineStudyDataset to a multi-view 2D segmentation + multi-label classification model using *_has_mask tensors to mask missing segmentation targets during loss calculation.