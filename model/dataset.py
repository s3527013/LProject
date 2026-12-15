import json
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

LEVELS = ("L3-L4", "L4-L5", "L5-S1")
TARGETS = ("herniation", "lss", "bulge")
CANONICAL_CLASSES = ("LDB", "Normal IVD", "SS", "TDB")
SAG_SEQUENCES = ("T1_TSE_SAG", "T2_TSE_SAG")


class LumbarSpineStudyDataset(Dataset):
    """PyTorch Dataset for multi-view lumbar spine MRI studies.

    Loads:
        - Sagittal MRI scans (T1 & T2) and stacked 4-channel binary segmentation masks.
        - Axial MRI scans and segmentation masks across L3-L4, L4-L5, and L5-S1.
        - Multi-label clinical targets (herniation, lss, bulge) per spinal level.
        - Boolean availability masks for both sagittal and axial segmentations.
    """

    def __init__(
        self,
        studies_json: Path | str,
        img_root: Path | str,
        sag_mask_root: Path | str,
        ax_mask_root: Path | str,
        sag_size: tuple[int, int] = (256, 256),
        ax_size: tuple[int, int] = (256, 256),
        transform: Callable[[dict], dict] | None = None,
    ) -> None:
        """Initialize the dataset.

        Args:
            studies_json: Path to the compiled `studies.json` file.
            img_root: Base directory containing `T1_TSE_SAG/`, `T2_TSE_SAG/`, and `T2_TSE_TRA/`.
            sag_mask_root: Root directory containing the sagittal class mask folders.
            ax_mask_root: Directory containing the axial mask PNGs (e.g., `L1_0001_D3.png`).
            sag_size: Target `(height, width)` to resize sagittal images and masks.
            ax_size: Target `(height, width)` to resize axial images and masks.
            transform: Optional callable taking and returning the sample dictionary
                (useful for synchronized spatial augmentations).
        """
        self.studies = json.loads(Path(studies_json).read_text())
        self.img_root = Path(img_root)
        self.sag_mask_root = Path(sag_mask_root)
        self.ax_mask_root = Path(ax_mask_root)
        self.sag_size = sag_size  # (H, W)
        self.ax_size = ax_size    # (H, W)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.studies)

    @staticmethod
    def _load_image(path: Path, size: tuple[int, int]) -> torch.Tensor:
        """Load a grayscale image, resize bilinearly, and normalize to [0, 1]."""
        with Image.open(path) as img:
            img = img.convert("L").resize((size[1], size[0]), Image.Resampling.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)  # Shape: (1, H, W)

    @staticmethod
    def _load_mask(path: Path, size: tuple[int, int]) -> torch.Tensor:
        """Load a binary segmentation mask using nearest-neighbor resizing."""
        with Image.open(path) as img:
            img = img.convert("L").resize((size[1], size[0]), Image.Resampling.NEAREST)
            arr = (np.asarray(img, dtype=np.float32) > 0).astype(np.float32)
        return torch.from_numpy(arr)  # Shape: (H, W)

    def _get_sag_seq_path(self, study: dict, seq: str) -> Path:
        """Resolve the sagittal image path for a specific sequence (T1_TSE_SAG or T2_TSE_SAG)."""
        for rel_path in study["sag_imgs"]:
            if rel_path.startswith(seq):
                return self.img_root / rel_path
        raise FileNotFoundError(f"Sequence {seq} not found for patient {study['patient_id']}")

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        study = self.studies[idx]
        pid = study["patient_id"]

        # --- 1. Sagittal Images & Multi-Class Masks (T1 & T2) ---
        sag_imgs = {}
        sag_masks = {}
        sag_has_mask = {}

        for seq in SAG_SEQUENCES:
            # Image tensor: (1, H_sag, W_sag)
            sag_imgs[seq] = self._load_image(self._get_sag_seq_path(study, seq), self.sag_size)

            # Stack 4 canonical classes into (4, H_sag, W_sag); zero-fill missing classes
            seq_mask_dict = study["sag_masks_by_seq"].get(seq, {})
            class_channels = []
            present_flags = []

            for cls_name in CANONICAL_CLASSES:
                rel_mask = seq_mask_dict.get(cls_name)
                if rel_mask is not None:
                    mask_tensor = self._load_mask(self.sag_mask_root / rel_mask, self.sag_size)
                    present_flags.append(True)
                else:
                    mask_tensor = torch.zeros(self.sag_size, dtype=torch.float32)
                    present_flags.append(False)
                class_channels.append(mask_tensor)

            sag_masks[seq] = torch.stack(class_channels, dim=0)           # (4, H_sag, W_sag)
            sag_has_mask[seq] = torch.tensor(present_flags, dtype=torch.bool)  # (4,)

        # --- 2. Axial Images & Masks Across Levels (L3-L4, L4-L5, L5-S1) ---
        ax_img_list = []
        ax_mask_list = []
        ax_has_mask_list = []

        for lvl in LEVELS:
            lvl_info = study["ax_by_level"][lvl]
            ax_img_list.append(self._load_image(self.img_root / lvl_info["img"], self.ax_size))

            if lvl_info["mask"] is not None:
                ax_mask_list.append(
                    self._load_mask(self.ax_mask_root / lvl_info["mask"], self.ax_size)
                )
                ax_has_mask_list.append(True)
            else:
                ax_mask_list.append(torch.zeros(self.ax_size, dtype=torch.float32))
                ax_has_mask_list.append(False)

        ax_imgs = torch.stack(ax_img_list, dim=0)                      # (3, 1, H_ax, W_ax)
        ax_masks = torch.stack(ax_mask_list, dim=0).unsqueeze(1)       # (3, 1, H_ax, W_ax)
        ax_has_mask = torch.tensor(ax_has_mask_list, dtype=torch.bool) # (3,)

        # --- 3. Clinical Pathology Labels ---
        # Shape: (3 levels, 3 targets) -> [L3-L4..L5-S1] x [herniation, lss, bulge]
        labels = torch.tensor(
            [[study["labels"][lvl][t] for t in TARGETS] for lvl in LEVELS],
            dtype=torch.float32,
        )

        sample = {
            "patient_id": pid,
            "sag_t1_img": sag_imgs["T1_TSE_SAG"],         # (1, H_sag, W_sag)
            "sag_t2_img": sag_imgs["T2_TSE_SAG"],         # (1, H_sag, W_sag)
            "sag_t1_mask": sag_masks["T1_TSE_SAG"],       # (4, H_sag, W_sag)
            "sag_t2_mask": sag_masks["T2_TSE_SAG"],       # (4, H_sag, W_sag)
            "sag_t1_has_mask": sag_has_mask["T1_TSE_SAG"], # (4,)
            "sag_t2_has_mask": sag_has_mask["T2_TSE_SAG"], # (4,)
            "ax_imgs": ax_imgs,                           # (3, 1, H_ax, W_ax)
            "ax_masks": ax_masks,                         # (3, 1, H_ax, W_ax)
            "ax_has_mask": ax_has_mask,                   # (3,)
            "labels": labels,                             # (3, 3)
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
