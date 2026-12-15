"""
Multi-View Lumbar Spine Dataset, Synchronized Augmentations, and Splitting Utilities.

Provides:
    - `LumbarSpineStudyDataset`: Loads sagittal (T1/T2) and axial (L3-L4 to L5-S1)
      MRI slices, segmentation masks, availability flags, and pathology labels.
    - `LumbarSyncAugment`: Applies geometrically synchronized spatial and intensity
      augmentations across paired images and masks.
    - `split_patients`: Partitions study indices into patient-disjoint train/val/test sets.
    - `build_imbalance_sampler_and_weights`: Computes class-imbalance `pos_weight`
      tensors and minority-oversampling `WeightedRandomSampler` instances.
"""

import json
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
import torchvision.transforms.functional as TF

from .config import CANONICAL_CLASSES, LEVELS, SAG_SEQUENCES, TARGETS


class LumbarSpineStudyDataset(Dataset):
    """PyTorch Dataset for multi-view lumbar spine MRI studies.

    Loads fixed-shape tensors for sagittal T1/T2 views, 4-channel sagittal masks,
    3-level axial views, axial masks, boolean mask-availability indicators, and
    multi-label clinical targets.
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
        """Initialize the multi-view dataset from a compiled `studies.json` manifest.

        Args:
            studies_json: Path to the JSON file containing patient study records.
            img_root: Root directory containing MRI sequence subfolders.
            sag_mask_root: Root directory containing sagittal class mask subfolders.
            ax_mask_root: Directory containing axial segmentation mask PNGs.
            sag_size: Target `(height, width)` for sagittal images and masks.
            ax_size: Target `(height, width)` for axial images and masks.
            transform: Optional callable accepting and returning a sample dictionary.
        """
        self.studies = json.loads(Path(studies_json).read_text())
        self.img_root = Path(img_root)
        self.sag_mask_root = Path(sag_mask_root)
        self.ax_mask_root = Path(ax_mask_root)
        self.sag_size = sag_size
        self.ax_size = ax_size
        self.transform = transform

    def __len__(self) -> int:
        """Return total number of patient studies in the dataset."""
        return len(self.studies)

    @staticmethod
    def _load_image(path: Path, size: tuple[int, int]) -> torch.Tensor:
        """Load a grayscale image, resize bilinearly, and normalize to `[0.0, 1.0]`.

        Args:
            path: Filesystem path to the image file.
            size: Target `(height, width)` tuple.

        Returns:
            Float tensor of shape `(1, H, W)`.
        """
        with Image.open(path) as img:
            # PIL resize expects (width, height)
            img = img.convert("L").resize((size[1], size[0]), Image.Resampling.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)

    @staticmethod
    def _load_mask(path: Path, size: tuple[int, int]) -> torch.Tensor:
        """Load a binary segmentation mask using nearest-neighbor interpolation.

        Args:
            path: Filesystem path to the mask PNG.
            size: Target `(height, width)` tuple.

        Returns:
            Binary float tensor (`0.0` or `1.0`) of shape `(H, W)`.
        """
        with Image.open(path) as img:
            img = img.convert("L").resize((size[1], size[0]), Image.Resampling.NEAREST)
            arr = (np.asarray(img, dtype=np.float32) > 0).astype(np.float32)
        return torch.from_numpy(arr)

    def _get_sag_seq_path(self, study: dict, seq: str) -> Path:
        """Resolve the relative image path for a specific sagittal sequence.

        Args:
            study: Single patient dictionary from `studies.json`.
            seq: Target sequence prefix (`"T1_TSE_SAG"` or `"T2_TSE_SAG"`).

        Returns:
            Full `Path` to the sagittal image file.

        Raises:
            FileNotFoundError: If the requested sequence is missing from `sag_imgs`.
        """
        for rel_path in study["sag_imgs"]:
            if rel_path.startswith(seq):
                return self.img_root / rel_path
        raise FileNotFoundError(f"Sequence {seq} not found for patient {study['patient_id']}")

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        """Load and assemble all views, masks, availability flags, and labels for one study.

        Args:
            idx: Index into `self.studies`.

        Returns:
            Dictionary containing tensors for sagittal/axial images, segmentation
            masks, boolean availability masks, and clinical labels.
        """
        study = self.studies[idx]
        pid = study["patient_id"]

        # --- 1. Load Sagittal Images & 4-Channel Class Masks (T1 & T2) ---
        sag_imgs: dict[str, torch.Tensor] = {}
        sag_masks: dict[str, torch.Tensor] = {}
        sag_has_mask: dict[str, torch.Tensor] = {}

        for seq in SAG_SEQUENCES:
            sag_imgs[seq] = self._load_image(self._get_sag_seq_path(study, seq), self.sag_size)

            seq_mask_dict = study["sag_masks_by_seq"].get(seq, {})
            class_channels: list[torch.Tensor] = []
            present_flags: list[bool] = []

            for cls_name in CANONICAL_CLASSES:
                rel_mask = seq_mask_dict.get(cls_name)
                if rel_mask is not None:
                    class_channels.append(
                        self._load_mask(self.sag_mask_root / rel_mask, self.sag_size)
                    )
                    present_flags.append(True)
                else:
                    # Zero-pad missing class masks and flag as unavailable for loss masking
                    class_channels.append(torch.zeros(self.sag_size, dtype=torch.float32))
                    present_flags.append(False)

            sag_masks[seq] = torch.stack(class_channels, dim=0)
            sag_has_mask[seq] = torch.tensor(present_flags, dtype=torch.bool)

        # --- 2. Load Axial Images & Masks Across L3-L4, L4-L5, L5-S1 ---
        ax_img_list: list[torch.Tensor] = []
        ax_mask_list: list[torch.Tensor] = []
        ax_has_mask_list: list[bool] = []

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

        # --- 3. Assemble Multi-Label Targets Matrix: (3 levels, 3 targets) ---
        labels = torch.tensor(
            [[study["labels"][lvl][t] for t in TARGETS] for lvl in LEVELS],
            dtype=torch.float32,
        )

        sample: dict[str, torch.Tensor | str] = {
            "patient_id": pid,
            "sag_t1_img": sag_imgs["T1_TSE_SAG"],
            "sag_t2_img": sag_imgs["T2_TSE_SAG"],
            "sag_t1_mask": sag_masks["T1_TSE_SAG"],
            "sag_t2_mask": sag_masks["T2_TSE_SAG"],
            "sag_t1_has_mask": sag_has_mask["T1_TSE_SAG"],
            "sag_t2_has_mask": sag_has_mask["T2_TSE_SAG"],
            "ax_imgs": torch.stack(ax_img_list, dim=0),
            "ax_masks": torch.stack(ax_mask_list, dim=0).unsqueeze(1),
            "ax_has_mask": torch.tensor(ax_has_mask_list, dtype=torch.bool),
            "labels": labels,
        }

        if self.transform is not None:
            sample = self.transform(sample)
        return sample


class LumbarSyncAugment:
    """Synchronized spatial and intensity augmentations for multi-view MRI + masks.

    Ensures geometric alignment is preserved by applying identical random affine
    parameters across sagittal T1/T2 images and masks, and shared geometric
    transforms across all three axial slices and their masks.
    """

    def __init__(
        self,
        max_rot_deg: float = 10.0,
        max_translate: float = 0.05,
        scale_range: tuple[float, float] = (0.95, 1.05),
        p_flip_ax: float = 0.5,
        p_intensity: float = 0.6,
    ) -> None:
        """Initialize augmentation hyperparameters.

        Args:
            max_rot_deg: Maximum absolute rotation angle in degrees.
            max_translate: Maximum fractional translation relative to image dimensions.
            scale_range: `(min_scale, max_scale)` isotropic zoom bounds.
            p_flip_ax: Probability of left-right horizontal flip on axial views.
            p_intensity: Probability of applying random gamma and Gaussian noise.
        """
        self.max_rot_deg = max_rot_deg
        self.max_translate = max_translate
        self.scale_range = scale_range
        self.p_flip_ax = p_flip_ax
        self.p_intensity = p_intensity

    def _sample_affine_params(self, h: int, w: int) -> tuple[float, list[int], float]:
        """Sample random rotation, pixel translation, and scale factor."""
        angle = float(torch.empty(1).uniform_(-self.max_rot_deg, self.max_rot_deg).item())
        tx = int(torch.empty(1).uniform_(-self.max_translate * w, self.max_translate * w).item())
        ty = int(torch.empty(1).uniform_(-self.max_translate * h, self.max_translate * h).item())
        scale = float(torch.empty(1).uniform_(self.scale_range[0], self.scale_range[1]).item())
        return angle, [tx, ty], scale
    
    def _augment_intensity(self, img: torch.Tensor) -> torch.Tensor:
        """Apply random gamma contrast adjustment and mild Gaussian noise."""
        if torch.rand(1).item() < self.p_intensity:
            gamma = float(torch.empty(1).uniform_(0.85, 1.15).item())
            img = torch.clamp(img, 1e-6, 1.0).pow(gamma)
            img = torch.clamp(img + torch.randn_like(img) * 0.02, 0.0, 1.0)
        return img

    def __call__(self, sample: dict) -> dict:
        """Apply synchronized spatial and intensity transforms on `sample`."""
        # --- A. Sagittal Views (T1 & T2 share identical spatial transform) ---
        _, h_sag, w_sag = sample["sag_t1_img"].shape
        angle_s, trans_s, scale_s = self._sample_affine_params(h_sag, w_sag)

        for key in ("sag_t1_img", "sag_t2_img"):
            aug = TF.affine(
                sample[key],
                angle=angle_s,
                translate=trans_s,
                scale=scale_s,
                shear=[0.0],
                interpolation=TF.InterpolationMode.BILINEAR,
            )
            sample[key] = self._augment_intensity(aug)

        for key in ("sag_t1_mask", "sag_t2_mask"):
            sample[key] = TF.affine(
                sample[key],
                angle=angle_s,
                translate=trans_s,
                scale=scale_s,
                shear=[0.0],
                interpolation=TF.InterpolationMode.NEAREST,
            )

        # --- B. Axial Views (All 3 levels share identical spatial transform) ---
        _, _, h_ax, w_ax = sample["ax_imgs"].shape
        angle_a, trans_a, scale_a = self._sample_affine_params(h_ax, w_ax)
        do_hflip = torch.rand(1).item() < self.p_flip_ax

        for lvl_i in range(sample["ax_imgs"].shape[0]):
            img = sample["ax_imgs"][lvl_i]
            msk = sample["ax_masks"][lvl_i]

            if do_hflip:
                img = TF.hflip(img)
                msk = TF.hflip(msk)

            img = TF.affine(
                img,
                angle=angle_a,
                translate=trans_a,
                scale=scale_a,
                shear=[0.0],
                interpolation=TF.InterpolationMode.BILINEAR,
            )
            msk = TF.affine(
                msk,
                angle=angle_a,
                translate=trans_a,
                scale=scale_a,
                shear=[0.0],
                interpolation=TF.InterpolationMode.NEAREST,
            )

            sample["ax_imgs"][lvl_i] = self._augment_intensity(img)
            sample["ax_masks"][lvl_i] = msk

        return sample


def split_patients(
    studies_json: Path | str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Create reproducible, patient-disjoint train/val/test dataset indices.

    Groups all records by `patient_id` prior to shuffling so no patient appears
    in more than one split partition.

    Args:
        studies_json: Path to `studies.json`.
        train_frac: Proportion of unique patients for training.
        val_frac: Proportion of unique patients for validation.
        seed: Random seed for deterministic patient shuffling.

    Returns:
        Tuple of `(train_indices, val_indices, test_indices)`.
    """
    studies = json.loads(Path(studies_json).read_text())
    rng = np.random.default_rng(seed)

    by_patient: dict[str, list[int]] = {}
    for idx, s in enumerate(studies):
        by_patient.setdefault(s["patient_id"], []).append(idx)

    patients = np.array(sorted(by_patient.keys()))
    rng.shuffle(patients)

    n = len(patients)
    n_train = max(1, int(n * train_frac))
    n_val = max(1, int(n * val_frac))

    train_pts = patients[:n_train]
    val_pts = patients[n_train : n_train + n_val]
    test_pts = patients[n_train + n_val :]

    train_idx = [i for p in train_pts for i in by_patient[p]]
    val_idx = [i for p in val_pts for i in by_patient[p]]
    test_idx = [i for p in test_pts for i in by_patient[p]]

    print(
        f"Patient-disjoint split ({n} patients): "
        f"train={len(train_pts)}, val={len(val_pts)}, test={len(test_pts)}"
    )
    return train_idx, val_idx, test_idx


def build_imbalance_sampler_and_weights(
    studies_json: Path | str,
    train_indices: list[int],
    oversample_power: float = 0.5,
) -> tuple[WeightedRandomSampler, torch.Tensor]:
    """Compute BCE `pos_weight` and a `WeightedRandomSampler` for minority oversampling.

    Statistics are computed strictly from `train_indices` to prevent data leakage.

    Args:
        studies_json: Path to `studies.json`.
        train_indices: List of study indices belonging to the training split.
        oversample_power: Exponent applied to inverse class frequency when weighting
            training studies (`0.0` yields uniform sampling).

    Returns:
        Tuple of `(WeightedRandomSampler, pos_weight_tensor)` where `pos_weight_tensor`
        has shape `(len(TARGETS),)`.
    """
    studies = json.loads(Path(studies_json).read_text())
    pos = np.zeros(len(TARGETS), dtype=np.float32)
    total_levels = 0.0

    # 1. Count positive occurrences per target across all training spinal levels
    for idx in train_indices:
        for lvl in LEVELS:
            for t_i, t in enumerate(TARGETS):
                pos[t_i] += float(studies[idx]["labels"][lvl][t] > 0.5)
            total_levels += 1.0

    neg = total_levels - pos
    # Clamp pos_weight to [1.0, 10.0] to avoid destabilizing gradients on rare labels
    pos_weight = np.clip(neg / np.maximum(pos, 1.0), 1.0, 10.0)
    print("Training pos_weight [herniation, lss, bulge]:", np.round(pos_weight, 2).tolist())

    # 2. Weight each training study by the rarest positive pathology it exhibits
    rarity = (total_levels / np.maximum(pos, 1.0)) ** oversample_power
    sample_weights: list[float] = []
    for idx in train_indices:
        w = 1.0
        for lvl in LEVELS:
            for t_i, t in enumerate(TARGETS):
                if studies[idx]["labels"][lvl][t] > 0.5:
                    w = max(w, float(rarity[t_i]))
        sample_weights.append(w)

    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_indices),
        replacement=True,
    )
    return sampler, torch.tensor(pos_weight, dtype=torch.float32)

