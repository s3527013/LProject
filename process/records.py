"""DICOM manifest record definitions for patient demographics and UIDs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ImageRecord:
    """Immutable metadata row written to output manifests for each extracted image."""

    patient_id: str
    disc_level: Optional[str]
    disc_id: Optional[str]
    patient_age: Optional[float]
    patient_sex: Optional[str]
    patient_weight: Optional[float]
    patient_size: Optional[float]
    occupation: Optional[str]
    study_instance_uid: Optional[str]
    series_instance_uid: Optional[str]
    sop_instance_uid: Optional[str]
    canonical_series: str
    dicom_root: str
    source: str
    output_path: str
    filename: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the dataclass fields into a dictionary for Polars."""
        return asdict(self)


def dcm_str(dataset: Any, attr: str) -> Optional[str]:
    """Safely extract a DICOM attribute as a non-empty stripped string."""
    val = getattr(dataset, attr, None)
    if val is None:
        return None
    text = str(val).strip()
    return text or None


def dcm_float(dataset: Any, attr: str) -> Optional[float]:
    """Safely extract a numeric DICOM attribute (e.g., weight, size) as a float."""
    text = dcm_str(dataset, attr)
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None
