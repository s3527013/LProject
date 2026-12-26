"""Orchestration entry point for extracting DICOM series into PNG view folders."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from .dcm import read_dicom
from .io_polars import read_manifest, read_slice_numbers, write_records_csv
from .png import save_png
from .records import ImageRecord, dcm_float, dcm_str
from .selectors import (
    canonical_series_name,
    find_series_dir,
    select_axial_disc_slices,
    select_middle_sagittal,
)

TARGET_FOLDERS: Tuple[str, ...] = (
    "T1_TSE_SAG",
    "T1_TSE_TRA",
    "T2_TSE_SAG",
    "T2_TSE_TRA",
)


def _rel(raw: Union[str, Path]) -> Path:
    """Convert string/Path to a normalized relative Path without resolving."""
    return Path(str(raw).replace("\\", "/"))


def age_in_years(age_str: Optional[str]) -> Optional[float]:
    """Convert DICOM Age String (e.g., '045Y', '006M') into float years."""
    if not age_str or len(age_str) < 2:
        return None
    try:
        val = int(age_str[:-1])
    except ValueError:
        return None
    unit = age_str[-1].upper()
    factors = {"Y": 1.0, "M": 1.0 / 12.0, "W": 1.0 / 52.1775, "D": 1.0 / 365.25}
    return round(val * factors[unit], 2) if unit in factors else None


def extract_from_manifest(
    dicom_root: Union[str, Path],
    valid_samples_csv: Union[str, Path],
    out_manifest_csv: Union[str, Path],
    out_dir: Union[str, Path],
    slices_csv: Optional[Union[str, Path]] = None,
    verbose: bool = False,
) -> Dict[str, int]:
    """Extract manifest DICOMs into four PNG view folders using relative paths."""
    root = _rel(dicom_root)
    out = _rel(out_dir)
    manifest_out = _rel(out_manifest_csv)
    rel_root_str = root.as_posix().lstrip("./") or "."
    slice_map = read_slice_numbers(slices_csv) if slices_csv is not None else None

    for folder in TARGET_FOLDERS:
        (out / folder).mkdir(parents=True, exist_ok=True)

    records: List[ImageRecord] = []
    counts: Dict[str, int] = {k: 0 for k in TARGET_FOLDERS}

    for patient_id, series_name in read_manifest(valid_samples_csv):
        canonical = canonical_series_name(series_name)
        series_dir = find_series_dir(root, patient_id, series_name)
        dicom_files = sorted(p for p in series_dir.iterdir() if p.is_file())

        selected: List[Tuple[Path, Optional[str]]] = []
        if canonical.endswith("_SAG"):
            middle = select_middle_sagittal(dicom_files)
            if middle is not None:
                selected.append(middle)
        elif canonical.endswith("_TRA") and slice_map is not None:
            patient_slices = slice_map.get(patient_id)
            if not patient_slices:
                raise KeyError(
                    f"No slice numbers for patient {patient_id} in {_rel(slices_csv).as_posix()}"
                )
            selected.extend(
                select_axial_disc_slices(dicom_files, patient_id, patient_slices)
            )
        else:
            selected = [(p, None) for p in dicom_files]

        for dcm_path, disc_level in selected:
            dataset, pixels = read_dicom(dcm_path)

            out_name = (
                f"{patient_id}_{disc_level}.png"
                if disc_level is not None
                else f"{patient_id}_{dcm_path.stem}.png"
            )
            rel_out_file = Path(canonical) / out_name
            dest_path = out / rel_out_file
            save_png(pixels, dest_path)

            records.append(
                ImageRecord(
                    patient_id=patient_id,
                    disc_level=disc_level,
                    disc_id=disc_level,
                    patient_age=age_in_years(dcm_str(dataset, "PatientAge")),
                    patient_sex=dcm_str(dataset, "PatientSex"),
                    patient_weight=dcm_float(dataset, "PatientWeight"),
                    patient_size=dcm_float(dataset, "PatientSize"),
                    occupation=dcm_str(dataset, "Occupation"),
                    study_instance_uid=dcm_str(dataset, "StudyInstanceUID"),
                    series_instance_uid=dcm_str(dataset, "SeriesInstanceUID"),
                    sop_instance_uid=dcm_str(dataset, "SOPInstanceUID"),
                    canonical_series=canonical,
                    dicom_root=rel_root_str,
                    source=dcm_path.relative_to(root).as_posix(),
                    output_path=rel_out_file.as_posix(),
                    filename=out_name,
                )
            )

            counts[canonical] += 1
            if verbose:
                print(f"[{canonical}] {dcm_path.as_posix()} -> {dest_path.as_posix()}")

    if records:
        write_records_csv(manifest_out, records)
        for series in TARGET_FOLDERS:
            series_rows = [r for r in records if r.canonical_series == series]
            if series_rows:
                write_records_csv(out / series / "manifest.csv", series_rows)

    return counts
