"""
Data Preparation, Sagittal Mask Auditing, and Study Manifest Compilation.

Provides:
    - `scan_sagittal_masks`: Recursively inventories sagittal segmentation masks,
      validates folder/filename conventions, and separates primary masks from variants.
    - `audit_missing_sagittal_masks`: Cross-joins expected `(patient_id, sequence, class)`
      cells against discovered primary masks and writes a missing-mask CSV report.
    - `build_studies_json`: Merges extracted MRI series manifests, clinical labels,
      axial masks, and sagittal masks into a complete patient-indexed `studies.json`.
"""

from collections import Counter
import json
from pathlib import Path
import re

import polars as pl

from .config import CANONICAL_CLASSES, LEVELS, TARGETS

# Deterministic display ordering for canonical sagittal mask classes
_CLASS_ORDER = {c: i for i, c in enumerate(CANONICAL_CLASSES)}

# Matches 'Sagittal_0001_T1_mask.png', 'Sagittal_0192_X1_mask.png', or '..._v2_mask.png'
_SAG_FNAME_RE = re.compile(
    r"^Sagittal_(\d{4})_(T[12]|X1)(?:_([A-Za-z0-9]+))?_mask\.png$", re.IGNORECASE
)

# Normalize X1 (unspecified sagittal sequence in source mask archive) to T2
_RAW_SEQ_TO_CANONICAL = {"T1": "T1", "T2": "T2", "X1": "T2"}


# Explicit Polars schema preventing Null/Int inference errors when early rows lack variants
_MASK_SCHEMA = {
    "class": pl.String,
    "patient_id": pl.String,
    "sequence": pl.String,
    "variant": pl.String,
    "filename": pl.String,
    "rel_path": pl.String,
}

# Mapping dictionaries for clinical label binarization and disc code normalization
_YESNO = {"yes": 1.0, "no": 0.0}
_SLUG = {lvl: lvl.replace("-", "_") for lvl in LEVELS}
_DISC_TO_LEVEL = {"D3": "L3-L4", "D4": "L4-L5", "D5": "L5-S1"}
_SEQ_MAP = {"T1": "T1_TSE_SAG", "T2": "T2_TSE_SAG"}


def _canonical_class(folder_name: str) -> str | None:
    """Normalize a parent directory name into a canonical class label.

    Args:
        folder_name: Immediate parent directory name containing the mask PNG.

    Returns:
        Matching canonical class string (`LDB`, `Normal IVD`, `SS`, `TDB`), or `None`.
    """
    m = re.search(r"\(([A-Z0-9]+)\)", folder_name)
    if m and m.group(1) in CANONICAL_CLASSES:
        return m.group(1)
    s = folder_name.strip()
    return s if s in CANONICAL_CLASSES else None


def scan_sagittal_masks(root: Path | str) -> pl.DataFrame:
    """Recursively scan a directory tree for sagittal mask PNGs and parse metadata.

    Args:
        root: Root directory containing class subfolders of sagittal mask PNGs.

    Returns:
        Polars DataFrame conforming to `_MASK_SCHEMA`.

    Raises:
        FileNotFoundError: If `root` does not exist or is not a directory.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(
            f"Sagittal mask root missing: {root_path.as_posix()}. "
            "Windows zips often double-nest the same folder name."
        )

    rows, bad_names, bad_classes = [], [], set()
    for path in root_path.rglob("Sagittal_*_mask.png"):
        cls = _canonical_class(path.parent.name)
        if cls is None:
            bad_classes.add(path.parent.name)
            cls = f"<unclassified:{path.parent.name}>"

        m = _SAG_FNAME_RE.match(path.name)
        if not m:
            bad_names.append(path.relative_to(root_path).as_posix())
            continue

        raw_seq = m.group(2).upper()
        rows.append(
            {
                "class": cls,
                "patient_id": m.group(1),
                "sequence": _RAW_SEQ_TO_CANONICAL[raw_seq],
                "variant": m.group(3),
                "filename": path.name,
                "rel_path": path.relative_to(root_path).as_posix(),
            }
        )

    df = pl.from_dicts(rows, schema=_MASK_SCHEMA)

    print(f"Scanned: {root_path.as_posix()}")
    print(f"  Files: {df.height}  Patients: {df['patient_id'].n_unique()}")
    print(f"  Classes: {sorted(df['class'].unique().to_list())}")
    if bad_classes:
        print(f"  [WARN] Non-canonical class folders: {sorted(bad_classes)}")
    if bad_names:
        print(f"  [WARN] {len(bad_names)} filenames don't match pattern")

    return df


def audit_missing_sagittal_masks(
    sag_primary: pl.DataFrame,
    extraction_manifest: Path | str,
    out_missing_csv: Path | str,
    fallback_manifest: Path | str | None = None,
) -> pl.DataFrame:
    """Audit discovered primary sagittal masks against the expected cohort manifest.

    Args:
        sag_primary: Filtered DataFrame of primary sagittal masks (`variant` is null).
        extraction_manifest: Primary extracted series CSV manifest.
        out_missing_csv: Destination CSV path for missing `(patient_id, sequence, class)` rows.
        fallback_manifest: Optional fallback CSV manifest if `extraction_manifest` is absent.

    Returns:
        Polars DataFrame of missing `(patient_id, sequence, class)` entries.
    """
    ext_path = Path(extraction_manifest)
    if ext_path.is_file():
        src = pl.read_csv(ext_path, infer_schema=False)
        src = src.filter(pl.col("canonical_series").str.contains("_SAG"))
        src = src.with_columns(
            pl.col("patient_id").cast(pl.String).str.zfill(4),
            pl.when(pl.col("canonical_series").str.contains("T1"))
            .then(pl.lit("T1"))
            .otherwise(pl.lit("T2"))
            .alias("sequence"),
        )
    elif fallback_manifest is not None and Path(fallback_manifest).is_file():
        src = pl.read_csv(fallback_manifest, infer_schema=False)
        src = src.filter(pl.col("series_name").str.contains("SAG"))
        src = src.with_columns(
            pl.col("patient_id").cast(pl.String).str.zfill(4),
            pl.when(pl.col("series_name").str.contains("T1"))
            .then(pl.lit("T1"))
            .otherwise(pl.lit("T2"))
            .alias("sequence"),
        )
    else:
        raise FileNotFoundError(f"Extraction manifest not found: {ext_path.as_posix()}")

    cohort = src.select("patient_id", "sequence").unique()
    classes_df = pl.DataFrame({"class": list(CANONICAL_CLASSES)})
    expected = cohort.join(classes_df, how="cross")

    present = (
        sag_primary.select("patient_id", "sequence", "class")
        .unique()
        .with_columns(pl.lit(True).alias("_present"))
    )
    joined = expected.join(
        present, on=["patient_id", "sequence", "class"], how="left"
    ).with_columns(pl.col("_present").fill_null(False))
    missing = joined.filter(~pl.col("_present")).drop("_present")

    print(
        f"\n=== Missing (patient, sequence, class) cells: {missing.height}/{expected.height} ==="
    )
    print(
        missing.group_by("class")
        .agg(
            pl.len().alias("n_missing"),
            pl.col("patient_id").n_unique().alias("n_patients"),
        )
        .with_columns(
            pl.col("class")
            .replace_strict(_CLASS_ORDER, return_dtype=pl.Int8)
            .alias("_o")
        )
        .sort("_o")
        .drop("_o")
    )

    out_path = Path(out_missing_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    missing.sort("patient_id", "sequence", "class").write_csv(out_path)
    print(f"\nWrote {out_path.as_posix()}  ({missing.height} rows).")
    return missing


def _load_sag_masks_by_ps(
    mask_df: pl.DataFrame,
) -> dict[tuple[str, str], dict[str, str]]:
    """Index primary sagittal mask relative paths by `(patient_id, sequence)` and class."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    for r in mask_df.iter_rows(named=True):
        out.setdefault((r["patient_id"], r["sequence"]), {})[r["class"]] = r["rel_path"]
    return out


def _load_ax_masks(mask_csv: Path) -> dict[tuple[str, str], str]:
    """Load axial mask relative paths indexed by `(patient_id, disc_level)`."""
    df = pl.read_csv(mask_csv, infer_schema=False).with_columns(
        pl.col("patient_id").cast(pl.String).str.zfill(4)
    )
    return {
        (r["patient_id"], r["disc_level"]): r["mask_path"]
        for r in df.iter_rows(named=True)
    }


def build_studies_json(
    extraction_manifest: Path | str,
    source_labels: Path | str,
    ax_mask_csv: Path | str,
    sag_mask_df: pl.DataFrame,
    out_json: Path | str,
) -> list[dict]:
    """Compile and export the unified patient-indexed `studies.json` dataset.

    Args:
        extraction_manifest: Path to extracted MRI series manifest CSV.
        source_labels: Path to clinical ground-truth CSV (`Herniation`, `Bulge`, `LSS`).
        ax_mask_csv: Path to axial segmentation mask manifest CSV.
        sag_mask_df: DataFrame of primary sagittal masks (`variant` is null).
        out_json: Output destination path for `studies.json`.

    Returns:
        List of complete patient study dictionaries written to `out_json`.
    """
    ext_path = Path(extraction_manifest)
    lbl_path = Path(source_labels)
    ax_csv_path = Path(ax_mask_csv)
    json_path = Path(out_json)

    if not ext_path.is_file():
        raise FileNotFoundError(ext_path.as_posix())
    if not lbl_path.is_file():
        raise FileNotFoundError(lbl_path.as_posix())

    manifest = (
        pl.read_csv(ext_path, infer_schema=False)
        .with_columns(
            pl.col("patient_id").cast(pl.String).str.strip_chars().str.zfill(4),
            pl.col("disc_id").cast(pl.String).str.strip_chars(),
            pl.col("canonical_series")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase(),
            pl.col("filename").cast(pl.String).str.strip_chars(),
        )
        .with_columns(
            pl.when(pl.col("canonical_series").str.contains("_SAG"))
            .then(pl.lit("sagittal"))
            .when(pl.col("canonical_series").str.contains("_TRA"))
            .then(pl.lit("axial"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("view"),
            pl.col("disc_id")
            .str.extract(r"(D[3-5])$", 1)
            .replace_strict(_DISC_TO_LEVEL, default=None)
            .alias("disc_level"),
            pl.concat_str(
                [pl.col("canonical_series"), pl.col("filename")],
                separator="/",
            ).alias("image_path"),
        )
    )
    if manifest.filter(pl.col("view").is_null()).height:
        raise ValueError("Some manifest rows could not be classified.")

    raw = pl.read_csv(lbl_path, infer_schema=False)
    required = {
        "patient_id",
        "disc_level",
        "herniation",
        "disc_bulge",
        "lumbar_spinal_stenosis",
    }
    if required - set(raw.columns):
        raise ValueError(
            f"Source labels missing: {sorted(required - set(raw.columns))}"
        )

    labels = raw.select(
        pl.col("patient_id").cast(pl.String).str.strip_chars().str.zfill(4),
        pl.col("disc_level").cast(pl.String).str.strip_chars().str.to_uppercase(),
        pl.col("herniation")
        .cast(pl.String)
        .str.strip_chars()
        .str.to_lowercase()
        .replace_strict(_YESNO, default=None, return_dtype=pl.Float32)
        .alias("herniation"),
        pl.col("disc_bulge")
        .cast(pl.String)
        .str.strip_chars()
        .str.to_lowercase()
        .replace_strict(_YESNO, default=None, return_dtype=pl.Float32)
        .alias("bulge"),
        pl.col("lumbar_spinal_stenosis")
        .cast(pl.String)
        .str.strip_chars()
        .str.to_lowercase()
        .replace_strict(_YESNO, default=None, return_dtype=pl.Float32)
        .alias("lss"),
    )

    axial_wide = (
        manifest.filter(
            (pl.col("view") == "axial") & pl.col("disc_level").is_not_null()
        )
        .sort(
            ["patient_id", "disc_level", "canonical_series"],
            descending=[False, False, True],
        )
        .group_by("patient_id", "disc_level", maintain_order=True)
        .agg(pl.col("image_path").first())
        .pivot(
            values="image_path",
            index="patient_id",
            on="disc_level",
            aggregate_function="first",
        )
        .rename({lvl: f"ax_{_SLUG[lvl]}" for lvl in LEVELS})
    )

    labels_wide = labels.pivot(
        values=list(TARGETS),
        index="patient_id",
        on="disc_level",
        aggregate_function="first",
    )

    sag_agg = (
        manifest.filter(pl.col("view") == "sagittal")
        .with_columns(pl.col("canonical_series").str.contains("T2").alias("_is_t2"))
        .sort(["patient_id", "_is_t2"], descending=[False, True])
        .group_by("patient_id", maintain_order=True)
        .agg(
            pl.col("image_path").alias("sag_imgs"),
            pl.col("image_path").first().alias("sag_img"),
        )
    )

    joined = axial_wide.join(labels_wide, on="patient_id", how="inner").join(
        sag_agg, on="patient_id", how="inner"
    )
    keep = joined.filter(
        pl.all_horizontal(*[pl.col(f"ax_{_SLUG[l]}").is_not_null() for l in LEVELS])
        & pl.all_horizontal(
            *[pl.col(f"{t}_{l}").is_not_null() for t in TARGETS for l in LEVELS]
        )
    ).sort("patient_id")

    ax_masks = _load_ax_masks(ax_csv_path) if ax_csv_path.is_file() else {}
    sag_masks_lu = _load_sag_masks_by_ps(sag_mask_df)

    studies = []
    for r in keep.iter_rows(named=True):
        pid = r["patient_id"]
        studies.append(
            {
                "patient_id": pid,
                "sag_img": r["sag_img"],
                "sag_imgs": list(r["sag_imgs"]),
                "sag_masks_by_seq": {
                    _SEQ_MAP[seq]: sag_masks_lu.get((pid, seq), {})
                    for seq in ("T1", "T2")
                },
                "ax_by_level": {
                    lvl: {
                        "img": r[f"ax_{_SLUG[lvl]}"],
                        "mask": ax_masks.get((pid, lvl)),
                    }
                    for lvl in LEVELS
                },
                "labels": {
                    lvl: {
                        "herniation": r[f"herniation_{lvl}"],
                        "lss": r[f"lss_{lvl}"],
                        "bulge": r[f"bulge_{lvl}"],
                    }
                    for lvl in LEVELS
                },
            }
        )

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(studies, indent=2))

    n_ax_any = sum(
        1
        for s in studies
        if any(s["ax_by_level"][lvl]["mask"] is not None for lvl in LEVELS)
    )
    n_ax_full = sum(
        1
        for s in studies
        if all(s["ax_by_level"][lvl]["mask"] is not None for lvl in LEVELS)
    )
    n_sag_any = sum(
        1
        for s in studies
        if any(v for seq in s["sag_masks_by_seq"].values() for v in seq.values())
    )

    balance = Counter()
    for s in studies:
        for lvl in LEVELS:
            for t in TARGETS:
                balance[t] += int(s["labels"][lvl][t] > 0.5)

    print(f"Patients kept:               {len(studies)}")
    print(f"  with axial mask (any level): {n_ax_any}")
    print(f"  with axial mask (all 3):     {n_ax_full}")
    print(f"  with ≥1 sagittal mask:       {n_sag_any}")
    print(f"Wrote {json_path.as_posix()}")
    print(f"Positive label counts:       {dict(balance)}")
    return studies
