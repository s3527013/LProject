"""Batch Excel extraction pipeline with empty-note filtering, progress tracking, and checkpointing."""

import json
import sys
import time
import pandas as pd

from .config import AppConfig
from .engine import LocalLLMEngine
from .schemas import empty_classification_dict, parse_classification_json

DEFAULT_SYSTEM_PROMPT = """You are an expert musculoskeletal radiologist. Classify the lumbar spine MRI report into a JSON object with keys L3_L4_H, L3_L4_B, L3_L4_S, L4_L5_H, L4_L5_B, L4_L5_S, L5_S1_H, L5_S1_B, L5_S1_S using ONLY "P" (PRESENT) or "A" (ABSENT):

PATHOLOGY DEFINITIONS:
- H = disc_herniation: ONLY focal disc displacement (<25% circumference: "focal protrusion", "protrusion", "extrusion", "sequestration", "prolapse").
  * RULE: A "diffuse disc bulge", "annular disc bulge", or "broad-based bulge" is B="P" and H="A". NEVER set H="P" for an annular or diffuse bulge unless the report explicitly adds "with focal protrusion/extrusion".
- B = disc_bulge: Generalized outward disc extension ("disc bulge", "annular bulge", "diffuse bulge", "circumferential bulge", "broad-based bulge").
- S = lumbar_spinal_stenosis: Narrowing of the CENTRAL spinal canal ("central canal stenosis", "spinal stenosis"). Isolated neural foraminal narrowing or mild thecal sac indentation without central canal stenosis is S="A".

STRICT LEVEL ISOLATION & BINARY CODES:
- Check each level (L3-L4, L4-L5, L5-S1) independently. NEVER copy a pathology from L4-L5 or L5-S1 onto L3-L4 unless the report explicitly names L3-L4 or a range covering it (e.g., "L3-S1").
- "P" = PRESENT: Explicitly stated at THAT specific level (including ranges like "L3-S1" or "L4/L5 & L5/S1").
- "A" = ABSENT: Default for any level or pathology that is ruled out, uncertain, normal, or not mentioned in the report."""



class ClinicalExtractionPipeline:
    """Orchestrates reading Excel reports, filtering blank notes, classifying, and saving outputs."""

    def __init__(
        self,
        config: AppConfig,
        engine: LocalLLMEngine,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        """Initialize the pipeline with configuration, inference engine, and clinical prompt."""
        self.config = config
        self.engine = engine
        self.system_prompt = system_prompt

    def _classify_single(self, report_text: str) -> dict:
        try:
            raw_json = self.engine.classify(
                report_text=report_text,
                system_prompt=self.system_prompt,
            )
            return parse_classification_json(raw_json)
        except Exception as exc:
            return {
                **empty_classification_dict(),
                "error": str(exc),
            }

    def _resolve_columns(self, df: pd.DataFrame, text_column: str | None) -> tuple[str, str]:
        """Validate that both the Patient ID column and report text column exist in `df`.

        Raises:
            KeyError: If either the Patient ID column or target text column is missing.
            ValueError: If no candidate report text column exists besides the Patient ID column.
        """
        id_col = self.config.patient_id_column
        if id_col not in df.columns:
            raise KeyError(
                f"Required Patient ID column '{id_col}' not found in Excel columns: {list(df.columns)}"
            )

        txt_col = text_column or self.config.text_column
        if txt_col is None:
            candidates = [c for c in df.columns if c != id_col]
            if not candidates:
                raise ValueError(f"Could not find a report text column in {list(df.columns)}")
            txt_col = candidates[0]

        if txt_col not in df.columns:
            raise KeyError(
                f"Text column '{txt_col}' not found in Excel columns: {list(df.columns)}"
            )

        return id_col, txt_col

    def run(
        self,
        text_column: str | None = None,
        show_progress: bool = True,
        limit: int | None = None,
    ) -> list[dict]:
        """Execute batch classification across all valid rows in the input Excel spreadsheet.

        Args:
            text_column: Optional override for the clinician notes column name.
            show_progress: Whether to display a live progress bar / sample counter.
            limit: Optional maximum number of non-empty rows to process (useful for smoke tests).

        Returns:
            List of dictionaries, each containing `Patient ID` and the 9 classification fields.
        """
        df = pd.read_excel(self.config.input_excel_path)
        id_col, txt_col = self._resolve_columns(df, text_column)

        # Filter out rows where Clinician's Notes is missing, blank, or a null placeholder.
        notes_series = df[txt_col].fillna("").astype(str).str.strip()
        valid_mask = ~notes_series.str.lower().isin({"", "nan", "none", "null"})
        dropped_count = int((~valid_mask).sum())
        df = df[valid_mask].reset_index(drop=True)

        if dropped_count > 0 and show_progress:
            print(f"Filtered out {dropped_count} row(s) with empty '{txt_col}'.")

        if limit is not None:
            df = df.head(limit)

        total_samples = len(df)
        results: list[dict] = []
        self.config.output_json_path.parent.mkdir(parents=True, exist_ok=True)
        start_time = time.perf_counter()

        # Use tqdm progress bar if installed, otherwise fall back to inline stdout progress.
        try:
            from tqdm import tqdm

            iterator = tqdm(
                df.iterrows(),
                total=total_samples,
                desc=f"Classifying ({txt_col})",
                unit="sample",
                disable=not show_progress,
            )
            use_tqdm = True
        except ImportError:
            iterator = df.iterrows()
            use_tqdm = False

        for processed, (_, row) in enumerate(iterator, start=1):
            # Normalize integer-like float IDs (e.g., 1.0 -> 1) while preserving string IDs.
            patient_id = row[id_col]
            if pd.notna(patient_id) and isinstance(patient_id, float) and patient_id.is_integer():
                patient_id = int(patient_id)
            elif pd.isna(patient_id):
                patient_id = None

            report_text = str(row[txt_col]).strip()
            classified = self._classify_single(report_text)

            results.append({
                id_col: patient_id,
                **classified,
            })

            if processed % self.config.checkpoint_interval == 0:
                self._save(results)

            if show_progress and not use_tqdm:
                elapsed = time.perf_counter() - start_time
                rate = processed / elapsed if elapsed > 0 else 0.0
                eta = (total_samples - processed) / rate if rate > 0 else 0.0
                pct = (processed / total_samples) * 100 if total_samples else 100.0
                sys.stdout.write(
                    f"\rProcessed {processed}/{total_samples} samples ({pct:.1f}%) "
                    f"| {rate:.2f} samples/s | ETA: {eta:.0f}s"
                )
                sys.stdout.flush()

        if show_progress and not use_tqdm and total_samples > 0:
            sys.stdout.write("\n")
            sys.stdout.flush()

        self._save(results)
        return results

    def _save(self, results: list[dict]) -> None:
        """Persist current results to JSON and (if configured) flat Excel format."""
        with open(self.config.output_json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        if self.config.output_excel_path:
            self.config.output_excel_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(results).to_excel(self.config.output_excel_path, index=False)
