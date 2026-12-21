"""Configuration dataclass for paths, hardware offloading, and inference settings."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppConfig:
    """Central configuration for the local lumbar NLP classification pipeline.

    Attributes:
        input_excel_path: Path to the source Excel file containing patient IDs and notes.
        output_json_path: Destination path for checkpointed and final JSON results.
        model_path: Path to the local GGUF model weights file.
        output_excel_path: Optional destination path to export flat results as an .xlsx file.
        patient_id_column: Exact column header in the input Excel file for patient IDs.
        text_column: Optional column header for clinician notes. If None, auto-selects
            the first column that is not `patient_id_column`.
        n_ctx: Context window size in tokens (must exceed prompt + note + max_tokens).
        n_batch: Prompt token batch size for parallel GPU prefill.
        n_threads: Number of CPU threads used for non-offloaded operations.
        n_gpu_layers: Number of transformer layers offloaded to GPU (-1 = all layers).
        flash_attn: Whether to enable Flash Attention for lower VRAM use and faster inference.
        use_kv_cache: Whether to cache prompt KV states in RAM across sequential reports.
        kv_cache_capacity_bytes: Maximum memory allocated to the in-memory KV prefix cache.
        temperature: Sampling temperature (0.0 for deterministic classification).
        max_tokens: Maximum tokens generated per report (48 is ample for level-anchored output).
        checkpoint_interval: Number of processed samples between intermediate disk saves.
    """

    input_excel_path: Path
    output_json_path: Path
    model_path: Path
    output_excel_path: Path | None = None
    patient_id_column: str = "Patient ID"
    text_column: str | None = None
    n_ctx: int = 8192
    n_batch: int = 512
    n_threads: int = 4
    n_gpu_layers: int = -1
    flash_attn: bool = True
    use_kv_cache: bool = True
    kv_cache_capacity_bytes: int = 512 * 1024 * 1024
    temperature: float = 0.0
    max_tokens: int = 48
    checkpoint_interval: int = 10
