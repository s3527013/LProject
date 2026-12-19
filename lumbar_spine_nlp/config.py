from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppConfig:
    input_excel_path: Path
    output_json_path: Path
    model_path: Path
    n_ctx: int = 4096
    n_threads: int = 8
    n_gpu_layers: int = 0
    temperature: float = 0.0
    max_tokens: int = 1024
    max_retries: int = 2
    checkpoint_interval: int = 10
