import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppConfig:
    input_excel_path: Path
    output_json_path: Path
    model_path: Path = Path("llama_models\Llama-3.2-1B-Instruct-Q4_K_M.gguf")

    # Provider settings: "local", "gemini", or "openai"
    provider: str = "gemini"
    model_name: str = "gemini-2.5-flash"
    api_key: str | None = None
    base_url: str = "https://googleapis.com"

    # Local GGUF model parameters
    n_ctx: int = 4096
    n_threads: int = 8
    n_gpu_layers: int = 0

    # Shared inference & pipeline parameters
    temperature: float = 0.0
    max_tokens: int = 1024
    max_retries: int = 2
    checkpoint_interval: int = 10

    def resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.provider == "gemini":
            return os.environ.get("GEMINI_API_KEY")
        if self.provider == "openai":
            return os.environ.get("OPENAI_API_KEY")
        return None
