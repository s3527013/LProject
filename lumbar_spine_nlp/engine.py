import os
from pathlib import Path
from llama_cpp import Llama
from .config import AppConfig


def ensure_local_model(
    model_dir: Path = Path("llama_models"),
    filename: str = "qwen2.5-3b-instruct-q5_k_m.gguf",
    repo_id: str = "Qwen/Qwen2.5-3B-Instruct-GGUF",
) -> Path:
    """Verifies or downloads qwen2.5-3b-instruct-q5_k_m.gguf, then locks offline mode."""
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / filename

    if not model_path.exists():
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(model_dir),
        )
        model_path = Path(downloaded)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return model_path


class LocalLLMEngine:
    """Local offline GGUF engine using llama-cpp-python."""

    def __init__(self, config: AppConfig):
        if not Path(config.model_path).exists():
            raise FileNotFoundError(f"Model file not found at: {config.model_path}")

        self.config = config
        self.llm = Llama(
            model_path=str(config.model_path),
            n_ctx=config.n_ctx,
            n_gpu_layers=config.n_gpu_layers,
            n_threads=config.n_threads,
            verbose=False,
        )

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.llm.create_chat_completion(
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return response["choices"][0]["message"]["content"]
