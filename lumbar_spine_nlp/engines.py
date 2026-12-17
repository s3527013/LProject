import os
from pathlib import Path
from typing import Protocol
from openai import OpenAI
from .config import AppConfig


class BaseLLMEngine(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        ...


def ensure_local_model(
    model_dir: Path = Path("models"),
    filename: str = "qwen2.5-3b-instruct-q5_k_m.gguf",
    repo_id: str = "Qwen/Qwen2.5-3B-Instruct-GGUF",
) -> Path:
    """Verifies or downloads the GGUF model, then locks HuggingFace offline mode."""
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
    """Offline GGUF inference engine powered by llama-cpp-python."""

    def __init__(self, config: AppConfig):
        from llama_cpp import Llama

        if not config.model_path or not Path(config.model_path).exists():
            raise FileNotFoundError(f"Local model not found at: {config.model_path}")

        self.config = config
        self.llm = Llama(
            model_path=str(config.model_path),
            n_ctx=config.n_ctx,
            n_threads=config.n_threads,
            n_gpu_layers=config.n_gpu_layers,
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


class OpenAICompatibleEngine:
    """Blended cloud engine supporting Gemini (via Gemini base URL) and OpenAI."""

    def __init__(self, config: AppConfig):
        self.config = config
        api_key = config.resolve_api_key()
        if not api_key:
            raise ValueError(
                f"Missing API key for provider '{config.provider}'. "
                "Set GEMINI_API_KEY / OPENAI_API_KEY or pass api_key in AppConfig."
            )

        client_kwargs = {"api_key": api_key}
        if config.provider == "gemini" or config.base_url:
            client_kwargs["base_url"] = config.base_url

        self.client = OpenAI(**client_kwargs)

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.config.model_name,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return response.choices[0].message.content


def build_engine(config: AppConfig) -> BaseLLMEngine:
    """Returns LocalLLMEngine or OpenAICompatibleEngine based on config.provider."""
    provider = config.provider.lower()
    if provider == "local":
        return LocalLLMEngine(config=config)
    if provider in {"gemini", "openai"}:
        return OpenAICompatibleEngine(config=config)
    raise ValueError(f"Unsupported provider: {config.provider}")
