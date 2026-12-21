"""Local GGUF inference engine using llama-cpp-python with native JSON Schema enforcement."""

import logging
import os
from pathlib import Path

from llama_cpp import Llama, LlamaRAMCache

from .config import AppConfig
from .schemas import CLASSIFICATION_JSON_SCHEMA

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path("llama_models")
DEFAULT_REPO_ID = "bartowski/google_medgemma-4b-it-GGUF"
DEFAULT_FILENAME = "google_medgemma-4b-it-Q4_K_M.gguf"


def ensure_local_model(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    filename: str = DEFAULT_FILENAME,
    repo_id: str = DEFAULT_REPO_ID,
    enforce_offline_after: bool = True,
) -> Path:
    """Verify a local GGUF model exists (downloading once if missing), then lock offline mode."""
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / filename

    if model_path.is_file() and model_path.stat().st_size > 0:
        logger.info("Model already exists locally: %s", model_path.resolve())
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        from huggingface_hub import hf_hub_download

        logger.info("Downloading %s from %s into %s ...", filename, repo_id, target_dir.resolve())
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(target_dir),
        )
        model_path = Path(downloaded)
        logger.info("Download complete: %s", model_path.resolve())

    if enforce_offline_after:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["DO_NOT_TRACK"] = "1"

    return model_path


class LocalLLMEngine:
    """Single-pass local GGUF classifier constrained by native JSON Schema decoding."""

    def __init__(self, config: AppConfig):
        if not Path(config.model_path).exists():
            raise FileNotFoundError(f"Model file not found at: {config.model_path}")

        self.config = config
        self.llm = Llama(
            model_path=str(config.model_path),
            n_ctx=config.n_ctx,
            n_gpu_layers=config.n_gpu_layers,
            n_batch=getattr(config, "n_batch", 512),
            flash_attn=getattr(config, "flash_attn", True),
            type_k=8,
            type_v=8,
            n_threads=config.n_threads,
            verbose=False,
        )

        if getattr(config, "use_kv_cache", True):
            capacity = getattr(config, "kv_cache_capacity_bytes", 512 * 1024 * 1024)
            self.llm.set_cache(LlamaRAMCache(capacity_bytes=capacity))

    def classify(self, report_text: str, system_prompt: str) -> str:
        """Return a JSON object string strictly adhering to `CLASSIFICATION_JSON_SCHEMA`."""
        response = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": report_text},
            ],
            response_format={
                "type": "json_object",
                "schema": CLASSIFICATION_JSON_SCHEMA,
            },
            temperature=self.config.temperature,
            max_tokens=512,  # Stops immediately at '}'; prevents truncation on pretty-printed JSON
        )

        return response["choices"][0]["message"]["content"]
    
