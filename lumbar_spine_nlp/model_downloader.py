"""Local GGUF Model Discovery & Automated Download Helper."""

import logging
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path("llama_models")
DEFAULT_REPO_ID = "bartowski/Llama-3.2-1B-Instruct-GGUF"
DEFAULT_FILENAME = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"


def ensure_local_model(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
    enforce_offline_after: bool = True,
) -> Path:
    """Return path to a local GGUF model, downloading from Hugging Face only if missing.

    Once verified locally, enforces offline environment flags so subsequent LLM
    inference operates strictly air-gapped from external network endpoints.
    """
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    local_path = target_dir / filename

    if local_path.is_file() and local_path.stat().st_size > 0:
        logger.info("Model already exists locally: %s", local_path.resolve())
    else:
        logger.info("Downloading %s from %s into %s ...", filename, repo_id, target_dir.resolve())
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(target_dir),
        )
        local_path = Path(downloaded_path)
        logger.info("Download complete: %s", local_path.resolve())

    if enforce_offline_after:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["DO_NOT_TRACK"] = "1"

    return local_path
