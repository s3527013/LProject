"""
Local GGUF Model Discovery & Automated Download Helper.
"""

from pathlib import Path
from huggingface_hub import hf_hub_download

DEFAULT_MODEL_DIR = Path("llama_models")
DEFAULT_REPO_ID = "bartowski/Llama-3.2-1B-Instruct-GGUF"
DEFAULT_FILENAME = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"


def ensure_local_model(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
) -> Path:
    """Return path to a local GGUF model, downloading from Hugging Face only if missing."""
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    local_path = target_dir / filename

    if local_path.is_file() and local_path.stat().st_size > 0:
        print(f"Model already exists locally: {local_path.resolve()}")
        return local_path

    print(f"Downloading {filename} from {repo_id} into {target_dir.resolve()} ...")
    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(target_dir),
    )
    print(f"Download complete: {downloaded_path}")
    return Path(downloaded_path)
