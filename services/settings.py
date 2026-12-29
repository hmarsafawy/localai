from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

APP_DIR = Path(__file__).resolve().parent.parent

# Hugging Face's name for the task. Each task gets its own folder under
# `models_dir()`, because each lays its files out differently.
TEXT_GENERATION_TASK = "text-generation"
TEXT_TO_IMAGE_TASK = "text-to-image"


def data_dir() -> Path:
    """Where runtimes, models and the database live: the app's own folder unless
    configured otherwise."""
    configured = os.getenv("LOCALAI_DATA_DIR")
    return Path(configured).expanduser().resolve() if configured else APP_DIR


def llama_runtimes_dir() -> Path:
    return data_dir() / "runtimes" / "llama.cpp"


def sd_runtimes_dir() -> Path:
    """stable-diffusion.cpp's builds, which run image models."""
    return data_dir() / "runtimes" / "stable-diffusion.cpp"


def llama_converter_dir() -> Path:
    """llama.cpp's safetensors-to-GGUF converter for each build, and the Python
    environments it runs in. Next to the builds, not among them."""
    return data_dir() / "runtimes" / "llama.cpp-converter"


def models_dir() -> Path:
    """Downloaded models, which can be moved to a bigger drive on their own. The
    default isn't `models` because `<app>/models` is the Python package."""
    configured = os.getenv("LOCALAI_MODELS_DIR")
    return Path(configured).expanduser().resolve() if configured else data_dir() / "model-files"


def text_models_dir() -> Path:
    return models_dir() / TEXT_GENERATION_TASK


def image_models_dir() -> Path:
    """Image models, and in `_components` the VAEs and text encoders they share."""
    return models_dir() / TEXT_TO_IMAGE_TASK


def database_path() -> Path:
    """The app's SQLite database. It stays with the data rather than the models,
    because SQLite can't lock a file reliably on a network drive."""
    return data_dir() / "localai.db"


def saved_images_dir() -> Path:
    """The pictures made in conversations, which the database refers to."""
    return data_dir() / "images"


def llama_server_logs_dir() -> Path:
    return data_dir() / "logs" / "llama-server"


def image_logs_dir() -> Path:
    return data_dir() / "logs" / "stable-diffusion.cpp"


def github_token() -> str | None:
    return os.getenv("GITHUB_TOKEN") or None


def api_key() -> str | None:
    """What requests to `/v1`, `/chat`, `/tools`, `/conversations` and
    `/images` must send as a bearer token. None leaves them open."""
    return os.getenv("LOCALAI_API_KEY") or None
