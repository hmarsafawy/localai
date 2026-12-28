from __future__ import annotations

from pydantic import BaseModel, Field


class LocalModelOption(BaseModel):
    """One downloaded (or partly downloaded) quantization or vision encoder."""

    id: str
    label: str
    quantization: str | None = None
    variant: str | None = None
    status: str = "incomplete"  # "complete" | "incomplete"
    # What llama-server is given. For a split model it's the first file, and it
    # finds the others next to it.
    path: str
    # Repo paths, which are also their paths inside the model's directory.
    files: list[str] = Field(default_factory=list)
    shards: int = 1
    size_bytes: int = 0
    bytes_on_disk: int = 0
    # Made here from the repo's safetensors, which had no GGUF. Until it's
    # done, `size_bytes` is an estimate.
    converted: bool = False


class LocalComponent(BaseModel):
    """A file an image model needs besides its own, such as its VAE or a text
    encoder. Models that need the same file share one copy."""

    # The `sd-cli` flag it's given with: `vae`, `clip_l`, `t5xxl` or `llm`.
    flag: str
    repo_id: str
    # Its path in that repo.
    file: str
    status: str = "incomplete"  # "complete" | "incomplete"
    path: str
    size_bytes: int = 0
    bytes_on_disk: int = 0


class LocalModel(BaseModel):
    repo_id: str
    task: str
    directory: str
    # What its own folder holds. Shared components aren't counted.
    size_on_disk_bytes: int = 0
    quantizations: list[LocalModelOption] = Field(default_factory=list)
    vision_encoders: list[LocalModelOption] = Field(default_factory=list)
    # An image model's: which stable-diffusion.cpp model it is (`FLUX.1`).
    image_family: str | None = None
    # The repo its GGUFs were made from, when that's known.
    base_model: str | None = None
    components: list[LocalComponent] = Field(default_factory=list)


class ModelLibrary(BaseModel):
    """Every model on this machine that the app downloaded."""

    models_dir: str
    free_bytes: int | None = None
    # Every model's files, and the components image models share, once each.
    size_on_disk_bytes: int = 0
    models: list[LocalModel] = Field(default_factory=list)
