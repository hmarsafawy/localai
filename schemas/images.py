from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from schemas.downloads import OPTION_PATTERN, REPO_ID_PATTERN

DEFAULT_SIZE = "1024x1024"
MIN_SIDE = 256
MAX_SIDE = 2048
# Each model here works on blocks of 16 pixels.
SIDE_STEP = 16

_SIZE = re.compile(r"^(\d{1,5})x(\d{1,5})$")
IMAGE_MODEL_PATTERN = rf"{REPO_ID_PATTERN.removesuffix('$')}(?::{OPTION_PATTERN.removeprefix('^').removesuffix('$')})?$"


class ImageSettings(BaseModel):
    """What to make. Only `prompt` is needed."""

    prompt: str = Field(min_length=1, max_length=32_000)
    # A downloaded image model's repo, with `:quantization` when several of it
    # are downloaded. By default the only one there is.
    model: str | None = Field(default=None, pattern=IMAGE_MODEL_PATTERN, max_length=400)
    n: int = Field(default=1, ge=1, le=10)
    # `WIDTHxHEIGHT`, or `auto` for 1024x1024.
    size: str = DEFAULT_SIZE
    negative_prompt: str | None = Field(default=None, max_length=32_000)
    # By default, what suits the model.
    steps: int | None = Field(default=None, ge=1, le=150)
    cfg_scale: float | None = Field(default=None, ge=0, le=30)
    # By default, random. Image number i is made with `seed` + i.
    seed: int | None = Field(default=None, ge=0, le=2**31 - 11)

    @field_validator("size")
    @classmethod
    def _valid_size(cls, value: str) -> str:
        if value == "auto":
            return DEFAULT_SIZE
        match = _SIZE.match(value)
        if match is None:
            raise ValueError("size must look like 1024x1024, or be auto")
        if any(not MIN_SIDE <= int(side) <= MAX_SIDE or int(side) % SIDE_STEP for side in match.groups()):
            raise ValueError(f"each side must be a multiple of {SIDE_STEP} from {MIN_SIDE} to {MAX_SIDE}")
        return value

    def dimensions(self) -> tuple[int, int]:
        width, height = self.size.split("x")
        return int(width), int(height)


class ImageGenerationRequest(ImageSettings):
    """OpenAI's image request, with `negative_prompt`, `steps`, `cfg_scale` and
    `seed` added. Only `prompt` is needed. `model` is a downloaded image model's
    repo, with `:quantization` when several of it are downloaded; by default the
    only one there is. OpenAI's other fields, such as `quality`, are ignored."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "model": "leejet/Z-Image-Turbo-GGUF",
                    "prompt": "A lighthouse on a cliff at dusk, oil painting",
                    "size": DEFAULT_SIZE,
                }
            ]
        }
    )

    # Images aren't kept, so there's no URL to give for one.
    response_format: Literal["b64_json"] = "b64_json"
    output_format: Literal["png"] = "png"
    stream: Literal[False] = False


class ImageData(BaseModel):
    b64_json: str
    # What to send to make this image again, with `n` 1.
    seed: int


class ImageGenerationResponse(BaseModel):
    created: int
    data: list[ImageData]
    size: str
    output_format: str = "png"
