"""`POST /v1/images/generations`: OpenAI's image API, for downloaded image
models. Nothing has to be started first: each request runs the model once
(services/image_generation.py). The app's errors are in OpenAI's format, as
for the rest of `/v1`."""

from __future__ import annotations

import base64
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import anyio
from anyio import to_thread
from fastapi import APIRouter, Depends, Request

from routes.inference_router import OpenAIError, require_api_key
from schemas.images import ImageData, ImageGenerationRequest, ImageGenerationResponse, ImageSettings
from services.github_runtimes import RuntimeConflictError, RuntimeNotFoundError
from services.image_generation import (
    GeneratedImage,
    ImageBusyError,
    ImageCancelledError,
    ImageGenerationError,
    ImageRequest,
    image_generation_service as service,
)
from services.model_downloads import LocalModelBusyError, LocalModelChoiceError, LocalModelNotFoundError

# How long a client should wait before asking again when the GPU is taken.
RETRY_AFTER_SECONDS = 30

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.post("/images/generations", response_model=ImageGenerationResponse)
async def generate_images(body: ImageGenerationRequest, request: Request) -> ImageGenerationResponse:
    """Makes `n` images of a `prompt`, and replies once they're all done, with
    each as a base64 PNG. The model is loaded for each request, so ask for
    several images at once with `n` rather than one by one.

    Requests take turns. If the GPU hasn't enough free memory, running chat
    models are paused once they've finished replying; the next message to one
    loads it again. Closing the connection stops the images being made."""
    images = await make_images(body, request)
    return ImageGenerationResponse(
        created=int(time.time()),
        data=[ImageData(b64_json=base64.b64encode(image.png).decode(), seed=image.seed) for image in images],
        size=body.size,
    )


async def make_images(body: ImageSettings, request: Request) -> list[GeneratedImage]:
    """Makes them, stopping if the client leaves. Raises OpenAIError if it can't."""
    width, height = body.dimensions()
    wanted = ImageRequest(
        prompt=body.prompt,
        model=body.model,
        negative_prompt=body.negative_prompt,
        width=width,
        height=height,
        count=body.n,
        steps=body.steps,
        cfg_scale=body.cfg_scale,
        seed=body.seed,
    )
    with image_errors():
        return await _generate(wanted, request)


@contextmanager
def image_errors() -> Iterator[None]:
    """Raises the service's errors as OpenAIErrors."""
    try:
        yield
    except (LocalModelNotFoundError, RuntimeNotFoundError) as error:
        raise OpenAIError(404, str(error), code="model_not_found") from error
    except LocalModelChoiceError as error:
        raise OpenAIError(400, str(error)) from error
    except (LocalModelBusyError, RuntimeConflictError) as error:
        raise OpenAIError(409, str(error)) from error
    except (ImageBusyError, ImageCancelledError) as error:
        raise OpenAIError(
            503, str(error), "server_error", "image_busy", headers={"Retry-After": str(RETRY_AFTER_SECONDS)}
        ) from error
    except ImageGenerationError as error:
        raise OpenAIError(500, str(error), "server_error", "image_generation_failed") from error


async def _generate(wanted: ImageRequest, request: Request) -> list[GeneratedImage]:
    """Runs it on a thread, and stops it if the client leaves."""
    cancelled = threading.Event()

    async def watch() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass
        cancelled.set()

    result: list[GeneratedImage] = []
    failure: Exception | None = None
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(watch)
        # Kept rather than raised here, where the task group would wrap it.
        try:
            result = await to_thread.run_sync(service.generate, wanted, cancelled)
        except Exception as error:
            failure = error
        tasks.cancel_scope.cancel()
    if failure is not None:
        raise failure
    return result
