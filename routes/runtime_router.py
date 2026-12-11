from anyio import to_thread
from fastapi import APIRouter, Body, HTTPException, Path, Response, status

from models.jobs import JobInfo
from models.runtime import LlamaConverters
from routes.runtime_routes import RUNTIME_ERRORS, add_runtime_routes, map_runtime_error
from schemas.runtime import (
    TAG_PATTERN,
    VERSION_PATTERN,
    ConverterInstallRequest,
    JobResponse,
    LlamaConvertersResponse,
    RuntimeInstallRequest,
)
from services.llama_converter import ConverterSpaceError, llama_converter_service as converter
from services.llama_runtime import llama_runtime_service as service

router = APIRouter()

add_runtime_routes(
    router,
    lambda: service,
    install_request=RuntimeInstallRequest,
    version_pattern=VERSION_PATTERN,
    versions="`stable`, `latest`, a stable version such as `v0.8.0`, or a build such as `b11960`",
)

_CONVERTER_ERRORS: tuple[type[Exception], ...] = (*RUNTIME_ERRORS, ConverterSpaceError)


def _map_converter_error(error: Exception) -> HTTPException:
    if isinstance(error, ConverterSpaceError):
        return HTTPException(status_code=507, detail=str(error))
    return map_runtime_error(error)


@router.get("/converter", response_model=LlamaConvertersResponse)
async def get_converters() -> LlamaConverters:
    """llama.cpp's converter from Hugging Face safetensors to GGUF, for each
    build it's set up for, and what each can convert. `ready` says whether the
    active build's is set up."""
    return await to_thread.run_sync(converter.status)


@router.post("/converter/install", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
async def install_converter(request: ConverterInstallRequest | None = Body(default=None)) -> JobInfo:
    """Sets up the converter for a build, the active one by default, and returns
    its job to follow at `/jobs/{job_id}/events`. It downloads the build's source
    (about 40 MB) and, unless another build's converter already has one that
    fits, a Python environment with PyTorch (about 1 GB)."""
    options = request or ConverterInstallRequest()
    try:
        return await to_thread.run_sync(converter.start_install, options.runtime_id)
    except _CONVERTER_ERRORS as error:
        raise _map_converter_error(error) from error


@router.delete("/converter/{tag}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_converter(tag: str = Path(pattern=TAG_PATTERN, max_length=20)) -> Response:
    """Removes a build's converter, and its Python environment unless another
    build's converter uses it too."""
    try:
        await to_thread.run_sync(converter.delete, tag)
    except _CONVERTER_ERRORS as error:
        raise _map_converter_error(error) from error
    return Response(status_code=status.HTTP_204_NO_CONTENT)
