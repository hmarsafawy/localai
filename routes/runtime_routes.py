"""The routes every engine's runtimes have: what's installed and on offer,
installing with a job to follow, switching and deleting. Each engine's router
adds these, and anything of its own."""

from collections.abc import Callable

from anyio import to_thread
from fastapi import APIRouter, Body, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from models.jobs import JobInfo
from models.runtime import AvailableBuilds, InstalledRuntimes
from routes.job_events import EVENT_STREAM_RESPONSES, job_events
from schemas.runtime import (
    AvailableBuildsResponse,
    InstalledRuntimesResponse,
    JobResponse,
    RuntimeActivateRequest,
)
from services.github_runtimes import (
    GitHubRateLimitError,
    GitHubRuntimeService,
    GitHubUnavailableError,
    RuntimeConflictError,
    RuntimeNotFoundError,
)

NO_SUCH_JOB = "No such job. Jobs don't survive a restart of the app."

RUNTIME_ERRORS: tuple[type[Exception], ...] = (
    RuntimeNotFoundError,
    RuntimeConflictError,
    GitHubRateLimitError,
    GitHubUnavailableError,
)


def map_runtime_error(error: Exception) -> HTTPException:
    if isinstance(error, RuntimeNotFoundError):
        return HTTPException(status_code=404, detail=str(error))
    if isinstance(error, RuntimeConflictError):
        return HTTPException(status_code=409, detail=str(error))
    if isinstance(error, GitHubRateLimitError):
        return HTTPException(status_code=429, detail=str(error))
    return HTTPException(status_code=502, detail=str(error))


def add_runtime_routes(
    router: APIRouter,
    service: Callable[[], GitHubRuntimeService],
    *,
    install_request: type[BaseModel],
    version_pattern: str,
    versions: str,
) -> None:
    """`service` is looked up on every request, so tests can swap it.
    `versions` describes what `version` can be, for the docs."""
    default_version = install_request.model_fields["version"].default

    @router.get("", response_model=InstalledRuntimesResponse)
    async def list_runtimes(refresh: bool = Query(default=False)) -> InstalledRuntimes:
        """Installed builds, which is active, and whether a newer one is out.
        Works offline. `refresh=true` re-tests every build on this machine."""
        return await to_thread.run_sync(service().list_installed, refresh)

    @router.get(
        "/available",
        response_model=AvailableBuildsResponse,
        description=(
            "The builds of a release that can run on this OS and CPU, best first, each with the reason "
            f"for its place. `version` is {versions}."
        ),
    )
    async def list_available_builds(
        version: str = Query(default=default_version, pattern=version_pattern),
    ) -> AvailableBuilds:
        try:
            return await to_thread.run_sync(service().available, version)
        except RUNTIME_ERRORS as error:
            raise map_runtime_error(error) from error

    @router.post(
        "/install",
        response_model=JobResponse,
        status_code=status.HTTP_202_ACCEPTED,
        description=(
            "Starts an install in the background and returns its job to follow. An empty request installs "
            f"`{default_version}` in the best build for this machine. With `backend=auto`, a build that "
            "can't see the GPU is dropped for the next best."
        ),
    )
    async def install_runtime(request: install_request | None = Body(default=None)) -> JobInfo:  # type: ignore[valid-type]
        options = request or install_request()
        try:
            return await to_thread.run_sync(
                service().start_install,
                options.version,  # type: ignore[attr-defined]
                options.backend,  # type: ignore[attr-defined]
                options.activate,  # type: ignore[attr-defined]
            )
        except RUNTIME_ERRORS as error:
            raise map_runtime_error(error) from error

    @router.get("/jobs", response_model=list[JobResponse])
    async def list_jobs() -> list[JobInfo]:
        """Every install since the app started, newest first."""
        return service().jobs.all_jobs()

    @router.get("/jobs/{job_id}", response_model=JobResponse)
    async def get_job(job_id: str) -> JobInfo:
        job = service().jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=NO_SUCH_JOB)
        return job

    @router.get("/jobs/{job_id}/events", response_class=StreamingResponse, responses=EVENT_STREAM_RESPONSES)
    async def follow_job(job_id: str) -> StreamingResponse:
        """The job's progress as it happens, as server-sent events, instead of
        polling `GET /jobs/{job_id}`. It ends once the job has finished."""
        return job_events(service().jobs, job_id, NO_SUCH_JOB)

    @router.delete("/jobs/{job_id}", response_model=JobResponse)
    async def cancel_job(job_id: str) -> JobInfo:
        """Asks a job to stop. What it already downloaded is kept, so installing
        the same build again picks up from there."""
        job = service().jobs.cancel(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=NO_SUCH_JOB)
        return job

    @router.put("/active", response_model=InstalledRuntimesResponse)
    async def set_active_runtime(request: RuntimeActivateRequest) -> InstalledRuntimes:
        """Switches to an installed build, which must run on this machine."""
        try:
            return await to_thread.run_sync(service().set_active, request.id)
        except RUNTIME_ERRORS as error:
            raise map_runtime_error(error) from error

    @router.delete("/{runtime_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_runtime(runtime_id: str) -> Response:
        """Removes an installed build. The active one has to be switched away from first."""
        try:
            await to_thread.run_sync(service().delete, runtime_id)
        except RUNTIME_ERRORS as error:
            raise map_runtime_error(error) from error
        return Response(status_code=status.HTTP_204_NO_CONTENT)
