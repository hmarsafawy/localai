"""Makes images with stable-diffusion.cpp's `sd-cli`, one process per request.

- Nothing is kept loaded between requests. An image model takes most of a GPU,
  and so does a chat model, so the memory is given back as soon as the images
  are written. The price is loading the model for every request.
- Requests take turns, and so does a paused chat model that's loading again
  (`LlamaServerService.gpu_turn`).
- Before `sd-cli` starts, chat models are paused, the oldest first, until the
  image model fits in the GPU's free memory (see `memory_needed`). Each finishes
  the reply it's in the middle of first, and its next request starts it again.
- `sd-cli` places the weights itself (`--auto-fit`, on by default): what doesn't
  fit on the GPU stays in RAM. It goes by the memory the driver says is free,
  which on Windows ignores what other programs use, so it's told what's really
  free (`--max-vram`).
- On Vulkan, the diffusion model runs without flash attention, which builds
  since about master-1304 turn on by themselves (`--attn-type auto`). It crashes
  `sd-cli` as sampling starts: seen with Z-Image on a Radeon RX 9070 XT, with
  master-1304, 1338, 1347 and 1352. Older builds have it off already.
- The prompt goes in a file rather than on the command line, where other
  programs could read it and where Windows limits its length.
"""

from __future__ import annotations

import logging
import random
import re
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from models.hardware import GpuInfo
from services.github_runtimes import (
    LaunchableRuntime,
    RuntimeConflictError,
    RuntimeNotFoundError,
    runtime_environment,
    same_gpu_name,
)
from services.hardware import HardwareService, hardware_service
from services.image_recipes import sampling_defaults
from services.llama_servers import LlamaServerService, llama_server_service, read_log_tail
from services.model_downloads import (
    AUTO,
    DIFFUSION_MODEL,
    IMAGE_HEADROOM_BYTES,
    LocalImageSelection,
    LocalModelBusyError,
    LocalModelChoiceError,
    LocalModelNotFoundError,
    ModelDownloadService,
    model_download_service,
)
from services.processes import NO_WINDOW, tie_to_app
from services.sd_runtime import SdRuntimeService, cli_binary_name, sd_runtime_service
from services.settings import image_logs_dir

logger = logging.getLogger(__name__)

GIB = 1024**3
# Left free of what `sd-cli` may use, as it does itself when it isn't told.
VRAM_MARGIN_BYTES = GIB // 2
MIN_VRAM_BUDGET_BYTES = GIB
# Requests that may wait for their turn. Each holds one of the app's threads.
MAX_WAITING = 8
# How long a chat model gets to finish its reply before the image is given up on.
REPLY_TIMEOUT_SECONDS = 180
# The driver can take a moment to count a stopped model's memory as free.
FREED_TIMEOUT_SECONDS = 5
POLL_SECONDS = 0.2
MAX_LOG_FILES = 30
FAILURE_SEARCH_LINES = 60
# `sd-cli` adds each image's position to the seed, in 32 bits to be safe.
MAX_SEED = 2**31 - 1

ATTENTION_OPTION = "--attn-type"

# `[ERROR  ] model.cpp:12   - message`, or in newer builds `[E] message --- model.cpp:12`.
_ERROR_LINE = re.compile(r"^\[E(?:RROR\s*)?\]\s*(?:\S+:\d+\s*-\s*)?(?P<message>.+?)(?:\s+---\s+\S+:\d+)?$")


class ImageGenerationError(Exception):
    """`sd-cli` ran and didn't make the images."""


class ImageBusyError(Exception):
    """The GPU can't be had right now. Trying again later can work."""


class ImageCancelledError(Exception):
    """The client left, or the app is shutting down."""


# Every way `ImageGenerationService` says it can't make an image.
IMAGE_ERRORS = (
    ImageBusyError,
    ImageCancelledError,
    ImageGenerationError,
    LocalModelBusyError,
    LocalModelChoiceError,
    LocalModelNotFoundError,
    RuntimeConflictError,
    RuntimeNotFoundError,
)


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    # `owner/name` or `owner/name:quantization`. None: the only one downloaded.
    model: str | None = None
    negative_prompt: str | None = None
    width: int = 1024
    height: int = 1024
    count: int = 1
    # Unset, the model's own (services/image_recipes.py), and a random seed.
    steps: int | None = None
    cfg_scale: float | None = None
    seed: int | None = None


@dataclass(frozen=True)
class GeneratedImage:
    png: bytes
    seed: int
    # The one that made it, as `owner/name:quantization`.
    model: str
    width: int
    height: int


def split_model_name(name: str | None) -> tuple[str | None, str]:
    """A model's repo and quantization. Repo ids can't have a colon."""
    if not name:
        return None, AUTO
    repo_id, _, quantization = name.partition(":")
    return repo_id, quantization or AUTO


def memory_needed(selection: LocalImageSelection) -> int:
    """The VRAM to have free before starting. The text encoders, the diffusion
    model and the VAE run one after the other, and each can leave the GPU when
    it's done, so what counts is the biggest of them rather than their sum. On
    top comes IMAGE_HEADROOM_BYTES for what it computes with. It's also what
    the download's `auto` quantization left room for."""
    files = [selection.model.size_bytes, *(component.size_bytes for component in selection.components)]
    return max(files) + IMAGE_HEADROOM_BYTES


def image_arguments(
    selection: LocalImageSelection,
    request: ImageRequest,
    seed: int,
    device: str | None,
    vram_free: int | None,
    extra: Sequence[str] = (),
) -> list[str]:
    """`sd-cli`'s arguments, to be run in the folder holding the prompt files."""
    names = (selection.repo_id, selection.base_model, Path(selection.model.path).name)
    defaults = sampling_defaults(selection.family, names)
    if defaults is None:
        raise LocalModelChoiceError(f"{selection.repo_id} is a {selection.family} model, which this app can't run.")
    arguments = ["--diffusion-model", selection.model.path]
    for component in selection.components:
        arguments += [f"--{component.flag}", component.path]
    arguments += ["--prompt-file", "prompt.txt"]
    if request.negative_prompt:
        arguments += ["--negative-prompt-file", "negative_prompt.txt"]
    arguments += ["--width", str(request.width), "--height", str(request.height)]
    arguments += ["--steps", str(request.steps or defaults.steps)]
    arguments += ["--cfg-scale", str(defaults.cfg_scale if request.cfg_scale is None else request.cfg_scale)]
    if defaults.sampling_method:
        arguments += ["--sampling-method", defaults.sampling_method]
    if defaults.flow_shift is not None:
        arguments += ["--flow-shift", str(defaults.flow_shift)]
    if defaults.sigmas is not None and request.steps in (None, defaults.steps):
        # They decide the number of steps, whatever `--steps` says.
        arguments += ["--sigmas", ",".join(map(str, defaults.sigmas))]
    arguments += ["--seed", str(seed), "--batch-count", str(request.count)]
    if device is not None and vram_free is not None:
        budget = max(vram_free - VRAM_MARGIN_BYTES, MIN_VRAM_BUDGET_BYTES)
        arguments += ["--max-vram", f"{device}={budget / GIB:.2f}"]
    return [*arguments, *extra, "--output", "image_%03d.png"]


def failure_reason(lines: list[str]) -> str | None:
    """The first error near the end of the log, which is the cause of the rest."""
    for line in lines[-FAILURE_SEARCH_LINES:]:
        match = _ERROR_LINE.match(line.strip())
        if match:
            return match["message"][:400]
    return None


def default_command(runtime: LaunchableRuntime) -> list[str]:
    return [str(runtime.directory / cli_binary_name())]


class ImageGenerationService:
    def __init__(
        self,
        runtimes: SdRuntimeService = sd_runtime_service,
        library: ModelDownloadService = model_download_service,
        hardware: HardwareService = hardware_service,
        chat_models: LlamaServerService = llama_server_service,
        logs_dir: Path | None = None,
        command: Callable[[LaunchableRuntime], list[str]] = default_command,
    ) -> None:
        self.runtimes = runtimes
        self.library = library
        self.chat_models = chat_models
        self._hardware = hardware
        self._logs_dir = logs_dir
        self._command = command
        self._lock = threading.Lock()
        self._waiting = 0
        # What the images being made need left alone.
        self._using: tuple[LocalImageSelection, str] | None = None
        self._shutdown = threading.Event()
        runtimes.add_busy_check(self._runtime_busy)
        library.add_busy_check(self._model_busy)

    @property
    def logs_dir(self) -> Path:
        return self._logs_dir or image_logs_dir()

    def check(self, model: str | None = None) -> None:
        """Raises one of IMAGE_ERRORS if there's no such model to make images
        with, or no build to run it. It doesn't wait for the GPU."""
        self.library.local_image_selection(*split_model_name(model))
        self.runtimes.launchable()

    def generate(self, request: ImageRequest, cancelled: threading.Event) -> list[GeneratedImage]:
        """Makes the images, returning once they're done. Setting `cancelled`
        stops it, wherever it has got to."""
        # So a bad request fails now, not when its turn comes.
        self.check(request.model)
        repo_id, quantization = split_model_name(request.model)
        with self._turn(cancelled):
            selection = self.library.local_image_selection(repo_id, quantization)
            runtime = self.runtimes.launchable()
            with self._lock:
                # From here its files and build can't be deleted.
                self._using = (selection, runtime.id)
            try:
                self._check_still_there(selection, runtime)
                device, free = self._make_room(selection, runtime, cancelled)
                return self._run(selection, runtime, request, device, free, cancelled)
            finally:
                with self._lock:
                    self._using = None

    def shutdown(self) -> None:
        """Stops the images being made, and any waiting."""
        self._shutdown.set()

    def wait_until_idle(self, timeout: float = 10) -> None:
        """After `shutdown`: until `sd-cli` has gone, which takes a moment."""
        deadline = time.monotonic() + timeout
        while self._using is not None and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS / 4)

    # Taking turns

    def _check_cancelled(self, cancelled: threading.Event) -> None:
        if cancelled.is_set() or self._shutdown.is_set():
            raise ImageCancelledError("The request was cancelled.")

    @contextmanager
    def _turn(self, cancelled: threading.Event) -> Iterator[None]:
        with self._lock:
            if self._waiting >= MAX_WAITING:
                raise ImageBusyError(f"{self._waiting} image requests are waiting already. Try again later.")
            self._waiting += 1
        try:
            while not self.chat_models.gpu_turn.acquire(timeout=POLL_SECONDS):
                self._check_cancelled(cancelled)
        finally:
            with self._lock:
                self._waiting -= 1
        try:
            self._check_cancelled(cancelled)
            yield
        finally:
            self.chat_models.gpu_turn.release()

    def _check_still_there(self, selection: LocalImageSelection, runtime: LaunchableRuntime) -> None:
        """The files were looked up before they were marked as in use, so a
        delete could have come in between. One that comes after is refused."""
        for path in (selection.model.path, *(component.path for component in selection.components)):
            if not Path(path).is_file():
                raise LocalModelNotFoundError(f"{selection.repo_id} has just been deleted.")
        if not Path(self._command(runtime)[0]).is_file():
            raise RuntimeConflictError(f"{runtime.id} has no {cli_binary_name()}. Install another build.")

    # Making room

    def _make_room(
        self, selection: LocalImageSelection, runtime: LaunchableRuntime, cancelled: threading.Event
    ) -> tuple[str | None, int | None]:
        """Pauses chat models until the image model fits. Returns the device it
        will run on and what's free there, each None if it isn't known."""
        if runtime.backend == "cpu":
            return None, None
        gpus = self._gpus()
        device = self.runtimes.current_device(runtime, gpus)
        gpu = next((gpu for gpu in gpus if device and same_gpu_name(device.name, gpu.name)), None)
        name = gpu.name if gpu else None
        needed = memory_needed(selection)
        free = self._free(name)
        for server in self.chat_models.on_gpu(name):
            # With the free memory unknown, the chat model can only be assumed
            # to be in the way.
            if free is not None and free >= needed:
                break
            self._wait_for_reply(server.id, server.model_name, cancelled)
            logger.info(
                "Pausing %s to make an image: %s needs %d MiB and %s MiB is free",
                server.model_name,
                selection.repo_id,
                needed // 1024**2,
                "an unknown number of" if free is None else free // 1024**2,
            )
            self.chat_models.pause(server.id)
            free = self._free_after_pause(name, free, needed)
        return device.id if device else None, free

    def _wait_for_reply(self, server_id: str, name: str, cancelled: threading.Event) -> None:
        deadline = time.monotonic() + REPLY_TIMEOUT_SECONDS
        while self.chat_models.is_replying(server_id):
            if time.monotonic() > deadline:
                raise ImageBusyError(f"{name} is still replying, and the image needs its GPU memory. Try again later.")
            self._check_cancelled(cancelled)
            time.sleep(POLL_SECONDS)

    def _gpus(self) -> list[GpuInfo]:
        try:
            return list(self._hardware.get_hardware().gpus)
        except Exception:
            logger.exception("Could not read the GPUs to make an image")
            return []

    def _free(self, gpu_name: str | None) -> int | None:
        # Two identical cards can't be told apart, so the fuller one counts.
        known = [
            gpu.vram_free_bytes for gpu in self._gpus() if gpu.name == gpu_name and gpu.vram_free_bytes is not None
        ]
        return min(known) if known else None

    def _free_after_pause(self, gpu_name: str | None, before: int | None, needed: int) -> int | None:
        """Waits for the memory to show as free, until it's enough or has gone
        up and stopped there."""
        if before is None:
            return self._free(gpu_name)
        deadline = time.monotonic() + FREED_TIMEOUT_SECONDS
        last = before
        while True:
            free = self._free(gpu_name)
            if free is None or free >= needed or (free > before and free <= last) or time.monotonic() > deadline:
                return free
            last = free
            time.sleep(POLL_SECONDS)

    # Running sd-cli

    def _run(
        self,
        selection: LocalImageSelection,
        runtime: LaunchableRuntime,
        request: ImageRequest,
        device: str | None,
        vram_free: int | None,
        cancelled: threading.Event,
    ) -> list[GeneratedImage]:
        # Always given, since sd-cli's own is 42 every time.
        seed = random.randint(0, MAX_SEED - request.count) if request.seed is None else request.seed
        extra: list[str] = []
        if runtime.backend == "vulkan" and self.runtimes.cli_has_option(runtime, ATTENTION_OPTION):
            extra = [ATTENTION_OPTION, "auto,diffusion=off"]
        command = [*self._command(runtime), *image_arguments(selection, request, seed, device, vram_free, extra)]
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._prune_logs()
        log_path = self.logs_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:12]}.log"
        with tempfile.TemporaryDirectory(prefix="localai-image-", ignore_cleanup_errors=True) as folder:
            work = Path(folder)
            (work / "prompt.txt").write_text(request.prompt, encoding="utf-8", newline="")
            if request.negative_prompt:
                (work / "negative_prompt.txt").write_text(request.negative_prompt, encoding="utf-8", newline="")
            with open(log_path, "wb") as log:
                log.write(f"> {subprocess.list2cmdline(command)}\n\n".encode())
                log.flush()
                try:
                    process = subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=work,
                        env=runtime_environment(runtime.directory, runtime.backend),
                        creationflags=NO_WINDOW,
                    )
                except OSError as error:
                    raise ImageGenerationError(f"Couldn't start sd-cli from {runtime.id}: {error}") from error
            tie_to_app(process)
            exit_code = self._wait(process, cancelled)
            images = [path.read_bytes() for path in sorted(work.glob("image_*.png"))]
        if exit_code != 0 or len(images) != request.count:
            reason = failure_reason(read_log_tail(log_path, FAILURE_SEARCH_LINES))
            cause = f": {reason}" if reason else f". Its log may say why: {log_path.name}"
            if exit_code == 0:
                made = f"made {len(images)} of {request.count} images"
            else:
                # Killed by a signal, or by an exception on Windows.
                made = "crashed" if exit_code < 0 or exit_code >= 0xC0000000 else "failed"
            raise ImageGenerationError(f"sd-cli {made} (exit code {exit_code}){cause}")
        model = f"{selection.repo_id}:{selection.model.id}"
        return [
            GeneratedImage(png, seed + index, model, request.width, request.height) for index, png in enumerate(images)
        ]

    def _wait(self, process: subprocess.Popen[bytes], cancelled: threading.Event) -> int:
        try:
            while True:
                try:
                    return process.wait(POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    self._check_cancelled(cancelled)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def _prune_logs(self) -> None:
        logs = sorted(self.logs_dir.glob("*.log"), key=lambda path: path.name, reverse=True)
        for old in logs[MAX_LOG_FILES - 1 :]:
            try:
                old.unlink()
            except OSError:
                pass  # Open in an editor, say. It'll go next time.

    # What the images being made need left alone

    def _runtime_busy(self, runtime_id: str) -> str | None:
        with self._lock:
            if self._using is not None and self._using[1] == runtime_id:
                return f"{runtime_id} is making an image. Try again once it's done."
        return None

    def _model_busy(self, repo_id: str, options: set[tuple[str, str]] | None) -> str | None:
        with self._lock:
            if self._using is None:
                return None
            selection = self._using[0]
        if selection.repo_id.casefold() != repo_id.casefold():
            return None
        if options is not None and (DIFFUSION_MODEL, selection.model.id) not in options:
            return None
        return f"{repo_id} is making an image. Try again once it's done."


image_generation_service = ImageGenerationService()
