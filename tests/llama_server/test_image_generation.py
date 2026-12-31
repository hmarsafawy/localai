"""`POST /v1/images/generations`, how it takes turns on the GPU with chat
models, `POST /chat/images`, which keeps the images in a conversation, and the
tool a chat model makes them with. `sd-cli` is `FAKE_CLI`, which does what its
"model" file says, and llama-server is `FAKE_SERVER`."""

from __future__ import annotations

import base64
import json
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import psutil
import pytest
from fastapi.testclient import TestClient

import main
import routes.chat_router as chat_router
import routes.image_router as image_router
import routes.inference_router as inference_router
import services.chat_tools as tools_module
import services.conversations as conversations_module
import services.image_generation as images_module
import services.saved_images as saved_images_module
from main import app
from models.downloads import LocalComponent, LocalModelOption
from models.hardware import GpuInfo
from models.runtime import RuntimeDevice
from services.conversations import image_note
from services.image_generation import (
    GIB,
    ImageBusyError,
    ImageCancelledError,
    ImageGenerationError,
    ImageGenerationService,
    ImageRequest,
    failure_reason,
    image_arguments,
    memory_needed,
    split_model_name,
)
from services.llama_runtime import LaunchableRuntime, RuntimeNotFoundError
from services.llama_servers import LlamaServerService, ModelNotRunningError, ModelPausedError
from services.model_downloads import LocalImageSelection, LocalModelNotFoundError
from services.saved_images import SavedImages, saved_images
from tests.llama_server.fakes import (
    PYTHON,
    REPO,
    FakeHardware,
    FakeLibrary,
    app_served,
    last_request,
    local_proxy,
    running,
)

IMAGE_REPO = "leejet/Z-Image-Turbo-GGUF"
SD_RUNTIME = "sd-master-1352-400a530-bin-win-vulkan-x64"
CARD = "AMD Radeon RX 9070 XT"

FAKE_CLI = r"""
import json, os, sys, time

args = sys.argv[1:]
def value(flag):
    return args[args.index(flag) + 1] if flag in args else None

model = value("--diffusion-model")
with open(model, encoding="utf-8") as file:
    behaviour = json.loads(file.read() or "{}")
with open(value("--prompt-file"), encoding="utf-8", newline="") as file:
    prompt = file.read()
with open(model + ".runs.jsonl", "a", encoding="utf-8") as record:
    record.write(json.dumps({"args": args, "prompt": prompt, "pid": os.getpid(), "started": time.time()}) + "\n")
print("[INFO ] main.cpp:10 - loading", flush=True)
time.sleep(behaviour.get("seconds", 0))
if "fail" in behaviour:
    print("[ERROR] stable-diffusion.cpp:99   - " + behaviour["fail"], flush=True)
    print("[ERROR] main.cpp:700 - new_sd_ctx_t failed", flush=True)
    sys.exit(1)
for index in range(behaviour.get("makes", int(value("--batch-count")))):
    with open(value("--output") % index, "wb") as image:
        image.write(b"\x89PNG image %d" % index)
"""


class FakeSdRuntimes:
    def __init__(self, runtime: LaunchableRuntime | None) -> None:
        self.runtime = runtime
        self.device: RuntimeDevice | None = RuntimeDevice(id="Vulkan0", name=CARD)
        self.checks: list[Callable[[str], str | None]] = []
        self.options = {"--attn-type"}

    def add_busy_check(self, check: Callable[[str], str | None]) -> None:
        self.checks.append(check)

    def launchable(self) -> LaunchableRuntime:
        if self.runtime is None:
            raise RuntimeNotFoundError("No stable-diffusion.cpp runtime is active.")
        return self.runtime

    def cli_has_option(self, runtime: LaunchableRuntime, option: str) -> bool:
        return option in self.options

    def current_device(self, runtime: LaunchableRuntime, gpus: list[GpuInfo]) -> RuntimeDevice | None:
        return self.device


class FakeImageLibrary:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.selection: LocalImageSelection | None = None
        self.asked: list[tuple[str | None, str]] = []
        self.checks: list = []

    def add_busy_check(self, check) -> None:
        self.checks.append(check)

    def add(self, size_bytes: int = 4 * GIB, **behaviour) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        model, vae, llm = (self.folder / name for name in ("z_image_turbo-Q4_K.gguf", "ae.safetensors", "qwen.gguf"))
        model.write_text(json.dumps(behaviour), encoding="utf-8")
        vae.write_bytes(b"vae")
        llm.write_bytes(b"llm")
        self.selection = LocalImageSelection(
            repo_id=IMAGE_REPO,
            family="Z-Image",
            base_model="Tongyi-MAI/Z-Image-Turbo",
            model=LocalModelOption(id="Q4_K", label="Q4_K", status="complete", path=str(model), size_bytes=size_bytes),
            components=(
                LocalComponent(flag="vae", repo_id="a/b", file="ae", status="complete", path=str(vae), size_bytes=1),
                LocalComponent(flag="llm", repo_id="c/d", file="llm", status="complete", path=str(llm), size_bytes=2),
            ),
        )
        return model

    def local_image_selection(self, repo_id: str | None = None, quantization: str = "auto") -> LocalImageSelection:
        self.asked.append((repo_id, quantization))
        if self.selection is None:
            raise LocalModelNotFoundError("No image model is in the library.")
        return self.selection


@pytest.fixture
def image_library(tmp_path: Path) -> FakeImageLibrary:
    return FakeImageLibrary(tmp_path / "image-files")


@pytest.fixture
def sd_runtimes(tmp_path: Path) -> FakeSdRuntimes:
    return FakeSdRuntimes(LaunchableRuntime(id=SD_RUNTIME, directory=tmp_path, backend="vulkan", gpu_device="Vulkan0"))


@pytest.fixture
def images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sd_runtimes: FakeSdRuntimes,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
    service: LlamaServerService,
) -> ImageGenerationService:
    monkeypatch.setattr(images_module, "POLL_SECONDS", 0.02)
    monkeypatch.setattr(images_module, "FREED_TIMEOUT_SECONDS", 0.2)
    fake = tmp_path / "fake_sd_cli.py"
    fake.write_text(FAKE_CLI, encoding="utf-8")
    return ImageGenerationService(
        runtimes=sd_runtimes,  # type: ignore[arg-type]
        library=image_library,  # type: ignore[arg-type]
        hardware=hardware,  # type: ignore[arg-type]
        chat_models=service,
        logs_dir=tmp_path / "image-logs",
        command=lambda runtime: [PYTHON, str(fake)],
    )


@pytest.fixture
def api(images: ImageGenerationService, service: LlamaServerService, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(image_router, "service", images)
    monkeypatch.setattr(chat_router, "image_service", images)
    monkeypatch.setattr(tools_module, "image_service", images)
    monkeypatch.setattr(inference_router, "servers", service)
    monkeypatch.setattr(inference_router, "proxy", local_proxy())
    monkeypatch.delenv("LOCALAI_API_KEY", raising=False)
    return TestClient(app)


def card(free_gib: float) -> GpuInfo:
    return GpuInfo(
        name=CARD, vendor="amd", kind="discrete", vram_total_bytes=16 * GIB, vram_free_bytes=int(free_gib * GIB)
    )


def free_once_stopped(hardware: FakeHardware, service: LlamaServerService, taken: float, freed: float) -> None:
    """A card whose free memory goes from `taken` to `freed` GiB once no chat model is up."""

    def get_hardware() -> SimpleNamespace:
        up = any(server.status in ("starting", "ready", "stopping") for server in service.all_servers())
        return SimpleNamespace(gpus=[card(taken if up else freed)])

    hardware.get_hardware = get_hardware  # type: ignore[method-assign]


def runs(model: Path) -> list[dict]:
    path = Path(f"{model}.runs.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def value(run: dict, flag: str) -> str | None:
    return run["args"][run["args"].index(flag) + 1] if flag in run["args"] else None


def until(condition: Callable[[], object], timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def in_background(work: Callable[[], object]) -> tuple[threading.Thread, list]:
    """Runs it on a thread. The list gets its result, or what it raised."""
    outcome: list = []

    def run() -> None:
        try:
            outcome.append(work())
        except Exception as error:
            outcome.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


# Making images


def test_images_come_back_as_base64(api: TestClient, image_library: FakeImageLibrary, hardware: FakeHardware) -> None:
    model = image_library.add()
    hardware.gpus = [card(15)]
    response = api.post(
        "/v1/images/generations",
        json={
            "model": f"{IMAGE_REPO}:Q4_K",
            "prompt": 'Un café, "déjà vu" 日本\nsecond line',
            "n": 2,
            "size": "768x1024",
            "seed": 7,
            "quality": "high",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [base64.b64decode(image["b64_json"]) for image in body["data"]] == [b"\x89PNG image 0", b"\x89PNG image 1"]
    assert [image["seed"] for image in body["data"]] == [7, 8]
    assert (body["size"], body["output_format"]) == ("768x1024", "png")
    assert image_library.asked[-1] == (IMAGE_REPO, "Q4_K")

    (run,) = runs(model)
    # As it was written, and not on the command line.
    assert run["prompt"] == 'Un café, "déjà vu" 日本\nsecond line'
    assert not any("café" in argument for argument in run["args"])
    assert (value(run, "--width"), value(run, "--height"), value(run, "--batch-count")) == ("768", "1024", "2")
    # Z-Image Turbo's own settings.
    assert (value(run, "--steps"), value(run, "--cfg-scale")) == ("8", "1.0")
    assert Path(value(run, "--vae") or "").name == "ae.safetensors"
    assert Path(value(run, "--llm") or "").name == "qwen.gguf"
    # 15 GiB free, less half a GiB.
    assert value(run, "--max-vram") == "Vulkan0=14.50"


def test_only_a_prompt_is_needed_and_the_seed_changes(
    api: TestClient, image_library: FakeImageLibrary, hardware: FakeHardware
) -> None:
    model = image_library.add()
    hardware.gpus = [card(15)]
    seeds = {api.post("/v1/images/generations", json={"prompt": "a cat"}).json()["data"][0]["seed"] for _ in range(2)}
    assert len(seeds) == 2
    assert {int(value(run, "--seed") or -1) for run in runs(model)} == seeds
    assert value(runs(model)[0], "--width") == "1024"
    assert image_library.asked[-1] == (None, "auto")


def test_settings_asked_for_replace_the_models_own(image_library: FakeImageLibrary) -> None:
    image_library.add()
    assert image_library.selection is not None
    request = ImageRequest("a cat", negative_prompt="dogs", steps=30, cfg_scale=0.0)
    arguments = image_arguments(image_library.selection, request, 1, None, None)
    run = {"args": arguments}
    assert (value(run, "--steps"), value(run, "--cfg-scale")) == ("30", "0.0")
    assert value(run, "--negative-prompt-file") == "negative_prompt.txt"
    assert "--max-vram" not in arguments


def test_a_set_schedule_is_only_used_for_its_own_number_of_steps(image_library: FakeImageLibrary) -> None:
    image_library.add()
    assert image_library.selection is not None
    turbo = replace(image_library.selection, family="Qwen-Image 2.1", base_model="Qwen/Qwen-Image-2.1-Turbo")

    def schedule(steps: int | None) -> str | None:
        return value({"args": image_arguments(turbo, ImageRequest("a cat", steps=steps), 1, None, None)}, "--sigmas")

    levels = schedule(None)
    assert levels is not None and levels.startswith("1.0,0.978453,") and levels.endswith(",0.0")
    assert schedule(8) == levels
    assert schedule(12) is None


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"prompt": ""},
        {"prompt": "a cat", "n": 0},
        {"prompt": "a cat", "n": 11},
        {"prompt": "a cat", "size": "1000x1000"},
        {"prompt": "a cat", "size": "128x128"},
        {"prompt": "a cat", "size": "4096x4096"},
        {"prompt": "a cat", "size": "big"},
        {"prompt": "a cat", "response_format": "url"},
        {"prompt": "a cat", "output_format": "webp"},
        {"prompt": "a cat", "stream": True},
        {"prompt": "a cat", "model": "../../secret"},
        {"prompt": "a cat", "model": "owner/name:Q4:K"},
    ],
)
def test_a_request_it_cant_do_is_refused(api: TestClient, image_library: FakeImageLibrary, body: dict) -> None:
    model = image_library.add()
    assert api.post("/v1/images/generations", json=body).status_code == 422
    assert not runs(model)


def test_errors_are_in_openais_format(
    api: TestClient, image_library: FakeImageLibrary, sd_runtimes: FakeSdRuntimes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def post() -> httpx.Response:
        return api.post("/v1/images/generations", json={"prompt": "a cat"})

    response = post()
    assert (response.status_code, response.json()["error"]["code"]) == (404, "model_not_found")

    image_library.add(fail="alloc compute buffer failed")
    response = post()
    assert response.status_code == 500
    error = response.json()["error"]
    # The first error, which caused the other.
    assert error["message"] == "sd-cli failed (exit code 1): alloc compute buffer failed"
    assert error["code"] == "image_generation_failed"

    sd_runtimes.runtime = None
    assert "runtime is active" in post().json()["error"]["message"]

    monkeypatch.setenv("LOCALAI_API_KEY", "app-secret")
    assert post().status_code == 401


def test_fewer_images_than_asked_for_is_an_error(
    images: ImageGenerationService, image_library: FakeImageLibrary
) -> None:
    image_library.add(makes=1)
    with pytest.raises(ImageGenerationError, match=r"made 1 of 2 images.*\.log"):
        images.generate(ImageRequest("a cat", count=2), threading.Event())


def test_failure_reason_reads_the_first_error() -> None:
    lines = ["[INFO ] a.cpp:1 - fine", "[ERROR] model.cpp:12   - no such file: 'x'", "[ERROR] main.cpp:3 - failed"]
    assert failure_reason(lines) == "no such file: 'x'"
    assert failure_reason(lines[:1]) is None
    # As newer builds write it.
    assert failure_reason(["[I] fine --- a.cpp:1", "[E] no such file: 'x' --- model.cpp:12"]) == "no such file: 'x'"


@pytest.mark.parametrize(
    ("backend", "options", "expected"),
    [("vulkan", {"--attn-type"}, "auto,diffusion=off"), ("vulkan", set(), None), ("rocm", {"--attn-type"}, None)],
)
def test_flash_attention_is_off_on_vulkan(
    images: ImageGenerationService,
    image_library: FakeImageLibrary,
    sd_runtimes: FakeSdRuntimes,
    tmp_path: Path,
    backend: str,
    options: set[str],
    expected: str | None,
) -> None:
    model = image_library.add()
    sd_runtimes.options = options
    sd_runtimes.runtime = LaunchableRuntime(id="sd", directory=tmp_path, backend=backend, gpu_device=None)
    images.generate(ImageRequest("a cat"), threading.Event())
    assert value(runs(model)[0], "--attn-type") == expected


def test_split_model_name() -> None:
    assert split_model_name(None) == (None, "auto")
    assert split_model_name("a/b") == ("a/b", "auto")
    assert split_model_name("a/b:Q4_K") == ("a/b", "Q4_K")


# Taking turns


def test_two_requests_dont_run_at_once(images: ImageGenerationService, image_library: FakeImageLibrary) -> None:
    model = image_library.add(seconds=0.5)
    threads = [in_background(lambda: images.generate(ImageRequest("a cat"), threading.Event())) for _ in range(2)]
    for thread, _ in threads:
        thread.join(20)
    assert all(isinstance(outcome[0], list) for _, outcome in threads), threads
    first, second = runs(model)
    assert second["started"] - first["started"] >= 0.5


def test_too_many_waiting_are_turned_away(
    images: ImageGenerationService,
    service: LlamaServerService,
    image_library: FakeImageLibrary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_library.add()
    monkeypatch.setattr(images_module, "MAX_WAITING", 1)
    cancelled = threading.Event()
    with service.gpu_turn:
        thread, outcome = in_background(lambda: images.generate(ImageRequest("a cat"), cancelled))
        until(lambda: images._waiting == 1)
        with pytest.raises(ImageBusyError, match="waiting already"):
            images.generate(ImageRequest("a cat"), threading.Event())
        # One that's waiting can be cancelled too.
        cancelled.set()
        thread.join(5)
        assert isinstance(outcome[0], ImageCancelledError)


def test_a_model_making_an_image_cant_be_deleted(
    images: ImageGenerationService, image_library: FakeImageLibrary, sd_runtimes: FakeSdRuntimes
) -> None:
    model = image_library.add(seconds=0.5)
    (model_busy,), (runtime_busy,) = image_library.checks, sd_runtimes.checks
    assert model_busy(IMAGE_REPO, None) is None
    thread, _ = in_background(lambda: images.generate(ImageRequest("a cat"), threading.Event()))
    until(lambda: runs(model))
    assert "making an image" in model_busy(IMAGE_REPO.lower(), None)
    assert "making an image" in model_busy(IMAGE_REPO, {("diffusion_model", "Q4_K")})
    assert model_busy(IMAGE_REPO, {("diffusion_model", "Q8_0")}) is None
    assert model_busy("other/model", None) is None
    assert "making an image" in runtime_busy(SD_RUNTIME)
    thread.join(10)
    assert model_busy(IMAGE_REPO, None) is None and runtime_busy(SD_RUNTIME) is None


# Stopping


def test_shutting_down_stops_the_image(images: ImageGenerationService, image_library: FakeImageLibrary) -> None:
    model = image_library.add(seconds=60)
    thread, outcome = in_background(lambda: images.generate(ImageRequest("a cat"), threading.Event()))
    until(lambda: runs(model))
    images.shutdown()
    images.wait_until_idle()
    assert not psutil.pid_exists(runs(model)[0]["pid"])
    thread.join(5)
    assert isinstance(outcome[0], ImageCancelledError)


def test_the_app_stops_images_when_it_shuts_down(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(main.image_generation_service, "shutdown", lambda: calls.append("images"))
    monkeypatch.setattr(main.llama_server_service, "stop_all", lambda: calls.append("servers"))
    monkeypatch.setattr(main.database, "open", lambda: None)
    monkeypatch.setattr(main.hardware_service, "preload", lambda: None)

    async def aclose() -> None:
        pass

    monkeypatch.setattr(main.inference_proxy, "aclose", aclose)
    with TestClient(app):
        assert calls == []
    assert calls == ["images", "servers"]


def test_a_client_that_leaves_stops_the_image(
    api: TestClient, service: LlamaServerService, image_library: FakeImageLibrary
) -> None:
    model = image_library.add(seconds=60)
    with app_served() as url, httpx.Client(trust_env=False) as client:
        with pytest.raises(httpx.ReadTimeout):
            client.post(f"{url}/v1/images/generations", json={"prompt": "a cat"}, timeout=httpx.Timeout(5, read=1.5))
        until(lambda: not psutil.pid_exists(runs(model)[0]["pid"]))
        # And the next one can have the GPU.
        until(lambda: not service.gpu_turn.locked())


# Making room


def test_memory_needed_is_the_biggest_file_and_headroom(image_library: FakeImageLibrary) -> None:
    image_library.add(size_bytes=4 * GIB)
    assert image_library.selection is not None
    assert memory_needed(image_library.selection) == 6 * GIB


def test_a_chat_model_that_leaves_room_keeps_running(
    images: ImageGenerationService,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
) -> None:
    library.add()
    image_library.add()
    hardware.gpus = [card(6)]
    server = running(service)
    images.generate(ImageRequest("a cat"), threading.Event())
    assert service.get(server.id).status == "ready"


def test_a_chat_model_in_the_way_is_paused_and_comes_back(
    api: TestClient,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
) -> None:
    chat_model = library.add(reply="Back again")
    model = image_library.add()
    free_once_stopped(hardware, service, taken=3, freed=15)
    server = running(service, context_size=4096)
    assert api.post("/v1/images/generations", json={"prompt": "a cat"}).status_code == 200
    assert value(runs(model)[0], "--max-vram") == "Vulkan0=14.50"

    paused = service.get(server.id)
    assert (paused.status, paused.error) == ("paused", None)
    assert not psutil.pid_exists(server.pid or 0)
    # It can still be chatted with, so it's still listed.
    assert [entry["id"] for entry in api.get("/v1/models").json()["data"]] == [server.model_name]

    # Its next message starts it again as it was.
    message = {"model": server.model_name, "messages": [{"role": "user", "content": "Hello"}]}
    response = api.post("/v1/chat/completions", json=message)
    assert response.json()["choices"][0]["message"]["content"] == "Back again"
    assert last_request(chat_model)["path"] == "/v1/chat/completions"
    back = service.find_running(server.model_name)
    assert back.id != server.id and back.settings == server.settings and back.runtime_id == server.runtime_id
    assert service.get(server.id).status == "stopped"


def test_models_are_paused_only_until_theres_room(
    images: ImageGenerationService,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
) -> None:
    library.add()
    library.add("ggml-org/tinygemma3-GGUF", "Q8_0")
    image_library.add()
    first, second = running(service), running(service, repo_id="ggml-org/tinygemma3-GGUF")

    def get_hardware() -> SimpleNamespace:
        return SimpleNamespace(gpus=[card(2 if service.get(first.id).status == "ready" else 8)])

    hardware.get_hardware = get_hardware  # type: ignore[method-assign]
    images.generate(ImageRequest("a cat"), threading.Event())
    assert (service.get(first.id).status, service.get(second.id).status) == ("paused", "ready")


def test_a_reply_is_finished_before_its_model_is_paused(
    images: ImageGenerationService,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replying = Path(f"{library.add()}.replying")
    model = image_library.add()
    hardware.gpus = [card(1)]
    server = running(service)
    replying.touch()
    thread, outcome = in_background(lambda: images.generate(ImageRequest("a cat"), threading.Event()))
    time.sleep(0.3)
    assert service.get(server.id).status == "ready" and not runs(model)
    replying.unlink()
    thread.join(10)
    assert isinstance(outcome[0], list) and service.get(server.id).status == "paused"

    # One that goes on too long keeps its model, and the image is given up on.
    again = service.resume(server.id)
    replying.touch()
    monkeypatch.setattr(images_module, "REPLY_TIMEOUT_SECONDS", 0.1)
    with pytest.raises(ImageBusyError, match="still replying"):
        images.generate(ImageRequest("a cat"), threading.Event())
    assert service.get(again.id).status == "ready"


@pytest.mark.parametrize("known", [True, False])
def test_with_the_free_memory_unknown_the_chat_model_is_paused(
    images: ImageGenerationService,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
    known: bool,
) -> None:
    library.add()
    model = image_library.add()
    hardware.gpus = [card(15)] if known else []
    server = running(service)
    images.generate(ImageRequest("a cat"), threading.Event())
    assert service.get(server.id).status == ("ready" if known else "paused")
    assert (value(runs(model)[0], "--max-vram") is None) is not known


def test_models_off_the_gpu_arent_paused(
    images: ImageGenerationService,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
    sd_runtimes: FakeSdRuntimes,
    tmp_path: Path,
) -> None:
    library.add()
    model = image_library.add()
    hardware.gpus = [card(1)]
    on_cpu = running(service, gpu_layers=0)
    images.generate(ImageRequest("a cat"), threading.Event())
    assert service.get(on_cpu.id).status == "ready"
    service.stop(on_cpu.id)

    # Nor is one on the GPU, for an image made on the CPU.
    server = running(service)
    sd_runtimes.runtime = LaunchableRuntime(id="cpu", directory=tmp_path, backend="cpu", gpu_device=None)
    images.generate(ImageRequest("a cat"), threading.Event())
    assert service.get(server.id).status == "ready"
    assert value(runs(model)[-1], "--max-vram") is None


# Paused models


def paused(service: LlamaServerService, **launch) -> str:
    server = running(service, **launch)
    service.pause(server.id)
    assert service.get(server.id).status == "paused"
    return server.id


def test_a_message_waits_for_the_image_to_be_done(service: LlamaServerService, library: FakeLibrary) -> None:
    library.add()
    server_id = paused(service)
    with service.gpu_turn:
        thread, outcome = in_background(lambda: service.resume(server_id))
        time.sleep(0.2)
        assert not outcome and len(service.all_servers()) == 1
    thread.join(10)
    assert outcome[0].status == "ready"


def test_two_messages_start_it_once(service: LlamaServerService, library: FakeLibrary) -> None:
    library.add()
    server_id = paused(service)
    threads = [in_background(lambda: service.resume(server_id)) for _ in range(2)]
    for thread, _ in threads:
        thread.join(10)
    first, second = (outcome[0] for _, outcome in threads)
    assert first.id == second.id and len(service.all_servers()) == 2


def test_a_running_model_is_found_before_a_paused_one(service: LlamaServerService, library: FakeLibrary) -> None:
    library.add()
    library.add("ggml-org/tinygemma3-GGUF", "Q8_0")
    server_id = paused(service)
    with pytest.raises(ModelPausedError) as error:
        service.find_running(None)
    assert error.value.server.id == server_id
    other = running(service, repo_id="ggml-org/tinygemma3-GGUF")
    assert service.find_running(None).id == other.id
    with pytest.raises(ModelPausedError):
        service.find_running(REPO)


def test_a_paused_model_can_be_stopped_or_launched(service: LlamaServerService, library: FakeLibrary) -> None:
    library.add()
    server_id = paused(service)
    assert service.stop(server_id).status == "stopped"
    with pytest.raises(ModelNotRunningError, match="No model is running"):
        service.find_running(None)

    server_id = paused(service)
    launched = running(service, context_size=8192)
    assert service.get(server_id).status == "stopped"
    assert service.find_running(None).id == launched.id


def test_a_paused_model_that_cant_come_back_says_why(service: LlamaServerService, library: FakeLibrary) -> None:
    model = library.add()
    server_id = paused(service)
    model.unlink()
    with pytest.raises(ModelNotRunningError, match="paused to make an image, and couldn't be started again.*deleted"):
        service.resume(server_id)
    model.write_text(json.dumps({"fail": "out of memory"}), encoding="utf-8")
    with pytest.raises(ModelNotRunningError, match="couldn't be started again: .*out of memory"):
        service.resume(server_id)


# In conversations


def make(api: TestClient, prompt: str = "A red fox", **fields: Any) -> dict[str, Any]:
    response = api.post("/chat/images", json={"prompt": prompt, **fields})
    assert response.status_code == 200, response.text
    return response.json()


def image_files() -> list[Path]:
    return sorted(saved_images.folder.glob("*"))


def test_images_are_kept_in_a_conversation(api: TestClient, image_library: FakeImageLibrary) -> None:
    image_library.add()
    made = make(api, n=2, size="768x1024", seed=7, system="Be brief.")
    reply = made["message"]
    assert (reply["role"], reply["model"]) == ("assistant", f"{IMAGE_REPO}:Q4_K")
    assert reply["content"] == '[Generated 2 images: "A red fox"]'
    assert [(image["width"], image["height"], image["seed"]) for image in reply["images"]] == [
        (768, 1024, 7),
        (768, 1024, 8),
    ]
    for number, image in enumerate(reply["images"]):
        response = api.get(image["url"])
        assert (response.status_code, response.headers["content-type"]) == (200, "image/png")
        assert response.content == b"\x89PNG image %d" % number

    kept = api.get(f"/conversations/{made['conversation_id']}").json()
    # No chat model has replied, so there's none for the next message to go to.
    assert (kept["title"], kept["model"], kept["message_count"]) == ("A red fox", None, 3)
    system, question, answer = kept["messages"]
    assert (system["role"], system["content"]) == ("system", "Be brief.")
    assert (question["role"], question["content"], question["images"]) == ("user", "A red fox", [])
    assert answer == reply


def test_the_chat_model_is_told_about_the_images(
    api: TestClient,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
) -> None:
    chat_model = library.add(reply="Noted")
    image_library.add()
    free_once_stopped(hardware, service, taken=3, freed=15)
    server = running(service)
    conversation_id = api.post("/chat", json={"content": "I'm Sam"}).json()["conversation_id"]
    assert make(api, conversation_id=conversation_id)["conversation_id"] == conversation_id
    assert service.get(server.id).status == "paused"
    assert api.get(f"/conversations/{conversation_id}").json()["model"] == server.model_name

    # The next message goes to the chat model it had, not to the one that made the image.
    response = api.post("/chat", json={"content": "Caption it", "conversation_id": conversation_id})
    assert response.status_code == 200, response.text
    assert json.loads(last_request(chat_model)["body"])["messages"] == [
        {"role": "user", "content": "I'm Sam"},
        {"role": "assistant", "content": "Noted"},
        {"role": "user", "content": "A red fox"},
        {"role": "assistant", "content": '[Generated an image: "A red fox"]'},
        {"role": "user", "content": "Caption it"},
    ]


def test_a_long_prompt_is_cut_in_the_note() -> None:
    assert image_note("a  red\nfox", 1) == '[Generated an image: "a red fox"]'
    assert len(image_note("fox " * 1000, 1)) < 110


def test_deleting_a_conversation_deletes_its_images(api: TestClient, image_library: FakeImageLibrary) -> None:
    image_library.add()
    gone, kept = make(api, n=2), make(api)
    assert len(image_files()) == 3
    assert api.delete(f"/conversations/{gone['conversation_id']}").status_code == 204
    (left,) = kept["message"]["images"]
    assert [path.stem for path in image_files()] == [left["id"]]
    assert api.get(gone["message"]["images"][0]["url"]).status_code == 404
    assert api.get(left["url"]).status_code == 200


def test_a_file_in_use_is_deleted_once_its_let_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = SavedImages(tmp_path / "pictures")
    images.write({"a": b"1", "b": b"2"})
    unlink, failures = Path.unlink, [PermissionError("in use")] * 2

    def in_use(path: Path, missing_ok: bool = False) -> None:
        if failures:
            raise failures.pop()
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(saved_images_module, "DELETE_RETRY_SECONDS", 0)
    monkeypatch.setattr(Path, "unlink", in_use)
    images.delete(["a", "b", "never-there"])
    assert list(images.folder.iterdir()) == []


def test_nothing_is_kept_when_the_images_fail(
    api: TestClient, image_library: FakeImageLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    def post(**fields: Any) -> tuple[int, str]:
        response = api.post("/chat/images", json={"prompt": "a cat", **fields})
        return response.status_code, response.json()["error"]["code"]

    model = image_library.add(fail="out of memory")
    assert post() == (500, "image_generation_failed")
    ran = len(runs(model))
    assert post(conversation_id="0" * 32) == (404, "conversation_not_found")
    assert len(runs(model)) == ran

    image_library.add()
    write, written = Path.write_bytes, []

    def disk_full(path: Path, data: bytes) -> int:
        if path.parent == saved_images.folder:
            if written:
                raise OSError(28, "No space left on device")
            written.append(path)
        return write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", disk_full)
        assert post(n=2) == (500, "image_not_saved")
    assert written and image_files() == []

    def broken(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("the database failed")

    with monkeypatch.context() as patch:
        patch.setattr(conversations_module, "_insert", broken)
        with pytest.raises(RuntimeError, match="the database failed"):
            post()
    assert image_files() == []
    assert api.get("/conversations").json() == []


def test_a_conversation_is_held_while_its_images_are_made(
    api: TestClient, image_library: FakeImageLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation_id = (image_library.add(), make(api))[1]["conversation_id"]
    model = image_library.add(seconds=60)
    before = len(runs(model))
    with app_served() as url, httpx.Client(trust_env=False, timeout=10) as client:
        body = {"prompt": "a cat", "conversation_id": conversation_id}

        def leave() -> None:
            client.post(f"{url}/chat/images", json=body, timeout=httpx.Timeout(5, read=2))

        thread, outcome = in_background(leave)
        until(lambda: len(runs(model)) > before)
        for response in (
            client.post(f"{url}/chat/images", json=body),
            client.post(f"{url}/chat", json={"content": "Hi", "conversation_id": conversation_id}),
        ):
            assert (response.status_code, response.json()["error"]["code"]) == (409, "conversation_busy")
        assert client.delete(f"{url}/conversations/{conversation_id}").status_code == 409
        thread.join(10)
        # The client left, so it's stopped, nothing is saved, and the conversation can go on.
        assert isinstance(outcome[0], httpx.ReadTimeout)
        until(lambda: conversation_id not in conversations_module.conversation_store._busy)
    assert not psutil.pid_exists(runs(model)[-1]["pid"])
    assert api.get(f"/conversations/{conversation_id}").json()["message_count"] == 2
    assert len(image_files()) == 1


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"prompt": " \n"},
        {"prompt": "a cat", "size": "100x100"},
        {"prompt": "a cat", "system": "Be brief.", "conversation_id": "0" * 32},
    ],
)
def test_a_chat_image_it_cant_make_is_refused(api: TestClient, image_library: FakeImageLibrary, body: dict) -> None:
    model = image_library.add()
    assert api.post("/chat/images", json=body).status_code == 422
    assert not runs(model)


def test_only_kept_images_are_given_and_only_with_the_key(
    api: TestClient, image_library: FakeImageLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_library.add()
    (image,) = make(api)["message"]["images"]
    # A file that's there without a record, and one asked for by a path.
    (saved_images.folder / "stray.png").write_bytes(b"stray")
    for name in ("stray", "0" * 32, "..%2Flocalai", "..%5Clocalai"):
        assert api.get(f"/images/{name}").status_code == 404
    monkeypatch.setenv("LOCALAI_API_KEY", "app-secret")
    assert api.get(image["url"]).status_code == 401
    assert api.post("/chat/images", json={"prompt": "a cat"}).status_code == 401
    assert api.get(image["url"], headers={"Authorization": "Bearer app-secret"}).status_code == 200
    saved_images.path(image["id"]).unlink()
    response = api.get(image["url"], headers={"Authorization": "Bearer app-secret"})
    assert (response.status_code, "gone" in response.json()["detail"]) == (404, True)


# Made by a chat model, with its tool


def draws(*calls: dict[str, Any], say: str = "") -> dict[str, Any]:
    """A round in which the model asks for images."""
    return {"say": say, "calls": [("generate_image", json.dumps(call)) for call in calls]}


FOX = {"prompts": ["A red fox in the snow"]}


def chat(api: TestClient, content: str = "Draw a fox", **fields: Any) -> httpx.Response:
    return api.post("/chat", json={"content": content, **fields})


def chat_requests(model: Path) -> list[dict[str, Any]]:
    lines = Path(f"{model}.requests.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line["body"]) for line in map(json.loads, lines) if line["path"] == "/v1/chat/completions"]


def kept(api: TestClient, conversation_id: str) -> list[dict[str, Any]]:
    return api.get(f"/conversations/{conversation_id}").json()["messages"]


def chunks(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


def test_a_chat_model_makes_an_image_which_ends_the_reply(
    api: TestClient,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
) -> None:
    chat_model = library.add(
        reply="Noted", tool_rounds=[draws({"prompts": FOX["prompts"] * 2, "wide": True}, say="Sure.")]
    )
    model = image_library.add()
    free_once_stopped(hardware, service, taken=3, freed=15)
    server = running(service)
    response = chat(api, image_model=f"{IMAGE_REPO}:Q4_K")
    assert response.status_code == 200, response.text
    body = response.json()

    (run,) = runs(model)
    assert (run["prompt"], value(run, "--width"), value(run, "--height")) == (FOX["prompts"][0], "1216", "832")
    assert value(run, "--batch-count") == "2"
    assert set(image_library.asked) == {(IMAGE_REPO, "Q4_K")}
    # It isn't loaded again just to say that the image is there.
    assert service.get(server.id).status == "paused"
    (sent,) = chat_requests(chat_model)
    assert "image_model" not in sent

    # Nothing a client of OpenAI's API would take for a call of its own to run.
    (choice,) = body["choices"]
    assert (choice["finish_reason"], choice["message"]) == ("stop", {"role": "assistant", "content": "Sure."})
    (call,) = body["tool_calls"]
    assert (call["name"], call["result"], call["failed"]) == (
        "generate_image",
        "2 images were made and shown to the user.",
        False,
    )
    assert [(image["width"], image["height"]) for image in body["images"]] == [(1216, 832)] * 2
    assert api.get(body["images"][1]["url"]).content == b"\x89PNG image 1"

    conversation_id = body["conversation_id"]
    question, asked, answer = kept(api, conversation_id)
    assert (question["content"], question["images"]) == ("Draw a fox", [])
    assert (asked["content"], asked["tool_calls"], asked["images"]) == ("Sure.", [call], [])
    assert (asked["model"], answer["model"]) == (server.model_name, f"{IMAGE_REPO}:Q4_K")
    assert answer["images"] == body["images"]
    assert answer["content"] == '[Generated 2 images: "A red fox in the snow"]'
    assert api.get(f"/conversations/{conversation_id}").json()["model"] == server.model_name

    # The next message loads the chat model again, and tells it what was made.
    assert chat(api, "Thanks", conversation_id=conversation_id, tools=[]).status_code == 200
    roles = [message["role"] for message in chat_requests(chat_model)[-1]["messages"]]
    assert roles == ["user", "assistant", "tool", "assistant", "user"]


def test_a_streamed_reply_ends_with_its_images(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, image_library: FakeImageLibrary
) -> None:
    library.add(tool_rounds=[draws(FOX, say="Sure.")])
    image_library.add()
    running(service)
    response = chat(api, stream=True, stream_options={"include_usage": True})
    assert response.status_code == 200, response.text
    said, started, done, end, usage = chunks(response.text)
    assert said["choices"][0]["delta"]["content"].strip() == "Sure."
    assert (started["tool_call"]["result"], done["tool_call"]["result"]) == (
        None,
        "The image was made and shown to the user.",
    )
    assert (end["choices"][0]["finish_reason"], len(end["images"])) == ("stop", 1)
    assert (usage["choices"], usage["usage"]["completion_tokens"]) == ([], 1)
    assert response.text.endswith("data: [DONE]\n\n")
    assert api.get(end["images"][0]["url"]).status_code == 200
    _, asked, answer = kept(api, response.headers["conversation-id"])
    assert (asked["tool_calls"], answer["images"]) == ([done["tool_call"]], end["images"])


def test_the_image_tool_is_offered_only_with_a_model_to_make_them(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, image_library: FakeImageLibrary
) -> None:
    chat_model = library.add(tool_rounds=[])
    running(service)

    def offered(**fields: Any) -> list[str]:
        assert chat(api, "Hi", **fields).status_code == 200
        return [tool["function"]["name"] for tool in chat_requests(chat_model)[-1].get("tools", [])]

    assert offered() == ["current_time"]
    # One that's named has to be there, unless the tool isn't wanted.
    refused = chat(api, "Hi", image_model=IMAGE_REPO)
    assert (refused.status_code, refused.json()["error"]["code"]) == (404, "model_not_found")
    assert offered(image_model=IMAGE_REPO, tools=["current_time"]) == ["current_time"]
    assert chat(api, "Hi", image_model="a/b/c").status_code == 422
    image_library.add()
    assert offered() == ["current_time", "generate_image"]
    assert offered(tools=["generate_image"]) == ["generate_image"]


@pytest.mark.parametrize("stream", [False, True])
def test_the_model_is_told_when_the_image_fails(
    api: TestClient,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    hardware: FakeHardware,
    stream: bool,
) -> None:
    chat_model = library.add(
        reply="Sorry", tool_rounds=[draws({"prompts": ["a"] * 5}), draws({"prompts": [" "]}), draws(FOX)]
    )
    model = image_library.add(fail="out of memory")
    free_once_stopped(hardware, service, taken=3, freed=15)
    running(service)
    response = chat(api, stream=stream)
    assert response.status_code == 200, response.text
    *rounds, answer = kept(api, response.headers["conversation-id"])[1:]
    results = [call["result"] for message in rounds for call in message["tool_calls"]]
    assert [message["images"] for message in rounds] == [[]] * 3
    assert "prompts: List should have at most 4 items" in results[0]
    assert results[1:] == ["Error: the prompt is empty.", "Error: sd-cli failed (exit code 1): out of memory"]
    assert (answer["content"].strip(), answer["images"]) == ("Sorry", [])
    # It was paused for the image, and loaded again to say so.
    assert (len(runs(model)), len(chat_requests(chat_model))) == (1, 4)
    assert image_files() == []


def test_different_images_in_one_call(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, image_library: FakeImageLibrary
) -> None:
    library.add(tool_rounds=[draws({"prompts": ["A poodle", "A beagle", "A poodle"]})])
    model = image_library.add()
    running(service)
    body = chat(api).json()
    # Those that are alike are made together.
    assert [(run["prompt"], value(run, "--batch-count")) for run in runs(model)] == [
        ("A poodle", "2"),
        ("A beagle", "1"),
    ]
    assert len(body["images"]) == 3
    assert kept(api, body["conversation_id"])[-1]["content"] == '[Generated 3 images: "A poodle; A beagle"]'


@pytest.mark.parametrize(
    ("shape", "size"),
    [
        ({"tall": True}, ("832", "1216")),
        ({"wide": False}, ("1024", "1024")),
        ({"wide": True, "tall": True}, ("1024", "1024")),
    ],
)
def test_the_shape_of_an_image(
    api: TestClient,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    shape: dict[str, bool],
    size: tuple[str, str],
) -> None:
    library.add(tool_rounds=[draws({**FOX, **shape})])
    model = image_library.add()
    running(service)
    assert chat(api).status_code == 200
    (run,) = runs(model)
    assert (value(run, "--width"), value(run, "--height")) == size


def test_the_images_made_before_one_failed_are_kept(
    api: TestClient,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    images: ImageGenerationService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library.add(tool_rounds=[draws({"prompts": ["A poodle", "A beagle"]})])
    image_library.add()
    running(service)
    generate = images.generate

    def fails_on_the_beagle(request: ImageRequest, cancelled: threading.Event) -> list[Any]:
        if request.prompt == "A beagle":
            raise ImageGenerationError("out of memory")
        return generate(request, cancelled)

    monkeypatch.setattr(images, "generate", fails_on_the_beagle)
    body = chat(api).json()
    (call,) = body["tool_calls"]
    assert (call["failed"], call["result"]) == (True, "Error: only 1 of 2 images were made. out of memory")
    assert (len(body["images"]), len(image_files())) == (1, 1)


def test_an_image_waits_until_the_other_tools_are_used(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, image_library: FakeImageLibrary
) -> None:
    both = {"say": "", "calls": [*draws(FOX)["calls"], ("current_time", "{}")]}
    library.add(tool_rounds=[both, draws(FOX)])
    model = image_library.add()
    running(service)
    body = chat(api).json()
    early, time_told, made = body["tool_calls"]
    assert early["failed"] and "call it by itself" in early["result"]
    assert not time_told["failed"] and not made["failed"]
    assert (len(runs(model)), len(body["images"])) == (1, 1)


@pytest.mark.parametrize("stream", [False, True])
def test_a_client_that_leaves_stops_the_image_a_chat_model_makes(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, image_library: FakeImageLibrary, stream: bool
) -> None:
    library.add(tool_rounds=[draws(FOX, say="Sure.")])
    model = image_library.add(seconds=60)
    running(service)
    with app_served() as url, httpx.Client(trust_env=False, timeout=httpx.Timeout(10, read=2)) as client:
        with pytest.raises(httpx.ReadTimeout):
            client.post(f"{url}/chat", json={"content": "Draw a fox", "stream": stream})
        until(lambda: not conversations_module.conversation_store._busy)
        (run,) = runs(model)
        until(lambda: not psutil.pid_exists(run["pid"]))
    conversations = api.get("/conversations").json()
    assert len(conversations) == stream
    if stream:
        # What the client had seen.
        _, answer = kept(api, conversations[0]["id"])
        assert (answer["content"].strip(), answer["finish_reason"]) == ("Sure.", "stopped")


def test_images_made_before_the_client_left_are_kept(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, image_library: FakeImageLibrary
) -> None:
    library.add(tool_rounds=[draws(FOX, {"prompts": ["A blue fox"]})])
    model = image_library.add()
    running(service)
    with app_served() as url, httpx.Client(trust_env=False, timeout=10) as client:
        with client.stream("POST", f"{url}/chat", json={"content": "Draw two", "stream": True}) as response:
            conversation_id = response.headers["conversation-id"]
            lines = (line for line in response.iter_lines() if '"tool_call"' in line)
            next(lines)
            # The second one takes a minute.
            until(lambda: len(runs(model)) == 1)
            image_library.add(seconds=60)
            next(lines)
            until(lambda: len(runs(model)) == 2)
        until(lambda: conversation_id not in conversations_module.conversation_store._busy)
    _, asked, answer = kept(api, conversation_id)
    assert [json.loads(call["arguments"]) for call in asked["tool_calls"]] == [FOX]
    assert answer["content"] == '[Generated an image: "A red fox in the snow"]'
    assert len(answer["images"]) == len(image_files()) == 1


def test_an_image_that_cant_be_saved_is_an_error(
    api: TestClient,
    service: LlamaServerService,
    library: FakeLibrary,
    image_library: FakeImageLibrary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library.add(tool_rounds=[draws(FOX)])
    image_library.add()
    running(service)

    def disk_full(*_: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(SavedImages, "write", disk_full)
    response = chat(api)
    assert (response.status_code, response.json()["error"]["code"]) == (500, "image_not_saved")
    response = chat(api, stream=True)
    assert chunks(response.text)[-1]["error"]["code"] == "image_not_saved"
    assert "[DONE]" not in response.text
    assert api.get("/conversations").json() == []
