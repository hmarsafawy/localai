"""Asset names and command output here are real: from stable-diffusion.cpp's
master-1221-9e2415c release, and from running its Windows Vulkan build on a PC
with a Radeon RX 9070 XT and the Ryzen's iGPU."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import routes.sd_runtime_router as sd_runtime_router
import services.sd_runtime as sd_module
from main import app
from models.hardware import GpuInfo
from models.jobs import JobInfo
from services.github_runtimes import LaunchableRuntime, ParsedBuild, Verification, rank_builds
from services.jobs import JobStore
from services.sd_runtime import (
    GITHUB_API,
    SdRuntimeService,
    parse_asset_name,
    parse_build_name,
    parse_list_devices,
    server_binary_name,
    verify_runtime,
)

from .test_llama_runtime import RADEON_IGPU, RX_9070, FakeGitHub, FakeHardware, hardware, nvidia

TAG = "master-1221-9e2415c"


@pytest.mark.parametrize(
    ("name", "os_name", "arch", "backend", "version"),
    [
        ("sd-master-9e2415c-bin-win-cpu-x64.zip", "windows", "x64", "cpu", None),
        ("sd-master-9e2415c-bin-win-vulkan-x64.zip", "windows", "x64", "vulkan", None),
        ("sd-master-9e2415c-bin-win-cuda12-x64.zip", "windows", "x64", "cuda", "12"),
        ("sd-master-9e2415c-bin-win-rocm-10.1.0-x64.zip", "windows", "x64", "rocm", "10.1.0"),
        ("sd-master-9e2415c-bin-Linux-Ubuntu-24.04-x86_64.zip", "linux", "x64", "cpu", None),
        ("sd-master-9e2415c-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip", "linux", "x64", "vulkan", None),
        ("sd-master-9e2415c-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip", "linux", "x64", "rocm", "10.1.0"),
        ("sd-master-9e2415c-bin-Darwin-macOS-26.7.3-arm64.zip", "macos", "arm64", "metal", None),
    ],
)
def test_parse_asset_name(name: str, os_name: str, arch: str, backend: str, version: str | None) -> None:
    build = parse_asset_name(name, TAG)
    assert build is not None
    assert (build.os, build.arch, build.backend, build.backend_version) == (os_name, arch, backend, version)
    assert (build.tag, build.build) == (TAG, 1221)
    # The id puts the build number back, and reads back as the same build.
    assert build.id.startswith("sd-master-1221-9e2415c-bin-")
    assert parse_build_name(build.id) == build


@pytest.mark.parametrize(
    "name",
    [
        "cudart-sd-bin-win-cu12-x64.zip",
        "sd-master-9e2415c-bin-win-vulkan-x64.tar.gz",
        "llama-b12047-bin-win-vulkan-x64.zip",
        ".downloads",
        "state.json",
    ],
)
def test_everything_else_is_ignored(name: str) -> None:
    assert parse_asset_name(name, TAG) is None
    assert parse_build_name(name) is None


def test_an_asset_needs_a_release_tag_it_can_read() -> None:
    assert parse_asset_name("sd-master-9e2415c-bin-win-vulkan-x64.zip", "v1.0") is None


WINDOWS_ASSETS = [
    "sd-master-9e2415c-bin-win-cpu-x64.zip",
    "sd-master-9e2415c-bin-win-cuda12-x64.zip",
    "sd-master-9e2415c-bin-win-rocm-10.1.0-x64.zip",
    "sd-master-9e2415c-bin-win-vulkan-x64.zip",
]


def order_for(gpus: list[GpuInfo]) -> list[str]:
    builds = [parse_asset_name(name, TAG) for name in WINDOWS_ASSETS]
    ranked, _ = rank_builds([build for build in builds if build], hardware(gpus))
    return [build.backend for build, _ in ranked]


def test_ranking_follows_the_same_order_as_llama_cpp() -> None:
    assert order_for([RX_9070, RADEON_IGPU]) == ["rocm", "vulkan", "cpu"]
    assert order_for([nvidia("12.8")]) == ["cuda", "vulkan", "cpu"]
    # CUDA 12 builds need a driver that supports CUDA 12.
    assert order_for([nvidia("11.8")]) == ["vulkan", "cpu"]
    assert order_for([]) == ["cpu"]


LIST_DEVICES = (
    "Vulkan0\tAMD Radeon RX 9070 XT\r\n"
    "Vulkan1\tAMD Radeon(TM) Graphics\r\n"
    "CPU\tAMD Ryzen 7 9700X 8-Core Processor             \r\n"
    "\n"
    "ggml_vulkan: Found 2 Vulkan devices:\n"
    "load_backend: loaded Vulkan backend from C:\\sd\\ggml-vulkan.dll\n"
)
VERSION = "stable-diffusion.cpp version unknown, commit 9e2415c\n"


def test_parse_list_devices() -> None:
    devices = parse_list_devices(LIST_DEVICES)
    assert [(device.id, device.name) for device in devices] == [
        ("Vulkan0", "AMD Radeon RX 9070 XT"),
        ("Vulkan1", "AMD Radeon(TM) Graphics"),
        ("CPU", "AMD Ryzen 7 9700X 8-Core Processor"),
    ]
    assert all(device.memory_total_bytes is None for device in devices)


def answering(monkeypatch: pytest.MonkeyPatch, devices: str) -> None:
    answers = {"--version": (0, VERSION), "--list-devices": (0, devices)}
    monkeypatch.setattr(sd_module, "_run_server_command", lambda path, backend, flag: answers[flag])


def test_a_vulkan_build_that_sees_the_gpu_passes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    answering(monkeypatch, LIST_DEVICES)
    result = verify_runtime(tmp_path, "vulkan", [RX_9070, RADEON_IGPU])
    assert result.verified, result.error
    assert (result.version, result.commit, result.gpu_device) == (None, "9e2415c", "Vulkan0")


def test_the_gpu_to_run_on_is_looked_up_again(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = LaunchableRuntime(id="sd", directory=tmp_path, backend="vulkan", gpu_device="Vulkan0")
    service = SdRuntimeService(root=tmp_path)
    # The iGPU comes first now, as when it's turned on in the BIOS.
    answering(monkeypatch, "Vulkan0\tAMD Radeon(TM) Graphics\nVulkan1\tAMD Radeon RX 9070 XT\nCPU\tAMD Ryzen 7\n")
    device = service.current_device(runtime, [RX_9070, RADEON_IGPU])
    assert device is not None and device.id == "Vulkan1"
    answering(monkeypatch, "CPU\tAMD Ryzen 7\n")
    assert service.current_device(runtime, [RX_9070]) is None


def test_an_option_is_looked_for_in_the_help_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asked: list[tuple] = []

    def run(*args: object) -> tuple[int, str]:
        asked.append(args)
        return 0, "  --attn-type <string>   auto|off\n  --fa   deprecated; use --attn-type flash\n"

    monkeypatch.setattr(sd_module, "run_runtime_command", run)
    runtime = LaunchableRuntime(id="sd", directory=tmp_path, backend="vulkan", gpu_device=None)
    service = SdRuntimeService(root=tmp_path)
    assert service.cli_has_option(runtime, "--attn-type")
    assert not service.cli_has_option(runtime, "--attn")
    assert len(asked) == 1


def test_a_gpu_build_that_only_sees_the_cpu_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    answering(monkeypatch, "CPU\tAMD Ryzen 7 9700X 8-Core Processor\n")
    result = verify_runtime(tmp_path, "rocm", [RX_9070])
    assert not result.verified
    assert result.error == "This rocm build found no GPU on this machine. The ROCm runtime may be missing."


def test_a_cpu_build_passes_with_only_the_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    answering(monkeypatch, "CPU\tAMD Ryzen 7 9700X 8-Core Processor\n")
    result = verify_runtime(tmp_path, "cpu", [])
    assert result.verified and result.gpu_device is None


def test_a_build_that_wont_start_says_why(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sd_module, "_run_server_command", lambda *args: (127, "ggml.dll was not found"))
    result = verify_runtime(tmp_path, "vulkan", [])
    assert not result.verified
    assert result.error == "sd-server wouldn't start (exit code 127): ggml.dll was not found"


# The service, against a stand-in for GitHub


def server_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr(server_binary_name(), b"binary")
        bundle.writestr("stable-diffusion.dll", b"library")
    return buffer.getvalue()


def cudart_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("cudart64_12.dll", b"cuda")
    return buffer.getvalue()


@pytest.fixture
def github() -> FakeGitHub:
    return FakeGitHub(GITHUB_API)


@pytest.fixture
def verifier(monkeypatch: pytest.MonkeyPatch) -> dict[str, Verification]:
    """Canned test results per backend, since the fake binaries can't be run."""
    results: dict[str, Verification] = {}

    def fake_verify(path: Path, backend: str, gpus: list[GpuInfo]) -> Verification:
        assert (path / server_binary_name()).is_file()
        return results.get(backend, Verification(True, commit="9e2415c", gpu_device=f"{backend}0"))

    monkeypatch.setattr(sd_module, "verify_runtime", fake_verify)
    return results


@pytest.fixture
def service(tmp_path: Path, github: FakeGitHub) -> SdRuntimeService:
    return SdRuntimeService(
        hardware=FakeHardware(hardware([RX_9070, RADEON_IGPU])),  # type: ignore[arg-type]
        client=httpx.Client(transport=httpx.MockTransport(github)),
        root=tmp_path / "runtimes",
        jobs=JobStore(),
    )


def wait_for(service: SdRuntimeService, job: JobInfo, timeout: float = 10) -> JobInfo:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = service.jobs.get(job.id)
        assert current is not None
        if current.status not in ("queued", "running"):
            return current
        time.sleep(0.01)
    raise AssertionError(f"job didn't finish: {service.jobs.get(job.id)}")


def test_latest_skips_a_release_still_uploading_this_machines_build(
    service: SdRuntimeService, github: FakeGitHub
) -> None:
    github.add_release("master-1220-aaaaaaa", {"sd-master-aaaaaaa-bin-win-rocm-10.1.0-x64.zip": b"x"})
    github.add_release("master-1221-9e2415c", {"sd-master-9e2415c-bin-win-cpu-x64.zip": b"x"})
    available = service.available()
    assert (available.requested, available.tag) == ("latest", "master-1220-aaaaaaa")
    assert [build.id for build in available.builds] == ["sd-master-1220-aaaaaaa-bin-win-rocm-10.1.0-x64"]


def test_a_named_release_that_doesnt_exist(service: SdRuntimeService) -> None:
    with pytest.raises(sd_module.RuntimeNotFoundError, match="no release called master-1-abcdef0"):
        service.available("master-1-abcdef0")


def test_the_cuda_dlls_come_with_a_windows_cuda_build(
    service: SdRuntimeService, github: FakeGitHub, verifier: dict
) -> None:
    service.hardware = FakeHardware(hardware([nvidia("12.8")]))  # type: ignore[assignment]
    github.add_release(
        TAG,
        {
            "sd-master-9e2415c-bin-win-cuda12-x64.zip": server_zip(),
            "cudart-sd-bin-win-cu12-x64.zip": cudart_zip(),
            "cudart-sd-bin-win-cu13-x64.zip": b"other",
        },
    )
    offered = service.available(TAG).builds[0]
    assert (offered.backend, offered.companion_asset) == ("cuda", "cudart-sd-bin-win-cu12-x64.zip")

    job = wait_for(service, service.start_install(TAG))
    assert job.status == "completed", job.error
    installed = service.root / "sd-master-1221-9e2415c-bin-win-cuda12-x64"
    assert (installed / "cudart64_12.dll").is_file()


def test_install_lists_and_activates_the_best_build(
    service: SdRuntimeService, github: FakeGitHub, verifier: dict
) -> None:
    github.add_release(TAG, {name: server_zip() for name in WINDOWS_ASSETS})
    job = wait_for(service, service.start_install())
    assert job.status == "completed", job.error
    assert job.result["runtime_id"] == "sd-master-1221-9e2415c-bin-win-rocm-10.1.0-x64"

    installed = service.list_installed()
    assert installed.active_id == job.result["runtime_id"]
    runtime = installed.runtimes[0]
    assert (runtime.tag, runtime.build, runtime.backend, runtime.verified) == (TAG, 1221, "rocm", True)
    assert runtime.server_path is not None and runtime.server_path.endswith(server_binary_name())
    assert installed.update_available is not None
    assert (installed.update_available.latest_tag, installed.update_available.latest_is_newer) == (TAG, False)

    launchable = service.launchable()
    assert (launchable.backend, launchable.gpu_device) == ("rocm", "rocm0")


def test_auto_install_falls_back_when_a_build_finds_no_gpu(
    service: SdRuntimeService, github: FakeGitHub, verifier: dict
) -> None:
    verifier["rocm"] = Verification(False, error="This rocm build found no GPU on this machine.")
    github.add_release(TAG, {name: server_zip() for name in WINDOWS_ASSETS})
    job = wait_for(service, service.start_install())
    assert job.result["runtime_id"] == "sd-master-1221-9e2415c-bin-win-vulkan-x64"
    assert any("rocm" in note for note in job.notes)


def test_a_newer_release_is_offered_as_an_update(
    service: SdRuntimeService, github: FakeGitHub, verifier: dict
) -> None:
    github.add_release(TAG, {"sd-master-9e2415c-bin-win-vulkan-x64.zip": server_zip()})
    assert wait_for(service, service.start_install(backend="vulkan")).status == "completed"
    github.add_release("master-1230-bbbbbbb", {"sd-master-bbbbbbb-bin-win-vulkan-x64.zip": b"x"})
    service._cache.clear()
    updates = service.list_installed().update_available
    assert updates is not None
    assert (updates.latest_tag, updates.latest_is_newer) == ("master-1230-bbbbbbb", True)


def test_installed_builds_list_newest_first(service: SdRuntimeService) -> None:
    for build in (1200, 1221, 1210):
        (service.root / f"sd-master-{build}-abcdef0-bin-win-cpu-x64").mkdir(parents=True)
    assert [build.build for build in service._installed_builds()] == [1221, 1210, 1200]


def test_ids_that_arent_runtimes_are_refused(service: SdRuntimeService) -> None:
    service.root.mkdir(parents=True)
    for runtime_id in ("..", "state.json", "sd-master-1-abcdef0-bin-win-cpu-x64"):
        with pytest.raises(sd_module.RuntimeNotFoundError):
            service.delete(runtime_id)


def test_with_nothing_active_it_says_how_to_install(service: SdRuntimeService) -> None:
    with pytest.raises(sd_module.RuntimeNotFoundError, match="POST /runtimes/stable-diffusion.cpp/install"):
        service.launchable()


# Routes


@pytest.fixture
def client(service: SdRuntimeService, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(sd_runtime_router, "service", service)
    return TestClient(app)


def test_an_install_over_http(client: TestClient, github: FakeGitHub, verifier: dict) -> None:
    github.add_release(TAG, {"sd-master-9e2415c-bin-win-vulkan-x64.zip": server_zip()})
    offered = client.get("/runtimes/stable-diffusion.cpp/available")
    assert offered.status_code == 200, offered.text
    assert offered.json()["tag"] == TAG

    started = client.post("/runtimes/stable-diffusion.cpp/install", json={"backend": "vulkan"})
    assert started.status_code == 202, started.text
    job_id = started.json()["id"]
    deadline = time.monotonic() + 10
    while client.get(f"/runtimes/stable-diffusion.cpp/jobs/{job_id}").json()["status"] in ("queued", "running"):
        assert time.monotonic() < deadline
        time.sleep(0.01)

    listed = client.get("/runtimes/stable-diffusion.cpp").json()
    assert listed["active_id"] == "sd-master-1221-9e2415c-bin-win-vulkan-x64"


@pytest.mark.parametrize("version", ["stable", "b11960", "master-1221", "v0.8.0"])
def test_llama_cpp_versions_are_refused(client: TestClient, version: str) -> None:
    response = client.get("/runtimes/stable-diffusion.cpp/available", params={"version": version})
    assert response.status_code == 422


def test_the_two_engines_keep_their_runtimes_apart(client: TestClient) -> None:
    assert client.delete("/runtimes/stable-diffusion.cpp/llama-b1-bin-win-vulkan-x64").status_code == 404


def test_folder_names_parse_whatever_the_build_number(tmp_path: Path) -> None:
    assert parse_build_name("sd-master-7-abcdef0-bin-win-vulkan-x64") == ParsedBuild(
        id="sd-master-7-abcdef0-bin-win-vulkan-x64",
        tag="master-7-abcdef0",
        build=7,
        os="windows",
        arch="x64",
        backend="vulkan",
    )
