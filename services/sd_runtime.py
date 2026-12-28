"""Finds, installs and switches between stable-diffusion.cpp builds, which run
image models (SD 1.x to 3.5, SDXL, FLUX, Qwen-Image, Z-Image and others) on the
same GPU backends llama.cpp uses.

How its releases differ from llama.cpp's:

- There are no stable releases. Every push to master is released, tagged
  `master-<number>-<commit>` (`master-1221-9e2415c`).
- Asset names carry the commit but not the number, and are written differently
  per OS: `sd-master-9e2415c-bin-win-cuda12-x64.zip`,
  `sd-master-9e2415c-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip`,
  `sd-master-9e2415c-bin-Darwin-macOS-26.7.3-arm64.zip`. So a runtime's id
  puts the number back in (`sd-master-1221-9e2415c-bin-win-vulkan-x64`), which
  keeps installed builds in order.
- The Windows CUDA DLLs come in one asset per CUDA major version,
  `cudart-sd-bin-win-cu12-x64.zip`, the same in every release.
- `sd-server --version` prints only the commit, and `--list-devices` prints
  `name<TAB>description` per device, with no memory sizes.

Asset names and command output here are from master-1221-9e2415c.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from models.hardware import GpuInfo, HardwareInfo
from models.runtime import RuntimeDevice
from services.github_runtimes import (
    RECENT_RELEASES,
    GitHubRuntimeService,
    LaunchableRuntime,
    ParsedBuild,
    ResolvedRelease,
    RuntimeNotFoundError,
    Verification,
    executable_name,
    failure,
    match_gpu_device,
    run_runtime_command,
)
from services.settings import sd_runtimes_dir

GITHUB_API = "https://api.github.com/repos/leejet/stable-diffusion.cpp"
SERVER_NAME = "sd-server"
# Makes images and exits. It's in every release next to sd-server.
CLI_NAME = "sd-cli"

_TAG = re.compile(r"^master-(?P<build>\d+)-(?P<commit>[0-9a-f]{7,40})$")
_ASSET = re.compile(r"^sd-master-(?P<commit>[0-9a-f]{7,40})-bin-(?P<rest>.+)\.zip$")
_FOLDER = re.compile(r"^sd-master-(?P<build>\d+)-(?P<commit>[0-9a-f]{7,40})-bin-(?P<rest>.+)$")
_COMPANION = re.compile(r"^cudart-sd-bin-win-cu(?P<version>\d+)-(?P<arch>x64|arm64)\.zip$")
# `cuda12`, `rocm`, `vulkan`: a backend, sometimes with its version run on.
_BACKEND_TOKEN = re.compile(r"^(?P<backend>[a-z]+)(?P<version>\d[\d.]*)?$")
_VERSION_LINE = re.compile(r"stable-diffusion\.cpp version (?P<version>\S+), commit (?P<commit>[0-9a-f]+)")
_DEVICE_LINE = re.compile(r"^(?P<id>[^\t\s]+)\t(?P<name>.*\S)\s*$")

_ARCHES = {"x64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}
_OS_BY_TOKEN = {"win": "windows", "Linux": "linux", "Darwin": "macos"}


def _parse_rest(rest: str) -> tuple[str, str, str, str | None] | None:
    """(os, arch, backend, backend version) from what follows `-bin-`. Windows
    names the backend before the arch (`win-rocm-10.1.0-x64`); Linux and macOS
    name the distro first and the backend after the arch, if at all
    (`Linux-Ubuntu-24.04-x86_64-vulkan`)."""
    tokens = rest.split("-")
    os_name = _OS_BY_TOKEN.get(tokens[0])
    position = next((index for index, token in enumerate(tokens) if token in _ARCHES), None)
    if os_name is None or position is None:
        return None
    arch = _ARCHES[tokens[position]]
    backend_tokens = tokens[1:position] if os_name == "windows" else tokens[position + 1 :]
    if not backend_tokens:
        default = "metal" if os_name == "macos" and arch == "arm64" else "cpu"
        return os_name, arch, default, None
    match = _BACKEND_TOKEN.match(backend_tokens[0])
    if match is None:
        return None
    version = "-".join(filter(None, [match["version"], *backend_tokens[1:]])) or None
    return os_name, arch, match["backend"], version


def parse_build_name(name: str) -> ParsedBuild | None:
    """Reads an installed runtime's folder name, which is the id."""
    match = _FOLDER.match(name)
    if match is None:
        return None
    parsed = _parse_rest(match["rest"])
    if parsed is None:
        return None
    os_name, arch, backend, version = parsed
    return ParsedBuild(
        id=name,
        tag=f"master-{match['build']}-{match['commit']}",
        build=int(match["build"]),
        os=os_name,
        arch=arch,
        backend=backend,
        backend_version=version,
    )


def parse_asset_name(name: str, tag: str) -> ParsedBuild | None:
    """Reads a release asset's name. The build number comes from the release's
    tag, since the asset names only the commit."""
    asset, release = _ASSET.match(name), _TAG.match(tag)
    if asset is None or release is None:
        return None
    return parse_build_name(f"sd-master-{release['build']}-{asset['commit']}-bin-{asset['rest']}")


def parse_list_devices(output: str) -> list[RuntimeDevice]:
    """Device lines from `sd-server --list-devices`. The ggml load messages it
    prints go to stderr and have no tab, so they don't match."""
    devices: list[RuntimeDevice] = []
    for line in output.splitlines():
        match = _DEVICE_LINE.match(line)
        if match:
            devices.append(RuntimeDevice(id=match["id"], name=match["name"]))
    return devices


def server_binary_name() -> str:
    return executable_name(SERVER_NAME)


def cli_binary_name() -> str:
    return executable_name(CLI_NAME)


def _run_server_command(runtime_dir: Path, backend: str, flag: str) -> tuple[int | None, str]:
    return run_runtime_command(runtime_dir, server_binary_name(), backend, flag)


def verify_runtime(runtime_dir: Path, backend: str, gpus: list[GpuInfo]) -> Verification:
    """Runs the build. It has to start, and a GPU build has to list a device
    other than the CPU, which every build lists."""
    code, output = _run_server_command(runtime_dir, backend, "--version")
    if code != 0:
        return Verification(False, error=failure(f"sd-server wouldn't start (exit code {code})", output))
    match = _VERSION_LINE.search(output)
    # Release builds say `version unknown`: the commit is what identifies them.
    version = match["version"] if match and match["version"] != "unknown" else None
    commit = match["commit"] if match else None

    code, output = _run_server_command(runtime_dir, backend, "--list-devices")
    if code != 0:
        return Verification(
            False,
            version=version,
            commit=commit,
            error=failure(f"Listing devices failed (exit code {code})", output),
        )
    devices = parse_list_devices(output)
    gpus_seen = [device for device in devices if not device.id.upper().startswith("CPU")]
    if backend != "cpu" and not gpus_seen:
        hint = " The ROCm runtime may be missing." if backend == "rocm" else ""
        return Verification(
            False, version=version, commit=commit, error=f"This {backend} build found no GPU on this machine.{hint}"
        )
    return Verification(
        True, version=version, commit=commit, devices=devices, gpu_device=match_gpu_device(gpus_seen, gpus)
    )


class SdRuntimeService(GitHubRuntimeService):
    engine = "stable-diffusion.cpp"
    github_api = GITHUB_API
    server_name = SERVER_NAME
    job_kind = "sd_runtime_install"
    install_route = "/runtimes/stable-diffusion.cpp/install"
    default_version = "latest"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cli_help: dict[str, str] = {}

    def default_root(self) -> Path:
        return sd_runtimes_dir()

    def parse_build_name(self, name: str) -> ParsedBuild | None:
        return parse_build_name(name)

    def parse_asset(self, name: str, tag: str) -> ParsedBuild | None:
        return parse_asset_name(name, tag)

    def companion_for(self, release: ResolvedRelease, build: ParsedBuild) -> dict[str, Any] | None:
        """The CUDA DLLs for a Windows CUDA build, matched on the CUDA major
        version. Linux builds expect CUDA to be installed."""
        if build.backend != "cuda" or build.os != "windows":
            return None
        major = (build.backend_version or "").split(".")[0]
        for asset in release.assets:
            match = _COMPANION.match(asset["name"])
            if match and match["version"] == major and match["arch"] == build.arch:
                return asset
        return None

    def verify(self, directory: Path, backend: str, gpus: list[GpuInfo]) -> Verification:
        return verify_runtime(directory, backend, gpus)

    def current_device(self, runtime: LaunchableRuntime, gpus: list[GpuInfo]) -> RuntimeDevice | None:
        """The GPU a build runs on, looked up again because numbering changes
        when a GPU is added or disabled. None if it sees none."""
        code, output = _run_server_command(runtime.directory, runtime.backend, "--list-devices")
        if code != 0:
            return None
        devices = [device for device in parse_list_devices(output) if not device.id.upper().startswith("CPU")]
        chosen = match_gpu_device(devices, gpus)
        return next((device for device in devices if device.id == chosen), None)

    def cli_has_option(self, runtime: LaunchableRuntime, option: str) -> bool:
        """Whether this build's `sd-cli` knows an option. Options come and go
        between builds, and one it doesn't know stops it."""
        if runtime.id not in self._cli_help:
            code, output = run_runtime_command(runtime.directory, cli_binary_name(), runtime.backend, "--help")
            if code != 0:
                return False
            self._cli_help[runtime.id] = output
        return re.search(rf"(?<!\S){re.escape(option)}(?!\S)", self._cli_help[runtime.id]) is not None

    def resolve_version(self, version: str, hardware: HardwareInfo, wanted_backend: str) -> ResolvedRelease:
        """`latest`, or a release's tag (`master-1221-9e2415c`). `latest` is the
        newest release carrying `wanted_backend` for this machine: the very
        newest may not have finished uploading."""
        if version == "latest":
            releases = self._github_json(f"/releases?per_page={RECENT_RELEASES}")
            builds = [
                self._to_resolved(release, version, None)
                for release in releases
                if _TAG.match(release["tag_name"]) and not release.get("draft")
            ]
            if not builds:
                raise RuntimeNotFoundError("GitHub listed no recent stable-diffusion.cpp builds")
            return self._newest_with(builds, hardware, wanted_backend)

        try:
            release = self._github_json(f"/releases/tags/{version}")
        except RuntimeNotFoundError as error:
            raise RuntimeNotFoundError(f"stable-diffusion.cpp has no release called {version}") from error
        return self._to_resolved(release, version, None)


sd_runtime_service = SdRuntimeService()
