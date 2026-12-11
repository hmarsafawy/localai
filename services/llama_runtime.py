"""Finds, installs and switches between llama.cpp builds.

Three things about llama.cpp's releases shape this:

- Every tag ships dozens of builds, so a runtime's id is its release asset name
  (`llama-b11960-bin-win-vulkan-x64`), which is also its folder name.
- Stable releases (`v0.8.0`) contain no binaries, just `nightly-tag.txt` naming
  the build (`b11960`) they correspond to.
- Having the right GPU isn't enough for a build to use it: on Windows a ROCm
  build reports no devices without the ROCm SDK. So every install is run and
  asked what it can see, and that answer is what counts.

What isn't particular to llama.cpp (downloading, testing and switching between
builds) is in `services.github_runtimes`.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import httpx

from models.hardware import GpuInfo, HardwareInfo
from models.runtime import RuntimeDevice, RuntimeUpdates
from services.github_runtimes import (
    ARCHIVE_SUFFIX,
    RECENT_RELEASES,
    GitHubRateLimitError,
    GitHubRuntimeService,
    GitHubUnavailableError,
    LaunchableRuntime,
    ParsedBuild,
    ResolvedRelease,
    RuntimeConflictError,
    RuntimeInstallError,
    RuntimeNotFoundError,
    UnsafeArchiveError,
    Verification,
    backend_preferences,
    executable_name,
    failure,
    find_server_dir,
    match_gpu_device,
    missing_library_hint,
    rank_builds,
    run_runtime_command,
    runtime_environment,
    safe_extract,
    same_gpu_name,
)
from services.hardware import budget_from_hardware
from services.model_options import MemoryBudget
from services.settings import llama_runtimes_dir

# Shared with the other engines, and still imported from here.
__all__ = [
    "GitHubRateLimitError",
    "GitHubUnavailableError",
    "LaunchableRuntime",
    "LlamaRuntimeService",
    "ParsedBuild",
    "RuntimeConflictError",
    "RuntimeInstallError",
    "RuntimeNotFoundError",
    "UnsafeArchiveError",
    "backend_preferences",
    "llama_runtime_service",
    "match_gpu_device",
    "missing_library_hint",
    "parse_build_name",
    "rank_builds",
    "runtime_environment",
    "safe_extract",
    "same_gpu_name",
    "server_binary_name",
    "server_dir",
    "verify_runtime",
]

logger = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com/repos/ggml-org/llama.cpp"
STABLE_TAG_ASSET = "nightly-tag.txt"

_BUILD_NAME = re.compile(
    r"^llama-(?P<tag>b(?P<build>\d+))-bin-(?P<os>win|ubuntu|linux|macos|android)-(?P<rest>.+)$"
)
_COMPANION_NAME = re.compile(
    r"^cudart-llama(?:-b\d+)?-bin-(?P<os>win|ubuntu|linux)-cuda-(?P<version>[\d.]+)-(?P<arch>[a-z0-9]+)"
    r"\.(?:zip|tar\.gz)$"
)
_DEVICE_LINE = re.compile(
    r"^\s*(?P<id>[^\s:]+):\s+(?P<name>.+?)\s+\((?P<total>\d+) MiB,\s*(?P<free>\d+) MiB free\)\s*$"
)
_VERSION_LINE = re.compile(r"version:\s*(?P<version>\S+)\s*\(build\s*(?P<build>\d+),\s*commit\s*(?P<commit>\w+)\)")
_STABLE_BUILD_TAG = re.compile(r"\bb\d{4,6}\b")

ARCHES = {"x64", "arm64", "s390x"}
OS_BY_TOKEN = {"win": "windows", "ubuntu": "linux", "linux": "linux", "macos": "macos", "android": "android"}


def parse_build_name(name: str) -> ParsedBuild | None:
    """Reads a release asset or folder name. Parsed rather than matched against
    a list, because backend versions keep changing (`rocm-7.14` -> `rocm-10.0`)."""
    identifier = ARCHIVE_SUFFIX.sub("", name)
    match = _BUILD_NAME.match(identifier)
    if match is None:
        return None
    tokens = match["rest"].split("-")
    arch = next((token for token in tokens if token in ARCHES), None)
    if arch is None:
        return None
    others = [token for token in tokens if token != arch]
    # `ubuntu-26.04-s390x`: a distro version in the place a backend would be.
    if others and re.fullmatch(r"\d+\.\d+", others[0]):
        others = others[1:]
    os_name = OS_BY_TOKEN[match["os"]]
    default_backend = "metal" if os_name == "macos" and arch == "arm64" else "cpu"
    return ParsedBuild(
        id=identifier,
        tag=match["tag"],
        build=int(match["build"]),
        os=os_name,
        arch=arch,
        backend=others[0] if others else default_backend,
        backend_version="-".join(others[1:]) or None,
    )


def parse_list_devices(output: str) -> list[RuntimeDevice]:
    """Device lines from `llama-server --list-devices`. Anything else it prints
    (load logs, the `(none)` placeholder) doesn't match and is skipped."""
    devices: list[RuntimeDevice] = []
    for line in output.splitlines():
        match = _DEVICE_LINE.match(line)
        if match:
            devices.append(
                RuntimeDevice(
                    id=match["id"], name=match["name"], memory_total_bytes=int(match["total"]) * 1024**2
                )
            )
    return devices


def parse_device_free_memory(output: str) -> dict[str, int]:
    """Device id -> bytes free, as the backend sees it. ROCm on Windows ignores
    what other programs are using, so this can be far more than is free."""
    free: dict[str, int] = {}
    for line in output.splitlines():
        match = _DEVICE_LINE.match(line)
        if match:
            free[match["id"]] = int(match["free"]) * 1024**2
    return free


def server_binary_name() -> str:
    return executable_name("llama-server")


def server_dir(runtime_dir: Path) -> Path | None:
    """The folder holding the executable. Installs put it at the top, but a Linux
    tarball extracted by hand still has its `llama-bNNNN/` wrapper folder."""
    return find_server_dir(runtime_dir, server_binary_name())


def _run_server_command(runtime_dir: Path, backend: str, flag: str) -> tuple[int | None, str]:
    return run_runtime_command(runtime_dir, server_binary_name(), backend, flag)


def verify_runtime(runtime_dir: Path, backend: str, gpus: list[GpuInfo]) -> Verification:
    """Runs the build. It has to start, and a GPU build has to find a GPU - a
    build that silently falls back to the CPU is the failure this exists for."""
    code, output = _run_server_command(runtime_dir, backend, "--version")
    if code != 0:
        return Verification(False, error=failure(f"llama-server wouldn't start (exit code {code})", output))
    match = _VERSION_LINE.search(output)
    version = match["version"] if match else None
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
    gpu_device = match_gpu_device(devices, gpus)
    if backend != "cpu" and not devices:
        hint = " The ROCm SDK may be missing." if backend == "rocm" else ""
        return Verification(
            False, version=version, commit=commit, error=f"This {backend} build found no GPU on this machine.{hint}"
        )
    return Verification(True, version=version, commit=commit, devices=devices, gpu_device=gpu_device)


class LlamaRuntimeService(GitHubRuntimeService):
    engine = "llama.cpp"
    github_api = GITHUB_API
    server_name = "llama-server"
    job_kind = "llama_runtime_install"
    install_route = "/runtimes/llama.cpp/install"
    default_version = "stable"

    def default_root(self) -> Path:
        return llama_runtimes_dir()

    def parse_build_name(self, name: str) -> ParsedBuild | None:
        return parse_build_name(name)

    def companion_for(self, release: ResolvedRelease, build: ParsedBuild) -> dict[str, Any] | None:
        """The CUDA DLLs, which ship separately from the build that needs them."""
        if build.backend != "cuda":
            return None
        for asset in release.assets:
            match = _COMPANION_NAME.match(asset["name"])
            if (
                match
                and OS_BY_TOKEN[match["os"]] == build.os
                and match["version"] == build.backend_version
                and match["arch"] == build.arch
            ):
                return asset
        return None

    def verify(self, directory: Path, backend: str, gpus: list[GpuInfo]) -> Verification:
        return verify_runtime(directory, backend, gpus)

    # Versions

    def _stable_build_tag(self, release: dict[str, Any]) -> str:
        """The build a stable release corresponds to, from the file it ships
        for exactly this, or failing that from its release notes."""
        tag = release["tag_name"]
        asset = next((item for item in release.get("assets") or [] if item["name"] == STABLE_TAG_ASSET), None)
        if asset is not None:
            url = asset["browser_download_url"]
            with self._cache_lock:
                cached = self._cache.get(url)
            if cached is not None:
                return cached[1]
            try:
                response = self.client.get(url, follow_redirects=True)
                response.raise_for_status()
            except httpx.HTTPError as error:
                raise GitHubUnavailableError(f"Could not read {STABLE_TAG_ASSET} for {tag}: {error}") from error
            content = response.text.strip()
            if re.fullmatch(r"b\d+", content):
                with self._cache_lock:
                    # A published release's build doesn't change, so no expiry.
                    self._cache[url] = (float("inf"), content)
                return content
        mentioned = _STABLE_BUILD_TAG.search(release.get("body") or "")
        if mentioned:
            return mentioned.group(0)
        raise RuntimeNotFoundError(f"Could not work out which build stable release {tag} corresponds to")

    def _resolve_stable_release(self, release: dict[str, Any], requested: str) -> ResolvedRelease:
        stable_version = release["tag_name"]
        build_tag = self._stable_build_tag(release)
        build = self._github_json(f"/releases/tags/{build_tag}")
        return self._to_resolved(build, requested, stable_version)

    def resolve_version(self, version: str, hardware: HardwareInfo, wanted_backend: str) -> ResolvedRelease:
        """`stable`, `latest`, a stable version (`v0.8.0`) or a build (`b11960`).
        `latest` is the newest build carrying `wanted_backend` for this machine:
        the very newest release may not have finished uploading."""
        if version == "stable":
            release = self._github_json("/releases/latest")
            if release["tag_name"].startswith("v"):
                return self._resolve_stable_release(release, version)
            return self._to_resolved(release, version, None)

        if version == "latest":
            releases = self._github_json(f"/releases?per_page={RECENT_RELEASES}")
            nightlies = [
                self._to_resolved(release, version, None)
                for release in releases
                if release["tag_name"].startswith("b") and not release.get("draft")
            ]
            if not nightlies:
                raise RuntimeNotFoundError("GitHub listed no recent llama.cpp builds")
            return self._newest_with(nightlies, hardware, wanted_backend)

        try:
            release = self._github_json(f"/releases/tags/{version}")
        except RuntimeNotFoundError as error:
            raise RuntimeNotFoundError(f"llama.cpp has no release called {version}") from error
        if version.startswith("v"):
            return self._resolve_stable_release(release, version)
        return self._to_resolved(release, version, None)

    def update_status(self, active: ParsedBuild | None, hardware: HardwareInfo) -> RuntimeUpdates | None:
        """Newer builds of the backend in use. `latest` skips one still uploading,
        so this never offers an update that can't be installed yet."""

        def is_newer(tag: str) -> bool | None:
            if active is None or not re.fullmatch(r"b\d+", tag):
                return None
            return int(tag[1:]) > active.build

        wanted = active.backend if active else backend_preferences(hardware)[0].backend
        try:
            stable = self.resolve_version("stable", hardware, wanted)
            latest = self.resolve_version("latest", hardware, wanted)
        except (GitHubRateLimitError, GitHubUnavailableError, RuntimeNotFoundError) as error:
            logger.info("Could not check for llama.cpp updates: %s", error)
            return None
        return RuntimeUpdates(
            stable_tag=stable.tag,
            stable_version=stable.stable_version,
            stable_is_newer=is_newer(stable.tag),
            latest_tag=latest.tag,
            latest_is_newer=is_newer(latest.tag),
        )

    # Running

    @staticmethod
    def current_devices(runtime: LaunchableRuntime) -> tuple[list[RuntimeDevice], dict[str, int]] | None:
        """The devices a build sees right now, and the memory it thinks each has
        free, or None if it couldn't be asked. Numbering can change after the
        build was tested, when a GPU is added or disabled."""
        code, output = _run_server_command(runtime.directory, runtime.backend, "--list-devices")
        if code != 0:
            return None
        return parse_list_devices(output), parse_device_free_memory(output)

    def memory_budget(self) -> MemoryBudget | None:
        """What a model can use right now, on the backend it would run on: the
        active build's, or else the one installing would pick. None if the
        hardware can't be read: a failure here must not fail whoever is only
        after a hint."""
        try:
            hardware = self.hardware.get_hardware()
            active = self._read_active()
            build = parse_build_name(active) if active else None
            backend = build.backend if build else backend_preferences(hardware)[0].backend
            return budget_from_hardware(hardware, backend)
        except Exception:
            logger.exception("Could not read the hardware for a memory estimate")
            return None


llama_runtime_service = LlamaRuntimeService()
