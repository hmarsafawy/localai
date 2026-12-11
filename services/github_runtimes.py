"""Installs, tests and switches between prebuilt engines published as GitHub
release assets: llama.cpp's builds, and stable-diffusion.cpp's.

Both are ggml projects and publish alike: every release ships one archive per
OS, CPU and GPU backend, sometimes with a second archive of CUDA DLLs. So
finding the right build, downloading and checking it, testing that it can see
the GPU, and keeping track of which is active work the same for both. What
differs (how assets are named, which versions exist, how a build reports its
version and devices) is left to a subclass.

A runtime's id is its folder name, which a subclass derives from the asset's
name, since a tag alone isn't unique.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from models.hardware import GpuInfo, HardwareInfo
from models.jobs import JobInfo
from models.runtime import (
    AvailableBuild,
    AvailableBuilds,
    InstalledRuntime,
    InstalledRuntimes,
    RuntimeDevice,
    RuntimeUpdates,
)
from services.hardware import HardwareService, budget_from_hardware, hardware_service, rocm_sdk_directories
from services.jobs import JobContext, JobStore, download_file
from services.model_options import MemoryBudget
from services.processes import NO_WINDOW
from services.settings import github_token

logger = logging.getLogger(__name__)

RELEASE_CACHE_SECONDS = 600
RECENT_RELEASES = 30
MANIFEST_NAME = "localai-runtime.json"
STATE_NAME = "state.json"
DOWNLOADS_DIR = ".downloads"
# Room to ask for on top of the download: a ROCm archive grows 4x when extracted
# (266 MB to 1.1 GB), and the download itself sits alongside until that's done.
ARCHIVE_SPACE_FACTOR = 5
VERIFY_TIMEOUT_SECONDS = 60
VERIFY_WORKERS = 4

ARCHIVE_SUFFIX = re.compile(r"\.(?:zip|tar\.gz)$")
_SAFE_RUNTIME_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Why `auto` never picks these, for builds that aren't in the ranked order.
_UNRANKED_REASONS = {
    "cuda": "Needs an NVIDIA GPU",
    "rocm": "Needs an AMD GPU and the ROCm runtime",
    "vulkan": "No usable Vulkan GPU was found",
    "sycl": "For Intel GPUs with oneAPI; not chosen automatically",
    "openvino": "For Intel hardware with OpenVINO; not chosen automatically",
    "opencl": "For Adreno GPUs; not chosen automatically",
    "snapdragon": "For Snapdragon devices; not chosen automatically",
    "zdnn": "For IBM Z accelerators; not chosen automatically",
}


class RuntimeNotFoundError(Exception):
    """A version, build or installed runtime that doesn't exist."""


class RuntimeConflictError(Exception):
    """The request is valid but can't be done in the current state."""


class GitHubRateLimitError(Exception):
    """GitHub is refusing calls until the rate limit resets."""


class GitHubUnavailableError(Exception):
    """GitHub couldn't be reached or answered with an error."""


class RuntimeInstallError(Exception):
    """An install that can't proceed, with a reason a user can act on."""


class UnsafeArchiveError(RuntimeInstallError):
    """An archive tried to write outside its destination."""


@dataclass(frozen=True)
class LaunchableRuntime:
    """An installed build that passed its test here, ready to run a model."""

    id: str
    # The folder holding the server executable.
    directory: Path
    backend: str
    # The device to run on (`ROCm1`), or None to leave it to the engine.
    gpu_device: str | None


@dataclass(frozen=True)
class ParsedBuild:
    id: str
    tag: str
    build: int
    os: str
    arch: str
    backend: str
    backend_version: str | None = None


def version_key(version: str | None) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version or ""))


def _primary_gpu(hardware: HardwareInfo) -> GpuInfo | None:
    discrete = [gpu for gpu in hardware.gpus if gpu.kind == "discrete"]
    return max(discrete, key=lambda gpu: gpu.vram_total_bytes or 0, default=None)


@dataclass(frozen=True)
class BackendPreference:
    backend: str
    reason: str
    # Only builds at or below this version qualify (a driver's CUDA limit).
    max_version: str | None = None


def backend_preferences(hardware: HardwareInfo) -> list[BackendPreference]:
    """The order to try backends in on this machine, best first."""
    if any(gpu.kind == "unified" for gpu in hardware.gpus):
        return [BackendPreference("metal", "Uses the Apple GPU through Metal")]

    cpu_reason = "Runs on the CPU. Works everywhere, but far slower than a GPU"
    primary = _primary_gpu(hardware)
    if primary is None:
        integrated = next((gpu for gpu in hardware.gpus if gpu.kind == "integrated"), None)
        if integrated is None:
            return [BackendPreference("cpu", "No GPU was found, so this runs on the CPU")]
        preferences = [
            BackendPreference(
                "cpu", f"{integrated.name} is an integrated GPU, so the CPU is the dependable choice"
            )
        ]
        if integrated.apis.vulkan:
            preferences.append(
                BackendPreference(
                    "vulkan",
                    f"Uses {integrated.name} through Vulkan. It shares system memory, and may or may not "
                    "beat the CPU",
                )
            )
        return preferences

    preferences = []
    if primary.vendor == "nvidia" and primary.apis.cuda:
        preferences.append(
            BackendPreference(
                "cuda",
                f"Best for {primary.name}: your driver supports up to CUDA {primary.apis.cuda}",
                max_version=primary.apis.cuda,
            )
        )
    elif primary.vendor == "amd" and primary.apis.rocm:
        preferences.append(BackendPreference("rocm", f"Best for {primary.name}: the ROCm runtime was found"))
    if primary.apis.vulkan:
        preferences.append(BackendPreference("vulkan", f"Uses {primary.name} through Vulkan, with no extra setup"))
    preferences.append(BackendPreference("cpu", cpu_reason))
    return preferences


def rank_builds(
    builds: list[ParsedBuild], hardware: HardwareInfo
) -> tuple[list[tuple[ParsedBuild, str]], list[tuple[ParsedBuild, str]]]:
    """Splits builds for this OS and CPU into (the order `auto` tries them in,
    the rest), each with the reason to show for it."""
    ranked: list[tuple[ParsedBuild, str]] = []
    placed: set[str] = set()
    for preference in backend_preferences(hardware):
        matches = [build for build in builds if build.backend == preference.backend]
        if preference.max_version is not None:
            limit = version_key(preference.max_version)
            matches = [build for build in matches if version_key(build.backend_version) <= limit]
        for build in sorted(matches, key=lambda build: version_key(build.backend_version), reverse=True):
            ranked.append((build, preference.reason))
            placed.add(build.id)

    others = [
        (build, _UNRANKED_REASONS.get(build.backend, "Not chosen automatically"))
        for build in builds
        if build.id not in placed
    ]
    others.sort(key=lambda entry: (entry[0].backend, entry[0].backend_version or ""))
    return ranked, others


def _normalized_gpu_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def same_gpu_name(device_name: str, gpu_name: str) -> bool:
    """Whether a runtime's device and a GPU the hardware lists are the same model
    of card. A backend can add or drop a word at either end, such as `NVIDIA`,
    so either name can contain the other."""
    device, gpu = _normalized_gpu_name(device_name), _normalized_gpu_name(gpu_name)
    return bool(device and gpu) and (device in gpu or gpu in device)


def match_gpu_device(devices: list[RuntimeDevice], gpus: list[GpuInfo]) -> str | None:
    """Which of a runtime's devices to run on. Matched by name because numbering
    differs per backend, and never by memory because a backend can report an
    integrated GPU as owning most of the system's RAM."""
    if not devices:
        return None
    by_kind: dict[str, list[str]] = {}
    for gpu in gpus:
        by_kind.setdefault(gpu.kind, []).append(gpu.name)

    def is_kind(device: RuntimeDevice, kind: str) -> bool:
        return any(same_gpu_name(device.name, known) for known in by_kind.get(kind, ()))

    for kind in ("discrete", "unified"):
        match = next((device for device in devices if is_kind(device, kind)), None)
        if match is not None:
            return match.id
    not_integrated = next((device for device in devices if not is_kind(device, "integrated")), None)
    return (not_integrated or devices[0]).id


def runtime_environment(runtime_dir: Path, backend: str) -> dict[str, str]:
    """The environment to run a build in. The ROCm SDK is only added for ROCm
    builds, so its DLLs can't be picked up by anything else."""
    environment = os.environ.copy()
    directories = [str(runtime_dir)]
    if backend == "rocm":
        directories.extend(rocm_sdk_directories())
    environment["PATH"] = os.pathsep.join([*directories, environment.get("PATH", "")])
    if sys.platform != "win32":
        environment["LD_LIBRARY_PATH"] = os.pathsep.join([str(runtime_dir), environment.get("LD_LIBRARY_PATH", "")])
    return environment


def executable_name(name: str) -> str:
    return f"{name}.exe" if sys.platform == "win32" else name


def find_server_dir(runtime_dir: Path, binary: str) -> Path | None:
    """The folder holding the executable. Installs put it at the top, but a Linux
    tarball extracted by hand still has its wrapper folder."""
    if (runtime_dir / binary).is_file():
        return runtime_dir
    nested = next(runtime_dir.glob(f"*/{binary}"), None)
    return nested.parent if nested is not None else None


def _tail(output: str, limit: int = 300) -> str:
    """The end of a failure message, which is where the cause is: a loader error
    starts with a long path and only names the missing library after it."""
    text = output.strip()
    return text if len(text) <= limit else "..." + text[-limit:]


_MISSING_LIBRARY = re.compile(r"error while loading shared libraries: (?P<library>[^:\s]+): cannot open shared object")
_OPENSSL_PACKAGES = (
    "libssl3 (Debian 12, Ubuntu 22.04), libssl3t64 (Debian 13, Ubuntu 24.04 and later) or openssl-libs (Fedora, RHEL)"
)
# The libraries a Linux build needs from the system to start that a bare server
# or container can lack, and the packages that have them. Read from llama.cpp
# b12359's ubuntu-x64 and ubuntu-vulkan-x64 builds. The others they need at
# start (libc, libm, libstdc++, libgcc_s) come with anything that runs C++.
_LINUX_PACKAGES = {
    "libgomp.so.1": "libgomp1 (Debian, Ubuntu) or libgomp (Fedora, RHEL)",
    "libssl.so.3": _OPENSSL_PACKAGES,
    "libcrypto.so.3": _OPENSSL_PACKAGES,
}


def missing_library_hint(output: str) -> str | None:
    """What to install when Linux's loader couldn't find a library. It names
    only the first one missing, so another can come up once that's installed."""
    match = _MISSING_LIBRARY.search(output)
    if match is None:
        return None
    library = match["library"]
    packages = _LINUX_PACKAGES.get(library)
    if packages is None:
        return f"This machine is missing {library}: install the package that has it."
    return f"This machine is missing {library}: install {packages}."


def failure(message: str, output: str) -> str:
    hint = missing_library_hint(output)
    return f"{message}: {_tail(output)}" + (f". {hint}" if hint else "")


@dataclass
class Verification:
    verified: bool
    version: str | None = None
    commit: str | None = None
    devices: list[RuntimeDevice] = field(default_factory=list)
    gpu_device: str | None = None
    error: str | None = None


def run_runtime_command(runtime_dir: Path, binary: str, backend: str, flag: str) -> tuple[int | None, str]:
    """Runs a build's executable with one flag, returning (exit code, stdout and
    stderr together). The exit code is None if it couldn't be run at all."""
    try:
        completed = subprocess.run(
            [str(runtime_dir / binary), flag],
            capture_output=True,
            check=False,
            timeout=VERIFY_TIMEOUT_SECONDS,
            cwd=runtime_dir,
            env=runtime_environment(runtime_dir, backend),
            creationflags=NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        return None, f"timed out after {VERIFY_TIMEOUT_SECONDS}s"
    except OSError as error:
        return None, str(error)
    output = completed.stdout + b"\n" + completed.stderr
    return completed.returncode, output.decode("utf-8", errors="replace")


def safe_extract(archive: Path, destination: Path, check: Callable[[], None] | None = None) -> None:
    """Extracts an archive, refusing any entry that would land outside
    `destination`. `check` runs between entries, so extraction can be cancelled."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            members = bundle.infolist()
            for member in members:
                if not (root / member.filename).resolve().is_relative_to(root):
                    raise UnsafeArchiveError(f"Archive entry escapes its folder: {member.filename}")
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise UnsafeArchiveError(f"Archive entry is a symbolic link: {member.filename}")
            for member in members:
                if check:
                    check()
                bundle.extract(member, root)
        return
    try:
        with tarfile.open(archive, "r:gz") as tar:
            for entry in tar:
                if check:
                    check()
                tar.extract(entry, root, filter="data")
    except tarfile.FilterError as error:
        raise UnsafeArchiveError(f"Archive entry refused: {error}") from error
    except tarfile.ReadError as error:
        raise RuntimeInstallError(f"{archive.name} isn't a readable archive: {error}") from error


def single_root(folder: Path) -> Path:
    """Descends through wrapper folders: Linux archives can nest everything under
    one folder, while Windows archives have no such folder."""
    entries = list(folder.iterdir())
    while len(entries) == 1 and entries[0].is_dir():
        folder = entries[0]
        entries = list(folder.iterdir())
    return folder


def digest_of(asset: dict[str, Any]) -> str | None:
    digest = asset.get("digest")
    if isinstance(digest, str) and digest.startswith("sha256:"):
        return digest.removeprefix("sha256:")
    return None


def _uploaded_assets(release: dict[str, Any]) -> list[dict[str, Any]]:
    # A release is published before CI has finished uploading to it.
    return [asset for asset in release.get("assets") or [] if asset.get("state", "uploaded") == "uploaded"]


@dataclass
class ResolvedRelease:
    requested: str
    tag: str
    stable_version: str | None
    commit: str | None
    published_at: datetime | None
    assets: list[dict[str, Any]]
    # The builds among `assets`, each with the asset it comes from.
    builds: list[tuple[ParsedBuild, dict[str, Any]]] = field(default_factory=list)

    def builds_for(self, os_name: str, arch: str) -> list[ParsedBuild]:
        return [build for build, _ in self.builds if build.os == os_name and build.arch == arch]

    def asset_for(self, build: ParsedBuild) -> dict[str, Any]:
        return next(asset for parsed, asset in self.builds if parsed.id == build.id)


class GitHubRuntimeService:
    """What every engine's runtimes have in common. A subclass names the engine
    and its repository, and says how to read its asset names and test a build."""

    # The engine's name in messages, such as `llama.cpp`.
    engine = ""
    github_api = ""
    # The executable a build is run as, without `.exe`.
    server_name = ""
    job_kind = ""
    # Where to install a runtime, for the error when none is active.
    install_route = ""
    default_version = "latest"

    def __init__(
        self,
        hardware: HardwareService = hardware_service,
        client: httpx.Client | None = None,
        root: Path | None = None,
        jobs: JobStore | None = None,
    ) -> None:
        self.hardware = hardware
        self.client = client or httpx.Client(timeout=httpx.Timeout(15.0, connect=5.0))
        self._root = root
        self.jobs = jobs or JobStore()
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._busy_checks: list[Callable[[str], str | None]] = []

    # What a subclass provides

    def default_root(self) -> Path:
        raise NotImplementedError

    def parse_build_name(self, name: str) -> ParsedBuild | None:
        """Reads an installed runtime's folder name."""
        raise NotImplementedError

    def parse_asset(self, name: str, tag: str) -> ParsedBuild | None:
        """Reads a release asset's name, from the release `tag`."""
        return self.parse_build_name(name)

    def companion_for(self, release: ResolvedRelease, build: ParsedBuild) -> dict[str, Any] | None:
        """An extra asset installed into the same folder, such as CUDA's DLLs."""
        return None

    def verify(self, directory: Path, backend: str, gpus: list[GpuInfo]) -> Verification:
        """Runs the build. It has to start, and a GPU build has to find a GPU."""
        raise NotImplementedError

    def resolve_version(self, version: str, hardware: HardwareInfo, wanted_backend: str) -> ResolvedRelease:
        raise NotImplementedError

    def update_status(self, active: ParsedBuild | None, hardware: HardwareInfo) -> RuntimeUpdates | None:
        """Whether a newer build of the backend in use is out, from the newest
        release that has one for this machine."""
        wanted = active.backend if active else backend_preferences(hardware)[0].backend
        try:
            latest = self.resolve_version("latest", hardware, wanted)
        except (GitHubRateLimitError, GitHubUnavailableError, RuntimeNotFoundError) as error:
            logger.info("Could not check for %s updates: %s", self.engine, error)
            return None
        newer = None
        builds = [build for build, _ in latest.builds]
        if active is not None and builds:
            newer = builds[0].build > active.build
        return RuntimeUpdates(latest_tag=latest.tag, latest_is_newer=newer)

    # Shared

    def add_busy_check(self, check: Callable[[str], str | None]) -> None:
        """`check(runtime_id)` returns why that runtime can't be deleted right
        now, or None. It's how a running server keeps its build from going."""
        self._busy_checks.append(check)

    @property
    def root(self) -> Path:
        return self._root or self.default_root()

    def binary_name(self) -> str:
        return executable_name(self.server_name)

    def server_dir(self, runtime_dir: Path) -> Path | None:
        return find_server_dir(runtime_dir, self.binary_name())

    # GitHub

    def _github_json(self, path: str) -> Any:
        """A cached API response. If GitHub can't answer, a stale copy is better
        than nothing: unauthenticated calls are limited to 60 an hour."""
        with self._cache_lock:
            cached = self._cache.get(path)
        if cached is not None and time.monotonic() - cached[0] < RELEASE_CACHE_SECONDS:
            return cached[1]

        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        token = github_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            response = self.client.get(f"{self.github_api}{path}", headers=headers, follow_redirects=True)
        except httpx.HTTPError as error:
            if cached is not None:
                return cached[1]
            raise GitHubUnavailableError(f"Could not reach GitHub: {error}") from error

        if response.status_code == 404:
            raise RuntimeNotFoundError(f"GitHub has no {self.engine} release at {path}")
        if response.status_code in (403, 429) and response.headers.get("X-RateLimit-Remaining") == "0":
            if cached is not None:
                return cached[1]
            raise GitHubRateLimitError(self._rate_limit_message(response))
        if response.status_code >= 400:
            if cached is not None:
                return cached[1]
            raise GitHubUnavailableError(f"GitHub answered with HTTP {response.status_code}")

        try:
            data = response.json()
        except ValueError as error:
            if cached is not None:
                return cached[1]
            raise GitHubUnavailableError("GitHub sent a response that couldn't be read") from error
        with self._cache_lock:
            self._cache[path] = (time.monotonic(), data)
        return data

    @staticmethod
    def _rate_limit_message(response: httpx.Response) -> str:
        reset = response.headers.get("X-RateLimit-Reset")
        when = ""
        if reset and reset.isdigit():
            when = f" It resets at {datetime.fromtimestamp(int(reset), UTC):%H:%M} UTC."
        return f"GitHub's rate limit was reached.{when} Setting GITHUB_TOKEN raises the limit."

    def _to_resolved(self, release: dict[str, Any], requested: str, stable_version: str | None) -> ResolvedRelease:
        published = release.get("published_at")
        tag = release["tag_name"]
        assets = _uploaded_assets(release)
        builds = []
        for asset in assets:
            build = self.parse_asset(asset["name"], tag)
            if build is not None:
                builds.append((build, asset))
        return ResolvedRelease(
            requested=requested,
            tag=tag,
            stable_version=stable_version,
            commit=release.get("target_commitish"),
            published_at=datetime.fromisoformat(published) if isinstance(published, str) else None,
            assets=assets,
            builds=builds,
        )

    def _newest_with(
        self, releases: list[ResolvedRelease], hardware: HardwareInfo, wanted_backend: str
    ) -> ResolvedRelease:
        """The newest release carrying `wanted_backend` for this machine: the
        very newest may not have finished uploading. Failing that, the newest."""
        for candidate in releases:
            builds = candidate.builds_for(hardware.os.system, hardware.os.arch)
            if any(build.backend == wanted_backend for build in builds):
                return candidate
        return releases[0]

    # What's on offer

    def available(self, version: str | None = None) -> AvailableBuilds:
        version = version or self.default_version
        hardware = self.hardware.get_hardware()
        preferred = backend_preferences(hardware)[0].backend
        release = self.resolve_version(version, hardware, preferred)
        ranked, others = rank_builds(release.builds_for(hardware.os.system, hardware.os.arch), hardware)

        builds = [
            self._available_build(release, build, reason, rank)
            for rank, (build, reason) in enumerate(ranked, start=1)
        ]
        builds.extend(self._available_build(release, build, reason, None) for build, reason in others)
        if builds and builds[0].rank is not None:
            builds[0].recommended = True
        return AvailableBuilds(
            requested=version,
            tag=release.tag,
            stable_version=release.stable_version,
            published_at=release.published_at,
            os=hardware.os.system,
            arch=hardware.os.arch,
            builds=builds,
        )

    def _available_build(
        self, release: ResolvedRelease, build: ParsedBuild, reason: str, rank: int | None
    ) -> AvailableBuild:
        companion = self.companion_for(release, build)
        return AvailableBuild(
            id=build.id,
            tag=build.tag,
            backend=build.backend,
            backend_version=build.backend_version,
            arch=build.arch,
            size_bytes=release.asset_for(build)["size"] + (companion["size"] if companion else 0),
            companion_asset=companion["name"] if companion else None,
            rank=rank,
            reason=reason,
            installed=self.server_dir(self.root / build.id) is not None,
        )

    # Installing

    def start_install(self, version: str | None = None, backend: str = "auto", activate: bool = True) -> JobInfo:
        """Looks everything up first, so a bad version or backend is an immediate
        error rather than a failed job. Then the work runs in the background."""
        version = version or self.default_version
        hardware = self.hardware.get_hardware()
        is_auto = backend == "auto"
        wanted = backend_preferences(hardware)[0].backend if is_auto else backend.split("-", 1)[0]
        release = self.resolve_version(version, hardware, wanted)
        builds = release.builds_for(hardware.os.system, hardware.os.arch)
        if is_auto:
            candidates = [build for build, _ in rank_builds(builds, hardware)[0]]
        else:
            candidates = self._explicit_candidates(builds, backend, release.tag, hardware)
        if not candidates:
            raise RuntimeNotFoundError(
                f"{release.tag} has no build for {hardware.os.system}-{hardware.os.arch}"
            )

        def work(context: JobContext) -> dict[str, Any]:
            return self._install(context, release, candidates, not is_auto, activate, hardware)

        return self.jobs.submit(self.job_kind, candidates[0].id, work)

    @staticmethod
    def _explicit_candidates(
        builds: list[ParsedBuild], backend: str, tag: str, hardware: HardwareInfo
    ) -> list[ParsedBuild]:
        """A named backend means that one build and no fallback: `cuda-12.4`
        exactly, or plain `cuda` meaning the best of them for this machine."""
        matching = [
            build
            for build in builds
            if backend in (build.backend, f"{build.backend}-{build.backend_version}")
        ]
        if not matching:
            on_offer = sorted(
                {f"{build.backend}-{build.backend_version}" if build.backend_version else build.backend for build in builds}
            )
            raise RuntimeNotFoundError(
                f"{tag} has no '{backend}' build for {hardware.os.system}-{hardware.os.arch}. "
                f"Available: {', '.join(on_offer) or 'none'}"
            )
        ranked = [build for build, _ in rank_builds(matching, hardware)[0]]
        return ranked[:1] or sorted(matching, key=lambda build: version_key(build.backend_version), reverse=True)[:1]

    def _install(
        self,
        context: JobContext,
        release: ResolvedRelease,
        candidates: list[ParsedBuild],
        explicit: bool,
        activate: bool,
        hardware: HardwareInfo,
    ) -> dict[str, Any]:
        rejected: list[str] = []
        for build in candidates:
            context.check_cancelled()
            path = self.root / build.id
            already_installed = path.exists()
            manifest: dict[str, Any] | None
            if already_installed:
                manifest = self._existing_build(build, hardware)
            else:
                manifest = self._download_and_prepare(context, release, build, explicit, hardware)

            if manifest is None:  # tried and thrown away; the reason is in the notes
                rejected.append(build.id)
                continue
            if not manifest.get("verified"):
                reason = manifest.get("verification_error")
                if explicit:
                    context.note(f"{build.id} was installed but not activated: {reason}")
                    return self._install_result(build, manifest, activated=False, already_installed=already_installed)
                rejected.append(build.id)
                context.note(f"Skipped {build.id}: {reason}")
                continue

            activated = False
            if activate:
                self._set_active(build.id)
                activated = True
            return self._install_result(build, manifest, activated=activated, already_installed=already_installed)
        raise RuntimeInstallError(
            f"No build worked on this machine (tried {', '.join(rejected)}). See this job's notes for why."
        )

    @staticmethod
    def _install_result(
        build: ParsedBuild, manifest: dict[str, Any], activated: bool, already_installed: bool
    ) -> dict[str, Any]:
        return {
            "runtime_id": build.id,
            "tag": build.tag,
            "stable_version": manifest.get("stable_version"),
            "backend": build.backend,
            "verified": bool(manifest.get("verified")),
            "gpu_device": manifest.get("gpu_device"),
            "activated": activated,
            "already_installed": already_installed,
        }

    def _existing_build(self, build: ParsedBuild, hardware: HardwareInfo) -> dict[str, Any]:
        path = self.root / build.id
        if self.server_dir(path) is None:
            raise RuntimeInstallError(
                f"{path} already exists but has no {self.binary_name()}. Remove that folder and try again."
            )
        manifest = self._read_manifest(path)
        # A build that found no GPU earlier may do now (say, the SDK was
        # installed since), so a repeat request gets a fresh answer.
        if manifest is None or not manifest.get("verified"):
            manifest = self._verify_and_record(path, build, hardware.gpus, manifest)
        return manifest

    def _download_and_prepare(
        self,
        context: JobContext,
        release: ResolvedRelease,
        build: ParsedBuild,
        explicit: bool,
        hardware: HardwareInfo,
    ) -> dict[str, Any] | None:
        """Downloads, extracts and tests a build away from the runtimes list, and
        only moves it into place if it's being kept. Returns None if it was
        tried and thrown away, with the reason in the job's notes."""
        asset = release.asset_for(build)
        companion = self.companion_for(release, build)
        if build.backend == "cuda" and companion is None:
            context.note(f"{release.tag} has no CUDA DLLs for {build.id}; it may not start")
        assets = [asset, companion] if companion else [asset]
        total = sum(item["size"] for item in assets)

        self.root.mkdir(parents=True, exist_ok=True)
        needed = total * ARCHIVE_SPACE_FACTOR
        free = shutil.disk_usage(self.root).free
        if free < needed:
            raise RuntimeInstallError(
                f"Not enough free space on the drive holding {self.root}: "
                f"{build.id} needs about {needed / 1e9:.1f} GB and {free / 1e9:.1f} GB is free"
            )

        downloads = self.root / DOWNLOADS_DIR
        archives: list[Path] = []
        context.update(stage="downloading")
        context.begin_transfer(total)
        transferred = 0
        for item in assets:
            digest = digest_of(item)
            if digest is None:
                context.note(f"GitHub published no checksum for {item['name']}, so it wasn't verified")
            # Prefixed with the tag: the Windows CUDA DLLs have the same asset
            # name in every release, and a partial must not resume across them.
            archive = downloads / f"{release.tag}-{item['name']}.partial"
            download_file(
                self.client,
                item["browser_download_url"],
                archive,
                context,
                sha256=digest,
                base_bytes=transferred,
            )
            context.update(stage="downloading")
            transferred += item["size"]
            archives.append(archive)

        staging = self.root / f".tmp-{build.id}"
        if staging.exists():
            shutil.rmtree(staging)
        try:
            context.update(stage="extracting")
            content = staging / "build"
            safe_extract(archives[0], content, context.check_cancelled)
            content = single_root(content)
            if not (content / self.binary_name()).is_file():
                raise RuntimeInstallError(f"{asset['name']} has no {self.binary_name()} in it")
            for extra in archives[1:]:
                extra_dir = staging / "extra"
                safe_extract(extra, extra_dir, context.check_cancelled)
                shutil.copytree(single_root(extra_dir), content, dirs_exist_ok=True)
                shutil.rmtree(extra_dir)

            context.update(stage="testing")
            manifest = self._verify_and_record(content, build, hardware.gpus, None, release, digest_of(asset))
            for archive in archives:
                archive.unlink(missing_ok=True)
            if not manifest.get("verified") and not explicit:
                context.note(f"{build.id} failed its test: {manifest.get('verification_error')}")
                return None

            context.update(stage="finalizing")
            os.replace(content, self.root / build.id)
            return manifest
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _verify_and_record(
        self,
        path: Path,
        build: ParsedBuild,
        gpus: list[GpuInfo],
        existing: dict[str, Any] | None,
        release: ResolvedRelease | None = None,
        digest: str | None = None,
    ) -> dict[str, Any]:
        verification = self.verify(self.server_dir(path) or path, build.backend, gpus)
        now = datetime.now(UTC).isoformat()
        manifest = dict(existing or {})
        manifest.update(
            id=build.id,
            tag=build.tag,
            verified=verification.verified,
            verification_error=verification.error,
            version=verification.version,
            commit=verification.commit,
            devices=[device.model_dump() for device in verification.devices],
            gpu_device=verification.gpu_device,
            verified_at=now,
        )
        if release is not None:
            manifest.update(stable_version=release.stable_version, digest=digest, installed_at=now)
        try:
            (path / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        except OSError as error:
            logger.warning("Could not save %s in %s: %s", MANIFEST_NAME, path, error)
        return manifest

    @staticmethod
    def _read_manifest(path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads((path / MANIFEST_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    # What's installed

    def list_installed(self, refresh: bool = False) -> InstalledRuntimes:
        hardware = self.hardware.get_hardware()
        host = (hardware.os.system, hardware.os.arch)
        builds = self._installed_builds()
        active = self._read_active()

        manifests = {build.id: self._read_manifest(self.root / build.id) for build in builds}
        to_verify = [
            build
            for build in builds
            if (build.os, build.arch) == host
            and (refresh or manifests[build.id] is None)
            and self.server_dir(self.root / build.id) is not None
        ]
        if to_verify:
            with ThreadPoolExecutor(max_workers=VERIFY_WORKERS) as pool:
                results = pool.map(
                    lambda build: self._verify_and_record(
                        self.root / build.id, build, hardware.gpus, manifests[build.id]
                    ),
                    to_verify,
                )
                for build, manifest in zip(to_verify, results):
                    manifests[build.id] = manifest

        runtimes = [
            self._installed_runtime(build, manifests[build.id], host, build.id == active) for build in builds
        ]
        return InstalledRuntimes(
            runtimes_dir=str(self.root),
            active_id=active if any(runtime.id == active for runtime in runtimes) else None,
            runtimes=runtimes,
            update_available=self.update_status(next((build for build in builds if build.id == active), None), hardware),
        )

    def _installed_builds(self) -> list[ParsedBuild]:
        if not self.root.is_dir():
            return []
        builds = [self.parse_build_name(entry.name) for entry in self.root.iterdir() if entry.is_dir()]
        return sorted(
            (build for build in builds if build is not None),
            key=lambda build: (-build.build, build.id),
        )

    def _installed_runtime(
        self, build: ParsedBuild, manifest: dict[str, Any] | None, host: tuple[str, str], active: bool
    ) -> InstalledRuntime:
        manifest = manifest or {}
        path = self.root / build.id
        directory = self.server_dir(path)
        return InstalledRuntime(
            id=build.id,
            tag=build.tag,
            build=build.build,
            stable_version=manifest.get("stable_version"),
            os=build.os,
            arch=build.arch,
            backend=build.backend,
            backend_version=build.backend_version,
            path=str(path),
            server_path=str(directory / self.binary_name()) if directory else None,
            compatible=(build.os, build.arch) == host,
            active=active,
            verified=manifest.get("verified"),
            verification_error=manifest.get("verification_error"),
            version=manifest.get("version"),
            commit=manifest.get("commit"),
            devices=[RuntimeDevice.model_validate(device) for device in manifest.get("devices") or []],
            gpu_device=manifest.get("gpu_device"),
            installed_at=manifest.get("installed_at"),
            verified_at=manifest.get("verified_at"),
        )

    def _installed_path(self, runtime_id: str) -> tuple[Path, ParsedBuild]:
        """Resolves an id from a request to a runtime folder. Checked strictly
        because deleting goes through here: it must only ever reach a real
        runtime folder directly inside the runtimes directory."""
        build = self.parse_build_name(runtime_id)
        if build is None or build.id != runtime_id or not _SAFE_RUNTIME_ID.match(runtime_id) or ".." in runtime_id:
            raise RuntimeNotFoundError(f"No installed runtime called {runtime_id}")
        path = self.root / runtime_id
        if path.is_symlink() or not path.is_dir() or path.resolve().parent != self.root.resolve():
            raise RuntimeNotFoundError(f"No installed runtime called {runtime_id}")
        return path, build

    def _usable(self, runtime_id: str) -> tuple[Path, ParsedBuild, dict[str, Any]]:
        """An installed build that runs on this machine, re-tested if it hadn't
        passed before."""
        path, build = self._installed_path(runtime_id)
        hardware = self.hardware.get_hardware()
        if (build.os, build.arch) != (hardware.os.system, hardware.os.arch):
            raise RuntimeConflictError(
                f"{runtime_id} is for {build.os}-{build.arch}, and this machine is "
                f"{hardware.os.system}-{hardware.os.arch}"
            )
        try:
            manifest = self._existing_build(build, hardware)
        except RuntimeInstallError as error:
            raise RuntimeConflictError(str(error)) from error
        if not manifest.get("verified"):
            raise RuntimeConflictError(
                f"{runtime_id} didn't pass its test on this machine: {manifest.get('verification_error')}"
            )
        return path, build, manifest

    def set_active(self, runtime_id: str) -> InstalledRuntimes:
        self._usable(runtime_id)
        self._set_active(runtime_id)
        return self.list_installed()

    def launchable(self, runtime_id: str | None = None) -> LaunchableRuntime:
        """The build to run a model with: the one named, or the active one."""
        if runtime_id is None:
            runtime_id = self._read_active()
            if runtime_id is None:
                raise RuntimeNotFoundError(
                    f"No {self.engine} runtime is active. Install one with POST {self.install_route}."
                )
        path, build, manifest = self._usable(runtime_id)
        directory = self.server_dir(path)
        if directory is None:
            raise RuntimeConflictError(f"{runtime_id} has no {self.binary_name()}")
        return LaunchableRuntime(
            id=runtime_id, directory=directory, backend=build.backend, gpu_device=manifest.get("gpu_device")
        )

    def delete(self, runtime_id: str) -> None:
        path, _ = self._installed_path(runtime_id)
        if self._read_active() == runtime_id:
            raise RuntimeConflictError(f"{runtime_id} is the active runtime. Switch to another one first.")
        if self.jobs.is_active(runtime_id):
            raise RuntimeConflictError(f"{runtime_id} is being installed right now")
        for check in self._busy_checks:
            reason = check(runtime_id)
            if reason:
                raise RuntimeConflictError(reason)
        shutil.rmtree(path)

    def memory_budget(self) -> MemoryBudget | None:
        """What a model can use right now, on the backend it would run on: the
        active build's, or else the one installing would pick. None if the
        hardware can't be read: a failure here must not fail whoever is only
        after a hint."""
        try:
            hardware = self.hardware.get_hardware()
            active = self._read_active()
            build = self.parse_build_name(active) if active else None
            backend = build.backend if build else backend_preferences(hardware)[0].backend
            return budget_from_hardware(hardware, backend)
        except Exception:
            logger.exception("Could not read the hardware for a memory estimate")
            return None

    def active_id(self) -> str | None:
        """The active build's id, without checking that it's still usable."""
        return self._read_active()

    def _read_active(self) -> str | None:
        try:
            data = json.loads((self.root / STATE_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        active = data.get("active") if isinstance(data, dict) else None
        return active if isinstance(active, str) else None

    def _set_active(self, runtime_id: str) -> None:
        with self._state_lock:
            self.root.mkdir(parents=True, exist_ok=True)
            temporary = self.root / f"{STATE_NAME}.tmp"
            temporary.write_text(json.dumps({"active": runtime_id}, indent=2), encoding="utf-8")
            os.replace(temporary, self.root / STATE_NAME)
