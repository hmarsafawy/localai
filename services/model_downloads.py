"""Downloads the quantization and vision encoder someone chose from a Hugging Face
text model, and keeps track of what's on disk.

Each repo gets a folder holding its files under their repo paths, plus a manifest.
A file only gets its real name once its checksum has passed, so what's complete is
worked out from the disk rather than trusted from a record of it.

A repo with no GGUF files is converted instead: its safetensors are downloaded
into a hidden folder, converted to GGUF by llama.cpp's converter for the active
runtime, and quantized. A vision model's vision encoder is converted from the
same download. Only the GGUFs are kept.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
from huggingface_hub import hf_hub_url
from huggingface_hub.errors import NotASafetensorsRepoError, SafetensorsParsingError
from huggingface_hub.utils import HfHubHTTPError, HFValidationError

from models.downloads import LocalComponent, LocalModel, LocalModelOption, ModelLibrary
from models.hf_model import HfModelRequirements, HfRequirementRole, HfRoleOption
from models.jobs import JobInfo
from services.huggingface import HuggingFaceService
from services.image_recipes import Component, ImageRecipe, diffusion_role, recipe_for, supported_models
from services.jobs import ACTIVE_STATUSES, JobContext, JobStore, download_file
from services.llama_converter import (
    ConverterCommand,
    ConverterPathError,
    LlamaConverterService,
    llama_converter_service,
)
from services.llama_runtime import (
    LaunchableRuntime,
    RuntimeConflictError,
    RuntimeNotFoundError,
    llama_runtime_service,
    parse_build_name,
)
from services.model_conversion import (
    CONVERTER_OUTTYPES,
    INTERMEDIATE,
    VISION_DEFAULT,
    ConversionError,
    conversion_options,
    convert,
    estimated_size_bytes,
    gguf_name,
    quantize,
    text_architectures,
    vision_architecture,
    vision_conversion_options,
)
from services.model_options import (
    MemoryBudget,
    OptionChoiceError,
    annotate_fit,
    default_option,
    language_model_options,
    match_option,
    vision_encoder_options,
)
from services.model_shape import shape_from_config
from services.sd_runtime import sd_runtime_service
from services.settings import TEXT_GENERATION_TASK, TEXT_TO_IMAGE_TASK, image_models_dir, text_models_dir
from services.tensor_signatures import is_vision_key

logger = logging.getLogger(__name__)

MANIFEST_NAME = "localai-model.json"
PARTIAL_SUFFIX = ".partial"
LANGUAGE_MODEL = "language_model"
VISION_ENCODER = "vision_encoder"
DIFFUSION_MODEL = "diffusion_model"
# Where image models keep the VAEs and text encoders they share, one folder per
# repo they come from. Repo folder names start with a letter or digit, so no
# model's folder can be called this.
COMPONENTS_DIR = "_components"
COMPONENT_TASK = "component"
# Left free on the GPU beside an image model's weights when `auto` picks one:
# the activations of a step at 1024x1024 and decoding the image with the VAE.
IMAGE_HEADROOM_BYTES = 2 * 1024**3
# Not picked by `auto`: next to Q8_0 they cost twice the memory for a
# difference in the images that's hard to see.
HIGH_PRECISION = ("F32", "F16", "BF16")
AUTO = "auto"
NONE = "none"

# A drive left completely full misbehaves in ways that have nothing to do with us.
SPACE_MARGIN_BYTES = 1_000_000_000
# A drop that made headway costs nothing to resume, so only fruitless tries count.
MAX_ATTEMPTS_WITHOUT_PROGRESS = 5
RETRY_DELAY_SECONDS = 2.0
RETRYABLE_STATUSES = (408, 429)

HUB_TIMEOUT = httpx.Timeout(15.0, connect=5.0)

# Where a conversion's download and its BF16 go, inside the model's folder.
SOURCE_DIR = ".source"
SOURCE_RECORD = "localai-source.json"
# What the converter reads besides the weights: the config, the tokenizer, the
# chat template and how images are prepared. Never code: the converter loads
# tokenizers in a way that would run a repo's own.
SOURCE_EXTENSIONS = (".json", ".model", ".txt", ".jinja", ".tiktoken")
CONFIG_FILE = "config.json"


class ModelDownloadRequestError(Exception):
    """The repo or the choice can't be downloaded, and trying again won't change that."""


class ModelAccessError(Exception):
    """The repo is listed publicly, but its files need a license accepted first."""


class HubUnavailableError(Exception):
    """Hugging Face couldn't be reached."""


class NotEnoughSpaceError(Exception):
    pass


class LocalModelNotFoundError(Exception):
    pass


class LocalModelBusyError(Exception):
    """It's downloading, or something has its files open."""


class LocalModelChoiceError(Exception):
    """A quantization or vision encoder that doesn't pick out one downloaded option."""


class ModelDownloadError(Exception):
    """A download that started and couldn't finish."""


@dataclass(frozen=True)
class _RepoFile:
    path: str
    size: int
    sha256: str | None


@dataclass(frozen=True)
class _Choice:
    role: str
    option: HfRoleOption
    files: tuple[_RepoFile, ...]

    @property
    def size_bytes(self) -> int:
        return sum(file.size for file in self.files)


@dataclass(frozen=True)
class LocalSelection:
    """Downloaded files to run: a quantization, and a vision encoder if wanted."""

    repo_id: str
    model: LocalModelOption
    vision: LocalModelOption | None


@dataclass(frozen=True)
class LocalImageSelection:
    """A downloaded image model to run, with the files it needs."""

    repo_id: str
    family: str
    base_model: str | None
    model: LocalModelOption
    components: tuple[LocalComponent, ...]


@dataclass(frozen=True)
class _ComponentFile:
    component: Component
    revision: str | None
    file: _RepoFile


@dataclass(frozen=True)
class _ImagePlan:
    """An image model to download, with the components it needs."""

    repo_id: str
    revision: str | None
    recipe: ImageRecipe
    base_model: str | None
    model: _Choice
    components: tuple[_ComponentFile, ...]
    notes: tuple[str, ...] = ()

    @property
    def size_bytes(self) -> int:
        return self.model.size_bytes + sum(item.file.size for item in self.components)


@dataclass(frozen=True)
class _ConversionPlan:
    """A safetensors repo to convert, worked out before the job starts."""

    repo_id: str
    revision: str | None
    architecture: str
    # What the converter may convert the text model as, the likelier first.
    # Which it is only shows once the converter is set up.
    architectures: tuple[str, ...]
    # The text model's, without its vision encoder.
    parameters: int
    files: tuple[_RepoFile, ...]
    target: HfRoleOption
    runtime: LaunchableRuntime
    tag: str
    notes: tuple[str, ...]
    vision: HfRoleOption | None = None
    vision_architecture: str | None = None
    vision_parameters: int | None = None
    # Asked for by name, rather than taken by `auto`, so it's not done without.
    vision_chosen: bool = False

    @property
    def source_bytes(self) -> int:
        return sum(file.size for file in self.files)

    @property
    def direct(self) -> bool:
        """Whether the converter writes the target itself, without `llama-quantize`."""
        return self.target.id in CONVERTER_OUTTYPES

    @property
    def text_disk_bytes(self) -> int:
        """The most converting the text model takes at once. The download goes
        once it's converted, so that's the download and the BF16, or the BF16
        and the quantization."""
        if self.direct:
            return self.source_bytes + (self.target.size_bytes or 0)
        intermediate = estimated_size_bytes(self.parameters, INTERMEDIATE)
        return max(self.source_bytes + intermediate, intermediate + (self.target.size_bytes or 0))

    @property
    def vision_bytes(self) -> int:
        return (self.vision.size_bytes or 0) if self.vision else 0


# (repo id, the (role, option id) pairs being deleted or None for all) -> why not.
BusyCheck = Callable[[str, set[tuple[str, str]] | None], str | None]


def repo_folder_name(repo_id: str) -> str:
    return repo_id.replace("/", "--")


def _is_safe_repo_path(path: str) -> bool:
    """Filenames come from whoever owns the repo and end up as paths on this
    machine, so one mustn't be able to reach outside the repo's folder. Windows
    ignores trailing dots and spaces, which makes `.. ` another way to say `..`."""
    if any(character in "\\:" or ord(character) < 32 for character in path):
        return False
    posix = PurePosixPath(path)
    return bool(posix.parts) and not posix.is_absolute() and all(part.rstrip(". ") for part in posix.parts)


def _gguf_files(info: Any) -> dict[str, _RepoFile]:
    files: dict[str, _RepoFile] = {}
    for sibling in getattr(info, "siblings", None) or []:
        if sibling.rfilename.lower().endswith(".gguf"):
            lfs = getattr(sibling, "lfs", None)
            files[sibling.rfilename] = _RepoFile(
                sibling.rfilename, getattr(sibling, "size", None) or 0, getattr(lfs, "sha256", None)
            )
    return files


def _source_files(repo_id: str, info: Any, weights: HfRoleOption) -> tuple[_RepoFile, ...]:
    """The weights, and what the converter reads next to them in the repo's
    top folder."""
    if any("/" in path for path in weights.files):
        raise ModelDownloadRequestError(
            f"{repo_id} keeps its weights in a subfolder, which converting doesn't support."
        )
    wanted = set(weights.files)
    files: list[_RepoFile] = []
    for sibling in getattr(info, "siblings", None) or []:
        path = sibling.rfilename
        if path in wanted or ("/" not in path and path.lower().endswith(SOURCE_EXTENSIONS)):
            if not _is_safe_repo_path(path):
                raise ModelDownloadRequestError(f"Refusing to download a file with an unsafe path: {path!r}")
            lfs = getattr(sibling, "lfs", None)
            files.append(_RepoFile(path, getattr(sibling, "size", None) or 0, getattr(lfs, "sha256", None)))
    missing = wanted - {file.path for file in files}
    if missing:
        raise ModelDownloadRequestError(f"{', '.join(sorted(missing))} isn't in the repo any more. Please try again.")
    return tuple(files)


def _converter_weights(info: Any) -> HfRoleOption | None:
    """The top folder's `model*.safetensors`, which is what llama.cpp's converter
    reads. For a model whose tensor names weren't recognised, such as a new or
    custom architecture: whether the converter knows it is up to its config.json."""
    sizes = {
        sibling.rfilename: getattr(sibling, "size", None) or 0
        for sibling in getattr(info, "siblings", None) or []
        if "/" not in sibling.rfilename
        and sibling.rfilename.startswith("model")
        and sibling.rfilename.endswith(".safetensors")
    }
    if not sizes:
        return None
    return HfRoleOption(
        id="safetensors",
        label="safetensors",
        format="safetensors",
        files=sorted(sizes),
        shards=len(sizes),
        size_bytes=sum(sizes.values()),
    )


def _convertible_as(architectures: list[str] | tuple[str, ...], supported: list[str] | None) -> str | None:
    """Which of `architectures` the converter converts the text model as, or
    None if it can't. Until it's set up and can say, the likelier one."""
    if supported is None:
        return architectures[0] if architectures else None
    return next((name for name in architectures if name in supported), None)


def _parameter_count(info: Any) -> int | None:
    """From the Hub's reading of the safetensors headers, when it has one."""
    total = getattr(getattr(info, "safetensors", None), "total", None)
    return total if isinstance(total, int) and total > 0 else None


def _source_revision(source: Path) -> str | None:
    """The repo version a conversion's download is of."""
    try:
        revision = json.loads((source / SOURCE_RECORD).read_text(encoding="utf-8")).get("revision")
    except (OSError, ValueError, AttributeError):
        return None
    return revision if isinstance(revision, str) else None


def _tree_size(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(_size_of(path) for path in folder.rglob("*") if path.is_file())


def _partial_path(path: Path) -> Path:
    return path.with_name(path.name + PARTIAL_SUFFIX)


def _size_of(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _free_bytes(path: Path) -> int | None:
    """Free space where `path` is or would be, since it may not exist yet."""
    for candidate in (path, *path.parents):
        if candidate.exists():
            try:
                return shutil.disk_usage(candidate).free
            except OSError:
                return None
    return None


def _read_manifest(folder: Path) -> dict[str, Any] | None:
    try:
        manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        logger.warning("Ignoring the unreadable manifest in %s: %s", folder, error)
        return None
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("options"), list)
        or not isinstance(manifest.get("files"), dict)
    ):
        logger.warning("Ignoring the malformed manifest in %s", folder)
        return None
    return manifest


def _write_manifest(folder: Path, manifest: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f"{MANIFEST_NAME}.tmp"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, folder / MANIFEST_NAME)


def _upsert_option(manifest: dict[str, Any], record: dict[str, Any]) -> None:
    """Puts an option's record in the manifest, in place of one for the same option."""
    for index, existing in enumerate(manifest["options"]):
        if existing.get("role") == record["role"] and existing.get("id") == record["id"]:
            manifest["options"][index] = record
            return
    manifest["options"].append(record)


def _is_complete(folder: Path, path: str, entry: dict[str, Any] | None) -> bool:
    if not entry or not entry.get("verified"):
        return False
    final = folder / path
    return final.is_file() and _size_of(final) == entry.get("size")


class ModelDownloadService:
    def __init__(
        self,
        hf: HuggingFaceService | None = None,
        budget: Callable[[], MemoryBudget | None] | None = None,
        client: httpx.Client | None = None,
        jobs: JobStore | None = None,
        root: Path | None = None,
        converter: LlamaConverterService | None = None,
        image_root: Path | None = None,
        image_budget: Callable[[], MemoryBudget | None] | None = None,
    ) -> None:
        self.hf = hf or HuggingFaceService()
        self._budget = budget or llama_runtime_service.memory_budget
        # Image models run on stable-diffusion.cpp, which may use another backend.
        self._image_budget = image_budget or sd_runtime_service.memory_budget
        self.converter = converter or llama_converter_service
        token = self.hf.token
        # httpx drops this header when a download redirects to another host, so
        # the token only ever reaches Hugging Face and not its CDN.
        self.client = client or httpx.Client(
            timeout=HUB_TIMEOUT, headers={"Authorization": f"Bearer {token}"} if token else None
        )
        # One at a time: a second download would only share the same connection,
        # and two jobs could otherwise write one vision encoder file at once.
        self.jobs = jobs or JobStore(max_concurrent=1)
        self.root = root or text_models_dir()
        # Next to the text models, whichever folder those are in.
        self.image_root = image_root or (root.parent / TEXT_TO_IMAGE_TASK if root else image_models_dir())
        self._lock = threading.Lock()
        self._busy_checks: list[BusyCheck] = []

    def add_busy_check(self, check: BusyCheck) -> None:
        """`check(repo_id, options)` returns why those files can't be deleted
        right now, or None. `options` holds the (role, option id) pairs being
        deleted, or is None for the whole repo. It's how a running model keeps
        its own files without blocking the deletion of others."""
        self._busy_checks.append(check)

    # Starting a download

    def start(
        self, repo_id: str, quantization: str = AUTO, vision_encoder: str = AUTO, context_size: int | None = None
    ) -> JobInfo:
        """Looks everything up first, so a bad repo or choice is an immediate
        error rather than a failed job. Then the work runs in the background.
        A repo without GGUF files is converted from its safetensors. `auto`
        picks the quantization for `context_size` tokens of context."""
        conversion: _ConversionPlan | None = None
        image: _ImagePlan | None = None
        try:
            info = self.hf.api.model_info(repo_id, files_metadata=True)
            if _gguf_files(info):
                resolved = self._resolve(info, repo_id, quantization, vision_encoder, context_size)
                if isinstance(resolved, _ImagePlan):
                    image = resolved
                else:
                    resolved_id, revision, model, vision = resolved
            else:
                conversion = self._plan_conversion(info, repo_id, quantization, vision_encoder, context_size)
        except HfHubHTTPError:
            raise  # Raised over the network, but the Hub did answer.
        except HFValidationError as error:
            raise ModelDownloadRequestError(f"'{repo_id}' isn't a valid Hugging Face repo: {error}") from error
        except (OSError, httpx.TransportError) as error:
            raise HubUnavailableError(f"Could not reach Hugging Face: {error}") from error
        if conversion is not None:
            return self._start_conversion(conversion)
        if image is not None:
            return self._start_image(image)

        choices = [model, vision] if vision else [model]
        self._check_space(self._folder(resolved_id), choices)

        warning = None
        if quantization.casefold() != AUTO and model.option.fit == "too_large":
            warning = (
                f"{model.option.id} is estimated not to fit in this machine's free memory, "
                "so it may not run. It's being downloaded anyway, as you chose it."
            )

        def work(context: JobContext) -> dict[str, Any]:
            if warning:
                context.note(warning)
            return self._download(context, resolved_id, revision, model, vision)

        vision_id = vision.option.id if vision else None
        return self.jobs.submit(
            "model_download",
            f"{resolved_id}:{model.option.id}+{vision_id or NONE}",
            work,
            details={
                "repo_id": resolved_id,
                "task": TEXT_GENERATION_TASK,
                "revision": revision,
                "quantization": model.option.id,
                "vision_encoder": vision_id,
                "size_bytes": sum(choice.size_bytes for choice in choices),
            },
        )

    def _resolve(
        self, info: Any, repo_id: str, quantization: str, vision_encoder: str, context_size: int | None
    ) -> tuple[str, str | None, _Choice, _Choice | None] | _ImagePlan:
        resolved_id = getattr(info, "id", None) or repo_id
        revision = getattr(info, "sha", None)
        files = _gguf_files(info)
        # A gated repo's listing is public and only its files are refused, and
        # without being able to read them it wouldn't be recognised as anything.
        self._check_access(resolved_id, revision, next(iter(files)))

        requirements = self.hf.get_model_requirements(resolved_id)
        image = self._plan_image(info, resolved_id, revision, requirements, quantization)
        if image is not None:
            return image
        annotate_fit(requirements, self._budget(), context_size, with_vision=vision_encoder.casefold() != NONE)

        model_options = language_model_options(requirements)
        if not model_options:
            raise ModelDownloadRequestError(self._not_a_text_model(resolved_id, requirements))
        model = self._choice(LANGUAGE_MODEL, self._pick_model(model_options, quantization), files)
        vision_option = self._pick_vision(vision_encoder_options(requirements), vision_encoder, resolved_id)
        vision = self._choice(VISION_ENCODER, vision_option, files) if vision_option else None
        return resolved_id, revision, model, vision

    def _check_access(self, repo_id: str, revision: str | None, path: str) -> None:
        response = self.client.head(hf_hub_url(repo_id, path, revision=revision), follow_redirects=False)
        if response.status_code in (401, 403):
            raise self._gated(repo_id)

    @staticmethod
    def _gated(repo_id: str) -> ModelAccessError:
        return ModelAccessError(
            f"{repo_id} is gated. Accept its license at https://huggingface.co/{repo_id}, "
            "then make sure HF_TOKEN in .env is a token from that account."
        )

    @staticmethod
    def _not_a_text_model(repo_id: str, requirements: HfModelRequirements) -> str:
        found = [role.role for role in requirements.roles if role.present]
        if found:
            return f"{repo_id} isn't a text model. It has these parts: {', '.join(found)}."
        return f"{repo_id} couldn't be recognised as a text model."

    @staticmethod
    def _pick_model(options: list[HfRoleOption], wanted: str) -> HfRoleOption:
        if wanted.casefold() == AUTO:
            chosen = default_option(options)
            if chosen is None:
                raise ModelDownloadRequestError(
                    "None of this repo's quantizations look like they'd fit on this machine, so pick one "
                    f"yourself. Available: {', '.join(option.id for option in options)}"
                )
            return chosen
        try:
            return match_option(options, wanted)
        except OptionChoiceError as error:
            raise ModelDownloadRequestError(f"Quantization {error}") from error

    @staticmethod
    def _pick_vision(options: list[HfRoleOption], wanted: str, repo_id: str) -> HfRoleOption | None:
        folded = wanted.casefold()
        if folded == NONE:
            return None
        if folded == AUTO:
            return default_option(options) or (options[0] if options else None)
        if not options:
            raise ModelDownloadRequestError(f"{repo_id} has no vision encoder to download.")
        try:
            return match_option(options, wanted)
        except OptionChoiceError as error:
            raise ModelDownloadRequestError(f"Vision encoder {error}") from error

    @staticmethod
    def _choice(role: str, option: HfRoleOption, files: dict[str, _RepoFile]) -> _Choice:
        chosen: list[_RepoFile] = []
        # Only GGUF: it's all llama.cpp reads, and it keeps a repo's `.py` files
        # from landing in a folder that restarts the server when one appears.
        for path in option.files:
            if not path.lower().endswith(".gguf"):
                continue
            if not _is_safe_repo_path(path):
                raise ModelDownloadRequestError(f"Refusing to download a file with an unsafe path: {path!r}")
            if path not in files:
                raise ModelDownloadRequestError(f"{path} isn't in the repo any more. Please try again.")
            chosen.append(files[path])
        if not chosen:
            raise ModelDownloadRequestError(f"{option.id} has no GGUF files.")
        return _Choice(role, option, tuple(chosen))

    def _folder(self, repo_id: str) -> Path:
        return self.root / repo_folder_name(repo_id)

    def _check_space(self, folder: Path, choices: list[_Choice]) -> None:
        """Counts what's still to fetch, so a nearly finished download can resume
        on a drive that wouldn't fit the whole file again."""
        manifest = _read_manifest(folder) or {"files": {}}
        files = {file.path: file for choice in choices for file in choice.files}
        needed = 0
        for path, file in files.items():
            entry = manifest["files"].get(path)
            if not self._up_to_date(folder, file, entry):
                needed += max(file.size - self._usable_partial_bytes(folder, file, entry), 0)
        self._require_space(needed, self.root)

    @staticmethod
    def _require_space(needed: int, where: Path) -> None:
        if not needed:
            return
        free = _free_bytes(where)
        if free is not None and free < needed + SPACE_MARGIN_BYTES:
            raise NotEnoughSpaceError(
                f"Not enough free space on the drive holding {where}: this needs about "
                f"{needed / 1e9:.1f} GB and {free / 1e9:.1f} GB is free. "
                "Free some up, or set LOCALAI_MODELS_DIR to a bigger drive."
            )

    @staticmethod
    def _same_version(file: _RepoFile, entry: dict[str, Any] | None) -> bool:
        if not entry:
            return False
        return entry.get("sha256") == file.sha256 and entry.get("size") == file.size

    @classmethod
    def _up_to_date(cls, folder: Path, file: _RepoFile, entry: dict[str, Any] | None) -> bool:
        return cls._same_version(file, entry) and _is_complete(folder, file.path, entry)

    @classmethod
    def _usable_partial_bytes(cls, folder: Path, file: _RepoFile, entry: dict[str, Any] | None) -> int:
        """A partial of an older version of the file is worthless. With no record
        of its version, it's still worth trying: the checksum will catch it."""
        if entry and not cls._same_version(file, entry):
            return 0
        return _size_of(_partial_path(folder / file.path))

    # Image models

    def _plan_image(
        self, info: Any, repo_id: str, revision: str | None, requirements: HfModelRequirements, quantization: str
    ) -> _ImagePlan | None:
        """None unless the repo is a GGUF diffusion model. One the app has no
        recipe for is refused: without its VAE and text encoders it can't run."""
        role = diffusion_role(requirements)
        if role is None:
            return None
        recipe = recipe_for(requirements)
        if recipe is None:
            raise ModelDownloadRequestError(
                f"{repo_id} is an image model, but which VAE and text encoders it needs isn't known yet. "
                f"Image models that can be downloaded: {supported_models()}."
            )
        options = [option for option in role.options if option.format == "gguf"]
        option, note = self._pick_image_option(options, quantization)
        model = self._choice(DIFFUSION_MODEL, option, _gguf_files(info))
        return _ImagePlan(
            repo_id=repo_id,
            revision=revision,
            recipe=recipe,
            base_model=requirements.resolved_from,
            model=model,
            components=self._component_files(recipe),
            notes=(note,) if note else (),
        )

    def _pick_image_option(self, options: list[HfRoleOption], wanted: str) -> tuple[HfRoleOption, str | None]:
        """The one asked for, or for `auto` the biggest below 16 bits that fits
        the GPU's free memory with IMAGE_HEADROOM_BYTES to spare, or half the
        RAM without a GPU. Only the diffusion model is counted: it's what runs
        at every step, while stable-diffusion.cpp moves the text encoders and
        the VAE out of the way when they're done. With nothing that fits, the
        smallest, which then runs partly from RAM."""
        if wanted.casefold() != AUTO:
            try:
                return match_option(options, wanted), None
            except OptionChoiceError as error:
                raise ModelDownloadRequestError(f"Quantization {error}") from error
        lower = [option for option in options if (option.quantization or "").upper() not in HIGH_PRECISION]
        by_size = sorted(lower or options, key=lambda option: option.size_bytes or 0)
        budget = self._image_budget()
        limit = None
        if budget is not None:
            if budget.has_gpu and budget.vram_free_bytes:
                limit = budget.vram_free_bytes - IMAGE_HEADROOM_BYTES
            elif budget.ram_available_bytes:
                limit = budget.ram_available_bytes // 2
        if limit is None:
            return by_size[-1], "This machine's free memory couldn't be read, so the biggest quantization was chosen."
        fitting = [option for option in by_size if (option.size_bytes or 0) <= limit]
        if fitting:
            return fitting[-1], None
        smallest = by_size[0]
        return smallest, (
            f"Even the smallest quantization, {smallest.id} at {(smallest.size_bytes or 0) / 1e9:.1f} GB, is more than "
            f"the {max(limit, 0) / 1e9:.1f} GB free for it, so part of it will run from RAM, which is slower."
        )

    def _component_files(self, recipe: ImageRecipe) -> tuple[_ComponentFile, ...]:
        found: list[_ComponentFile] = []
        listings: dict[str, Any] = {}
        for component in recipe.components:
            if not _is_safe_repo_path(component.path):
                raise ModelDownloadRequestError(f"Refusing to download a file with an unsafe path: {component.path!r}")
            if component.repo_id not in listings:
                listings[component.repo_id] = self.hf.api.model_info(component.repo_id, files_metadata=True)
            info = listings[component.repo_id]
            sibling = next(
                (item for item in getattr(info, "siblings", None) or [] if item.rfilename == component.path), None
            )
            if sibling is None:
                raise ModelDownloadRequestError(
                    f"{component.repo_id} no longer has {component.path}, which {recipe.name} models need."
                )
            lfs = getattr(sibling, "lfs", None)
            file = _RepoFile(component.path, getattr(sibling, "size", None) or 0, getattr(lfs, "sha256", None))
            found.append(_ComponentFile(component, getattr(info, "sha", None), file))
        return tuple(found)

    def _image_folder(self, repo_id: str) -> Path:
        return self.image_root / repo_folder_name(repo_id)

    def _component_folder(self, repo_id: str) -> Path:
        return self.image_root / COMPONENTS_DIR / repo_folder_name(repo_id)

    def _image_targets(self, plan: _ImagePlan) -> list[tuple[str, str | None, Path, _RepoFile]]:
        """(repo, revision, folder, file) for each file the model needs."""
        folder = self._image_folder(plan.repo_id)
        targets = [(plan.repo_id, plan.revision, folder, file) for file in plan.model.files]
        targets.extend(
            (item.component.repo_id, item.revision, self._component_folder(item.component.repo_id), item.file)
            for item in plan.components
        )
        return targets

    def _check_image_space(self, plan: _ImagePlan) -> None:
        needed = 0
        for _, _, folder, file in self._image_targets(plan):
            entry = (_read_manifest(folder) or {"files": {}})["files"].get(file.path)
            if not self._up_to_date(folder, file, entry):
                needed += max(file.size - self._usable_partial_bytes(folder, file, entry), 0)
        self._require_space(needed, self.image_root)

    @staticmethod
    def _component_records(plan: _ImagePlan) -> list[dict[str, str]]:
        return [
            {"flag": item.component.flag, "repo_id": item.component.repo_id, "path": item.component.path}
            for item in plan.components
        ]

    def _start_image(self, plan: _ImagePlan) -> JobInfo:
        self._check_image_space(plan)

        def work(context: JobContext) -> dict[str, Any]:
            for note in plan.notes:
                context.note(note)
            return self._download_image(context, plan)

        return self.jobs.submit(
            "model_download",
            f"{plan.repo_id}:{plan.model.option.id}",
            work,
            details={
                "repo_id": plan.repo_id,
                "task": TEXT_TO_IMAGE_TASK,
                "revision": plan.revision,
                "quantization": plan.model.option.id,
                "vision_encoder": None,
                "image_family": plan.recipe.name,
                "components": self._component_records(plan),
                "size_bytes": plan.size_bytes,
            },
        )

    def _download_image(self, context: JobContext, plan: _ImagePlan) -> dict[str, Any]:
        # It may have sat in the queue while another download used the space up.
        self._check_image_space(plan)
        folder = self._image_folder(plan.repo_id)
        self._record_files(
            folder,
            plan.repo_id,
            TEXT_TO_IMAGE_TASK,
            plan.revision,
            [plan.model],
            extra={
                "image_family": plan.recipe.name,
                "base_model": plan.base_model,
                "components": self._component_records(plan),
            },
        )
        for item in plan.components:
            self._record_files(
                self._component_folder(item.component.repo_id),
                item.component.repo_id,
                COMPONENT_TASK,
                item.revision,
                [],
                files=[item.file],
            )

        targets = self._image_targets(plan)
        pending = [
            not _is_complete(folder_, file.path, (_read_manifest(folder_) or {"files": {}})["files"].get(file.path))
            for _, _, folder_, file in targets
        ]
        total = sum(file.size for _, _, _, file in targets)
        context.update(stage="downloading")
        context.begin_transfer(
            total,
            sum(
                _size_of(_partial_path(folder_ / file.path)) if waiting else file.size
                for (_, _, folder_, file), waiting in zip(targets, pending)
            ),
        )
        base_bytes = 0
        for (repo_id, revision, folder_, file), waiting in zip(targets, pending):
            if waiting:
                self._fetch(context, repo_id, revision, folder_, file, base_bytes)
            base_bytes += file.size

        context.update(stage=None, current_file=None)
        context.progress(total)
        return {
            "repo_id": plan.repo_id,
            "task": TEXT_TO_IMAGE_TASK,
            "directory": str(folder),
            "image_family": plan.recipe.name,
            "quantization": plan.model.option.id,
            "model_path": str(folder / plan.model.files[0].path),
            "components": [
                {**record, "file": str(self._component_folder(record["repo_id"]) / record["path"])}
                for record in self._component_records(plan)
            ],
            "already_downloaded": not any(pending),
        }

    def _prune_components(self) -> None:
        """Deletes the shared files no image model needs any more, nor any
        download that's waiting or running. Called with the lock held."""
        needed: set[tuple[str, str]] = set()
        if self.image_root.is_dir():
            for folder in self.image_root.iterdir():
                manifest = _read_manifest(folder) if folder.is_dir() else None
                for record in (manifest or {}).get("components") or []:
                    needed.add((record["repo_id"], record["path"]))
        for job in self.jobs.all_jobs():
            if job.status in ACTIVE_STATUSES:
                for record in job.details.get("components") or []:
                    needed.add((record["repo_id"], record["path"]))

        components = self.image_root / COMPONENTS_DIR
        if not components.is_dir():
            return
        for folder in components.iterdir():
            manifest = _read_manifest(folder) if folder.is_dir() else None
            if manifest is None:
                continue
            repo_id = manifest.get("repo_id")
            for path in list(manifest["files"]):
                if (repo_id, path) in needed:
                    continue
                target = folder / path
                target.unlink(missing_ok=True)
                _partial_path(target).unlink(missing_ok=True)
                manifest["files"].pop(path)
                parent = target.parent
                while parent != folder and parent.is_dir() and not any(parent.iterdir()):
                    parent.rmdir()
                    parent = parent.parent
            if manifest["files"]:
                _write_manifest(folder, manifest)
            else:
                shutil.rmtree(folder)

    # Starting a conversion

    def _plan_conversion(
        self, info: Any, repo_id: str, quantization: str, vision_encoder: str, context_size: int | None
    ) -> _ConversionPlan:
        resolved_id = getattr(info, "id", None) or repo_id
        revision = getattr(info, "sha", None)
        requirements = self.hf.get_model_requirements(resolved_id)
        weights, has_vision_weights = self._safetensors_weights(resolved_id, info, requirements)
        files = _source_files(resolved_id, info, weights)
        self._check_access(resolved_id, revision, weights.files[0])
        config = self._config(resolved_id, revision, info)
        architectures = text_architectures(config)
        if not architectures:
            raise ModelDownloadRequestError(
                f"{resolved_id} has no GGUF files, and its config.json doesn't say what model it is, "
                "so it can't be converted."
            )

        try:
            runtime = self.converter.runtimes.launchable()
        except (RuntimeNotFoundError, RuntimeConflictError) as error:
            raise ModelDownloadRequestError(
                f"{resolved_id} has no GGUF files, so it has to be converted, which needs a llama.cpp runtime: {error}"
            ) from error
        try:
            self.converter.check_path()
        except ConverterPathError as error:
            raise ModelDownloadRequestError(
                f"{resolved_id} has no GGUF files, so it has to be converted, but {error}"
            ) from error
        build = parse_build_name(runtime.id)
        tag = build.tag if build else runtime.id
        supported = self.converter.architectures(tag)
        architecture = _convertible_as(architectures, supported)
        if architecture is None:
            raise ModelDownloadRequestError(self._unconvertible(resolved_id, architectures, tag))

        encoder = vision_architecture(config) if has_vision_weights is not False else None
        vision_parameters = self._vision_parameters(resolved_id, revision) if encoder else None
        if vision_parameters == 0:
            encoder = None  # Its config declares one, but none of its weights are one.
        # The Hub's count includes the vision encoder, which the text model leaves out.
        parameters = _parameter_count(info) or (weights.size_bytes or 0) // 2
        if vision_parameters and vision_parameters < parameters:
            parameters -= vision_parameters
        vision, vision_note = self._plan_vision(resolved_id, tag, encoder, vision_parameters, vision_encoder)
        options = conversion_options(resolved_id, parameters)
        shape = shape_from_config(config)
        for option in options:
            option.shape = shape
        roles = [HfRequirementRole(role=LANGUAGE_MODEL, present=True, options=options)]
        if vision is not None:
            roles.append(HfRequirementRole(role=VISION_ENCODER, required=False, present=True, options=[vision]))
        annotate_fit(HfModelRequirements(model_id=resolved_id, roles=roles), self._budget(), context_size)
        target = self._pick_model(options, quantization)

        notes: list[str] = []
        if supported is None:
            notes.append(
                f"llama.cpp's converter for {tag} isn't set up yet, so it's set up first. "
                "That's needed once, and takes about 1 GB."
            )
        if vision_note:
            notes.append(vision_note)
        if quantization.casefold() != AUTO and target.fit == "too_large":
            notes.append(
                f"{target.id} is estimated not to fit in this machine's free memory, "
                "so it may not run. It's being converted anyway, as you chose it."
            )
        return _ConversionPlan(
            repo_id=resolved_id,
            revision=revision,
            architecture=architecture,
            architectures=tuple(architectures),
            parameters=parameters,
            files=files,
            target=target,
            runtime=runtime,
            tag=tag,
            notes=tuple(notes),
            vision=vision,
            vision_architecture=encoder,
            vision_parameters=vision_parameters or None,
            vision_chosen=vision_encoder.casefold() not in (AUTO, NONE),
        )

    @staticmethod
    def _safetensors_weights(
        repo_id: str, info: Any, requirements: HfModelRequirements
    ) -> tuple[HfRoleOption, bool | None]:
        """The weights to convert, and whether they include a vision encoder,
        which is None when that's unknown."""
        found = [
            (option, role.has_vision_weights)
            for role in requirements.roles
            if role.role.startswith(LANGUAGE_MODEL)
            for option in role.options
            if option.format == "safetensors"
        ]
        if not found and not any(role.present for role in requirements.roles):
            unrecognised = _converter_weights(info)
            if unrecognised is not None:
                return unrecognised, None
        if not found:
            formats = sorted({option.format for role in requirements.roles for option in role.options if option.format})
            known = f" It has {', '.join(formats)} weights, which aren't safe or can't be converted." if formats else ""
            raise ModelDownloadRequestError(
                f"{repo_id} has neither GGUF files to run nor safetensors weights to convert.{known}"
            )
        # The plain weights, rather than a variant such as an int8 copy.
        plain = [pair for pair in found if pair[0].variant is None and pair[0].quantization is None]
        return min(plain or found, key=lambda pair: pair[0].size_bytes or 0)

    def _config(self, repo_id: str, revision: str | None, info: Any) -> dict[str, Any]:
        """The repo's config.json, which is what the converter goes by. The Hub's
        summary of it leaves out a vision model's text and vision configs, so
        it's only used when there's no config.json to read."""
        response = self.client.get(hf_hub_url(repo_id, CONFIG_FILE, revision=revision), follow_redirects=True)
        if response.status_code in (401, 403):
            raise self._gated(repo_id)
        if response.status_code != 404 and not response.is_success:
            raise HubUnavailableError(f"Hugging Face answered {response.status_code} for {repo_id}'s {CONFIG_FILE}")
        try:
            config = response.json() if response.is_success else None
        except ValueError:
            config = None
        if isinstance(config, dict):
            return config
        summary = getattr(info, "config", None)
        return summary if isinstance(summary, dict) else {}

    def _vision_parameters(self, repo_id: str, revision: str | None) -> int | None:
        """How many of the weights are the vision encoder's, from the safetensors
        headers: 0 if none are, and None if the headers couldn't be read."""
        try:
            metadata = self.hf.api.get_safetensors_metadata(repo_id, revision=revision)
        except (
            HfHubHTTPError,
            NotASafetensorsRepoError,
            SafetensorsParsingError,
            OSError,
            ValueError,
            httpx.HTTPError,
        ) as error:
            logger.warning("Couldn't read the safetensors headers of %s: %s", repo_id, error)
            return None
        return sum(
            tensor.parameter_count
            for file in metadata.files_metadata.values()
            for name, tensor in file.tensors.items()
            if is_vision_key(name)
        )

    def _plan_vision(
        self, repo_id: str, tag: str, architecture: str | None, parameters: int | None, wanted: str
    ) -> tuple[HfRoleOption | None, str | None]:
        """The vision encoder to convert, if any, and a note when `auto` leaves
        one out. Until the converter is set up, whether it can is only known
        once it is."""
        folded = wanted.casefold()
        if folded == NONE:
            return None, None
        if architecture is None:
            if folded == AUTO:
                return None, None
            raise ModelDownloadRequestError(f"{repo_id} has no vision encoder to convert.")
        supported = self.converter.vision_architectures(tag)
        if supported is not None and architecture not in supported:
            reason = self._vision_unconvertible(architecture, tag)
            if folded == AUTO:
                return None, f"Converted as a text model: {reason}"
            raise ModelDownloadRequestError(f"{reason} Choose vision_encoder none to convert it as a text model.")
        options = vision_conversion_options(repo_id, parameters)
        if folded == AUTO:
            return next(option for option in options if option.id == VISION_DEFAULT), None
        try:
            return match_option(options, wanted), None
        except OptionChoiceError as error:
            raise ModelDownloadRequestError(f"Vision encoder {error}") from error

    @staticmethod
    def _unconvertible(repo_id: str, architectures: list[str] | tuple[str, ...], tag: str) -> str:
        # The last is the model's own name, which is the one people know it by.
        return (
            f"llama.cpp {tag} can't convert {architectures[-1]} models, so {repo_id} can't be converted. "
            "Look for a GGUF version of it on Hugging Face, or try a newer llama.cpp runtime."
        )

    @staticmethod
    def _vision_unconvertible(architecture: str, tag: str) -> str:
        return f"llama.cpp {tag} can't convert {architecture}'s vision encoder."

    def _start_conversion(self, plan: _ConversionPlan) -> JobInfo:
        self._check_conversion_space(plan)

        def work(context: JobContext) -> dict[str, Any]:
            for note in plan.notes:
                context.note(note)
            return self._convert(context, plan)

        return self.jobs.submit(
            "model_conversion",
            f"{plan.repo_id}:{plan.target.id}+{plan.vision.id if plan.vision else NONE}",
            work,
            details=self._conversion_details(plan),
        )

    def _conversion_details(self, plan: _ConversionPlan) -> dict[str, Any]:
        return {
            "repo_id": plan.repo_id,
            "task": TEXT_GENERATION_TASK,
            "revision": plan.revision,
            "quantization": plan.target.id,
            "vision_encoder": plan.vision.id if plan.vision else None,
            "size_bytes": plan.source_bytes,
            "conversion": {
                "source_format": "safetensors",
                "architecture": plan.architecture,
                "parameters": plan.parameters,
                "converter": plan.tag,
                "estimated_size_bytes": plan.target.size_bytes,
                "disk_needed_bytes": self._disk_needed(plan),
                "vision_encoder": (
                    {
                        "architecture": plan.vision_architecture,
                        "parameters": plan.vision_parameters,
                        "estimated_size_bytes": plan.vision.size_bytes,
                    }
                    if plan.vision
                    else None
                ),
            },
        }

    def _converted_already(self, plan: _ConversionPlan) -> tuple[bool, bool]:
        """Whether the text model is converted already, and the vision encoder
        if one's wanted."""
        folder = self._folder(plan.repo_id)
        manifest = _read_manifest(folder) or {"files": {}}

        def done(option: HfRoleOption) -> bool:
            return _is_complete(folder, option.files[0], manifest["files"].get(option.files[0]))

        return done(plan.target), plan.vision is None or done(plan.vision)

    def _disk_needed(self, plan: _ConversionPlan) -> int:
        """The most what's left to convert takes at once. A vision encoder is
        converted from the same download, and kept, so it adds to all of it."""
        text_done, vision_done = self._converted_already(plan)
        vision = 0 if vision_done else plan.vision_bytes
        if not text_done:
            return plan.text_disk_bytes + vision
        return 0 if vision_done else plan.source_bytes + vision

    def _check_conversion_space(self, plan: _ConversionPlan) -> None:
        """What's downloaded or converted already counts towards the peak."""
        folder = self._folder(plan.repo_id)
        needed = max(self._disk_needed(plan) - _tree_size(folder / SOURCE_DIR), 0)
        free = _free_bytes(self.root)
        if free is not None and free < needed + SPACE_MARGIN_BYTES:
            raise NotEnoughSpaceError(
                f"Not enough free space on the drive holding {self.root}: converting {plan.repo_id} to "
                f"{plan.target.id} needs about {needed / 1e9:.1f} GB at once, and {free / 1e9:.1f} GB is free. "
                "Free some up, or set LOCALAI_MODELS_DIR to a bigger drive."
            )

    # The background work

    def _download(
        self,
        context: JobContext,
        repo_id: str,
        revision: str | None,
        model: _Choice,
        vision: _Choice | None,
    ) -> dict[str, Any]:
        folder = self._folder(repo_id)
        choices = [model, vision] if vision else [model]
        # It may have sat in the queue while another download used the space up.
        self._check_space(folder, choices)
        self._record_choices(repo_id, revision, choices)

        files = list({file.path: file for choice in choices for file in choice.files}.values())
        total = sum(file.size for file in files)
        manifest = _read_manifest(folder) or {"files": {}}
        pending = [file for file in files if not _is_complete(folder, file.path, manifest["files"].get(file.path))]
        pending_paths = {file.path for file in pending}
        context.update(stage="downloading")
        context.begin_transfer(
            total,
            sum(
                _size_of(_partial_path(folder / file.path)) if file.path in pending_paths else file.size
                for file in files
            ),
        )

        base_bytes = 0
        for file in files:
            if file.path in pending_paths:
                self._fetch(context, repo_id, revision, folder, file, base_bytes)
            base_bytes += file.size

        context.update(stage=None, current_file=None)
        context.progress(total)
        return {
            "repo_id": repo_id,
            "task": TEXT_GENERATION_TASK,
            "directory": str(folder),
            "quantization": model.option.id,
            "model_path": str(folder / model.files[0].path),
            "vision_encoder": vision.option.id if vision else None,
            "vision_encoder_path": str(folder / vision.files[0].path) if vision else None,
            "already_downloaded": not pending,
        }

    def _record_choices(self, repo_id: str, revision: str | None, choices: list[_Choice]) -> None:
        """Written before any data arrives, so an unfinished download shows up in
        the library and can be deleted from there."""
        self._record_files(self._folder(repo_id), repo_id, TEXT_GENERATION_TASK, revision, choices)

    def _record_files(
        self,
        folder: Path,
        repo_id: str,
        task: str,
        revision: str | None,
        choices: list[_Choice],
        files: list[_RepoFile] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Records options and the files they need, plus `files` that belong to
        no option (an image model's shared components), and `extra` fields."""
        with self._lock:
            manifest = _read_manifest(folder) or {"repo_id": repo_id, "task": task, "options": [], "files": {}}
            for choice in choices:
                self._record_option(manifest, choice)
            manifest.update(extra or {})
            for file in [*(file for choice in choices for file in choice.files), *(files or [])]:
                entry = manifest["files"].get(file.path)
                if entry and not self._same_version(file, entry):
                    # The repo changed. Any partial is of the old version, but a
                    # finished file stays usable until its replacement is verified.
                    _partial_path(folder / file.path).unlink(missing_ok=True)
                    entry = None
                manifest["files"][file.path] = {
                    "size": file.size,
                    "sha256": file.sha256,
                    "revision": entry["revision"] if entry and entry.get("verified") else revision,
                    "verified": bool(entry and entry.get("verified")),
                }
            _write_manifest(folder, manifest)

    @staticmethod
    def _record_option(manifest: dict[str, Any], choice: _Choice) -> None:
        _upsert_option(
            manifest,
            {
                "role": choice.role,
                "id": choice.option.id,
                "label": choice.option.label,
                "quantization": choice.option.quantization,
                "variant": choice.option.variant,
                "files": [file.path for file in choice.files],
                "shards": len(choice.files),
                "size_bytes": choice.size_bytes,
            },
        )

    def _fetch(
        self,
        context: JobContext,
        repo_id: str,
        revision: str | None,
        folder: Path,
        file: _RepoFile,
        base_bytes: int,
    ) -> None:
        final = folder / file.path
        partial = _partial_path(final)
        url = hf_hub_url(repo_id, file.path, revision=revision)
        context.update(stage="downloading", current_file=file.path)

        fruitless_attempts = 0
        noted_a_drop = False
        while True:
            before = _size_of(partial)
            try:
                download_file(
                    self.client,
                    url,
                    partial,
                    context,
                    sha256=file.sha256,
                    base_bytes=base_bytes,
                    size=file.size or None,
                )
                break
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if status in (401, 403):
                    raise ModelDownloadError(
                        f"Hugging Face refused access to {file.path} ({status}). If the repo is gated, accept its "
                        f"license at https://huggingface.co/{repo_id} and check HF_TOKEN in .env."
                    ) from error
                if status not in RETRYABLE_STATUSES and status < 500:
                    raise ModelDownloadError(
                        f"Hugging Face answered {status} for {file.path}. The repo may have changed; try again."
                    ) from error
                failure: Exception = error
            except httpx.TransportError as error:
                failure = error

            fruitless_attempts = 0 if _size_of(partial) > before else fruitless_attempts + 1
            if fruitless_attempts >= MAX_ATTEMPTS_WITHOUT_PROGRESS:
                raise ModelDownloadError(
                    f"Gave up on {file.path} after {fruitless_attempts} tries in a row with no new data "
                    f"({failure}). What's downloaded so far is kept, so starting it again will resume."
                ) from failure
            if not noted_a_drop:
                context.note(f"The connection dropped during {file.path}; resuming automatically.")
                noted_a_drop = True
            context.wait(RETRY_DELAY_SECONDS * max(fruitless_attempts, 1))

        with self._lock:
            os.replace(partial, final)
            manifest = _read_manifest(folder)
            if manifest is not None and file.path in manifest["files"]:
                manifest["files"][file.path].update(verified=True, revision=revision)
                _write_manifest(folder, manifest)

    def _convert(self, context: JobContext, plan: _ConversionPlan) -> dict[str, Any]:
        folder = self._folder(plan.repo_id)
        source = folder / SOURCE_DIR
        text_done, vision_done = self._converted_already(plan)
        if text_done and vision_done:
            return self._conversion_result(plan, already_converted=True)

        if self.converter.architectures(plan.tag) is None:
            self.converter.ensure_installed(context, plan.tag)
            plan = self._check_new_converter(context, plan, text_done)
            vision_done = vision_done or plan.vision is None
            if text_done and vision_done:
                return self._conversion_result(plan, already_converted=True)
        # It may have sat in the queue while another download used the space up.
        self._check_conversion_space(plan)
        if not text_done:
            self._record_conversion(plan)

        final = folder / plan.target.files[0]
        intermediate = source / gguf_name(plan.repo_id, INTERMEDIATE)
        convert_text = not text_done and (
            plan.direct or not intermediate.is_file() or _source_revision(source) != plan.revision
        )
        if convert_text or not vision_done:
            self._download_source(context, plan, source)
            command = self.converter.command(plan.tag)
            if convert_text:
                context.update(stage="converting", current_file=None)
                converted = final if plan.direct else intermediate
                partial = _partial_path(converted)
                convert(context, command, source, partial, plan.target.id if plan.direct else INTERMEDIATE)
                os.replace(partial, converted)
            if plan.vision is not None and not vision_done:
                plan = self._convert_vision(context, plan, plan.vision, command, source)
            # The BF16 is all that quantizing needs. Kept if quantizing fails, so
            # trying again starts from it.
            for file in plan.files:
                (source / file.path).unlink(missing_ok=True)
        if not text_done:
            if not plan.direct:
                context.update(stage="quantizing", current_file=None)
                partial = _partial_path(final)
                quantize(context, plan.runtime, intermediate, partial, plan.target.id)
                os.replace(partial, final)
            context.update(stage="finalizing", current_file=None)
            self._save_converted(plan, LANGUAGE_MODEL, plan.target, final)
        shutil.rmtree(source, ignore_errors=True)
        return self._conversion_result(plan, already_converted=False)

    def _check_new_converter(self, context: JobContext, plan: _ConversionPlan, text_done: bool) -> _ConversionPlan:
        """What a converter can convert is only known once it's set up. A vision
        encoder left to `auto` that it can't convert is done without."""
        architecture = _convertible_as(plan.architectures, self.converter.architectures(plan.tag) or [])
        if architecture is None and not text_done:
            raise ModelDownloadError(self._unconvertible(plan.repo_id, plan.architectures, plan.tag))
        if architecture is not None:
            plan = replace(plan, architecture=architecture)
        supported = self.converter.vision_architectures(plan.tag) or []
        if plan.vision is not None and plan.vision_architecture not in supported:
            reason = self._vision_unconvertible(plan.vision_architecture or "its", plan.tag)
            if plan.vision_chosen:
                raise ModelDownloadError(reason)
            context.note(f"Converted as a text model: {reason}")
            plan = replace(plan, vision=None)
        context.update(details=self._conversion_details(plan))
        return plan

    def _convert_vision(
        self,
        context: JobContext,
        plan: _ConversionPlan,
        vision: HfRoleOption,
        command: ConverterCommand,
        source: Path,
    ) -> _ConversionPlan:
        """Converts the vision encoder from the same download as the text model.
        One left to `auto` that fails is done without, as one the converter
        doesn't know is, rather than failing the text model with it."""
        final = self._folder(plan.repo_id) / vision.files[0]
        # In the download's folder until it's done, so what a failure leaves goes with that.
        partial = _partial_path(source / final.name)
        context.update(stage="converting_vision_encoder", current_file=None)
        try:
            convert(context, command, source, partial, vision.id, vision=True)
        except ConversionError as error:
            partial.unlink(missing_ok=True)
            if plan.vision_chosen:
                raise
            context.note(f"Converted as a text model: its vision encoder couldn't be converted. {error}")
            plan = replace(plan, vision=None)
            context.update(details=self._conversion_details(plan))
            return plan
        os.replace(partial, final)
        self._save_converted(plan, VISION_ENCODER, vision, final)
        return plan

    def _download_source(self, context: JobContext, plan: _ConversionPlan, source: Path) -> None:
        """Into `source`, resuming what an earlier try left, unless that was of
        another version of the repo."""
        if _source_revision(source) != plan.revision:
            shutil.rmtree(source, ignore_errors=True)
        source.mkdir(parents=True, exist_ok=True)
        (source / SOURCE_RECORD).write_text(json.dumps({"revision": plan.revision}), encoding="utf-8")

        pending = {file.path for file in plan.files if _size_of(source / file.path) != file.size}
        context.update(stage="downloading")
        context.begin_transfer(
            plan.source_bytes,
            sum(
                _size_of(_partial_path(source / file.path)) if file.path in pending else file.size
                for file in plan.files
            ),
        )
        base_bytes = 0
        for file in plan.files:
            if file.path in pending:
                self._fetch(context, plan.repo_id, plan.revision, source, file, base_bytes)
            base_bytes += file.size
        context.update(current_file=None)
        context.progress(plan.source_bytes)

    def _record_conversion(self, plan: _ConversionPlan) -> None:
        """Written before anything is downloaded, so an unfinished conversion
        shows up in the library and can be deleted from there. A vision encoder
        is only recorded once it's converted: what an unfinished one leaves is
        in the download's folder, which goes with the text model's record."""
        folder = self._folder(plan.repo_id)
        name = plan.target.files[0]
        with self._lock:
            manifest = _read_manifest(folder) or {
                "repo_id": plan.repo_id,
                "task": TEXT_GENERATION_TASK,
                "options": [],
                "files": {},
            }
            _upsert_option(manifest, self._converted_record(plan, LANGUAGE_MODEL, plan.target, plan.target.size_bytes))
            entry = manifest["files"].get(name)
            if not (entry and entry.get("verified")):
                manifest["files"][name] = {"size": None, "sha256": None, "revision": plan.revision, "verified": False}
            _write_manifest(folder, manifest)

    def _save_converted(self, plan: _ConversionPlan, role: str, option: HfRoleOption, final: Path) -> None:
        """Records a converted file as finished, at its real size."""
        folder = self._folder(plan.repo_id)
        size = _size_of(final)
        with self._lock:
            manifest = _read_manifest(folder)
            if manifest is None:
                raise ModelDownloadError(f"{plan.repo_id}'s record of its files went missing while it was converted")
            manifest["files"][final.name] = {"size": size, "sha256": None, "revision": plan.revision, "verified": True}
            _upsert_option(manifest, self._converted_record(plan, role, option, size))
            _write_manifest(folder, manifest)

    @staticmethod
    def _converted_record(plan: _ConversionPlan, role: str, option: HfRoleOption, size: int | None) -> dict[str, Any]:
        return {
            "role": role,
            "id": option.id,
            "label": option.label,
            "quantization": option.quantization,
            "variant": None,
            "files": [option.files[0]],
            "shards": 1,
            "size_bytes": size,
            "converted": {"from_revision": plan.revision, "converter": plan.tag},
        }

    def _conversion_result(self, plan: _ConversionPlan, already_converted: bool) -> dict[str, Any]:
        folder = self._folder(plan.repo_id)
        final = folder / plan.target.files[0]
        return {
            "repo_id": plan.repo_id,
            "task": TEXT_GENERATION_TASK,
            "directory": str(folder),
            "quantization": plan.target.id,
            "model_path": str(final),
            "vision_encoder": plan.vision.id if plan.vision else None,
            "vision_encoder_path": str(folder / plan.vision.files[0]) if plan.vision else None,
            "already_downloaded": already_converted,
            "converted_with": plan.tag,
            "size_bytes": _size_of(final),
        }

    # What's on disk

    def library(self) -> ModelLibrary:
        models: list[LocalModel] = []
        for folder in sorted(self._model_folders(), key=lambda path: path.name.casefold()):
            manifest = _read_manifest(folder)
            if manifest is not None:
                models.append(self._local_model(folder, manifest))
        return ModelLibrary(
            models_dir=str(self.root),
            free_bytes=_free_bytes(self.root),
            size_on_disk_bytes=sum(model.size_on_disk_bytes for model in models) + self._components_on_disk(),
            models=models,
        )

    def _model_folders(self) -> list[Path]:
        """Every model's folder, text and image."""
        return [
            folder
            for root in (self.root, self.image_root)
            if root.is_dir()
            for folder in root.iterdir()
            if folder.is_dir() and folder.name != COMPONENTS_DIR
        ]

    def _components_on_disk(self) -> int:
        components = self.image_root / COMPONENTS_DIR
        if not components.is_dir():
            return 0
        total = 0
        for folder in components.iterdir():
            manifest = _read_manifest(folder) if folder.is_dir() else None
            for path in (manifest or {}).get("files") or {}:
                total += _size_of(folder / path) + _size_of(_partial_path(folder / path))
        return total

    def _local_component(self, record: dict[str, Any]) -> LocalComponent:
        folder = self._component_folder(record["repo_id"])
        entry = ((_read_manifest(folder) or {}).get("files") or {}).get(record["path"])
        complete = _is_complete(folder, record["path"], entry)
        size = (entry or {}).get("size") or 0
        return LocalComponent(
            flag=record["flag"],
            repo_id=record["repo_id"],
            file=record["path"],
            status="complete" if complete else "incomplete",
            path=str(folder / record["path"]),
            size_bytes=size,
            bytes_on_disk=size if complete else _size_of(_partial_path(folder / record["path"])),
        )

    def _local_model(self, folder: Path, manifest: dict[str, Any]) -> LocalModel:
        size_on_disk = sum(
            _size_of(folder / path) + _size_of(_partial_path(folder / path)) for path in manifest["files"]
        ) + _tree_size(folder / SOURCE_DIR)
        options = sorted(
            (self._local_option(folder, manifest, record) for record in manifest["options"]),
            key=lambda option: (option[1].size_bytes, option[1].id),
        )
        return LocalModel(
            repo_id=manifest.get("repo_id") or folder.name.replace("--", "/", 1),
            task=manifest.get("task") or TEXT_GENERATION_TASK,
            directory=str(folder),
            size_on_disk_bytes=size_on_disk,
            quantizations=[option for role, option in options if role in (LANGUAGE_MODEL, DIFFUSION_MODEL)],
            vision_encoders=[option for role, option in options if role == VISION_ENCODER],
            image_family=manifest.get("image_family"),
            base_model=manifest.get("base_model"),
            components=[self._local_component(record) for record in manifest.get("components") or []],
        )

    @staticmethod
    def _local_option(
        folder: Path, manifest: dict[str, Any], record: dict[str, Any]
    ) -> tuple[str | None, LocalModelOption]:
        files = record.get("files") or []
        on_disk = 0
        complete = bool(files)
        for path in files:
            entry = manifest["files"].get(path)
            if _is_complete(folder, path, entry):
                on_disk += entry["size"]
            else:
                complete = False
                on_disk += _size_of(_partial_path(folder / path))
        return record.get("role"), LocalModelOption(
            id=record["id"],
            label=record.get("label") or record["id"],
            quantization=record.get("quantization"),
            variant=record.get("variant"),
            status="complete" if complete else "incomplete",
            path=str(folder / files[0]) if files else str(folder),
            files=files,
            shards=record.get("shards") or len(files),
            size_bytes=record.get("size_bytes") or 0,
            bytes_on_disk=on_disk,
            converted=bool(record.get("converted")),
        )

    # Choosing what to run

    def local_selection(self, repo_id: str, quantization: str = AUTO, vision_encoder: str = AUTO) -> LocalSelection:
        """The downloaded files to run, which have to be complete. `auto` means
        the only quantization downloaded, and a vision encoder if there is one."""
        model = self._find_local(repo_id)
        if model is None:
            raise LocalModelNotFoundError(f"{repo_id} isn't in the library. Download it with POST /downloads first.")
        if model.task != TEXT_GENERATION_TASK:
            raise LocalModelChoiceError(f"{model.repo_id} is an image model, which llama.cpp can't run.")
        downloading = self._downloading_options(model.repo_id)
        chosen = self._pick_local_model(model, quantization)
        self._check_runnable(model.repo_id, chosen, downloading)
        vision = self._pick_local_vision(model, vision_encoder)
        if vision is not None:
            self._check_runnable(model.repo_id, vision, downloading)
        return LocalSelection(repo_id=model.repo_id, model=chosen, vision=vision)

    def local_image_selection(self, repo_id: str | None = None, quantization: str = AUTO) -> LocalImageSelection:
        """The downloaded image model to run, which has to be complete along
        with its components. Without a repo, the only one there is."""
        if repo_id is None:
            images = [model for model in self.library().models if model.task == TEXT_TO_IMAGE_TASK]
            if not images:
                raise LocalModelNotFoundError("No image model is in the library. Download one with POST /downloads first.")
            if len(images) > 1:
                names = ", ".join(model.repo_id for model in images)
                raise LocalModelChoiceError(f"Several image models are downloaded: {names}. Send one of them as `model`.")
            model = images[0]
        else:
            found = self._find_local(repo_id)
            if found is None:
                raise LocalModelNotFoundError(f"{repo_id} isn't in the library. Download it with POST /downloads first.")
            model = found
        if model.task != TEXT_TO_IMAGE_TASK or model.image_family is None:
            raise LocalModelChoiceError(f"{model.repo_id} isn't an image model.")
        chosen = self._pick_local_model(model, quantization)
        self._check_runnable(model.repo_id, chosen, self._downloading_options(model.repo_id))
        missing = [component.file for component in model.components if component.status != "complete"]
        if missing:
            raise LocalModelBusyError(
                f"{model.repo_id} is missing {', '.join(missing)}. Start its download again to finish it."
            )
        return LocalImageSelection(model.repo_id, model.image_family, model.base_model, chosen, tuple(model.components))

    def _existing_folder(self, repo_id: str) -> Path | None:
        """The repo's folder, matched however it's capitalised, as it is on
        Hugging Face. Windows ignores case anyway; Linux doesn't."""
        wanted = repo_folder_name(repo_id).casefold()
        return next((folder for folder in self._model_folders() if folder.name.casefold() == wanted), None)

    def _find_local(self, repo_id: str) -> LocalModel | None:
        folder = self._existing_folder(repo_id)
        manifest = _read_manifest(folder) if folder else None
        return self._local_model(folder, manifest) if folder and manifest is not None else None

    def _downloading_options(self, repo_id: str) -> set[str | None]:
        return {
            option
            for job in self.jobs.all_jobs()
            if job.status in ACTIVE_STATUSES and job.details.get("repo_id", "").casefold() == repo_id.casefold()
            for option in (job.details.get("quantization"), job.details.get("vision_encoder"))
        }

    @staticmethod
    def _match_local(options: list[LocalModelOption], wanted: str, what: str) -> LocalModelOption:
        candidates = [
            HfRoleOption(id=option.id, label=option.label, quantization=option.quantization) for option in options
        ]
        try:
            matched = match_option(candidates, wanted)
        except OptionChoiceError as error:
            raise LocalModelChoiceError(f"{what} {error}") from error
        return next(option for option in options if option.id == matched.id)

    def _pick_local_model(self, model: LocalModel, wanted: str) -> LocalModelOption:
        if wanted.casefold() != AUTO:
            return self._match_local(model.quantizations, wanted, "Quantization")
        complete = [option for option in model.quantizations if option.status == "complete"]
        if len(complete) == 1:
            return complete[0]
        if complete:
            raise LocalModelChoiceError(
                f"{model.repo_id} has several quantizations downloaded, so pick one: "
                f"{', '.join(option.id for option in complete)}"
            )
        if len(model.quantizations) == 1:
            return model.quantizations[0]  # Unfinished, which `_check_runnable` explains.
        raise LocalModelChoiceError(
            f"{model.repo_id} has no quantization fully downloaded. Finish one with POST /downloads, "
            f"or pick one: {', '.join(option.id for option in model.quantizations) or 'none'}"
        )

    def _pick_local_vision(self, model: LocalModel, wanted: str) -> LocalModelOption | None:
        folded = wanted.casefold()
        if folded == NONE:
            return None
        if folded != AUTO:
            if not model.vision_encoders:
                raise LocalModelChoiceError(f"{model.repo_id} has no vision encoder downloaded.")
            return self._match_local(model.vision_encoders, wanted, "Vision encoder")
        # Without one finished, it runs as text only rather than not at all.
        complete = [option for option in model.vision_encoders if option.status == "complete"]
        for preferred in ("F16", "BF16"):
            match = next((option for option in complete if option.quantization == preferred), None)
            if match is not None:
                return match
        return complete[0] if complete else None

    @staticmethod
    def _check_runnable(repo_id: str, option: LocalModelOption, downloading: set[str | None]) -> None:
        if option.id in downloading:
            raise LocalModelBusyError(f"{repo_id} {option.id} is still downloading.")
        if option.status != "complete":
            raise LocalModelBusyError(
                f"{repo_id} {option.id} is only partly downloaded "
                f"({option.bytes_on_disk / 1e9:.1f} of {option.size_bytes / 1e9:.1f} GB). "
                "Start its download again to finish it."
            )

    def delete(self, repo_id: str, quantization: str | None = None, vision_encoder: str | None = None) -> None:
        """Removes a repo's files, or only the options named, along with anything
        half downloaded. A running or queued download of the repo blocks this."""
        with self._lock:
            folder = self._existing_folder(repo_id)
            if folder is None:
                raise LocalModelNotFoundError(f"{repo_id} isn't in the library")
            if any(
                job.status in ACTIVE_STATUSES and job.details.get("repo_id", "").casefold() == repo_id.casefold()
                for job in self.jobs.all_jobs()
            ):
                raise LocalModelBusyError(f"{repo_id} is downloading. Cancel that first.")
            whole = quantization is None and vision_encoder is None
            manifest, doomed = (
                (None, []) if whole else self._doomed_options(folder, repo_id, quantization, vision_encoder)
            )
            # Every doomed record was picked by its role.
            options = None if whole else {(record["role"], record["id"]) for record in doomed}
            for check in self._busy_checks:
                reason = check(repo_id, options)
                if reason:
                    raise LocalModelBusyError(reason)
            try:
                if manifest is None:
                    shutil.rmtree(folder)
                else:
                    self._delete_options(folder, manifest, doomed)
                if folder.parent == self.image_root:
                    self._prune_components()
            except PermissionError as error:
                raise LocalModelBusyError(f"Something has {repo_id}'s files open: {error}") from error

    @staticmethod
    def _doomed_options(
        folder: Path, repo_id: str, quantization: str | None, vision_encoder: str | None
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The manifest, and the records of the options named."""
        manifest = _read_manifest(folder)
        if manifest is None:
            raise LocalModelNotFoundError(f"{repo_id} has no readable record of its options")

        doomed: list[dict[str, Any]] = []
        model_role = DIFFUSION_MODEL if manifest.get("task") == TEXT_TO_IMAGE_TASK else LANGUAGE_MODEL
        for role, wanted in ((model_role, quantization), (VISION_ENCODER, vision_encoder)):
            if wanted is None:
                continue
            records = [record for record in manifest["options"] if record.get("role") == role]
            options = [
                HfRoleOption(id=record["id"], label=record["id"], quantization=record.get("quantization"))
                for record in records
            ]
            try:
                matched = match_option(options, wanted)
            except OptionChoiceError as error:
                raise LocalModelNotFoundError(f"{repo_id}: {error}") from error
            doomed.append(next(record for record in records if record["id"] == matched.id))
        return manifest, doomed

    @staticmethod
    def _delete_options(folder: Path, manifest: dict[str, Any], doomed: list[dict[str, Any]]) -> None:
        manifest["options"] = [record for record in manifest["options"] if record not in doomed]
        if any(record.get("converted") and record.get("role") == LANGUAGE_MODEL for record in doomed) or not any(
            record.get("converted") for record in manifest["options"]
        ):
            # What an unfinished conversion left, which is the text model's. Nothing's
            # converting: that blocks deleting.
            shutil.rmtree(folder / SOURCE_DIR, ignore_errors=True)
        if not manifest["options"]:
            shutil.rmtree(folder)
            return

        still_needed = {path for record in manifest["options"] for path in record.get("files") or []}
        for record in doomed:
            for path in record.get("files") or []:
                if path in still_needed:
                    continue
                target = folder / path
                target.unlink(missing_ok=True)
                _partial_path(target).unlink(missing_ok=True)
                manifest["files"].pop(path, None)
                # A split model can have a folder of its own (`BF16/...`).
                parent = target.parent
                while parent != folder and not any(parent.iterdir()):
                    parent.rmdir()
                    parent = parent.parent
        _write_manifest(folder, manifest)


model_download_service = ModelDownloadService()
