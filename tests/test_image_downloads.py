"""Image models from POST /downloads: the diffusion model's GGUF, and the VAE and
text encoders stable-diffusion.cpp needs with it, which models share. Repo and
file names are real, from leejet/FLUX.1-schnell-gguf and the repos its
recipe takes components from."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import services.model_downloads as downloads_module
from models.hf_model import HfModelRequirements, HfRequirementRole
from models.jobs import JobInfo
from services.image_recipes import RECIPES, recipe_for, sampling_defaults
from services.model_downloads import (
    COMPONENTS_DIR,
    LocalModelBusyError,
    LocalModelChoiceError,
    LocalModelNotFoundError,
    ModelDownloadRequestError,
    ModelDownloadService,
)
from services.model_options import MemoryBudget, attach_options

from .test_model_downloads import FakeHub, content, sha256_of

SCHNELL = "leejet/FLUX.1-schnell-gguf"
DEV = "city96/FLUX.1-dev-gguf"
VAE = "split_files/vae/ae.safetensors"
CLIP_L = "clip_l.safetensors"
T5XXL = "t5xxl_fp16.safetensors"


class FakeImageHf:
    """Each repo's listing, and requirements as the real service gives them for
    a FLUX.1 GGUF repo: a transformer role whose options are its GGUFs."""

    token = "hf_test"

    def __init__(self, hub: FakeHub) -> None:
        self.hub = hub
        self.api = self
        self.repos: dict[str, list[str]] = {
            SCHNELL: ["flux1-schnell-Q4_0.gguf", "flux1-schnell-Q8_0.gguf", "flux1-schnell-F16.gguf"],
            DEV: ["flux1-dev-Q4_0.gguf"],
            "Comfy-Org/z_image_turbo": [VAE],
            "comfyanonymous/flux_text_encoders": [CLIP_L, T5XXL],
        }
        self.pipeline_class: str | None = "FluxPipeline"

    def model_info(self, repo_id: str, files_metadata: bool = False) -> SimpleNamespace:
        assert files_metadata
        return SimpleNamespace(
            id=repo_id,
            sha="c0ffee",
            siblings=[
                SimpleNamespace(rfilename=name, size=len(self.hub.files[name]), lfs=SimpleNamespace(sha256=sha256_of(self.hub.files[name])))
                for name in self.repos[repo_id]
                if name in self.hub.files
            ],
        )

    def get_model_requirements(self, repo_id: str) -> HfModelRequirements:
        ggufs = [name for name in self.repos[repo_id] if name.endswith(".gguf")]
        requirements = HfModelRequirements(
            model_id=repo_id,
            pipeline_class=self.pipeline_class,
            resolved_from="black-forest-labs/FLUX.1-schnell",
            roles=[
                HfRequirementRole(role="transformer", architecture="FluxTransformer2DModel", present=True, files=ggufs),
                HfRequirementRole(role="vae", architecture="AutoencoderKL", present=False),
            ],
        )
        attach_options(requirements, {name: len(self.hub.files[name]) for name in ggufs})
        return requirements


@pytest.fixture
def hub() -> FakeHub:
    fake = FakeHub()
    fake.files = {
        "flux1-schnell-Q4_0.gguf": content("q4", 4000),
        "flux1-schnell-Q8_0.gguf": content("q8", 8000),
        "flux1-schnell-F16.gguf": content("f16", 16000),
        "flux1-dev-Q4_0.gguf": content("dev", 4000),
        VAE: content("vae", 300),
        CLIP_L: content("clip", 200),
        T5XXL: content("t5", 900),
    }
    return fake


@pytest.fixture
def hf(hub: FakeHub) -> FakeImageHf:
    return FakeImageHf(hub)


@pytest.fixture
def budget() -> dict[str, MemoryBudget | None]:
    return {"value": MemoryBudget(has_gpu=True, vram_free_bytes=10_000, ram_available_bytes=100_000)}


@pytest.fixture(autouse=True)
def no_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    # The files here are a few KB, so the real 2 GiB would leave nothing.
    monkeypatch.setattr(downloads_module, "IMAGE_HEADROOM_BYTES", 0)
    monkeypatch.setattr(downloads_module, "RETRY_DELAY_SECONDS", 0)


@pytest.fixture
def service(tmp_path: Path, hub: FakeHub, hf: FakeImageHf, budget: dict) -> ModelDownloadService:
    return ModelDownloadService(
        hf=hf,  # type: ignore[arg-type]
        client=httpx.Client(transport=httpx.MockTransport(hub)),
        root=tmp_path / "model-files" / "text-generation",
        image_budget=lambda: budget["value"],
    )


def wait_for(service: ModelDownloadService, job: JobInfo, timeout: float = 10) -> JobInfo:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = service.jobs.get(job.id)
        assert current is not None
        if current.status not in ("queued", "running"):
            return current
        time.sleep(0.01)
    raise AssertionError(f"job didn't finish: {service.jobs.get(job.id)}")


def downloaded(hub: FakeHub) -> list[str]:
    return sorted({file for file, _ in hub.gets})


def test_a_flux_model_comes_with_its_vae_and_text_encoders(service: ModelDownloadService, hub: FakeHub) -> None:
    job = wait_for(service, service.start(SCHNELL))
    assert job.status == "completed", job.error
    # The biggest under 16 bits that fits the 10,000 bytes free.
    assert job.result["quantization"] == "Q8_0"
    assert job.details["task"] == "text-to-image"
    assert job.details["size_bytes"] == 8000 + 300 + 200 + 900
    assert downloaded(hub) == sorted([CLIP_L, "flux1-schnell-Q8_0.gguf", VAE, T5XXL])

    image_root = service.image_root
    assert image_root == service.root.parent / "text-to-image"
    assert (image_root / "leejet--FLUX.1-schnell-gguf" / "flux1-schnell-Q8_0.gguf").is_file()
    assert (image_root / COMPONENTS_DIR / "Comfy-Org--z_image_turbo" / VAE).is_file()
    assert {(item["flag"], Path(item["file"]).name) for item in job.result["components"]} == {
        ("vae", "ae.safetensors"),
        ("clip_l", CLIP_L),
        ("t5xxl", T5XXL),
    }

    library = service.library()
    (model,) = library.models
    assert (model.repo_id, model.task, model.image_family) == (SCHNELL, "text-to-image", "FLUX.1")
    assert [(option.id, option.status) for option in model.quantizations] == [("Q8_0", "complete")]
    assert all(component.status == "complete" for component in model.components)
    assert model.size_on_disk_bytes == 8000
    assert library.size_on_disk_bytes == 8000 + 300 + 200 + 900


def test_a_second_model_reuses_the_shared_components(service: ModelDownloadService, hub: FakeHub) -> None:
    assert wait_for(service, service.start(SCHNELL, quantization="Q4_0")).status == "completed"
    hub.gets.clear()
    job = wait_for(service, service.start(DEV))
    assert job.status == "completed", job.error
    assert downloaded(hub) == ["flux1-dev-Q4_0.gguf"]
    assert service.library().size_on_disk_bytes == 4000 + 4000 + 300 + 200 + 900


def test_16_bit_is_only_downloaded_when_asked_for(service: ModelDownloadService) -> None:
    job = wait_for(service, service.start(SCHNELL, quantization="F16"))
    assert job.result["quantization"] == "F16"


def test_with_nothing_that_fits_the_smallest_is_taken_with_a_note(
    service: ModelDownloadService, budget: dict
) -> None:
    budget["value"] = MemoryBudget(has_gpu=True, vram_free_bytes=1000, ram_available_bytes=100_000)
    job = wait_for(service, service.start(SCHNELL))
    assert job.result["quantization"] == "Q4_0"
    assert any("part of it will run from RAM" in note for note in job.notes)


def test_without_a_gpu_half_the_ram_is_the_limit(service: ModelDownloadService, budget: dict) -> None:
    budget["value"] = MemoryBudget(has_gpu=False, vram_free_bytes=None, ram_available_bytes=10_000)
    assert wait_for(service, service.start(SCHNELL)).result["quantization"] == "Q4_0"


def test_an_unknown_quantization_is_refused(service: ModelDownloadService) -> None:
    with pytest.raises(ModelDownloadRequestError, match="Quantization"):
        service.start(SCHNELL, quantization="Q5_K_M")
    assert not service.jobs.all_jobs()


def test_a_component_gone_from_its_repo_is_a_clear_error(service: ModelDownloadService, hf: FakeImageHf) -> None:
    hf.repos["comfyanonymous/flux_text_encoders"] = [CLIP_L]
    with pytest.raises(ModelDownloadRequestError, match="no longer has t5xxl_fp16.safetensors"):
        service.start(SCHNELL)


def test_llama_cpp_isnt_given_an_image_model(service: ModelDownloadService) -> None:
    assert wait_for(service, service.start(SCHNELL)).status == "completed"
    with pytest.raises(LocalModelChoiceError, match="image model"):
        service.local_selection(SCHNELL)


def test_shared_components_go_with_the_last_model_that_needs_them(service: ModelDownloadService) -> None:
    wait_for(service, service.start(SCHNELL, quantization="Q4_0"))
    wait_for(service, service.start(DEV))
    components = service.image_root / COMPONENTS_DIR

    service.delete(DEV)
    assert (components / "comfyanonymous--flux_text_encoders" / T5XXL).is_file()
    assert [model.repo_id for model in service.library().models] == [SCHNELL]

    service.delete(SCHNELL)
    assert not any(components.iterdir())
    assert service.library().size_on_disk_bytes == 0


def test_one_quantization_of_an_image_model_can_be_deleted(service: ModelDownloadService) -> None:
    wait_for(service, service.start(SCHNELL, quantization="Q4_0"))
    wait_for(service, service.start(SCHNELL, quantization="Q8_0"))
    service.delete(SCHNELL, quantization="Q4_0")
    (model,) = service.library().models
    assert [option.id for option in model.quantizations] == ["Q8_0"]
    assert all(component.status == "complete" for component in model.components)


# Choosing one to run


def test_the_only_image_model_is_the_one_to_run(service: ModelDownloadService) -> None:
    with pytest.raises(LocalModelNotFoundError, match="No image model"):
        service.local_image_selection()
    wait_for(service, service.start(SCHNELL, quantization="Q4_0"))
    selection = service.local_image_selection()
    assert (selection.repo_id, selection.family, selection.model.id) == (SCHNELL, "FLUX.1", "Q4_0")
    assert selection.base_model == "black-forest-labs/FLUX.1-schnell"
    assert {component.flag for component in selection.components} == {"vae", "clip_l", "t5xxl"}
    assert all(Path(component.path).is_file() for component in selection.components)

    wait_for(service, service.start(DEV))
    with pytest.raises(LocalModelChoiceError, match="Several image models"):
        service.local_image_selection()
    assert service.local_image_selection(DEV.upper()).repo_id == DEV


def test_an_image_model_missing_a_component_isnt_run(service: ModelDownloadService) -> None:
    wait_for(service, service.start(SCHNELL, quantization="Q4_0"))
    (service.image_root / COMPONENTS_DIR / "Comfy-Org--z_image_turbo" / VAE).unlink()
    with pytest.raises(LocalModelBusyError, match="missing split_files/vae/ae.safetensors"):
        service.local_image_selection(SCHNELL)


# Recipes


def requirements(model_id: str, pipeline_class: str | None, resolved_from: str | None = None) -> HfModelRequirements:
    return HfModelRequirements(model_id=model_id, pipeline_class=pipeline_class, resolved_from=resolved_from)


def test_flux2_klein_is_told_apart_by_its_base_model() -> None:
    small = recipe_for(requirements("leejet/FLUX.2-klein-4B-GGUF", "Flux2KleinPipeline", "black-forest-labs/FLUX.2-klein-4B"))
    large = recipe_for(requirements("leejet/FLUX.2-klein-9B-GGUF", "Flux2KleinPipeline", "black-forest-labs/FLUX.2-klein-9B"))
    assert small is not None and large is not None
    assert [component.path for component in small.components if component.flag == "llm"] == ["Qwen3-4B-Q8_0.gguf"]
    assert [component.path for component in large.components if component.flag == "llm"] == ["Qwen3-8B-Q8_0.gguf"]
    # Without its base model, a klein model's text encoder can't be told.
    assert recipe_for(requirements("someone/klein-gguf", "Flux2KleinPipeline")) is None


@pytest.mark.parametrize(
    ("pipeline_class", "name"),
    [
        ("FluxPipeline", "FLUX.1"),
        ("ZImagePipeline", "Z-Image"),
        ("QwenImagePipeline", "Qwen-Image"),
        ("QwenImage21Pipeline", "Qwen-Image 2.1"),
        ("Krea2Pipeline", "Krea 2"),
    ],
)
def test_recipes_are_found_by_pipeline_class(pipeline_class: str, name: str) -> None:
    recipe = recipe_for(requirements("someone/model-gguf", pipeline_class))
    assert recipe is not None and recipe.name == name


def test_every_recipe_has_a_vae_and_a_text_encoder() -> None:
    for recipe in RECIPES:
        flags = {component.flag for component in recipe.components}
        assert "vae" in flags and flags & {"llm", "clip_l", "t5xxl"}, recipe.name


@pytest.mark.parametrize(
    ("family", "names", "steps", "cfg_scale"),
    [
        ("FLUX.1", ["city96/FLUX.1-dev-gguf"], 20, 1.0),
        ("FLUX.1", ["leejet/FLUX.1-schnell-gguf"], 4, 1.0),
        # Told by its base model or its file when its own name doesn't say.
        ("FLUX.1", ["someone/fast", "black-forest-labs/FLUX.1-schnell"], 4, 1.0),
        ("FLUX.2 klein 4B", ["leejet/FLUX.2-klein-4B-GGUF", None], 4, 1.0),
        ("FLUX.2 klein 9B", ["leejet/FLUX.2-klein-base-9B-GGUF"], 20, 4.0),
        ("Z-Image", ["someone/z", None, "z_image_turbo-Q4_K.gguf"], 8, 1.0),
        ("Z-Image", ["someone/Z-Image-GGUF"], 20, 5.0),
        ("Qwen-Image", ["QuantStack/Qwen-Image-GGUF"], 20, 2.5),
        ("Qwen-Image 2.1", ["unsloth/Qwen-Image-2.1-GGUF", "Qwen/Qwen-Image-2.1"], 20, 6.0),
        ("Qwen-Image 2.1", ["someone/quantized", "Qwen/Qwen-Image-2.1-Turbo"], 8, 1.0),
        ("Krea 2", ["byteshape/Krea-2-Turbo-GGUF", "krea/Krea-2-Turbo"], 8, 1.0),
        ("Krea 2", ["someone/quantized", "krea/Krea-2-Raw"], 20, 7.0),
        # This repo has both, and names Turbo as its base model.
        ("Krea 2", ["realrebelai/KREA-2_GGUFs", "krea/Krea-2-Turbo", "Krea-2-Base-Q8_0.gguf"], 20, 7.0),
        ("Krea 2", ["realrebelai/KREA-2_GGUFs", "krea/Krea-2-Turbo", "Krea-2-Turbo-Q8_0.gguf"], 8, 1.0),
    ],
)
def test_each_version_of_a_model_has_its_own_settings(
    family: str, names: list[str | None], steps: int, cfg_scale: float
) -> None:
    defaults = sampling_defaults(family, names)
    assert defaults is not None and (defaults.steps, defaults.cfg_scale) == (steps, cfg_scale)


def test_a_set_schedule_has_a_level_for_each_step_and_the_end() -> None:
    settings = [recipe.defaults for recipe in RECIPES] + [item for recipe in RECIPES for _, item in recipe.variants]
    schedules = [item for item in settings if item.sigmas is not None]
    assert schedules
    for item in schedules:
        assert item.sigmas is not None and len(item.sigmas) == item.steps + 1 and item.sigmas[-1] == 0


def test_an_unknown_family_has_no_settings() -> None:
    assert sampling_defaults("SDXL", ["someone/sdxl"]) is None
