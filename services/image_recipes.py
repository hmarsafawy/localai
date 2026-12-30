"""What stable-diffusion.cpp needs next to a diffusion model to make images.

A GGUF repo of a diffusion model (`leejet/FLUX.1-schnell-gguf`) holds only the
diffusion model itself. stable-diffusion.cpp also needs the model's VAE and its
text encoders, each as a single file, which the diffusers repo the model comes
from doesn't have: it keeps them as folders of shards in diffusers' layout. So
which files to use, and which `sd-cli` flag each is given with, follows
stable-diffusion.cpp's own docs (docs/models/*.md), with one change: files
from gated repos are swapped for identical ones from open repos, so no model
needs a license accepted first.

- FLUX.1's VAE is `ae.safetensors` from black-forest-labs/FLUX.1-schnell,
  which is gated. Comfy-Org/z_image_turbo has the same file (sha256 afc8e282).
- FLUX.2's VAE is `ae.safetensors` from black-forest-labs/FLUX.2-dev, also
  gated. Comfy-Org/flux2-klein-4B has the same file (sha256 868fe7b3).
- Text encoders that are language models (`--llm`) are taken as Q8_0 GGUFs,
  which keep the text encoder's quality at about half the size of BF16. They
  run once per image, so their speed matters far less than the diffusion
  model's.

Each recipe also has the settings its docs page uses. They matter: a distilled
model such as FLUX.1 schnell is made for 4 steps, and stable-diffusion.cpp's own
default guidance of 7 spoils the images of every model here.

Recipes are found by the model's base repo, then by its diffusers pipeline
class. FLUX.2 klein's 4B and 9B share a pipeline class but need different text
encoders, so they are only found by base repo.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from models.hf_model import HfModelRequirements, HfRequirementRole

# The roles that hold the diffusion model, as the requirements name them.
DIFFUSION_ROLES = ("transformer", "unet")


@dataclass(frozen=True)
class Component:
    # The `sd-cli` flag that takes this file, without dashes: `vae`,
    # `clip_l`, `t5xxl` or `llm`.
    flag: str
    repo_id: str
    path: str


@dataclass(frozen=True)
class SamplingDefaults:
    """Left unset, a setting is stable-diffusion.cpp's to choose."""

    steps: int
    cfg_scale: float
    sampling_method: str | None = None
    flow_shift: float | None = None
    # The noise level at each step and after the last, for a model distilled to
    # a fixed schedule. They only go with `steps` as it is here.
    sigmas: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ImageRecipe:
    name: str
    components: tuple[Component, ...]
    defaults: SamplingDefaults
    # For versions of the model that need others, by a word in their name.
    variants: tuple[tuple[str, SamplingDefaults], ...] = ()
    base_models: tuple[str, ...] = ()
    pipeline_classes: tuple[str, ...] = ()


FLUX1_VAE = Component("vae", "Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors")
FLUX2_VAE = Component("vae", "Comfy-Org/flux2-klein-4B", "split_files/vae/flux2-vae.safetensors")

KLEIN = SamplingDefaults(steps=4, cfg_scale=1.0)
# The undistilled klein, which is what its repos call it.
KLEIN_VARIANTS = (("klein-base", SamplingDefaults(steps=20, cfg_scale=4.0)),)

KREA2_TURBO = SamplingDefaults(steps=8, cfg_scale=1.0, sampling_method="euler")
KREA2_RAW = SamplingDefaults(steps=20, cfg_scale=7.0, sampling_method="euler")

QWEN_IMAGE_21_TURBO = SamplingDefaults(
    steps=8,
    cfg_scale=1.0,
    sampling_method="euler",
    sigmas=(1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0),
)

RECIPES: tuple[ImageRecipe, ...] = (
    ImageRecipe(
        "FLUX.2 klein 4B",
        (FLUX2_VAE, Component("llm", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q8_0.gguf")),
        KLEIN,
        KLEIN_VARIANTS,
        base_models=("black-forest-labs/FLUX.2-klein-4B", "black-forest-labs/FLUX.2-klein-base-4B"),
    ),
    ImageRecipe(
        "FLUX.2 klein 9B",
        (FLUX2_VAE, Component("llm", "unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q8_0.gguf")),
        KLEIN,
        KLEIN_VARIANTS,
        base_models=("black-forest-labs/FLUX.2-klein-9B", "black-forest-labs/FLUX.2-klein-base-9B"),
    ),
    ImageRecipe(
        "FLUX.1",
        (
            FLUX1_VAE,
            Component("clip_l", "comfyanonymous/flux_text_encoders", "clip_l.safetensors"),
            Component("t5xxl", "comfyanonymous/flux_text_encoders", "t5xxl_fp16.safetensors"),
        ),
        SamplingDefaults(steps=20, cfg_scale=1.0, sampling_method="euler"),
        (("schnell", SamplingDefaults(steps=4, cfg_scale=1.0, sampling_method="euler")),),
        pipeline_classes=("FluxPipeline",),
    ),
    ImageRecipe(
        "Z-Image",
        (FLUX1_VAE, Component("llm", "unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q8_0.gguf")),
        SamplingDefaults(steps=20, cfg_scale=5.0),
        (("turbo", SamplingDefaults(steps=8, cfg_scale=1.0)),),
        pipeline_classes=("ZImagePipeline",),
    ),
    ImageRecipe(
        "Qwen-Image",
        (
            Component("vae", "Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors"),
            Component("llm", "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct.Q8_0.gguf"),
        ),
        SamplingDefaults(steps=20, cfg_scale=2.5, sampling_method="euler", flow_shift=3.0),
        pipeline_classes=("QwenImagePipeline",),
    ),
    ImageRecipe(
        "Qwen-Image 2.1",
        (
            # Not interchangeable with the first Qwen-Image's.
            Component("vae", "Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors"),
            Component("llm", "Qwen/Qwen3-VL-8B-Instruct-GGUF", "Qwen3VL-8B-Instruct-Q8_0.gguf"),
        ),
        SamplingDefaults(steps=20, cfg_scale=6.0, sampling_method="euler"),
        (("turbo", QWEN_IMAGE_21_TURBO),),
        pipeline_classes=("QwenImage21Pipeline",),
    ),
    ImageRecipe(
        "Krea 2",
        (
            Component("vae", "Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/vae/wan_2.1_vae.safetensors"),
            Component("llm", "Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen3VL-4B-Instruct-Q8_0.gguf"),
        ),
        KREA2_RAW,
        # A repo can hold both versions with Turbo as its base model, so a file
        # that says it's the undistilled one comes first.
        (("krea-2-base", KREA2_RAW), ("turbo", KREA2_TURBO)),
        pipeline_classes=("Krea2Pipeline",),
    ),
)


def recipe_for(requirements: HfModelRequirements) -> ImageRecipe | None:
    bases = {name.casefold() for name in (requirements.resolved_from, requirements.model_id) if name}
    for recipe in RECIPES:
        if any(base.casefold() in bases for base in recipe.base_models):
            return recipe
    for recipe in RECIPES:
        if requirements.pipeline_class in recipe.pipeline_classes:
            return recipe
    return None


def sampling_defaults(family: str, names: Iterable[str | None]) -> SamplingDefaults | None:
    """The settings for a downloaded model, by its recipe's name. `names` are
    whatever says which version it is: its repo, base repo and file. None if
    there's no such recipe any more."""
    recipe = next((recipe for recipe in RECIPES if recipe.name == family), None)
    if recipe is None:
        return None
    text = " ".join(name for name in names if name).casefold().replace("_", "-")
    return next((defaults for word, defaults in recipe.variants if word in text), recipe.defaults)


def diffusion_role(requirements: HfModelRequirements) -> HfRequirementRole | None:
    """The role holding the repo's own GGUF diffusion model, if it has one."""
    for role in requirements.roles:
        if role.role in DIFFUSION_ROLES and role.present and any(option.format == "gguf" for option in role.options):
            return role
    return None


def supported_models() -> str:
    return ", ".join(recipe.name for recipe in RECIPES)
