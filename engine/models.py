"""Model settings from config/models.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG = Path(__file__).parent.parent / "config"


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    family: str
    licence: str
    repo: str
    files: dict  # copy name -> file
    sizes: dict  # copy name -> bytes
    revision: str
    steps: dict  # quality name -> steps
    max_steps: int  # for custom quality
    max_megapixels: float
    guidance: float
    guidance_range: list | None  # None if the model has no guidance setting
    max_sequence_length: int
    seconds_per_step: float
    scheduler: dict


@dataclass(frozen=True)
class MemoryPlan:
    copy: str
    low_vram: bool  # keep models in RAM and move each part to the GPU only when needed


_config = yaml.safe_load((CONFIG / "models.yaml").read_text(encoding="utf-8"))
MODELS = {key: Model(key=key, **values) for key, values in _config["models"].items()}
DEFAULT_MODEL = _config["default"]
SHARED = _config["shared"]
LORA_BASES = _config["lora_bases"]
PROMPT_HELPER = _config["prompt_helper"]
ZEROGPU_MODELS = _config["zerogpu"].pop("models")
ZEROGPU_PLAN = MemoryPlan(**_config["zerogpu"])


def plan_for(total_gb):
    """The best copy and mode for a GPU with this much memory."""
    for row in _config["memory"]:
        if total_gb >= row["at_least"]:
            return MemoryPlan(copy=row["copy"], low_vram=row["low_vram"])


def pipeline_class(family):
    """The class that runs a family's models: ours if we have one, or else the one in diffusers."""
    import diffusers

    name = SHARED[family]["pipeline"]
    if hasattr(diffusers, name):
        return getattr(diffusers, name)
    from . import flux3

    return getattr(flux3, name)
