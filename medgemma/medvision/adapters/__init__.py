# medvision/adapters/__init__.py
"""
The four model adapters, behind one registry.

Every driver — training, evaluation, index building — reaches a model
only through `build_adapter`, so adding or swapping a model is a change
in one place and no caller knows which model it is holding.
"""
from __future__ import annotations

from typing import Dict, Type

from ..config import StudyConfig
from .base import GenerationResult, ModelAdapter, build_projection_head, match_dtype
from .blip2 import BLIP2Adapter
from .clip_medgemma import CLIPMedGemmaAdapter
from .llava_ov import LlavaOneVisionAdapter
from .medgemma import MedGemmaAdapter

ADAPTERS: Dict[str, Type[ModelAdapter]] = {
    "clip": CLIPMedGemmaAdapter,
    "blip2": BLIP2Adapter,
    "llava_ov": LlavaOneVisionAdapter,
    "medgemma": MedGemmaAdapter,
}


def build_adapter(cfg: StudyConfig, use_finetuned: bool = True) -> ModelAdapter:
    """
    Instantiate the adapter for a configuration, without loading weights.

    `use_finetuned` decides which of the two states the adapter will load:
    the best-on-validation checkpoint, or the published base weights for
    the base-versus-fine-tuned comparison.
    """
    key = cfg.model.key
    if key not in ADAPTERS:
        raise KeyError(
            f"No adapter for model '{key}'. Available: {sorted(ADAPTERS)}"
        )
    return ADAPTERS[key](cfg, use_finetuned=use_finetuned)


__all__ = [
    "ADAPTERS",
    "BLIP2Adapter",
    "CLIPMedGemmaAdapter",
    "GenerationResult",
    "LlavaOneVisionAdapter",
    "MedGemmaAdapter",
    "ModelAdapter",
    "build_adapter",
    "build_projection_head",
    "match_dtype",
]
