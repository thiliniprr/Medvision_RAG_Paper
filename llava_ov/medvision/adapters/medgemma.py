# medvision/adapters/medgemma.py
"""
MedGemma 4B-IT as a single model doing both retrieval and generation.

Gated repository: needs a HuggingFace token with access granted. The
token comes from the environment only — see `config.hf_token`.
"""
from __future__ import annotations

import logging
from typing import Sequence

from PIL import Image

from . import _chatvlm
from ._util import generation_kwargs
from .base import ModelAdapter

logger = logging.getLogger(__name__)


class MedGemmaAdapter(ModelAdapter):
    key = "medgemma"
    label = "MedGemma 4B-IT"

    def load(self, *, generator: bool = True) -> None:
        import torch

        self.model, self.processor = _chatvlm.load_vlm(
            self.spec.hf_name, self.hf_kwargs(), self.processor_kwargs())
        self._dtype = getattr(torch, self.spec.torch_dtype)
        self.build_projections()

        if self.use_finetuned:
            ckpt = self.checkpoint_dir()
            if self.load_checkpoint(ckpt):
                self.trained = True
            else:
                raise FileNotFoundError(
                    f"{self.label}: no checkpoint at {ckpt}. Train this "
                    f"configuration first, or evaluate with --base to report "
                    f"base-model numbers deliberately."
                )
        else:
            self.model = self.attach_lora(self.model)
            self.trained = False
        logger.info(f"{self.label} ready ({self.encoder_tag})")

    # ---- features ----

    def _image_features(self, images: Sequence[Image.Image]):
        return _chatvlm.vision_features(self.model, self.processor, images,
                                      self.device, self._dtype)

    def _text_features(self, texts: Sequence[str]):
        return _chatvlm.text_features(self.model, self.processor, texts,
                                    self.device, self.spec.max_seq_length)

    # ---- generation ----

    def generate(self, image: Image.Image, prompt: str,
                 max_new_tokens: int, min_new_tokens: int = 0) -> str:
        return _chatvlm.generate(
            self.model, self.processor, image, prompt, self.device,
            max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
            **generation_kwargs(self.tokenizer))

    def generation_loss(self, images: Sequence[Image.Image],
                        prompts: Sequence[str], targets: Sequence[str]):
        return _chatvlm.generation_loss(
            self.model, self.processor, images, prompts, targets,
            self.device, self.spec.max_seq_length)
