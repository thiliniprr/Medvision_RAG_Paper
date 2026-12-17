# medvision/adapters/llava_ov.py
"""
LLaVA-OneVision, Qwen2-0.5B variant.

The smallest model in the study, and the only general-purpose (rather
than medical) vision-language model among the generators, which is the
contrast it contributes.

Its processor tiles each image at several resolutions and returns
(batch, patches, 3, H, W). Generation wants every tile; a single
retrieval embedding does not, so the shared chat path is asked to
collapse to the whole-image view.

V1's LLaVA pipeline fell back to base weights without failing when no
adapter was found, so a smoke test reported "OK" for an untrained model.
Here a missing checkpoint raises, and `trained` is what the results
record — a base-weights run is only ever reported as a base-weights run.
"""
from __future__ import annotations

import logging
from typing import Sequence

from PIL import Image

from . import _chatvlm
from ._util import generation_kwargs
from .base import ModelAdapter

logger = logging.getLogger(__name__)


class LlavaOneVisionAdapter(ModelAdapter):
    key = "llava_ov"
    label = "LLaVA-OneVision 0.5B"

    def load(self, *, generator: bool = True) -> None:
        import torch
        from transformers import LlavaOnevisionForConditionalGeneration

        self.model, self.processor = _chatvlm.load_vlm(
            self.spec.hf_name, self.hf_kwargs(), self.processor_kwargs(),
            model_class=LlavaOnevisionForConditionalGeneration)
        self._dtype = getattr(torch, self.spec.torch_dtype)

        tok = self.processor.tokenizer
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        # Before anything tokenises an image. Anyres tiling turned one
        # chest radiograph into 29,592 image features, and every one of
        # them needs a placeholder token the prompt cannot afford and the
        # truncation must not touch.
        _chatvlm.limit_image_tiling(self.processor, self.label, self.model)

        self.build_projections()

        if self.use_finetuned:
            ckpt = self.checkpoint_dir()
            if self.load_checkpoint(ckpt):
                self.trained = True
            else:
                raise FileNotFoundError(
                    f"{self.label}: no checkpoint at {ckpt}. Train this "
                    f"configuration first, or evaluate with --base."
                )
        else:
            self.model = self.attach_lora(self.model)
            self.trained = False
        logger.info(f"{self.label} ready ({self.encoder_tag})")

    # ---- features ----

    def _image_features(self, images: Sequence[Image.Image]):
        return _chatvlm.vision_features(
            self.model, self.processor, images, self.device, self._dtype,
            collapse=True)

    def _text_features(self, texts: Sequence[str]):
        return _chatvlm.text_features(
            self.model, self.processor, texts, self.device,
            self.spec.max_seq_length)

    # ---- generation ----

    def generate(self, image: Image.Image, prompt: str,
                 max_new_tokens: int, min_new_tokens: int = 0) -> str:
        return _chatvlm.generate(
            self.model, self.processor, image, prompt, self.device,
            max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
            image_token=_chatvlm.LLAVA_IMAGE_TOKEN,
            **generation_kwargs(self.tokenizer))

    def generation_loss(self, images: Sequence[Image.Image],
                        prompts: Sequence[str], targets: Sequence[str]):
        return _chatvlm.generation_loss(
            self.model, self.processor, images, prompts, targets,
            self.device, self.spec.max_seq_length,
            image_token=_chatvlm.LLAVA_IMAGE_TOKEN)
