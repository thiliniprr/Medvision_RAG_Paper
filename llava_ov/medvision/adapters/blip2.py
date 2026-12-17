# medvision/adapters/blip2.py
"""
BLIP-2 with an OPT-2.7B language model.

The one model in the study that is not a chat model: its prompts are
plain text with no image placeholder, because the Q-Former feeds the
language model 32 query embeddings rather than inline image tokens. So
generation and the stage-2 loss are written here instead of coming from
the shared chat path.

One correction from V1 is worth stating. V1 set this model's
`max_seq_length` to 75 with the comment "OPT-2.7B context window". OPT-2.7B
holds 2048 tokens; 75 appears to have been copied from CLIP's 77-token
text limit. MIMIC-CXR findings routinely run past 75 tokens, so V1
trained BLIP-2 on truncated targets while asking it at evaluation for
full-length reports. V2 uses the study's shared 512.
"""
from __future__ import annotations

import logging
from typing import Sequence

from PIL import Image

from . import _chatvlm
from ..generation import clean_generated
from ._util import generation_kwargs
from .base import ModelAdapter

logger = logging.getLogger(__name__)

#: BLIP-2's own submodule names, which differ from the chat models'.
VISION_PATHS = ("vision_model", "model.vision_model")
LANGUAGE_PATHS = ("language_model.model", "model.language_model",
                  "language_model")


class BLIP2Adapter(ModelAdapter):
    key = "blip2"
    label = "BLIP-2 OPT-2.7B"

    def load(self, *, generator: bool = True) -> None:
        import torch
        from transformers import Blip2ForConditionalGeneration

        self.model, self.processor = _chatvlm.load_vlm(
            self.spec.hf_name, self.hf_kwargs(), self.processor_kwargs(),
            model_class=Blip2ForConditionalGeneration)
        self._dtype = getattr(torch, self.spec.torch_dtype)

        tok = self.processor.tokenizer
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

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
            paths=VISION_PATHS)

    def _text_features(self, texts: Sequence[str]):
        return _chatvlm.text_features(
            self.model, self.processor, texts, self.device,
            self.spec.max_seq_length, paths=LANGUAGE_PATHS)

    # ---- generation ----

    def _encode_pair(self, images: Sequence[Image.Image],
                     texts: Sequence[str]):
        rgb = [im.convert("RGB") if im.mode != "RGB" else im for im in images]
        inputs = self.processor(images=rgb, text=list(texts),
                                padding=True, truncation=True,
                                max_length=self.spec.max_seq_length,
                                return_tensors="pt")
        out = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                continue
            out[k] = (v.to(device=self.device, dtype=self._dtype)
                      if k == "pixel_values" else v.to(self.device))
        return out

    def generate(self, image: Image.Image, prompt: str,
                 max_new_tokens: int, min_new_tokens: int = 0) -> str:
        import torch

        inputs = self._encode_pair([image], [prompt])
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min(min_new_tokens, max_new_tokens),
                **generation_kwargs(self.tokenizer))
        text = self.processor.batch_decode(
            output, skip_special_tokens=True)[0]
        # BLIP-2 has returned the prompt with the continuation in some
        # transformers versions and only the continuation in others, so the
        # prompt is stripped by text rather than sliced by token count.
        return clean_generated(text, prompt)

    def generation_loss(self, images: Sequence[Image.Image],
                        prompts: Sequence[str], targets: Sequence[str]):
        """
        Teacher-forced loss with the prompt masked out of the labels.

        BLIP-2's forward aligns `labels` with `input_ids` and prepends the
        Q-Former's query embeddings itself, so the prompt-and-target
        sequence is built as plain text and only the target positions are
        scored.
        """
        tok = self.processor.tokenizer
        texts = [f"{p}\n{t}{tok.eos_token or ''}"
                 for p, t in zip(prompts, targets)]
        inputs = self._encode_pair(images, texts)

        # Lengths of the prompt halves, tokenised the same way, to find
        # where each target begins.
        prompt_lengths = [
            len(tok(p, add_special_tokens=True,
                    truncation=True,
                    max_length=self.spec.max_seq_length)["input_ids"])
            for p in prompts
        ]

        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100
        for i, n in enumerate(prompt_lengths):
            labels[i, :min(n, labels.shape[1])] = -100

        if (labels != -100).sum() == 0:
            raise ValueError(
                f"{self.label}: every label was masked — the prompts fill the "
                f"{self.spec.max_seq_length}-token budget, leaving no target "
                f"tokens to train on."
            )
        inputs["labels"] = labels
        return self.model(**inputs).loss
