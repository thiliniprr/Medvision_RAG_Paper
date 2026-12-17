# medvision/adapters/clip_medgemma.py
"""
CLIP for retrieval, MedGemma for generation.

The only configuration in the study where the retrieval encoder and the
generator are different models, which is the point of including it: it
separates "did alignment improve retrieval" from "did fine-tuning improve
the language model".

Division of labour between the two stages:

  stage 1  CLIP's vision and text towers plus both projection heads are
           trained contrastively. CLIP is 151M parameters, so it is
           fine-tuned directly rather than through LoRA, and MedGemma is
           not loaded at all.
  stage 2  MedGemma's LoRA adapters are trained to generate from the
           retrieved neighbours. CLIP and the projection heads are
           frozen, so the index built after stage 1 remains the index
           that evaluation queries.

CLIP's text tower is hard-capped at 77 tokens by its positional
embeddings. That caps the *caption side of retrieval* only; generation
runs on MedGemma under the study's shared 512-token budget. Captions are
truncated to 77 tokens for the text embedding, which is reported rather
than worked around, since lifting the cap would mean changing CLIP's
architecture and no longer evaluating CLIP.
"""
from __future__ import annotations

import logging
import os
from typing import Any, List, Sequence

from PIL import Image

from ..config import CLIP_GENERATOR_HF_NAME, MODELS
from . import _chatvlm
from ._util import freeze, generation_kwargs
from .base import ModelAdapter

logger = logging.getLogger(__name__)

#: CLIP's positional embedding table size, minus nothing — the processor
#: handles the special tokens within this budget.
CLIP_TEXT_LIMIT = 77

#: Generator for this configuration. MedGemma is the medical VLM already
#: in the study, so the comparison isolates the retrieval encoder.
# Re-exported from config so that prefetch_cache.py can read it without
# importing this module, which pulls in numpy, torch and peft.
GENERATOR_HF_NAME = CLIP_GENERATOR_HF_NAME


class CLIPMedGemmaAdapter(ModelAdapter):
    key = "clip"
    label = "CLIP+MedGemma"

    def __init__(self, cfg, use_finetuned: bool = True):
        super().__init__(cfg, use_finetuned=use_finetuned)
        self.generator: Any = None
        self.generator_processor: Any = None
        self._dtype = None

    @property
    def tokenizer(self):
        """
        The length budget is measured in the *generator's* tokens.

        Using CLIP's tokenizer here would compute a 77-token-scale budget
        for a model generating under a 512-token one.
        """
        if self.generator_processor is not None:
            return getattr(self.generator_processor, "tokenizer", None)
        return getattr(self.processor, "tokenizer", None)

    # ---- loading ----

    def load(self, *, generator: bool = True) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._dtype = getattr(torch, self.spec.torch_dtype)

        logger.info(f"loading {self.spec.hf_name}")
        clip_kwargs = {k: v for k, v in self.hf_kwargs().items()
                       if k not in ("token",)}
        # CLIP is small and trained directly, so it stays in float32:
        # a full fine-tune in bfloat16 loses too much in the optimiser.
        clip_kwargs["torch_dtype"] = torch.float32
        clip_kwargs.pop("device_map", None)
        self.model = CLIPModel.from_pretrained(self.spec.hf_name, **clip_kwargs)
        self.model.to(self.device)
        self.processor = CLIPProcessor.from_pretrained(
            self.spec.hf_name,
            **{k: v for k, v in self.processor_kwargs().items()
               if k != "token"})
        self.build_projections()

        if generator:
            self.load_generator()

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
            self.trained = False
        logger.info(f"{self.label} ready ({self.encoder_tag})")

    def load_generator(self) -> None:
        """Load MedGemma, with LoRA attached when it is going to be trained."""
        if self.generator is not None:
            return
        gen_kwargs = self.hf_kwargs()
        self.generator, self.generator_processor = _chatvlm.load_vlm(
            GENERATOR_HF_NAME, gen_kwargs, self.processor_kwargs())
        if not self.use_finetuned:
            # MedGemma's own target modules, not this configuration's:
            # the CLIP spec's list is empty because the retriever is
            # fine-tuned directly, and the generator is a different
            # model with a different module naming.
            self.generator = self.attach_lora(
                self.generator,
                target_modules=MODELS["medgemma"].lora_target_modules,
                what=f"{self.label} generator ({GENERATOR_HF_NAME})")

    # ---- features ----

    def _image_features(self, images: Sequence[Image.Image]):
        rgb = [im.convert("RGB") if im.mode != "RGB" else im for im in images]
        batch = self.processor.image_processor(images=rgb, return_tensors="pt")
        pixel_values = batch["pixel_values"].to(
            device=self.device, dtype=next(self.model.parameters()).dtype)
        out = self.model.vision_model(pixel_values=pixel_values)
        return out.pooler_output

    def _text_features(self, texts: Sequence[str]):
        batch = self.processor.tokenizer(
            list(texts), return_tensors="pt", padding="max_length",
            truncation=True, max_length=CLIP_TEXT_LIMIT,
        ).to(self.device)
        out = self.model.text_model(input_ids=batch["input_ids"],
                                    attention_mask=batch["attention_mask"])
        return out.pooler_output

    # ---- generation (MedGemma) ----

    def _require_generator(self) -> None:
        if self.generator is None:
            raise RuntimeError(
                f"{self.label}: the generator was not loaded. Call "
                f"load(generator=True) before generating."
            )

    def generate(self, image: Image.Image, prompt: str,
                 max_new_tokens: int, min_new_tokens: int = 0) -> str:
        self._require_generator()
        return _chatvlm.generate(
            self.generator, self.generator_processor, image, prompt,
            self.device, max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            **generation_kwargs(self.tokenizer))

    def generation_loss(self, images: Sequence[Image.Image],
                        prompts: Sequence[str], targets: Sequence[str]):
        self._require_generator()
        return _chatvlm.generation_loss(
            self.generator, self.generator_processor, images, prompts,
            targets, self.device, self.spec.max_seq_length)

    # ---- stages ----

    def prepare_for_stage(self, stage: int) -> List[Any]:
        """
        Stage 1 trains CLIP and the heads; stage 2 trains MedGemma's LoRA.

        The base implementation looks for LoRA parameters on `self.model`,
        which here is CLIP — fine-tuned directly and carrying none.
        """
        if stage == 1:
            if self.model is None:
                raise RuntimeError("load() must precede prepare_for_stage")
            for p in self.model.parameters():
                p.requires_grad = True
            modules: List[Any] = [self.model]
            for head in (self.image_projection, self.text_projection):
                if head is not None:
                    for p in head.parameters():
                        p.requires_grad = True
                    modules.append(head)
            if self.generator is not None:
                freeze(self.generator)
            return modules

        self._require_generator()
        lora = [n for n, _ in self.generator.named_parameters() if "lora_" in n]
        if not lora:
            raise RuntimeError(
                f"{self.label}: the generator carries no LoRA parameters, so "
                f"stage 2 would train nothing. It is attached at load time "
                f"when use_finetuned is False."
            )
        for n, p in self.generator.named_parameters():
            p.requires_grad = "lora_" in n
        freeze(self.model)
        freeze(self.image_projection)
        freeze(self.text_projection)
        return [self.generator]

    def train_mode(self, stage: int) -> None:
        if stage == 1:
            self.model.train()
            for head in (self.image_projection, self.text_projection):
                if head is not None:
                    head.train()
            if self.generator is not None:
                self.generator.eval()
        else:
            self.model.eval()
            for head in (self.image_projection, self.text_projection):
                if head is not None:
                    head.eval()
            self.generator.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        if self.generator is not None:
            self.generator.eval()

    # ---- checkpointing ----

    def _save_backbone(self, directory: str) -> None:
        """
        Two models, two subdirectories.

        Keeping them apart means stage 2 can be rerun without touching the
        stage-1 encoder, and the encoder that built the index is
        identifiable after the fact.
        """
        self.model.save_pretrained(os.path.join(directory, "clip_encoder"))
        self.processor.save_pretrained(os.path.join(directory, "clip_encoder"))
        if self.generator is not None and hasattr(self.generator,
                                                  "save_pretrained"):
            self.generator.save_pretrained(
                os.path.join(directory, "medgemma_lora"))

    def _load_backbone(self, directory: str) -> bool:
        import torch
        from transformers import CLIPModel

        clip_dir = os.path.join(directory, "clip_encoder")
        loaded = False
        if os.path.isfile(os.path.join(clip_dir, "config.json")):
            self.model = CLIPModel.from_pretrained(
                clip_dir, torch_dtype=torch.float32).to(self.device)
            logger.info(f"  loaded CLIP encoder from {clip_dir}")
            loaded = True
        else:
            logger.warning(
                f"{self.label}: no CLIP encoder under {clip_dir}; retrieval "
                f"would run on base CLIP weights."
            )

        lora_dir = os.path.join(directory, "medgemma_lora")
        if self.generator is not None and os.path.isfile(
                os.path.join(lora_dir, "adapter_config.json")):
            from peft import PeftModel
            self.generator = PeftModel.from_pretrained(
                self.generator, lora_dir, is_trainable=False)
            self.generator.eval()
            logger.info(f"  loaded MedGemma LoRA from {lora_dir}")
        elif self.generator is not None:
            logger.warning(
                f"{self.label}: no MedGemma LoRA under {lora_dir}; generation "
                f"would run on base MedGemma."
            )
        return loaded
