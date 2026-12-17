# medvision/adapters/base.py
"""
The interface every model adapter implements.

All four models do the same four things — load weights, embed an image,
embed a caption, generate a caption — but each does them differently
enough that V1 ended up with four divergent copies of the surrounding
pipeline. Here the pipeline is written once and the differences live
behind this interface.

Each adapter owns, and only the adapter owns:

  * which HuggingFace class loads the weights
  * how an image becomes pixel values (Gemma 3 refuses a prompt with no
    image placeholder; BLIP-2 does not care)
  * where the image embedding comes from (vision tower vs. pooled
    hidden states)
  * how a prompt is assembled (chat template vs. plain text)
  * dtype handling between the vision stack and the projection heads

Everything else — retrieval, metrics, length budgets, checkpointing,
base-vs-fine-tuned comparison — is shared.
"""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from ..config import (LORA_ALPHA, LORA_DROPOUT, LORA_R, PROJECTION_DIM,
                      PROJECTION_DROPOUT, PROJECTION_HIDDEN_DIM,
                      PROJECTION_NUM_LAYERS, StudyConfig, hf_token)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════
#  Shared projection head
# ════════════════════════════════════════════════════════════════════

def build_projection_head(input_dim: int,
                          output_dim: int = PROJECTION_DIM,
                          hidden_dim: int = PROJECTION_HIDDEN_DIM,
                          num_layers: int = PROJECTION_NUM_LAYERS,
                          dropout: float = PROJECTION_DROPOUT):
    """
    MLP projecting an encoder's features into the contrastive space.

    Identical for all 8 configurations, so alignment capacity is not a
    confound. Kept in float32 even when the backbone runs bfloat16:
    fp32 heads are more stable to train, and callers cast their inputs
    to the head's dtype rather than the reverse.
    """
    import torch.nn as nn

    layers: List[Any] = []
    dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def match_dtype(tensor, module):
    """
    Cast `tensor` to `module`'s parameter dtype.

    The vision stack runs in the model's compute dtype (bfloat16) while
    the projection head is float32, and F.linear refuses to mix them
    ("mat1 and mat2 must have the same dtype"). Casting the input rather
    than the head preserves the head's numerical behaviour.
    """
    try:
        p = next(module.parameters())
    except (StopIteration, AttributeError):
        return tensor
    if tensor.dtype != p.dtype or tensor.device != p.device:
        return tensor.to(device=p.device, dtype=p.dtype)
    return tensor


# ════════════════════════════════════════════════════════════════════
#  Adapter interface
# ════════════════════════════════════════════════════════════════════

@dataclass
class GenerationResult:
    """One generated caption plus what produced it."""
    text: str
    mode: str
    seconds: float = 0.0
    min_new_tokens: int = 0
    max_new_tokens: int = 0
    prompt_tokens: int = 0


class ModelAdapter(ABC):
    """
    One model, in one of two states: base weights or fine-tuned.

    `trained` records which, and it travels into the results, so a run on
    base weights can never be reported as a fine-tuned result.
    """

    #: Set by subclasses.
    key: str = ""
    label: str = ""

    #: Which checkpoint load() reads when use_finetuned is set:
    #: "best" — best_model/, written when both stages finished;
    #: "stage1" — stage1_alignment/, the fine-tuned RETRIEVER alone.
    #: The V3.1 grid evaluates stage-1 retrievers with base generators,
    #: and a run cancelled during stage 2 has no best_model at all.
    checkpoint_source: str = "best"
    #: When true, generate() runs with LoRA adapters disabled, so the
    #: same loaded model embeds as the fine-tuned retriever and writes
    #: as the published base generator. Weights with no adapters (CLIP's
    #: MedGemma generator under a stage-1 checkpoint) are already base.
    generate_with_base: bool = False

    def __init__(self, cfg: StudyConfig, use_finetuned: bool = True):
        self.cfg = cfg
        self.spec = cfg.model
        self.use_finetuned = use_finetuned
        self.trained = False

        self.model: Any = None
        self.processor: Any = None
        self.image_projection: Any = None
        self.text_projection: Any = None

        self._device = None

    # ---- properties ----

    @property
    def device(self):
        import torch
        if self._device is None:
            self._device = torch.device(
                self.cfg.device if torch.cuda.is_available() else "cpu"
            )
        return self._device

    @property
    def encoder_tag(self) -> str:
        """Goes into the index metadata and the result records."""
        return "finetuned" if self.trained else "base"

    @property
    def tokenizer(self):
        """The tokenizer the length budget is measured in."""
        return getattr(self.processor, "tokenizer", None)

    # ---- required of every adapter ----

    def checkpoint_dir(self) -> str:
        """The checkpoint load() should read, per checkpoint_source."""
        if self.checkpoint_source == "stage1":
            return self.cfg.paths.stage1_dir
        return self.cfg.paths.best_model_dir

    def generation_weights(self):
        """
        Context for generate(): base weights when generate_with_base is
        set and the backbone carries PEFT adapters, otherwise a no-op.
        disable_adapter() restores the adapters on exit, so retrieval
        embeddings before and after stay fine-tuned.
        """
        from contextlib import nullcontext

        if self.generate_with_base and hasattr(self.model,
                                               "disable_adapter"):
            return self.model.disable_adapter()
        return nullcontext()

    @abstractmethod
    def load(self, *, generator: bool = True) -> None:
        """
        Load weights and processor, and the fine-tuned checkpoint when
        `use_finetuned` is set. Must leave `trained` accurate.

        `generator=False` asks for the retrieval encoder only. It matters
        for CLIP+MedGemma, where stage-1 alignment touches CLIP alone and
        there is no reason to put a 4B generator on the card; the other
        three adapters are a single model and ignore it.
        """

    @abstractmethod
    def _image_features(self, images: Sequence[Image.Image]):
        """
        Backbone image features, differentiable, before projection.

        Shape (n, spec.vision_hidden_size). This is the only image-side
        method an adapter writes; the projection, the dtype cast and the
        no-grad numpy path are shared below so that training and indexing
        cannot drift apart.
        """

    @abstractmethod
    def _text_features(self, texts: Sequence[str]):
        """Backbone caption features, differentiable. (n, text_hidden_size)."""

    @abstractmethod
    def generate(self,
                 image: Image.Image,
                 prompt: str,
                 max_new_tokens: int,
                 min_new_tokens: int = 0) -> str:
        """Generate a caption for one image under a token budget."""

    @abstractmethod
    def generation_loss(self,
                        images: Sequence[Image.Image],
                        prompts: Sequence[str],
                        targets: Sequence[str]):
        """
        Teacher-forced loss for stage 2, with the prompt tokens masked out.

        Only the reference caption is scored: leaving prompt tokens in the
        labels would train the model to reproduce the retrieved
        neighbours, which is the opposite of what the few-shot prompt is
        for.
        """

    # ---- the shared contrastive path ----

    def align_forward(self, images: Sequence[Image.Image],
                      texts: Sequence[str]):
        """
        Project images and captions into the contrastive space.

        Differentiable — this is what stage 1 optimises, and what
        `encode_images`/`encode_texts` call under no_grad, so the
        embeddings in the index are the ones training produced.
        """
        img = self.image_projection(
            match_dtype(self._image_features(images), self.image_projection))
        txt = self.text_projection(
            match_dtype(self._text_features(texts), self.text_projection))
        return img, txt

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """
        Embed images into the contrastive space.

        Returns (n, PROJECTION_DIM) float32. L2-normalisation is left to
        the index so one convention applies everywhere.
        """
        import torch

        with torch.no_grad():
            feats = self._image_features(images)
            out = self.image_projection(match_dtype(feats, self.image_projection))
        return out.detach().float().cpu().numpy()

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed captions into the same space. (n, PROJECTION_DIM) float32."""
        import torch

        with torch.no_grad():
            feats = self._text_features(texts)
            out = self.text_projection(match_dtype(feats, self.text_projection))
        return out.detach().float().cpu().numpy()

    def load_generator(self) -> None:
        """
        Load the generator, if it is a separate model loaded separately.

        A no-op for the three single-model adapters. CLIP+MedGemma
        overrides it so stage 2 can bring MedGemma up after alignment has
        finished with the card.
        """
        return None

    # ---- shared helpers ----

    def hf_kwargs(self) -> Dict[str, Any]:
        """Common from_pretrained arguments, including the gated token."""
        import torch

        kwargs: Dict[str, Any] = {
            "torch_dtype": getattr(torch, self.spec.torch_dtype),
            "device_map": "auto",
        }
        if self.cfg.hf_cache_dir:
            kwargs["cache_dir"] = self.cfg.hf_cache_dir
        if self.spec.gated:
            tok = hf_token()
            if not tok:
                from ..config import TOKEN_FILENAMES, token_file_candidates
                searched = "\n    ".join(token_file_candidates()[:8])
                raise RuntimeError(
                    f"{self.spec.hf_name} is a gated repository and no "
                    f"HuggingFace token was found.\n"
                    f"  Looked at the HF_TOKEN, HUGGING_FACE_HUB_TOKEN, "
                    f"HUGGINGFACEHUB_API_TOKEN and HUGGINGFACE_TOKEN "
                    f"environment variables, then these files:\n"
                    f"    {searched}\n"
                    f"  A token file may be named any of "
                    f"{', '.join(TOKEN_FILENAMES)}. To point at one "
                    f"directly, set HF_TOKEN_FILE=/path/to/hf_token."
                )
            kwargs["token"] = tok
        return kwargs

    def processor_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if self.cfg.hf_cache_dir:
            kwargs["cache_dir"] = self.cfg.hf_cache_dir
        if self.spec.gated:
            tok = hf_token()
            if tok:
                kwargs["token"] = tok
        return kwargs

    def enable_gradient_checkpointing(self, model: Any,
                                      subject: str = "") -> Any:
        """
        Recompute activations in the backward pass instead of storing
        them. Off with MEDVISION_GRAD_CHECKPOINT=0.

        Mathematically identical — same gradient, same schedule — so it
        changes throughput and memory, never a result. It costs roughly
        a third more time per step and buys back most of the activation
        memory, which is what stage 2 of a 4B model spends.

        It does not help with the logits. Gemma3's vocabulary is 262k
        tokens, so `lm_head` over a micro-batch of 8 at ~1k positions is
        several gigabytes before the float32 upcast that cross-entropy
        does, and that tensor is live whatever the checkpointing. When
        stage 2 still runs out of memory, the micro-batch is the lever:
        MEDVISION_MICRO_SCALE_STAGE2 divides it and gradient
        accumulation keeps the effective batch at 32, so lowering it is
        also free of consequence for the result.
        """
        import os

        if os.environ.get("MEDVISION_GRAD_CHECKPOINT", "1").lower() \
                in ("0", "false", "no", "off"):
            return model
        if not hasattr(model, "gradient_checkpointing_enable"):
            return model

        config = getattr(model, "config", None)
        if config is not None and hasattr(config, "use_cache"):
            # The KV cache and checkpointing are mutually exclusive;
            # leaving it on makes transformers warn and silently turn
            # checkpointing back off.
            config.use_cache = False
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:          # older transformers
            model.gradient_checkpointing_enable()
        # With a frozen base and LoRA on top, the checkpointed blocks
        # receive inputs that do not require grad, and the recomputed
        # graph then has nothing to differentiate.
        if hasattr(model, "enable_input_require_grads"):
            try:
                model.enable_input_require_grads()
            except Exception as exc:                    # noqa: BLE001
                logger.warning(f"enable_input_require_grads failed: {exc}")
        logger.info(f"{subject or self.label}: gradient checkpointing on")
        return model

    def attach_lora(self, target_model: Any,
                    target_modules: Optional[Sequence[str]] = None,
                    what: Optional[str] = None) -> Any:
        """
        Wrap a model in LoRA adapters with the study's shared settings.

        `target_modules` defaults to this configuration's own spec, which
        is right whenever the model being wrapped *is* the configuration's
        model. It has to be passed explicitly when an adapter wraps a
        second, different model — the CLIP pipeline's MedGemma generator
        being the case in point: the CLIP spec carries an empty list,
        because the retriever is fine-tuned directly rather than through
        LoRA, and handing that empty list to the generator is what made
        both CLIP configurations fail after a full stage 1.

        No `task_type`. Every model here is image-text, and
        `TaskType.CAUSAL_LM` makes PEFT return a PeftModelForCausalLM
        whose `generate` substitutes its own
        `prepare_inputs_for_generation` — one written for text-only
        models, which can drop `pixel_values` on the way through. A
        plain PeftModel forwards both `forward` and `generate` to the
        wrapped model untouched, with the LoRA layers active because
        they are injected in place. Saving and loading are unaffected.
        """
        modules = list(self.spec.lora_target_modules
                       if target_modules is None else target_modules)
        subject = what or self.label

        # Checked before importing peft: this is a configuration error,
        # and it should be reachable without the library installed so a
        # test can cover it. PEFT's own message for an empty list ("No
        # `target_modules` passed but also no `target_parameters` found")
        # names neither the model nor the configuration, and it arrives
        # only after stage 1 has already run.
        if not modules:
            raise ValueError(
                f"{self.label}: no LoRA target modules for {subject}. "
                f"MODELS['{self.spec.key}'].lora_target_modules is empty, "
                f"which is correct only for a model trained directly "
                f"rather than through LoRA. An adapter wrapping a second "
                f"model must pass that model's own target_modules to "
                f"attach_lora()."
            )

        from peft import LoraConfig, get_peft_model

        lora = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=modules,
            bias="none",
        )
        wrapped = get_peft_model(target_model, lora)
        trainable = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
        total = sum(p.numel() for p in wrapped.parameters())
        self.enable_gradient_checkpointing(wrapped, subject)
        logger.info(
            f"{subject}: LoRA attached — trainable {trainable:,} / "
            f"{total:,} ({100 * trainable / max(total, 1):.2f}%)"
        )
        return wrapped

    def build_projections(self) -> None:
        """Create the image and text projection heads on the right device."""
        self.image_projection = build_projection_head(
            self.spec.vision_hidden_size).to(self.device)
        self.text_projection = build_projection_head(
            self.spec.text_hidden_size).to(self.device)

    # ---- checkpointing ----

    def save_checkpoint(self, directory: str, extra: Optional[Dict] = None) -> None:
        """
        Save what training changed: LoRA adapters (or the full encoder for
        CLIP) plus both projection heads.
        """
        import json

        import torch

        os.makedirs(directory, exist_ok=True)
        self._save_backbone(directory)

        if self.image_projection is not None:
            torch.save(self.image_projection.state_dict(),
                       os.path.join(directory, "image_projection.pt"))
        if self.text_projection is not None:
            torch.save(self.text_projection.state_dict(),
                       os.path.join(directory, "text_projection.pt"))

        with open(os.path.join(directory, "adapter_meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump({
                "model": self.spec.key,
                "model_hf": self.spec.hf_name,
                "label": self.label,
                "projection_dim": PROJECTION_DIM,
                **(extra or {}),
            }, f, indent=2)
        logger.info(f"checkpoint saved: {directory}")

    def load_checkpoint(self, directory: str) -> bool:
        """
        Load a checkpoint. Returns whether one was actually found, so the
        caller can refuse to report base numbers as fine-tuned.
        """
        import torch

        if not self.is_checkpoint(directory):
            return False
        ok = self._load_backbone(directory)

        for name, head in (("image_projection", self.image_projection),
                           ("text_projection", self.text_projection)):
            path = os.path.join(directory, f"{name}.pt")
            if head is not None and os.path.isfile(path):
                head.load_state_dict(torch.load(path, map_location=self.device))
                head.to(self.device)
                logger.info(f"  loaded {name}")
        return ok

    @staticmethod
    def is_checkpoint(directory: str) -> bool:
        """
        Whether a directory holds a loadable checkpoint.

        Existence is not enough: training creates these directories up
        front, and an empty one previously sent PEFT looking for an
        adapter_config.json that was never written.
        """
        if not os.path.isdir(directory):
            return False
        # adapter_meta.json is written last by save_checkpoint, so its
        # presence means the save completed; the rest cover checkpoints
        # whose weights sit in subdirectories.
        markers = ("adapter_meta.json", "adapter_config.json", "config.json",
                   "adapter_model.safetensors", "adapter_model.bin")
        return any(os.path.isfile(os.path.join(directory, m)) for m in markers)

    # ---- subclass hooks ----

    #: Subdirectory the LoRA adapters live in, keeping them separate from
    #: the projection heads saved alongside.
    LORA_SUBDIR = "lora"

    def _save_backbone(self, directory: str) -> None:
        """Default: a PEFT-wrapped model saves its adapters."""
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(
                os.path.join(directory, self.LORA_SUBDIR))

    def _load_backbone(self, directory: str) -> bool:
        """
        Default: load PEFT adapters onto the current model.

        Returns False, loudly, when the directory has projection heads but
        no adapters. V1's LLaVA pipeline silently fell back to base
        weights in that case and reported the result as fine-tuned — a
        smoke test passed on an untrained model.
        """
        from peft import PeftModel

        lora_dir = os.path.join(directory, self.LORA_SUBDIR)
        if not os.path.isfile(os.path.join(lora_dir, "adapter_config.json")):
            # Tolerate a checkpoint written flat rather than under lora/.
            if os.path.isfile(os.path.join(directory, "adapter_config.json")):
                lora_dir = directory
            else:
                logger.warning(
                    f"{self.label}: {directory} holds no LoRA adapters, so "
                    f"the backbone would stay at base weights."
                )
                return False
        self.model = PeftModel.from_pretrained(
            self.model, lora_dir, is_trainable=False
        )
        self.model.eval()
        logger.info(f"  loaded LoRA adapters from {lora_dir}")
        return True

    # ---- what trains in each stage ----

    def prepare_for_stage(self, stage: int) -> List[Any]:
        """
        Set requires_grad for a training stage and return what trains.

        The default suits the three LoRA models: stage 1 trains the LoRA
        adapters together with both projection heads, so the backbone can
        move towards the contrastive objective rather than only the heads
        on top of it; stage 2 trains the LoRA adapters for generation,
        with the projection heads frozen so the index built after stage 1
        stays the index evaluation uses. CLIP+MedGemma overrides this,
        because its encoder and its generator are different models.
        """
        from ._util import freeze

        if self.model is None:
            raise RuntimeError("load() must be called before prepare_for_stage")

        lora_params = [p for n, p in self.model.named_parameters()
                       if "lora_" in n]
        if not lora_params:
            raise RuntimeError(
                f"{self.label}: no LoRA parameters found — attach_lora() was "
                f"not called, so stage {stage} would train nothing."
            )
        for n, p in self.model.named_parameters():
            p.requires_grad = "lora_" in n

        modules: List[Any] = [self.model]
        if stage == 1:
            for head in (self.image_projection, self.text_projection):
                if head is not None:
                    for p in head.parameters():
                        p.requires_grad = True
                    modules.append(head)
        else:
            freeze(self.image_projection)
            freeze(self.text_projection)
        return modules

    def train_mode(self, stage: int) -> None:
        """Put the trainable pieces in train mode, the rest in eval."""
        if self.model is not None:
            self.model.train()
        for head in (self.image_projection, self.text_projection):
            if head is None:
                continue
            head.train() if stage == 1 else head.eval()

    def eval_mode(self) -> None:
        for m in (self.model, self.image_projection, self.text_projection):
            if m is not None:
                m.eval()
