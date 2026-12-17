# medvision/adapters/_chatvlm.py
"""
The chat-style vision-language path, shared by three of the four models.

MedGemma, LLaVA-OneVision and the MedGemma generator behind CLIP all work
the same way: a chat template places an image placeholder, the processor
pairs the placeholder with pixel values, and `generate` continues from
the prompt. Only the fallback placeholder token and the model class
differ. Writing it once is the whole point of V2 — in V1 these three code
paths were separate copies and three distinct bugs lived in them.

Two quirks are encoded here because each cost a run:

1. The processors pair text and images strictly. Calling one as
   `processor(text=".", images=[img])` raises

       ValueError: Prompt contained 0 image tokens but received 1 images

   because the prompt needs one placeholder per image. A retrieval
   embedding has no prompt at all, so the text path is bypassed and
   `processor.image_processor` is called directly.

2. LLaVA-OneVision tiles images and returns (batch, patches, 3, H, W).
   Generation wants every tile; a single retrieval embedding does not, so
   `collapse=True` takes the whole-image view.

The matching dtype quirk — a bfloat16 vision tower feeding a float32
projection head — is handled by `base.match_dtype` at the single point
where the two meet.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from ..generation import SYSTEM_PROMPT
from ._util import (collapse_patches, mean_pool, pooled_or_mean,
                    resolve_submodule, squeeze_patch_batch)

logger = logging.getLogger(__name__)

#: Candidate attribute paths, newest transformers layout first. The
#: submodule layout has moved across releases — `language_model` became
#: `model.language_model` for Gemma 3 — so adapters ask by candidate list
#: and get a readable error instead of an AttributeError mid-forward.
VISION_TOWER_PATHS = ("vision_tower", "model.vision_tower",
                      "vision_model", "model.vision_model")
LANGUAGE_MODEL_PATHS = ("model.language_model", "language_model.model",
                        "language_model", "model")

#: Placeholder each family uses when a chat template is unavailable.
GEMMA_IMAGE_TOKEN = "<start_of_image>"
LLAVA_IMAGE_TOKEN = "<image>"


def load_vlm(hf_name: str,
             hf_kwargs: Dict[str, Any],
             processor_kwargs: Dict[str, Any],
             model_class: Optional[Any] = None) -> Tuple[Any, Any]:
    """
    Load an image-text model and its processor.

    Returns (model, processor) — that order, always. V1 unpacked a
    comparable helper backwards in one place and spent a run on
    `TypeError: load_base_model() missing 1 required positional argument`
    followed by a processor being used as a model, so the order is fixed
    here and never varied.
    """
    from transformers import AutoProcessor

    if model_class is None:
        from transformers import AutoModelForImageTextToText as model_class

    logger.info(f"loading {hf_name}")
    model = model_class.from_pretrained(hf_name, **hf_kwargs)
    processor = AutoProcessor.from_pretrained(hf_name, **processor_kwargs)
    model.eval()
    return model, processor


# ════════════════════════════════════════════════════════════════════
#  Retrieval features
# ════════════════════════════════════════════════════════════════════

def image_pixel_values(processor: Any, images: Sequence[Image.Image],
                       device: Any, dtype: Any, collapse: bool = False):
    """
    Pixel values for embedding, taking the image path only.

    `processor.image_processor` skips the text/image pairing check that
    makes the full processor raise on an image with no prompt.
    """
    rgb = [im.convert("RGB") if im.mode != "RGB" else im for im in images]
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        raise RuntimeError(
            "processor exposes no image_processor; cannot embed images "
            "without building a prompt with image placeholders."
        )
    batch = image_processor(images=rgb, return_tensors="pt")
    pixel_values = batch["pixel_values"]
    if collapse:
        pixel_values = squeeze_patch_batch(pixel_values, len(rgb))
        pixel_values = collapse_patches(pixel_values)
    return pixel_values.to(device=device, dtype=dtype)


def vision_features(model: Any, processor: Any, images: Sequence[Image.Image],
                    device: Any, dtype: Any, collapse: bool = False,
                    paths: Sequence[str] = VISION_TOWER_PATHS):
    """
    Pooled vision-tower features for a batch of images — differentiable.

    No no_grad here: stage 1 backpropagates through this, and the no-grad
    path for index building wraps it in the shared adapter base. Two
    copies of the forward pass, one with gradients and one without, is how
    an index ends up built from a different computation than the one that
    was trained.
    """
    tower = resolve_submodule(model, paths, "vision tower")
    pixel_values = image_pixel_values(processor, images, device, dtype,
                                      collapse=collapse)
    return pooled_or_mean(tower(pixel_values=pixel_values))


def text_features(model: Any, processor: Any, texts: Sequence[str],
                  device: Any, max_length: int,
                  paths: Sequence[str] = LANGUAGE_MODEL_PATHS):
    """Pooled language-model features for a batch of captions."""
    lm = resolve_submodule(model, paths, "language model")
    tokenizer = processor.tokenizer
    batch = tokenizer(list(texts), return_tensors="pt", padding=True,
                      truncation=True, max_length=max_length).to(device)
    call = {"input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"]}
    # A bare decoder returns last_hidden_state; a ...ForCausalLM wrapper
    # returns logits and only exposes hidden states when asked. Which of
    # the two `paths` resolves to varies by transformers version, so ask
    # for hidden states and accept either shape.
    try:
        out = lm(output_hidden_states=True, **call)
    except TypeError:
        out = lm(**call)

    hidden = getattr(out, "last_hidden_state", None)
    if hidden is None:
        states = getattr(out, "hidden_states", None)
        if not states:
            raise ValueError(
                f"{type(lm).__name__} returned neither last_hidden_state nor "
                f"hidden_states; cannot build a caption embedding from it."
            )
        hidden = states[-1]
    return mean_pool(hidden, batch["attention_mask"])


# ════════════════════════════════════════════════════════════════════
#  Prompting
# ════════════════════════════════════════════════════════════════════

def build_messages(prompt: str,
                   system_prompt: Optional[str] = SYSTEM_PROMPT
                   ) -> List[Dict[str, Any]]:
    """Chat messages with exactly one image placeholder."""
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        })
    messages.append({
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ],
    })
    return messages


def prepare_generation_inputs(processor: Any, image: Image.Image, prompt: str,
                              device: Any,
                              image_token: str = GEMMA_IMAGE_TOKEN,
                              system_prompt: Optional[str] = SYSTEM_PROMPT
                              ) -> Dict[str, Any]:
    """
    Tokenise one image-and-prompt pair.

    The chat template is the documented route and keeps the placeholder
    count right. Processors without a usable template fall back to an
    explicit placeholder token, which is what the template itself emits.
    """
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    messages = build_messages(prompt, system_prompt)

    if hasattr(processor, "apply_chat_template"):
        try:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            if "pixel_values" not in inputs:
                # Some versions template the text but drop the image.
                text = processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False)
                inputs = processor(text=text, images=[rgb],
                                   return_tensors="pt")
            return {k: v.to(device) for k, v in inputs.items()
                    if hasattr(v, "to")}
        except (TypeError, ValueError, KeyError) as exc:
            logger.warning(f"chat template unusable ({exc}); using fallback")

    text = f"{image_token}\n{prompt}"
    inputs = processor(text=text, images=[rgb], return_tensors="pt")
    return {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}


# ════════════════════════════════════════════════════════════════════
#  Training and generation
# ════════════════════════════════════════════════════════════════════

def image_token_id(processor: Any, model: Any = None) -> Optional[int]:
    """
    The id of the image placeholder token, or None if it can't be found.

    Needed because the placeholder count in the prompt must equal the
    number of features the vision tower produces, so these tokens are
    the one part of a sequence that must never be truncated away.
    """
    for holder in (model, getattr(model, "config", None), processor):
        if holder is None:
            continue
        for attr in ("image_token_index", "image_token_id"):
            value = getattr(holder, attr, None)
            if isinstance(value, int) and value >= 0:
                return value

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return None
    for candidate in (getattr(processor, "image_token", None),
                      GEMMA_IMAGE_TOKEN, LLAVA_IMAGE_TOKEN):
        if not isinstance(candidate, str) or not candidate:
            continue
        try:
            value = tokenizer.convert_tokens_to_ids(candidate)
        except Exception:                               # noqa: BLE001
            continue
        if isinstance(value, int) and value >= 0 \
                and value != getattr(tokenizer, "unk_token_id", None):
            return value
    return None


def trim_keeping_images(ids: Any, labels: Any, limit: int,
                        img_id: Optional[int]) -> Any:
    """
    Trim a sequence to `limit` without ever dropping an image token.

    The old behaviour was `ids[-limit:]`, which trims from the front —
    and the image block sits at the front of both chat templates. On
    MIMIC-CXR, where three retrieved reports make a long prompt, that cut
    straight through the placeholders and the model raised

        ValueError: Image features and image tokens do not match,
                    tokens: 4996, features: 29592

    hours into a run. Here the placeholders are all kept and the earliest
    *text* tokens go instead, which was the original intent: the caption
    and the instruction nearest it matter more than the first retrieved
    example.

    If the image block alone meets or exceeds the limit, the sequence is
    returned whole. Keeping it valid matters more than keeping it short —
    a sequence with the wrong placeholder count cannot be run at all.
    """
    import torch

    if ids.shape[0] <= limit:
        return ids, labels

    keep = torch.zeros_like(ids, dtype=torch.bool)
    if img_id is not None:
        keep |= ids == img_id
    n_image = int(keep.sum())

    budget = limit - n_image
    if budget <= 0:
        return ids, labels

    text_positions = (~keep).nonzero(as_tuple=True)[0]
    keep[text_positions[-budget:]] = True
    kept = keep.nonzero(as_tuple=True)[0]
    return ids[kept], labels[kept]


def batch_pixel_values(values: List[Any]) -> Any:
    """
    Stack per-sample `pixel_values` that may carry different tile counts.

    LLaVA-OneVision tiles by aspect ratio, so one sample's tensor is
    (1, tiles, C, H, W) with `tiles` varying per image. Concatenating on
    the batch dimension then fails the moment two images in a micro-batch
    tile differently:

        RuntimeError: Sizes of tensors must match except in dimension 0.
                      Expected size 7 but got size 5

    transformers slices each sample back to its own tile count using
    `image_sizes`, so the correct batching pads the tile dimension up to
    the batch maximum rather than concatenating along it. The padding is
    never read: each sample's `image_sizes` entry bounds what the model
    takes.
    """
    import torch

    if not values:
        return None
    if values[0].dim() != 5:
        # (1, C, H, W): one fixed view per image, nothing to reconcile.
        return torch.cat(values, dim=0)

    tiles = max(v.shape[1] for v in values)
    padded = []
    for v in values:
        if v.shape[1] < tiles:
            shape = (v.shape[0], tiles - v.shape[1]) + tuple(v.shape[2:])
            v = torch.cat([v, v.new_zeros(shape)], dim=1)
        padded.append(v)
    return torch.cat(padded, dim=0)


def limit_image_tiling(processor: Any, label: str = "",
                       model: Any = None) -> Optional[int]:
    """
    Hold anyres tiling to a single view.

    LLaVA-OneVision tiles each image against `image_grid_pinpoints`, and
    a chest radiograph came out as 29,592 image features — against a
    512-token caption budget. Every one of those needs a placeholder in
    the prompt, and placeholders cannot be trimmed, so the sequence
    cannot be brought back down afterwards: the only way to make stage 2
    tractable is to stop the tiling at source.

    One view per image also makes the image-token count constant across
    samples, so a micro-batch's memory stops depending on the aspect
    ratios that happen to land in it. It does reduce LLaVA's effective
    input resolution, which belongs in the paper's threats to validity
    rather than being silently absorbed — hence the log line.

    Both the processor and the model have to be pinned, and `model` is
    not optional in practice. The processor decides how many tiles are
    produced; the model independently recomputes how many it expects,
    from `image_sizes` against its own `config.image_grid_pinpoints`,
    and splits the vision tower's output by that count. Pinning only
    the processor makes the two disagree and the split fails:

        RuntimeError: split_with_sizes expects split_sizes to sum
        exactly to 16 ... but got split_sizes=[5, 5, 5, 5, 5, 5, 5, 5]

    where 16 is 8 samples x 2 pinned tiles and 5 is what the unpinned
    config still expected. The argument defaults to None only so that a
    caller without a loaded model yet gets the processor pinned rather
    than a TypeError; it then has to call again with the model.
    """
    processor_image = getattr(processor, "image_processor", None)
    if processor_image is None:
        return None
    before = getattr(processor_image, "image_grid_pinpoints", None)
    if not before:
        return None

    size = getattr(processor_image, "size", None) or {}
    if not isinstance(size, dict):
        size = {}
    height = size.get("height") or size.get("shortest_edge") or 384
    width = size.get("width") or height
    pinned = [[int(height), int(width)]]
    processor_image.image_grid_pinpoints = pinned

    # The model's own copy, which is what get_image_features splits by.
    config = getattr(model, "config", None)
    if config is None:
        logger.warning(
            f"{label}: image tiling pinned on the processor but no model "
            f"was passed, so the model's config.image_grid_pinpoints is "
            f"unchanged and the two will disagree; call "
            f"limit_image_tiling again with the model")
    else:
        for holder in (config, getattr(config, "vision_config", None)):
            if holder is not None and getattr(
                    holder, "image_grid_pinpoints", None):
                holder.image_grid_pinpoints = list(pinned)

    logger.info(
        f"{label}: image tiling held to a single {height}x{width} view "
        f"(was {len(before)} grid pinpoints) — anyres tiling produced "
        f"tens of thousands of image tokens per image, which no caption "
        f"budget can accommodate")
    return len(before)


def generation_loss(model: Any, processor: Any, images: Sequence[Image.Image],
                    prompts: Sequence[str], targets: Sequence[str],
                    device: Any, max_seq_length: int,
                    image_token: str = GEMMA_IMAGE_TOKEN):
    """
    Teacher-forced loss over the reference caption only.

    These processors pair text and images strictly, so each example goes
    through the chat template on its own and the batch is padded here.
    Prompt tokens are labelled -100: scoring them would train the model to
    reproduce the retrieved neighbours quoted in the prompt, which is the
    opposite of what the few-shot prompt is for.
    """
    import torch

    tokenizer = processor.tokenizer
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    eos = tokenizer.eos_token or ""

    input_ids: List[Any] = []
    labels: List[Any] = []
    pixel_values: List[Any] = []
    extra_keys: Dict[str, List[Any]] = {}
    limit = max_seq_length * 2
    img_id = image_token_id(processor, model)

    for image, prompt, target in zip(images, prompts, targets):
        inputs = prepare_generation_inputs(processor, image, prompt, device,
                                           image_token=image_token)
        prompt_ids = inputs["input_ids"][0]
        target_ids = tokenizer(
            target + eos,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_length,
        )["input_ids"][0].to(device)

        ids = torch.cat([prompt_ids, target_ids])
        lab = torch.cat([torch.full_like(prompt_ids, -100), target_ids])
        ids, lab = trim_keeping_images(ids, lab, limit, img_id)

        input_ids.append(ids)
        labels.append(lab)
        if "pixel_values" in inputs:
            pixel_values.append(inputs["pixel_values"])
        # LLaVA-OneVision also needs image_sizes to un-tile the patches.
        for key in ("image_sizes",):
            if key in inputs:
                extra_keys.setdefault(key, []).append(inputs[key])

    width = max(x.shape[0] for x in input_ids)
    n = len(input_ids)
    padded_ids = torch.full((n, width), pad_id, dtype=torch.long, device=device)
    padded_labels = torch.full((n, width), -100, dtype=torch.long,
                               device=device)
    attention = torch.zeros((n, width), dtype=torch.long, device=device)
    for i, (ids, lab) in enumerate(zip(input_ids, labels)):
        k = ids.shape[0]
        padded_ids[i, :k] = ids
        padded_labels[i, :k] = lab
        attention[i, :k] = 1

    kwargs: Dict[str, Any] = {
        "input_ids": padded_ids,
        "attention_mask": attention,
        "labels": padded_labels,
    }
    if pixel_values:
        kwargs["pixel_values"] = batch_pixel_values(pixel_values)
    for key, values in extra_keys.items():
        kwargs[key] = torch.cat(values, dim=0)
    return model(**kwargs).loss


def generate(model: Any, processor: Any, image: Image.Image, prompt: str,
             device: Any, max_new_tokens: int, min_new_tokens: int = 0,
             image_token: str = GEMMA_IMAGE_TOKEN, **gen_kwargs) -> str:
    """Generate one caption, returning only the newly generated tokens."""
    import torch

    inputs = prepare_generation_inputs(processor, image, prompt, device,
                                       image_token=image_token)
    prompt_len = int(inputs["input_ids"].shape[-1])

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min(min_new_tokens, max_new_tokens),
            **gen_kwargs,
        )
    # Slicing by prompt length is more reliable than string-stripping the
    # decoded prompt, which special tokens perturb. If the model returned
    # only the continuation, there is nothing to strip.
    sequence = output[0]
    if sequence.shape[0] > prompt_len:
        sequence = sequence[prompt_len:]
    return processor.decode(sequence, skip_special_tokens=True).strip()
