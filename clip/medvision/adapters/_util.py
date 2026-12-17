# medvision/adapters/_util.py
"""
Small helpers the adapters share.

Mostly these absorb differences between transformers versions. The
submodule layout of multimodal models has moved more than once —
`model.language_model` became `model.model.language_model` for Gemma 3,
and `vision_tower` is sometimes the SigLIP wrapper and sometimes the
inner vision model — so the adapters ask for a submodule by a list of
candidate paths rather than by one hardcoded attribute chain. A wrong
guess then fails with a readable message instead of an AttributeError
deep inside a forward pass.
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence

logger = logging.getLogger(__name__)


#: Names too generic to search for by suffix. "model" matches dozens of
#: submodules in any transformer, so a search on it would return
#: whichever happened to be shallowest.
_UNSEARCHABLE = {"model", "base_model"}


def unwrap_model(model: Any) -> Any:
    """
    Peel PEFT's wrappers off, returning the real HuggingFace model.

    `get_peft_model` returns a PeftModel whose `.base_model` is a
    LoraModel whose `.model` is the original. Attribute access is
    supposed to forward through both, and mostly does — but each wrapper
    adds a level, and transformers has been moving submodules deeper at
    the same time, so a fixed path like "model.vision_tower" stops
    reaching a tower that now lives at "base_model.model.model.
    vision_tower".
    """
    seen = set()
    while True:
        if id(model) in seen:
            return model
        seen.add(id(model))
        if hasattr(model, "get_base_model"):
            try:
                model = model.get_base_model()
                continue
            except Exception:  # noqa: BLE001
                pass
        inner = getattr(model, "base_model", None)
        if inner is not None and inner is not model:
            model = inner
            continue
        return model


def find_submodule_by_name(root: Any, names: Sequence[str]) -> Optional[Any]:
    """
    The shallowest submodule whose final name component matches.

    `named_modules()` walks the whole tree, so this finds a module
    however deeply wrapping and refactoring have buried it. Shallowest
    wins because the outermost match is the component itself rather than
    something inside it.
    """
    targets = {n.split(".")[-1] for n in names} - _UNSEARCHABLE
    if not targets or not hasattr(root, "named_modules"):
        return None

    best_depth = None
    best_module = None
    for name, module in root.named_modules():
        if not name:
            continue
        if name.split(".")[-1] not in targets:
            continue
        depth = name.count(".")
        if best_depth is None or depth < best_depth:
            best_depth, best_module = depth, module
    if best_module is not None:
        logger.debug(f"located {sorted(targets)} by search at depth "
                     f"{best_depth}")
    return best_module


def resolve_submodule(root: Any, candidates: Sequence[str],
                      what: str = "submodule") -> Any:
    """
    Find a submodule, by path if possible and by search if not.

    Three steps, cheapest first:

      1. the dotted candidate paths, on the model as given
      2. the same, on the model with PEFT's wrappers removed
      3. a search of every submodule for one whose name ends with a
         candidate's last component

    Step 3 is what makes this survive both a PEFT wrapper and a
    transformers release that moves a submodule deeper. Without it,
    attaching LoRA was enough to hide the vision tower:

        AttributeError: could not locate the vision tower on
        PeftModelForCausalLM

    Raises with the paths tried and the attributes present, which is
    what makes a version mismatch diagnosable from a log.
    """
    for base in (root, unwrap_model(root)):
        for path in candidates:
            node = base
            ok = True
            for part in path.split("."):
                if not hasattr(node, part):
                    ok = False
                    break
                node = getattr(node, part)
            if ok and node is not None and node is not base:
                return node

    found = find_submodule_by_name(root, candidates)
    if found is not None:
        return found

    present = [a for a in dir(root) if not a.startswith("_")][:40]
    raise AttributeError(
        f"could not locate the {what} on {type(root).__name__}. "
        f"Tried the paths {list(candidates)} on the model and on its "
        f"unwrapped form, then searched every submodule for a name "
        f"ending in one of "
        f"{sorted({c.split('.')[-1] for c in candidates} - _UNSEARCHABLE)}. "
        f"Available attributes include: {present}"
    )


def mean_pool(hidden, attention_mask=None):
    """
    Mean over the sequence, honouring the attention mask.

    Padding tokens carry arbitrary values, so including them makes an
    embedding depend on the batch's longest caption. Masked pooling is
    the reason a text embedding is reproducible one caption at a time or
    in a batch of 32.
    """
    if attention_mask is None:
        return hidden.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


def pooled_or_mean(output, attention_mask=None):
    """
    Prefer a model's own pooled output, fall back to masked mean.

    Some vision towers expose `pooler_output`, some do not, and whether
    they do changes between transformers releases.
    """
    pooled = getattr(output, "pooler_output", None)
    if pooled is not None:
        return pooled
    hidden = getattr(output, "last_hidden_state", None)
    if hidden is None:
        raise ValueError(
            f"{type(output).__name__} exposes neither pooler_output nor "
            f"last_hidden_state; cannot pool it into an embedding."
        )
    return mean_pool(hidden, attention_mask)


def collapse_patches(pixel_values):
    """
    Reduce an any-resolution pixel tensor to one view per image.

    LLaVA-OneVision's processor tiles each image and returns
    (batch, patches, 3, H, W). Generation wants all the tiles; a single
    retrieval embedding does not, and averaging tiles of different crops
    blurs the embedding. Index 0 is the whole image resized, which is the
    view that corresponds to what the other three models embed.
    """
    if hasattr(pixel_values, "ndim") and pixel_values.ndim == 5:
        return pixel_values[:, 0]
    return pixel_values


def squeeze_patch_batch(pixel_values, batch_size: int):
    """
    Undo the processor's flattening of a tiled batch, when it occurs.

    Some versions return (batch * patches, 3, H, W) with no patch axis.
    If the leading dimension is a clean multiple of the batch, reshape so
    `collapse_patches` can take the first view of each image.
    """
    if not hasattr(pixel_values, "ndim") or pixel_values.ndim != 4:
        return pixel_values
    lead = pixel_values.shape[0]
    if batch_size > 0 and lead != batch_size and lead % batch_size == 0:
        per = lead // batch_size
        return pixel_values.reshape(batch_size, per, *pixel_values.shape[1:])
    return pixel_values


def trainable_parameters(*modules) -> List[Any]:
    """Collect requires_grad parameters across several modules, in order."""
    params: List[Any] = []
    seen = set()
    for m in modules:
        if m is None:
            continue
        for p in m.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return params


def generation_kwargs(tokenizer: Optional[Any] = None) -> dict:
    """
    The study's decoding settings, identical for all four models.

    Nothing here is tuned per model: a decoding difference would show up
    in the metrics as a model difference.
    """
    from ..config import (GEN_DO_SAMPLE, GEN_NUM_BEAMS,
                          GEN_REPETITION_PENALTY, GEN_TEMPERATURE, GEN_TOP_P)

    kwargs = {
        "do_sample": GEN_DO_SAMPLE,
        "num_beams": GEN_NUM_BEAMS,
        "repetition_penalty": GEN_REPETITION_PENALTY,
    }
    if GEN_DO_SAMPLE:
        kwargs["temperature"] = GEN_TEMPERATURE
        kwargs["top_p"] = GEN_TOP_P
    if tokenizer is not None:
        pad = getattr(tokenizer, "pad_token_id", None)
        if pad is None:
            pad = getattr(tokenizer, "eos_token_id", None)
        if pad is not None:
            kwargs["pad_token_id"] = pad
    return kwargs


def freeze(module: Optional[Any]) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = False
