# medvision/generation.py
"""
Prompt construction and generation-length control.

Two generation modes, both reported for every configuration:

  few_shot   the query image plus the top-k retrieved captions as
             in-context examples
  zero_shot  the query image alone, no retrieved context

The zero-shot arm is what makes the few-shot numbers interpretable: it
separates the benefit of retrieval from the model's own captioning
ability, and it is also the arm that is comparable across base and
fine-tuned weights.

Generation length tracks the retrieved captions. A fixed 256-token cap
lets a model pad far past the reference and inflate recall-weighted
metrics while hurting precision; matching the length of the cases the
caption is grounded in keeps output in the same regime as the references.
The budget is computed per query with the model's own tokenizer, so it is
in the same units as max_new_tokens.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

from .config import (LENGTH_CEILING, LENGTH_FLOOR, LENGTH_SLACK)
from .retrieval import Neighbour

logger = logging.getLogger(__name__)

#: Subword tokens per whitespace word, for the no-tokenizer fallback.
_TOKENS_PER_WORD = 1.3

SYSTEM_PROMPT = (
    "You are an experienced radiologist. Describe the findings in the "
    "image in the style of a radiology report. Be specific and concise. "
    "Report only what the image shows."
)

FEW_SHOT_HEADER = (
    "Here are reports for similar cases retrieved from the archive:"
)

QUERY_INSTRUCTION = (
    "Now write the findings for the image above, in the same style and at "
    "a similar length."
)


@dataclass
class LengthBudget:
    """Generation length derived from the retrieved captions."""
    min_new_tokens: int
    max_new_tokens: int
    target_tokens: int
    n_retrieved: int
    mean_retrieved_tokens: int

    @property
    def has_signal(self) -> bool:
        """False when there was no retrieval to measure."""
        return self.max_new_tokens > 0

    def as_dict(self) -> Dict[str, int]:
        return dict(self.__dict__)


def count_tokens(text: str, tokenizer: Optional[Any] = None) -> int:
    """Token count, in the model's own units when a tokenizer is given."""
    if not text:
        return 0
    if tokenizer is not None:
        for kwargs in ({"add_special_tokens": False}, {}):
            try:
                return len(tokenizer.encode(text, **kwargs))
            except TypeError:
                continue
            except Exception:
                break
    return max(1, int(round(len(text.split()) * _TOKENS_PER_WORD)))


def length_budget(neighbours: Sequence[Neighbour],
                  tokenizer: Optional[Any] = None,
                  slack: float = LENGTH_SLACK,
                  floor: int = LENGTH_FLOOR,
                  ceiling: int = LENGTH_CEILING) -> LengthBudget:
    """
    Turn retrieved captions into a (min, max) new-token bracket.

    max sits `slack` above the mean so the model can finish its last
    sentence; min sits the same distance below so it cannot stop after
    one line when the neighbours average eighty tokens.

    With no retrieval the budget reports no signal, and the caller keeps
    its configured default rather than using the zeros here.
    """
    lengths = [count_tokens(n.caption, tokenizer)
               for n in (neighbours or []) if n.caption and n.caption.strip()]
    if not lengths:
        return LengthBudget(0, 0, 0, 0, 0)

    mean = max(1, int(round(sum(lengths) / len(lengths))))
    target = int(max(floor, min(ceiling, mean)))
    hi = int(min(ceiling, round(target * (1.0 + slack))))
    lo = int(max(1, min(target, round(target * (1.0 - slack)))))
    lo = min(lo, hi)
    return LengthBudget(
        min_new_tokens=lo,
        max_new_tokens=hi,
        target_tokens=target,
        n_retrieved=len(lengths),
        mean_retrieved_tokens=mean,
    )


def build_few_shot_text(neighbours: Sequence[Neighbour],
                        include_scores: bool = False) -> str:
    """
    The retrieved cases as in-context examples.

    Similarity scores are left out by default: they are an artefact of
    the retrieval system rather than something a radiologist would write,
    and including them invites the model to echo numbers into the report.
    """
    if not neighbours:
        return ""
    lines = [FEW_SHOT_HEADER]
    for i, n in enumerate(neighbours, start=1):
        if include_scores:
            lines.append(f"Case {i} (similarity {n.score:.3f}): {n.caption}")
        else:
            lines.append(f"Case {i}: {n.caption}")
    return "\n".join(lines)


def build_prompt(neighbours: Sequence[Neighbour],
                 mode: str = "few_shot",
                 include_scores: bool = False) -> str:
    """
    The text half of the prompt. Adapters add the image placeholder in
    whatever form their processor requires.
    """
    if mode not in ("few_shot", "zero_shot"):
        raise ValueError(f"mode must be few_shot or zero_shot, got {mode!r}")

    parts = [SYSTEM_PROMPT]
    if mode == "few_shot" and neighbours:
        parts.append(build_few_shot_text(neighbours, include_scores))
    parts.append(QUERY_INSTRUCTION)
    return "\n\n".join(p for p in parts if p)


def clean_generated(text: str, prompt: Optional[str] = None) -> str:
    """
    Tidy a model's raw output.

    Strips any echoed prompt, the role markers the chat templates leave
    behind, and leading labels like "Findings:" that would otherwise be
    scored as content against the reference.
    """
    out = (text or "").strip()

    if prompt:
        # Some models echo the prompt before their answer.
        idx = out.find(prompt)
        if idx != -1:
            out = out[idx + len(prompt):].strip()

    for marker in ("<|im_end|>", "<|im_start|>", "<end_of_turn>",
                   "<start_of_turn>", "</s>", "<pad>", "ASSISTANT:",
                   "assistant\n", "model\n"):
        out = out.replace(marker, " ")

    out = out.strip()
    for label in ("Findings:", "FINDINGS:", "Report:", "REPORT:",
                  "Impression:", "IMPRESSION:"):
        if out.startswith(label):
            out = out[len(label):].strip()

    return " ".join(out.split())
