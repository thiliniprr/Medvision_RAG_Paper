# medvision/datasets.py
"""
Dataset loading for MIMIC-CXR and ROCOv2.

One loader serves both, driven by the DatasetSpec, so the two datasets
cannot drift apart the way the V1 per-dataset scripts did.

Split handling is resolved at run time and logged, because the two
datasets do not name their splits identically and a mirror can change.
The rules:

  * train      — training data
  * validation — checkpoint selection, every epoch
  * test       — final numbers, read once

If a dataset exposes no test split, a deterministic slice of train is
held out as test (seeded, never overlapping the training rows) and the
record says so, so a missing test split can never be mistaken for a real
one in the results.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from .config import DatasetSpec, StudyConfig

logger = logging.getLogger(__name__)

#: Names a validation split may go by, in priority order.
VAL_ALIASES = ["validation", "validate", "valid", "val", "dev"]
TEST_ALIASES = ["test", "testing", "eval"]
TRAIN_ALIASES = ["train", "training"]

#: Fraction of train held out as test when a dataset has no test split.
#: Batches each worker keeps ready ahead of the GPU.
PREFETCH_FACTOR = 4

#: More workers than this stop helping and start contending for memory
#: bandwidth, which on a Grace-Hopper node is the scarce resource.
# Ceiling on the auto-derived worker count. Roihu gives 72 cores per
# GPU, so a cap of 24 left most of them idle while image decode was the
# bottleneck. The ceiling is not the default: `worker_count` still
# follows the cores the scheduler actually granted, and the site profile
# sets a lower figure, because four configurations sharing one node also
# share its host memory and each worker holds `PREFETCH_FACTOR`
# micro-batches of decoded images.
MAX_WORKERS = 48

HELDOUT_TEST_FRACTION = 0.10


@dataclass
class SplitPlan:
    """Which split each role maps to, and how it was decided."""
    train: str
    validation: str
    test: str
    available: List[str]
    test_is_heldout_from_train: bool = False
    validation_is_heldout_from_train: bool = False

    def describe(self) -> Dict[str, Any]:
        return {
            "available_splits": self.available,
            "train_split": self.train,
            "validation_split": self.validation,
            "test_split": self.test,
            "test_is_heldout_from_train": self.test_is_heldout_from_train,
            "validation_is_heldout_from_train":
                self.validation_is_heldout_from_train,
        }


def _first_present(aliases: Sequence[str], available: Sequence[str]) -> Optional[str]:
    for a in aliases:
        if a in available:
            return a
    return None


def plan_splits(dataset_name: str, cache_dir: Optional[str] = None) -> SplitPlan:
    """
    Decide the train/validation/test mapping for a dataset.

    Raises when there is no usable train split, since nothing can proceed
    without one.
    """
    from datasets import get_dataset_split_names

    available = list(get_dataset_split_names(dataset_name, cache_dir=cache_dir))
    logger.info(f"{dataset_name}: available splits = {available}")

    train = _first_present(TRAIN_ALIASES, available)
    if train is None:
        raise RuntimeError(
            f"{dataset_name} exposes no train split. Available: {available}"
        )

    val = _first_present(VAL_ALIASES, available)
    test = _first_present(TEST_ALIASES, available)

    plan = SplitPlan(train=train, validation=val or train,
                     test=test or train, available=available)

    if val is None:
        plan.validation_is_heldout_from_train = True
        logger.warning(
            f"{dataset_name} has no validation split; holding out part of "
            f"'{train}' for checkpoint selection."
        )
    if test is None:
        plan.test_is_heldout_from_train = True
        logger.warning(
            "=" * 72 + "\n"
            f"{dataset_name} has no test split. A seeded "
            f"{HELDOUT_TEST_FRACTION:.0%} slice of '{train}' will be held "
            f"out as test and excluded from training.\n"
            "Results must state that the test set is a held-out slice of "
            "train, not an official test split.\n" + "=" * 72
        )
    return plan


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "n/a", "null"):
        return ""
    return " ".join(text.split())


def _caption_of(item: Dict[str, Any], spec: DatasetSpec) -> str:
    """Caption for one row, honouring the column priority (findings first)."""
    for col in spec.caption_columns:
        text = _clean_text(item.get(col))
        if text:
            return text
    return ""


def _id_of(item: Dict[str, Any], spec: DatasetSpec, i: int) -> str:
    for col in spec.id_columns:
        v = item.get(col)
        if v not in (None, ""):
            return str(v)
    return f"{spec.key}_{i}"


@dataclass
class Record:
    """One image-caption pair, the unit everything downstream consumes."""
    image: Image.Image
    caption: str
    image_id: str
    index: int
    findings: str = ""
    impression: str = ""

    def as_row(self) -> Dict[str, Any]:
        """Serialisable form (no image) for prediction files."""
        return {
            "image_id": self.image_id,
            "index": self.index,
            "reference": self.caption,
            "findings": self.findings,
            "impression": self.impression,
        }


def load_records(cfg: StudyConfig,
                 role: str,
                 plan: Optional[SplitPlan] = None,
                 max_samples: int = 0) -> List[Record]:
    """
    Load records for one role: "train", "validation" or "test".

    Rows without a usable image or caption are dropped; the count of each
    is logged so a silently shrinking split is visible.
    """
    from datasets import load_dataset

    spec = cfg.dataset
    if plan is None:
        plan = plan_splits(spec.hf_name, cfg.hf_cache_dir)

    split_name = {"train": plan.train,
                  "validation": plan.validation,
                  "test": plan.test}[role]

    ds = load_dataset(spec.hf_name, split=split_name,
                      cache_dir=cfg.hf_cache_dir)
    logger.info(f"{spec.hf_name}[{split_name}] -> {len(ds)} rows (role={role})")

    # When validation or test is carved out of train, partition by a
    # seeded shuffle so the three roles never overlap.
    selected_indices: Optional[List[int]] = None
    if split_name == plan.train and role in ("validation", "test"):
        selected_indices = _heldout_indices(len(ds), role, plan, cfg.seed)
    elif split_name == plan.train and role == "train" and (
            plan.test_is_heldout_from_train
            or plan.validation_is_heldout_from_train):
        selected_indices = _heldout_indices(len(ds), "train", plan, cfg.seed)

    if selected_indices is not None:
        ds = ds.select(selected_indices)
        logger.info(f"  held-out partition for '{role}': {len(ds)} rows")

    records: List[Record] = []
    no_image = no_caption = 0
    for i, item in enumerate(ds):
        if 0 < max_samples <= len(records):
            break
        record = _record_from(item, spec, i)
        if record is None:
            if not isinstance(item.get(spec.image_column), Image.Image):
                no_image += 1
            else:
                no_caption += 1
            continue
        records.append(record)

    logger.info(
        f"  usable: {len(records)} "
        f"(dropped {no_image} without image, {no_caption} without caption)"
    )
    if not records:
        raise RuntimeError(
            f"No usable records for {spec.hf_name}[{split_name}] (role={role}). "
            f"Checked caption columns {spec.caption_columns}."
        )
    return records


def _heldout_indices(n: int, role: str, plan: SplitPlan, seed: int) -> List[int]:
    """
    Partition train indices when validation and/or test come out of train.

    A seeded permutation gives: test slice, then validation slice, then
    the remainder for training. Deterministic, and the three never
    overlap.
    """
    import random

    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)

    cut = 0
    test_idx: List[int] = []
    val_idx: List[int] = []

    if plan.test_is_heldout_from_train:
        k = max(1, int(n * HELDOUT_TEST_FRACTION))
        test_idx = order[cut:cut + k]
        cut += k
    if plan.validation_is_heldout_from_train:
        k = max(1, int(n * HELDOUT_TEST_FRACTION))
        val_idx = order[cut:cut + k]
        cut += k

    train_idx = order[cut:]

    return {"test": test_idx, "validation": val_idx, "train": train_idx}[role]


def _record_from(item: Dict[str, Any], spec: Any,
                 index: int) -> Optional[Record]:
    """One row to a Record, or None when it is unusable."""
    image = item.get(spec.image_column)
    if not isinstance(image, Image.Image):
        return None
    caption = _caption_of(item, spec)
    if not caption:
        return None
    return Record(
        image=image.convert("RGB") if image.mode != "RGB" else image,
        caption=caption,
        image_id=_id_of(item, spec, index),
        index=index,
        findings=_clean_text(item.get("findings")),
        impression=_clean_text(item.get("impression")),
    )


# ════════════════════════════════════════════════════════════════════
#  Lazy, parallel loading
# ════════════════════════════════════════════════════════════════════
#
# `load_records` decodes every image into a list before training starts.
# That is fine for a smoke run and wrong for everything else: 200,000
# decoded chest radiographs do not fit in memory, and decoding them one
# at a time on the main process leaves the GPU waiting on a single core.
# On Roihu that showed up as 1-14% CPU against 17-92% GPU — a whole node
# paying for one decoder.
#
# `RecordSet` is the same thing lazily: it holds the Arrow table and
# decodes a row only when asked, so DataLoader workers decode many rows
# at once while the GPU works on the previous batch.

class RecordSet:
    """
    A split as an indexable, lazily-decoded sequence of Records.

    Implements the torch Dataset protocol without importing torch, so
    the package still imports on a login node with no GPU stack.

    Unusable rows yield None and are dropped by the collate function
    rather than being filtered up front — filtering up front would mean
    decoding everything first, which is the cost this exists to avoid.
    """

    def __init__(self, hf_dataset: Any, spec: Any, name: str = ""):
        self._ds = hf_dataset
        self._spec = spec
        self.name = name

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, index: int) -> Optional[Record]:
        return _record_from(self._ds[int(index)], self._spec, int(index))

    def captions(self) -> List[str]:
        """
        Every caption, without decoding a single image.

        Arrow reads one column without touching the others, so this is
        cheap even where the image column is gigabytes. The retrieval
        index needs the captions long before it needs the pixels.
        """
        columns = [c for c in self._spec.caption_columns
                   if c in self._ds.column_names]
        if not columns:
            return [""] * len(self._ds)
        table = self._ds.select_columns(columns)
        out: List[str] = []
        for row in table:
            text = ""
            for column in columns:
                text = _clean_text(row.get(column))
                if text:
                    break
            out.append(text)
        return out

    def image_ids(self) -> List[str]:
        """
        Every image id, again without decoding images.

        Uses the same `_id_of` the decoder does, over the id columns
        alone, so an id computed here always matches the one on the
        Record — which is what lets evaluation skip an already-generated
        sample without decoding it to find out.
        """
        columns = [c for c in self._spec.id_columns
                   if c in self._ds.column_names]
        if not columns:
            return [_id_of({}, self._spec, i) for i in range(len(self._ds))]
        table = self._ds.select_columns(columns)
        return [_id_of(row, self._spec, i) for i, row in enumerate(table)]


def load_recordset(cfg: StudyConfig,
                   role: str,
                   plan: Optional[SplitPlan] = None,
                   max_samples: int = 0,
                   sample_seed: Optional[int] = None) -> RecordSet:
    """
    A RecordSet for one role — the lazy counterpart of `load_records`.

    Nothing is decoded. The split is resolved, any held-out partition
    applied and the cap imposed, all as index selections on Arrow.
    """
    from datasets import load_dataset

    spec = cfg.dataset
    if plan is None:
        plan = plan_splits(spec.hf_name, cfg.hf_cache_dir)

    split_name = {"train": plan.train,
                  "validation": plan.validation,
                  "test": plan.test}[role]
    ds = load_dataset(spec.hf_name, split=split_name,
                      cache_dir=cfg.hf_cache_dir)

    selected_indices: Optional[List[int]] = None
    if split_name == plan.train and role in ("validation", "test"):
        selected_indices = _heldout_indices(len(ds), role, plan, cfg.seed)
    elif split_name == plan.train and role == "train" and (
            plan.test_is_heldout_from_train
            or plan.validation_is_heldout_from_train):
        selected_indices = _heldout_indices(len(ds), "train", plan, cfg.seed)
    if selected_indices is not None:
        ds = ds.select(selected_indices)

    if 0 < max_samples < len(ds):
        if sample_seed is not None:
            # A seeded random draw, not the first N: the head of a split
            # can be ordered (by patient, modality or source article), so
            # first-N is not a representative sample. Sorted indices keep
            # Arrow access sequential and the row order stable.
            import random as _random
            chosen = sorted(_random.Random(sample_seed).sample(
                range(len(ds)), max_samples))
            ds = ds.select(chosen)
        else:
            ds = ds.select(range(max_samples))

    logger.info(
        f"{spec.hf_name}[{split_name}] role={role}: {len(ds)} rows "
        f"(lazy — decoded by the data workers)"
        + (f" [seeded sample, seed={sample_seed}]"
           if sample_seed is not None and 0 < max_samples else "")
    )
    return RecordSet(ds, spec, name=f"{spec.key}:{role}")


def collate_records(batch: Sequence[Optional[Record]]) -> List[Record]:
    """Drop unusable rows; the batch is simply that bit smaller."""
    return [r for r in batch if r is not None]


def worker_count(requested: int = 0) -> int:
    """
    How many data workers to run.

    `MEDVISION_WORKERS` wins. Otherwise it follows the cores the
    scheduler actually gave this task, leaving one for the main process:
    asking for more workers than cores makes them contend rather than
    help, and asking for far fewer is what left 94% of the CPUs idle.
    """
    explicit = os.environ.get("MEDVISION_WORKERS")
    if explicit:
        try:
            return max(0, int(explicit))
        except ValueError:
            pass
    if requested > 0:
        return requested

    cores = os.environ.get("SLURM_CPUS_PER_TASK")
    if cores:
        try:
            return max(0, min(MAX_WORKERS, int(cores) - 1))
        except ValueError:
            pass
    return max(0, min(MAX_WORKERS, (os.cpu_count() or 3) - 1))


def make_loader(recordset: Any,
                batch_size: int,
                shuffle: bool,
                num_workers: Optional[int] = None,
                seed: int = 42,
                epoch: int = 0,
                drop_last: bool = False) -> Any:
    """
    A DataLoader over a RecordSet, with workers decoding in parallel.

    The settings that matter:

    * `num_workers` turns one decoding core into many. Zero keeps
      everything on the main process — right for a handful of samples,
      ruinous for a real split.
    * `persistent_workers` keeps them alive between epochs; respawning
      twenty times re-imports torch each time.
    * `prefetch_factor` keeps each worker a few batches ahead, so the
      GPU never waits on a decode.
    * `pin_memory` is off deliberately: a batch is a list of PIL images,
      not tensors, so there is nothing to pin. The processors build
      tensors later, inside the adapters.
    * Shuffling is seeded per epoch, so a run resumed after a walltime
      cut sees the order it would have seen anyway.
    """
    import torch
    from torch.utils.data import DataLoader

    workers = worker_count() if num_workers is None else max(0, num_workers)

    kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "collate_fn": collate_records,
        "drop_last": drop_last,
        "pin_memory": False,
    }
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed + epoch)
        kwargs["generator"] = generator
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = PREFETCH_FACTOR
    return DataLoader(recordset, **kwargs)
