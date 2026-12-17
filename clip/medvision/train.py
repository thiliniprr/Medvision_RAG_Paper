# medvision/train.py
"""
Two-stage training, written once for all 8 configurations.

    stage 1   contrastive alignment of images and captions
    index     FAISS index over the training captions, from stage 1's encoder
    stage 2   caption generation conditioned on the top-3 neighbours

Three decisions here are worth stating plainly, because each one changes
what the numbers mean.

**Checkpoint selection is on validation, never test.** Every epoch is
scored on the validation split and the best one is kept. The test split
is opened once, by `evaluate.py`, for the final numbers. Selecting on
test would mean the reported figures were chosen by the thing they
measure, and no amount of averaging repairs that.

**The effective batch is identical across all 8 configurations.** Each
model's micro-batch is whatever fits one card; gradient accumulation
makes up the rest to `EFFECTIVE_BATCH_SIZE`. So a difference in the
results is a difference between models, not between batch sizes.

**Stage 2 retrieves with the query excluded.** The training images are in
the index they are queried against, so the nearest neighbour would
otherwise be the example's own gold caption, and the model would learn
to copy its prompt rather than read the image.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .adapters import ModelAdapter, build_adapter
from .adapters._util import trainable_parameters
from .config import (CONTRASTIVE_TEMPERATURE, MAX_GRAD_NORM, STAGE1_EPOCHS,
                     STAGE1_LR, STAGE1_WARMUP_RATIO, STAGE2_EPOCHS, STAGE2_LR,
                     STAGE2_WARMUP_RATIO, WEIGHT_DECAY, StudyConfig, protocol_caps,
                     EARLY_STOP_PATIENCE,
                     _micro_scale)
from .datasets import (Record, SplitPlan, load_recordset,
                       make_loader, plan_splits, worker_count)
from .generation import build_prompt
from .resume import (Deadline, EPOCH_MARGIN, RunState, StageState,
                     caps_match, claim_run_directory,
                     normalise_caps,
                     TimeBudgetExceeded, beat, finish_heartbeat,
                     load_optimizer, load_state, save_optimizer, save_state,
                     start_heartbeat)
from .retrieval import RetrievalIndex, build_index

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════
#  Reproducibility
# ════════════════════════════════════════════════════════════════════

def set_seed(seed: int) -> None:
    """Seed every generator the run touches."""
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ════════════════════════════════════════════════════════════════════
#  Bookkeeping
# ════════════════════════════════════════════════════════════════════

@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    val_loss: float
    seconds: float
    is_best: bool = False
    #: Median seconds per micro-batch step, first step excluded. This is
    #: what scales linearly with the split size, so it is the basis
    #: plan_runtime.py extrapolates a walltime from — including from a
    #: smoke run of eight examples.
    median_step_seconds: float = 0.0


@dataclass
class StageResult:
    """What one stage produced, written to the run directory as JSON."""
    stage: int
    epochs: List[EpochRecord] = field(default_factory=list)
    best_epoch: int = -1
    best_val_loss: float = float("inf")
    n_train: int = 0
    n_validation: int = 0
    micro_batch: int = 0
    grad_accum: int = 0
    #: The site scale this stage's micro-batch was multiplied by. Stage 1
    #: decides the contrastive negative count, so two runs with different
    #: values here are not the same experiment; stage 2's is neutral.
    micro_scale: float = 1.0
    learning_rate: float = 0.0
    seconds: float = 0.0
    #: Measured, from the best epoch's training pass.
    median_step_seconds: float = 0.0
    micro_steps_per_epoch: int = 0
    #: True when the stage ended on patience rather than the epoch cap.
    early_stopped: bool = False

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["epochs"] = [asdict(e) for e in self.epochs]
        return d


def _median_step(times: Sequence[float]) -> float:
    """
    Median step time, with the first step dropped.

    The first step of a run pays for CUDA context setup, kernel
    autotuning and the first allocation of every buffer, and is several
    times the steady-state cost. Including it would inflate every
    walltime estimate built on this number. The median rather than the
    mean because a single long step — a checkpoint flush, a contended
    filesystem — should not move it.
    """
    usable = list(times)[1:] if len(times) > 1 else list(times)
    if not usable:
        return 0.0
    usable.sort()
    mid = len(usable) // 2
    if len(usable) % 2:
        return float(usable[mid])
    return float((usable[mid - 1] + usable[mid]) / 2.0)


def _build_scheduler(optimizer: Any, total_steps: int, warmup_ratio: float):
    """Linear warmup into cosine decay, the same schedule for every model."""
    from torch.optim.lr_scheduler import LambdaLR

    warmup = max(1, int(total_steps * warmup_ratio))

    def curve(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, curve)


# ════════════════════════════════════════════════════════════════════
#  Stage 1 — contrastive alignment
# ════════════════════════════════════════════════════════════════════

#: How many non-finite steps a stage tolerates before it gives up.
#: A couple can be one pathological sample; a stage that keeps
#: producing them is not training, and running it to the end costs
#: hours for a checkpoint that will never be written.
MAX_NONFINITE_STEPS = 8  # kept for reference; the live rule is _give_up

#: When to stop a stage over non-finite steps. Not a total count: on
#: 2026-12-12 BLIP-2 (both corpora) and LLaVA on ROCOv2 had a finite
#: loss throughout and a NaN gradient on 1.4-2.4% of steps. Skipping
#: those updates kept the weights clean and training was progressing,
#: but a total cap of 8 killed all three runs within six minutes.
#: Skipping a step with a non-finite gradient is what torch's GradScaler
#: does in mixed precision; it only signals divergence when frequent or
#: back to back.
MAX_CONSECUTIVE_NONFINITE = 20
MAX_NONFINITE_FRACTION = 0.10
NONFINITE_MIN_STEPS = 200

#: Steps skipped per stage, for the log line and the training record.
SKIPPED_STEPS = {1: 0, 2: 0}


def _give_up(total: int, consecutive: int, steps: int) -> bool:
    """Whether non-finite steps mean divergence rather than noise."""
    if consecutive > MAX_CONSECUTIVE_NONFINITE:
        return True
    return steps >= NONFINITE_MIN_STEPS and total / steps > MAX_NONFINITE_FRACTION


def _peak_memory() -> str:
    """Peak GPU memory since the last call, then reset — the headroom
    figure needed before any micro-batch can safely be raised."""
    try:
        import torch
        if not torch.cuda.is_available():
            return "peak mem n/a"
        peak = torch.cuda.max_memory_allocated() / 2**30
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.reset_peak_memory_stats()
        return f"peak {peak:.1f}/{total:.0f} GiB"
    except Exception:  # noqa: BLE001 — a log line must never stop training
        return "peak mem n/a"


def out_of_patience(epoch: int, best_epoch: int, patience: int) -> bool:
    """
    Early stopping: true once `patience` consecutive epochs have ended
    without a new best. patience <= 0 disables it. best_epoch < 1 means
    no finite validation loss yet (NaN epochs raise before this runs,
    but the guard keeps the predicate total).
    """
    if patience <= 0 or best_epoch < 1:
        return False
    return epoch - best_epoch >= patience


class NonFiniteLoss(RuntimeError):
    """
    A stage produced non-finite losses and cannot train.

    Raised in place of the old "completed no epochs", which is what
    this condition used to look like from the outside. BLIP-2 on
    MIMIC-CXR ran ten epochs at 12.5 minutes each on 2026-12-11, every
    one of them `train nan val nan`, and then failed with a message
    about completing no epochs: two hours of GPU for no checkpoint and
    a misleading diagnosis.

    The mechanism is worth stating, because gradient clipping looks
    like protection against it and is the opposite. `clip_grad_norm_`
    computes a total norm, derives `clip_coef = max_norm / norm`, and
    multiplies every gradient by it. A single non-finite gradient makes
    the norm non-finite, so the coefficient is non-finite, so *every*
    gradient becomes non-finite, so the optimizer writes NaN into every
    trainable weight. From then on every forward is NaN, training and
    validation alike, and no later epoch can recover. One bad step
    ends the run.

    So the guards below keep NaN out of the gradients rather than
    trying to recover from it: a non-finite loss skips its backward, and
    a non-finite gradient norm skips the optimizer step.
    """


def contrastive_loss(image_emb: Any, text_emb: Any,
                     temperature: float = CONTRASTIVE_TEMPERATURE):
    """
    Symmetric InfoNCE over a batch, in both directions.

    Each image's caption is its positive and the other captions in the
    micro-batch are the negatives. No hard-negative mining and no PCA
    whitening: both were dropped from the study on purpose, so the
    alignment objective is the same for all 8 configurations.

    Note this means the number of negatives is the *micro*-batch, not the
    effective batch — gradient accumulation cannot share negatives across
    accumulation steps. That is a property of the method, identical for
    every model, and is recorded in the run metadata.
    """
    import torch
    import torch.nn.functional as F

    img = F.normalize(image_emb.float(), dim=-1)
    txt = F.normalize(text_emb.float(), dim=-1)
    logits = img @ txt.t() / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels)
                  + F.cross_entropy(logits.t(), labels))


def _stage1_epoch(adapter: ModelAdapter, loader: Any,
                  optimizer: Any, scheduler: Any, micro_batch: int,
                  grad_accum: int, train: bool) -> float:
    import torch
    from tqdm import tqdm

    if train:
        adapter.train_mode(1)
    else:
        adapter.eval_mode()

    batches = loader
    n_batches = len(loader)
    total, counted = 0.0, 0
    params = (trainable_parameters(*adapter.prepare_for_stage(1))
              if train else [])

    if train:
        optimizer.zero_grad(set_to_none=True)

    step_times: List[float] = []
    desc = "stage 1 train" if train else "stage 1 val"
    nonfinite = 0
    consecutive = 0
    for i, batch in enumerate(tqdm(batches, desc=desc, leave=False)):
        images = [r.image for r in batch]
        texts = [r.caption for r in batch]
        if len(batch) < 2:
            # A single example has no negatives, so InfoNCE is degenerate.
            continue

        step_started = time.time()
        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            img_emb, txt_emb = adapter.align_forward(images, texts)
            loss = contrastive_loss(img_emb, txt_emb)

        if not torch.isfinite(loss):
            # Never let this reach backward: see NonFiniteLoss.
            nonfinite += 1
            consecutive += 1
            if nonfinite <= 3:
                # Name the records, not just the step. Without the ids
                # a NaN says only that one happened; with them the
                # offending samples can be pulled out and inspected,
                # which is the difference between a diagnosis and
                # another round of guessing.
                ids = [getattr(r, "image_id", "?") for r in batch]
                lengths = [len(getattr(r, "caption", "") or "")
                           for r in batch]
                logger.warning(
                    f"  stage 1 step {i + 1}: loss is "
                    f"{float(loss.detach())}, skipping the step\n"
                    f"    image embeddings finite: "
                    f"{bool(torch.isfinite(img_emb).all())}, text "
                    f"embeddings finite: "
                    f"{bool(torch.isfinite(txt_emb).all())}\n"
                    f"    image_ids: {ids}\n"
                    f"    caption lengths: {lengths}")
            if train:
                optimizer.zero_grad(set_to_none=True)
            if _give_up(nonfinite, consecutive, i + 1):
                raise NonFiniteLoss(
                    f"stage 1: {nonfinite} non-finite losses in "
                    f"{i + 1} step(s). The encoder is producing NaN or "
                    f"Inf embeddings, so alignment cannot train. "
                    f"Reproduce with "
                    f"MEDVISION_GRAD_CHECKPOINT=0 and a smoke run to "
                    f"isolate it, and check the model's dtype against "
                    f"its vision tower.")
            continue

        if train:
            (loss / grad_accum).backward()
            if (i + 1) % grad_accum == 0 or (i + 1) == n_batches:
                norm = torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
                if torch.isfinite(norm):
                    optimizer.step()
                    scheduler.step()
                    consecutive = 0
                else:
                    # clip_grad_norm_ has already multiplied every
                    # gradient by a non-finite coefficient; stepping
                    # here is what poisons the weights for good.
                    nonfinite += 1
                    consecutive += 1
                    logger.warning(
                        f"  stage 1 step {i + 1}: gradient norm is "
                        f"{float(norm)}, skipping the optimizer step "
                        f"to keep NaN out of the weights")
                    if _give_up(nonfinite, consecutive, i + 1):
                        raise NonFiniteLoss(
                            f"stage 1: {nonfinite} non-finite gradient "
                            f"norms in {i + 1} step(s); training is "
                            f"diverging rather than learning.")
                optimizer.zero_grad(set_to_none=True)

        total += float(loss.detach())
        counted += 1
        step_times.append(time.time() - step_started)

        # Rate-limited inside beat(), so calling it every step is cheap.
        beat(stage=1, step=i + 1, total_steps=n_batches,
             loss=round(total / max(1, counted), 4),
             mode="train" if train else "validation")

    if train and nonfinite:
        SKIPPED_STEPS[1] += nonfinite
        logger.info(f"  stage 1: {nonfinite} step(s) skipped this epoch "
                    f"for a non-finite gradient or loss "
                    f"({100.0 * nonfinite / max(1, counted + nonfinite):.1f}%)")
    return total / max(1, counted), _median_step(step_times)


def _run_stage(stage: int,
               adapter: ModelAdapter,
               cfg: StudyConfig,
               epoch_fn: Any,
               n_train: int,
               n_val: int,
               micro: int,
               accum: int,
               learning_rate: float,
               total_epochs: int,
               warmup_ratio: float,
               checkpoint_dir: str,
               deadline: Deadline,
               state: RunState,
               extra_log: str = "") -> StageResult:
    """
    Run one training stage, resuming and stopping on the clock.

    Both stages differ only in what one epoch does, so the loop — best-on
    -validation checkpointing, the learning-rate schedule, the resume
    bookkeeping and the walltime check — is written once here. In V1 the
    equivalent logic was duplicated per model and drifted.

    Raises `TimeBudgetExceeded` when the next epoch would not fit, having
    first written everything needed to continue in another job.
    """
    import torch

    stage_state: StageState = state.stage(stage)

    params = trainable_parameters(*adapter.prepare_for_stage(stage))
    if not params:
        raise RuntimeError(
            f"{adapter.label}: stage {stage} has no trainable parameters."
        )

    optimizer = torch.optim.AdamW(params, lr=learning_rate,
                                  weight_decay=WEIGHT_DECAY)
    steps_per_epoch = max(1, math.ceil(n_train / micro / accum))
    scheduler = _build_scheduler(optimizer, steps_per_epoch * total_epochs,
                                 warmup_ratio)

    result = StageResult(
        stage=stage, n_train=n_train, n_validation=n_val, micro_batch=micro,
        grad_accum=accum, micro_scale=_micro_scale(stage),
        learning_rate=learning_rate,
        micro_steps_per_epoch=math.ceil(n_train / micro))
    # Carry forward what earlier links in the chain already did.
    result.epochs = [EpochRecord(**e) for e in stage_state.history]
    result.best_epoch = stage_state.best_epoch
    result.best_val_loss = stage_state.best_val_loss
    result.median_step_seconds = stage_state.median_step_seconds
    result.seconds = stage_state.seconds_spent

    done = stage_state.epochs_completed
    if done:
        # Restore the checkpoint from the best epoch so far, then the
        # optimizer, so the schedule continues rather than restarting.
        if adapter.load_checkpoint(checkpoint_dir):
            logger.info(f"stage {stage}: reloaded checkpoint from "
                        f"{checkpoint_dir}")
        load_optimizer(cfg.paths.run_dir, stage, optimizer, scheduler)

    started = time.time()
    logger.info(
        f"stage {stage}: {n_train} train / {n_val} val, micro-batch {micro} "
        f"x accum {accum} = {micro * accum} effective, epochs "
        f"{done + 1}-{total_epochs}, lr {learning_rate}{extra_log}"
    )
    logger.info(f"  {deadline.describe()}")

    for epoch in range(done + 1, total_epochs + 1):
        # Will this epoch fit? The best estimate is the last one that ran,
        # in this process or a previous link. The first epoch of a process
        # also pays for weight loading, so a fresh process with no history
        # is given the benefit of the doubt and simply starts.
        estimate = stage_state.last_epoch_seconds
        if estimate > 0 and not deadline.fits(estimate * EPOCH_MARGIN):
            save_optimizer(cfg.paths.run_dir, stage, optimizer, scheduler)
            save_state(cfg.paths.run_dir, state)
            logger.warning(
                f"stage {stage}: stopping before epoch {epoch} — it needs "
                f"about {estimate / 3600.0:.2f} h and "
                f"{deadline.seconds_left / 3600.0:.2f} h remain."
            )
            raise TimeBudgetExceeded(stage, epoch - 1)

        t0 = time.time()
        train_loss, step_seconds = epoch_fn(optimizer, scheduler, True, epoch)
        val_loss, _ = epoch_fn(None, None, False, epoch)
        elapsed = time.time() - t0

        # nan < inf is False, so a NaN epoch is never "best" and the
        # stage would otherwise run to the end and then report having
        # completed no epochs. Explicit, so it reads as intended.
        is_best = math.isfinite(val_loss) and val_loss < result.best_val_loss
        if is_best:
            result.best_val_loss = val_loss
            result.best_epoch = epoch
            result.median_step_seconds = step_seconds
            adapter.save_checkpoint(checkpoint_dir, extra={
                "stage": stage, "epoch": epoch, "val_loss": val_loss,
            })
        record = EpochRecord(
            epoch=epoch, train_loss=train_loss, val_loss=val_loss,
            seconds=elapsed, is_best=is_best,
            median_step_seconds=step_seconds)
        result.epochs.append(record)

        # Persist after every epoch, so a kill at the wall costs at most
        # the epoch in progress.
        stage_state.epochs_completed = epoch
        stage_state.best_epoch = result.best_epoch
        stage_state.best_val_loss = result.best_val_loss
        stage_state.median_step_seconds = result.median_step_seconds
        stage_state.last_epoch_seconds = elapsed
        stage_state.history = [asdict(e) for e in result.epochs]
        stage_state.seconds_spent = result.seconds + (time.time() - started)
        save_optimizer(cfg.paths.run_dir, stage, optimizer, scheduler)
        save_state(cfg.paths.run_dir, state)

        logger.info(
            f"  epoch {epoch:2d}/{total_epochs}  train {train_loss:.4f}  "
            f"val {val_loss:.4f}  {elapsed / 60:.1f} min"
            f"{'  <- best' if is_best else ''}  |  {_peak_memory()}"
            f"  |  {deadline.describe()}"
        )
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            # Nine more epochs cannot recover from NaN weights, and on
            # 2026-12-11 that cost two hours of GH200 time.
            raise NonFiniteLoss(
                f"stage {stage} epoch {epoch}: train {train_loss}, val "
                f"{val_loss}. Stopping here rather than running the "
                f"remaining {total_epochs - epoch} epoch(s), which "
                f"cannot recover. See NonFiniteLoss.")

        beat(force=True, stage=stage, epoch=epoch, total_epochs=total_epochs,
             train_loss=round(train_loss, 4), val_loss=round(val_loss, 4),
             best_epoch=result.best_epoch,
             best_val_loss=round(result.best_val_loss, 4),
             status="training",
             hours_left=round(deadline.seconds_left / 3600.0, 2))

        if out_of_patience(epoch, result.best_epoch, EARLY_STOP_PATIENCE):
            # Resume-safe: epoch and best_epoch both live in the saved
            # state, so a chained link reaches the same verdict.
            result.early_stopped = True
            logger.info(
                f"  stage {stage}: early stop after epoch {epoch} — no "
                f"improvement in {EARLY_STOP_PATIENCE} epoch(s) since "
                f"best epoch {result.best_epoch} "
                f"(val {result.best_val_loss:.4f})")
            break

    result.seconds = stage_state.seconds_spent
    if result.best_epoch < 0:
        if result.epochs and not any(
                math.isfinite(e.val_loss) for e in result.epochs):
            raise NonFiniteLoss(
                f"stage {stage}: all {len(result.epochs)} epoch(s) gave a "
                f"non-finite validation loss, so no checkpoint was ever "
                f"saved. This is not an empty run — the epochs happened "
                f"and the weights are NaN. See NonFiniteLoss.")
        raise RuntimeError(f"stage {stage} completed no epochs")

    stage_state.finished = True
    save_state(cfg.paths.run_dir, state)
    # Reload the best epoch so what follows uses it, not the last one.
    adapter.load_checkpoint(checkpoint_dir)
    logger.info(
        f"stage {stage} done: best epoch {result.best_epoch} "
        f"(val {result.best_val_loss:.4f})"
    )
    return result


def train_stage1(adapter: ModelAdapter, cfg: StudyConfig,
                 train_set: Any,
                 val_set: Any,
                 deadline: Optional[Deadline] = None,
                 state: Optional[RunState] = None) -> StageResult:
    """Align images and captions, keeping the best epoch on validation."""
    spec = cfg.model
    micro = spec.micro_batch(1)
    accum = spec.grad_accum(1)
    deadline = deadline or Deadline()
    state = state or RunState(config=cfg.name)
    workers = worker_count()
    logger.info(f"stage 1 data loading: {workers} worker(s)")

    def epoch_fn(optimizer, scheduler, train, epoch=0):
        loader = make_loader(train_set if train else val_set,
                             batch_size=micro, shuffle=train,
                             num_workers=workers, seed=cfg.seed, epoch=epoch)
        return _stage1_epoch(adapter, loader, optimizer, scheduler,
                             micro, accum, train=train)

    return _run_stage(
        stage=1, adapter=adapter, cfg=cfg, epoch_fn=epoch_fn,
        n_train=len(train_set), n_val=len(val_set),
        micro=micro, accum=accum, learning_rate=STAGE1_LR,
        total_epochs=STAGE1_EPOCHS, warmup_ratio=STAGE1_WARMUP_RATIO,
        checkpoint_dir=cfg.paths.stage1_dir, deadline=deadline, state=state)


# ════════════════════════════════════════════════════════════════════
#  Index over the training corpus
# ════════════════════════════════════════════════════════════════════

def build_training_index(adapter: ModelAdapter, cfg: StudyConfig,
                         record_set: Any,
                         directory: Optional[str] = None) -> RetrievalIndex:
    """
    Index the training captions with the current encoder.

    The index is the retrieval corpus for both stage 2 and evaluation. It
    is tagged with the encoder that built it, and `RetrievalIndex.search`
    refuses a query of a different width, so a base-encoder query can
    never silently hit a fine-tuned index.

    Images stream through the same worker pool training uses, and the
    captions and ids are taken from the very batches that produced the
    embeddings — not from a separate pass — so a dropped row cannot
    shift a caption onto the wrong vector.
    """
    import numpy as np
    from tqdm import tqdm

    adapter.eval_mode()
    batch_size = max(1, cfg.model.micro_batch(1))
    workers = worker_count()
    loader = make_loader(record_set, batch_size=batch_size, shuffle=False,
                         num_workers=workers)

    logger.info(
        f"building the {adapter.encoder_tag} index over {len(record_set)} "
        f"training captions ({workers} data worker(s))"
    )

    chunks: List[Any] = []
    captions: List[str] = []
    image_ids: List[str] = []
    for batch in tqdm(loader, desc=f"{adapter.label}: embedding"):
        if not batch:
            continue
        chunks.append(adapter.encode_images([r.image for r in batch]))
        captions.extend(r.caption for r in batch)
        image_ids.extend(r.image_id for r in batch)

    if not chunks:
        raise RuntimeError(
            f"{cfg.name}: no usable rows to index — every row in the "
            f"training split was dropped for want of an image or caption."
        )
    embeddings = np.concatenate(chunks, axis=0).astype(np.float32)

    index = build_index(
        embeddings=embeddings,
        captions=captions,
        image_ids=image_ids,
        encoder=adapter.encoder_tag,
    )
    index.save(directory or cfg.paths.index_dir)
    return index


# ════════════════════════════════════════════════════════════════════
#  Stage 2 — retrieval-conditioned generation
# ════════════════════════════════════════════════════════════════════

def _stage2_prompts(adapter: ModelAdapter, index: RetrievalIndex,
                    records: Sequence[Record], top_k: int) -> List[str]:
    """
    Few-shot prompts for a micro-batch, with each query's own entry
    excluded from its retrieval.
    """
    embeddings = adapter.encode_images([r.image for r in records])
    prompts: List[str] = []
    for record, emb in zip(records, embeddings):
        neighbours = index.search(emb, top_k=top_k,
                                  exclude_image_id=record.image_id)
        prompts.append(build_prompt(neighbours, mode="few_shot"))
    return prompts


def _stage2_epoch(adapter: ModelAdapter, index: RetrievalIndex,
                  cfg: StudyConfig, loader: Any, optimizer: Any,
                  scheduler: Any, micro_batch: int, grad_accum: int,
                  train: bool) -> float:
    import torch
    from tqdm import tqdm

    if train:
        adapter.train_mode(2)
    else:
        adapter.eval_mode()

    batches = loader
    n_batches = len(loader)
    total, counted = 0.0, 0
    params = (trainable_parameters(*adapter.prepare_for_stage(2))
              if train else [])
    if train:
        optimizer.zero_grad(set_to_none=True)

    step_times: List[float] = []
    desc = "stage 2 train" if train else "stage 2 val"
    nonfinite = 0
    consecutive = 0
    for i, batch in enumerate(tqdm(batches, desc=desc, leave=False)):
        step_started = time.time()
        prompts = _stage2_prompts(adapter, index, batch, cfg.top_k)
        images = [r.image for r in batch]
        targets = [r.caption for r in batch]

        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            loss = adapter.generation_loss(images, prompts, targets)

        if not torch.isfinite(loss):
            nonfinite += 1
            consecutive += 1
            if nonfinite <= 3:
                ids = [getattr(r, "image_id", "?") for r in batch]
                lengths = [len(getattr(r, "caption", "") or "")
                           for r in batch]
                logger.warning(
                    f"  stage 2 step {i + 1}: loss is "
                    f"{float(loss.detach())}, skipping the step\n"
                    f"    image_ids: {ids}\n"
                    f"    caption lengths: {lengths}")
            if train:
                optimizer.zero_grad(set_to_none=True)
            if _give_up(nonfinite, consecutive, i + 1):
                raise NonFiniteLoss(
                    f"stage 2: {nonfinite} non-finite losses in "
                    f"{i + 1} step(s); generation cannot train.")
            continue

        if train:
            (loss / grad_accum).backward()
            if (i + 1) % grad_accum == 0 or (i + 1) == n_batches:
                norm = torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
                if torch.isfinite(norm):
                    optimizer.step()
                    scheduler.step()
                    consecutive = 0
                else:
                    nonfinite += 1
                    consecutive += 1
                    logger.warning(
                        f"  stage 2 step {i + 1}: gradient norm is "
                        f"{float(norm)}, skipping the optimizer step")
                    if _give_up(nonfinite, consecutive, i + 1):
                        raise NonFiniteLoss(
                            f"stage 2: {nonfinite} non-finite gradient "
                            f"norms in {i + 1} step(s).")
                optimizer.zero_grad(set_to_none=True)

        total += float(loss.detach())
        counted += 1
        step_times.append(time.time() - step_started)

        # Rate-limited inside beat(), so calling it every step is cheap.
        beat(stage=2, step=i + 1, total_steps=n_batches,
             loss=round(total / max(1, counted), 4),
             mode="train" if train else "validation")

    if train and nonfinite:
        SKIPPED_STEPS[2] += nonfinite
        logger.info(f"  stage 2: {nonfinite} step(s) skipped this epoch "
                    f"for a non-finite gradient or loss "
                    f"({100.0 * nonfinite / max(1, counted + nonfinite):.1f}%)")
    return total / max(1, counted), _median_step(step_times)


def train_stage2(adapter: ModelAdapter, cfg: StudyConfig,
                 index: RetrievalIndex, train_set: Any,
                 val_set: Any,
                 deadline: Optional[Deadline] = None,
                 state: Optional[RunState] = None) -> StageResult:
    """Train generation from the retrieved neighbours."""
    spec = cfg.model
    micro = spec.micro_batch(2)
    accum = spec.grad_accum(2)
    deadline = deadline or Deadline()
    state = state or RunState(config=cfg.name)
    workers = worker_count()
    logger.info(f"stage 2 data loading: {workers} worker(s)")

    def epoch_fn(optimizer, scheduler, train, epoch=0):
        loader = make_loader(train_set if train else val_set,
                             batch_size=micro, shuffle=train,
                             num_workers=workers, seed=cfg.seed, epoch=epoch)
        return _stage2_epoch(adapter, index, cfg, loader, optimizer,
                             scheduler, micro, accum, train=train)

    return _run_stage(
        stage=2, adapter=adapter, cfg=cfg, epoch_fn=epoch_fn,
        n_train=len(train_set), n_val=len(val_set),
        micro=micro, accum=accum, learning_rate=STAGE2_LR,
        total_epochs=STAGE2_EPOCHS, warmup_ratio=STAGE2_WARMUP_RATIO,
        checkpoint_dir=cfg.paths.stage2_dir, deadline=deadline, state=state,
        extra_log=f", top-{cfg.top_k} retrieval")


# ════════════════════════════════════════════════════════════════════
#  Driver
# ════════════════════════════════════════════════════════════════════

def _promote_best(adapter: ModelAdapter, cfg: StudyConfig) -> None:
    """
    Write the final checkpoint to `best_model/`.

    Every configuration ends with the same directory name, so evaluation
    and the orchestrator do not need per-model knowledge. V1 renamed this
    directory mid-project and the evaluation scripts went looking for a
    path that no longer existed.
    """
    adapter.save_checkpoint(cfg.paths.best_model_dir, extra={
        "stage": "final",
        "selected_on": "validation loss",
        "promoted_from": [cfg.paths.stage1_dir, cfg.paths.stage2_dir],
    })


def train(cfg: StudyConfig,
          plan: Optional[SplitPlan] = None,
          deadline: Optional[Deadline] = None) -> Dict[str, Any]:
    """
    Train one of the 8 configurations, as far as the walltime allows.

    Returns the run record, which is also written to the run directory so
    `collect_results.py` can read it without re-running anything. The
    record carries `complete`: False means the walltime ran out with
    state saved, and the orchestrator should submit the next link in the
    chain. That is not a failure, and it is the normal case on a cluster
    whose GPU partition caps at 36 hours.
    """
    set_seed(cfg.seed)
    cfg.paths.ensure()
    deadline = deadline or Deadline()

    # Before anything expensive: refuse to share this directory with
    # another live process. Two writers interleave their epochs through
    # one resume_state.json and produce a training record assembled
    # from two weight trajectories.
    claim_run_directory(cfg.paths.run_dir, cfg.name, "train")
    start_heartbeat(cfg.paths.run_dir, cfg.name, "train")
    # The caps this run uses. Saved progress made under different caps
    # belongs to a different experiment — see load_state.
    # normalise_caps: --max-train defaults to 0 meaning "all of it",
    # so 0 and None are the same run and must record identically.
    caps = normalise_caps({"train": cfg.max_train_samples,
                           "eval": cfg.max_eval_samples,
                           "index": cfg.max_index_samples})
    state = load_state(cfg.paths.run_dir, cfg.name, caps)

    # A chained link re-runs every configuration its array task owns,
    # including ones earlier links finished. Loading a 4B model to
    # discover there is nothing to do costs minutes per link, so the
    # saved state is consulted first.
    if state.complete:
        existing = os.path.join(cfg.paths.run_dir, "training_record.json")
        if os.path.isfile(existing) and _record_matches_caps(existing, caps):
            logger.info(f"{cfg.name}: already trained ({state.links} job(s)); "
                        f"nothing to do")
            finish_heartbeat("completed", "already trained")
            try:
                with open(existing, encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, json.JSONDecodeError):
                logger.warning("  its record is unreadable; retraining")
        else:
            logger.warning(
                f"{cfg.name}: state says complete but no training record "
                f"exists; retraining.")

    state.links += 1
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if job_id and job_id not in state.job_ids:
        state.job_ids.append(job_id)
    save_state(cfg.paths.run_dir, state)

    if plan is None:
        plan = plan_splits(cfg.dataset.hf_name, cfg.hf_cache_dir)
    train_set = load_recordset(cfg, "train", plan, cfg.max_train_samples)
    val_set = load_recordset(cfg, "validation", plan, cfg.max_eval_samples)
    train_records, val_records = train_set, val_set
    if not len(train_records):
        raise RuntimeError(f"{cfg.name}: the training split is empty")
    if not len(val_records):
        raise RuntimeError(
            f"{cfg.name}: the validation split is empty, so no checkpoint "
            f"could be selected without touching test."
        )

    adapter = build_adapter(cfg, use_finetuned=False)

    # Stage 1 does not need the generator; for CLIP+MedGemma that keeps a
    # 4B model off the card during alignment. A resumed run that is past
    # stage 1 needs it from the start.
    needs_generator = (cfg.model.key != "clip") or state.stage1.finished
    adapter.load(generator=needs_generator)

    stage1: Optional[StageResult] = None
    stage2: Optional[StageResult] = None
    index: Optional[RetrievalIndex] = None
    complete = False
    stopped_at = ""

    try:
        if state.stage1.finished:
            logger.info("stage 1 already complete; loading its checkpoint")
            if not adapter.load_checkpoint(cfg.paths.stage1_dir):
                raise RuntimeError(
                    f"{cfg.name}: resume state says stage 1 finished but no "
                    f"checkpoint is at {cfg.paths.stage1_dir}. Delete "
                    f"{cfg.paths.run_dir}/resume_state.json to start over."
                )
            stage1 = _stage_result_from_state(cfg, state, 1,
                                              len(train_records),
                                              len(val_records))
        else:
            stage1 = train_stage1(adapter, cfg, train_records, val_records,
                                  deadline=deadline, state=state)

        # The index belongs to stage 1's encoder, so it is built once and
        # reused by later links rather than recomputed each time.
        existing = RetrievalIndex.load(cfg.paths.index_dir)
        if state.index_built and existing is not None \
                and len(existing) == len(train_records):
            logger.info(f"reusing the index at {cfg.paths.index_dir}")
            index = existing
        else:
            index = build_training_index(adapter, cfg, train_records)
            state.index_built = True
            save_state(cfg.paths.run_dir, state)

        # V3.1: the study trains retrievers only — generators are
        # evaluated at base weights, few-shot. MEDVISION_STAGE1_ONLY=1
        # ends the run after stage 1 with a complete record: the
        # fine-tuned retriever in stage1_alignment/ is the deliverable
        # (eval_grid.py loads it directly), so stage 2 never runs and
        # nothing is promoted to best_model.
        if os.environ.get("MEDVISION_STAGE1_ONLY", "").strip() == "1":
            logger.info(
                "MEDVISION_STAGE1_ONLY=1: stopping after stage 1 — the "
                "fine-tuned retriever is saved in stage1_alignment/; "
                "evaluate with eval_grid.py")
            state.stage2.finished = True   # nothing left to do, not undone
        else:
            # Alignment is done; for CLIP+MedGemma the generator is what
            # stage 2 trains. A no-op for the others.
            adapter.load_generator()

            if state.stage2.finished:
                logger.info(
                    "stage 2 already complete; loading its checkpoint")
                adapter.load_checkpoint(cfg.paths.stage2_dir)
                stage2 = _stage_result_from_state(cfg, state, 2,
                                                  len(train_records),
                                                  len(val_records))
            else:
                stage2 = train_stage2(adapter, cfg, index, train_records,
                                      val_records, deadline=deadline,
                                      state=state)

            _promote_best(adapter, cfg)
        state.promoted = True
        save_state(cfg.paths.run_dir, state)
        complete = True

    except TimeBudgetExceeded as stop:
        stopped_at = str(stop)
        finish_heartbeat("incomplete", stopped_at)
        logger.warning(f"{cfg.name}: {stopped_at}")
        logger.warning(
            f"  state saved in {cfg.paths.run_dir}; resubmitting this "
            f"configuration will continue from here."
        )

    stage1_dict = (stage1.as_dict() if stage1 else
                   _stage_result_from_state(cfg, state, 1,
                                            len(train_records),
                                            len(val_records)).as_dict())
    stage2_dict = (stage2.as_dict() if stage2 else
                   _stage_result_from_state(cfg, state, 2,
                                            len(train_records),
                                            len(val_records)).as_dict())

    # Fine-tuning cost, which the paper reports per configuration. The
    # two stages are summed rather than a wall-clock span taken, because
    # a chained run's span includes however long it waited in the queue
    # between links — a property of the cluster's load that day, not of
    # the model.
    stage1_seconds = float(stage1_dict.get("seconds") or 0.0)
    stage2_seconds = float(stage2_dict.get("seconds") or 0.0)

    record: Dict[str, Any] = {
        "config": cfg.describe(),
        "splits": plan.describe(),
        "n_train": len(train_records),
        "n_validation": len(val_records),
        "stage1": stage1_dict,
        "stage2": stage2_dict,
        "index": ({"size": len(index), "dim": index.dim,
                   "encoder": index.encoder,
                   "directory": cfg.paths.index_dir} if index else None),
        "best_model_dir": cfg.paths.best_model_dir,
        "contrastive_negatives": "within micro-batch",
        "finetune_seconds": stage1_seconds + stage2_seconds,
        "finetune_hours": (stage1_seconds + stage2_seconds) / 3600.0,
        "gpus_per_task": 1,
        "complete": complete,
        "stopped_at": stopped_at,
        "chain_links": state.links,
        "job_ids": state.job_ids,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        # Updates skipped for a non-finite gradient or loss, as
        # GradScaler would; report alongside the results.
        "skipped_steps": {"stage1": SKIPPED_STEPS[1],
                          "stage2": SKIPPED_STEPS[2]},
        # What the run was trained on. A record carrying any cap is a
        # smoke or debug run, and make_paper_assets refuses to report
        # its numbers as results.
        "caps": dict(state.caps),
        # "full_run" means "ran the study protocol": caps equal to
        # protocol_caps(). Smoke (8 samples) and ad-hoc caps both fail
        # it, and so does an uncapped run, which saw different data.
        "full_run": caps_match(state.caps, normalise_caps(protocol_caps())),
    }
    out = os.path.join(cfg.paths.run_dir, "training_record.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    logger.info(f"training record written: {out}")
    if complete:
        finish_heartbeat("completed", "training finished")
    return record


def _record_matches_caps(path: str,
                         caps: Dict[str, Optional[int]]) -> bool:
    """
    Whether an existing training record was made under these caps.

    The resume state is the first guard and normally catches a mismatch
    on its own. This is the second: a record left behind by a smoke run
    whose state file was deleted, or written by an older version that
    stamped no caps at all, must not be returned as a finished result.
    An unstamped record never matches: retraining costs time, and
    publishing eight samples as a result costs the paper.
    """
    try:
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if "caps" not in record:
        return False
    return caps_match(record.get("caps") or {}, caps)


def _stage_result_from_state(cfg: StudyConfig, state: RunState, stage: int,
                             n_train: int, n_val: int) -> StageResult:
    """
    Rebuild a StageResult from saved progress, without retraining.

    Needed so a link that only runs stage 2 still writes a complete
    record covering stage 1, and so `collect_results.py` and
    `plan_runtime.py` see the same fields whichever link wrote the file.
    """
    spec = cfg.model
    stage_state = state.stage(stage)
    learning_rate = STAGE1_LR if stage == 1 else STAGE2_LR
    result = StageResult(
        stage=stage, n_train=n_train, n_validation=n_val,
        micro_batch=spec.micro_batch(stage), grad_accum=spec.grad_accum(stage),
        learning_rate=learning_rate,
        micro_steps_per_epoch=math.ceil(n_train / spec.micro_batch(stage)),
        best_epoch=stage_state.best_epoch,
        best_val_loss=stage_state.best_val_loss,
        median_step_seconds=stage_state.median_step_seconds,
        seconds=stage_state.seconds_spent,
    )
    result.epochs = [EpochRecord(**e) for e in stage_state.history]
    return result
