# medvision/evaluate.py
"""
Evaluation for one configuration, in either of two states.

The same code path runs the fine-tuned model and the base model, so the
base-versus-fine-tuned comparison is a difference between two runs of one
procedure rather than between two scripts. In V1 the eight evaluation
scripts were near-duplicates and had drifted: Clinical F1 was computed in
two of them, two of the X-ray scripts were ROCOv2 copies that loaded the
wrong dataset, and the no-adapter case behaved three different ways.

What a run does, in order:

  1. Load the model — fine-tuned checkpoint, or published base weights.
  2. Build (or load) a retrieval index over the *training* captions,
     using the encoder being evaluated. The base model gets its own
     index from the base encoder: querying a fine-tuned index with base
     embeddings would measure neither model.
  3. For each test image: retrieve the top 3, measure retrieval quality,
     derive the length budget from the retrieved captions, generate a
     caption few-shot from those neighbours.
  4. Score every metric the MedCapVQA caption evaluation used.
  5. Write per-sample predictions to CSV and the aggregate to JSON.

The test split is read here and only here. Checkpoints were selected on
validation, in `train.py`.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .adapters import ModelAdapter, build_adapter
from .config import (EVAL_SAMPLE_SEED, BERTSCORE_BATCH_SIZE, BERTSCORE_MODEL,
                     BERTSCORE_NUM_LAYERS, LENGTH_CEILING,
                     StudyConfig, protocol_caps)
from .datasets import (Record, SplitPlan, load_recordset,
                       make_loader, plan_splits, worker_count)
from .generation import (LengthBudget, build_prompt, clean_generated,
                         length_budget)
#: Neighbours fetched for metrics; the prompt still carries cfg.top_k.
METRIC_TOP_K = 5

from .metrics import (CiderScorer, SampleScores, add_bertscore, aggregate,
                      recall_at_k, score_sample)
from .resume import (Deadline, TimeBudgetExceeded, beat, caps_match,
                     claim_run_directory, finish_heartbeat,
                     normalise_caps, start_heartbeat)
from .retrieval import Neighbour, RetrievalIndex, top1_similarity
from .train import set_seed

logger = logging.getLogger(__name__)

#: Fallback budget when retrieval returned nothing to measure.
DEFAULT_MAX_NEW_TOKENS = 160


@dataclass
class Prediction:
    """One test case: what was retrieved, what was generated, how it scored."""
    image_id: str
    reference: str
    prediction: str
    neighbours: List[Dict[str, Any]] = field(default_factory=list)
    top1_score: float = 0.0
    retrieval_hit_at_1: bool = False
    retrieval_hit_at_3: bool = False
    min_new_tokens: int = 0
    max_new_tokens: int = 0
    # The three stages of the pipeline, timed separately. The paper
    # reports a query-to-caption latency, and a single total would not
    # say whether the cost is in the encoder, the index or the decoder —
    # which is the only part of it anyone can act on.
    encode_seconds: float = 0.0
    retrieve_seconds: float = 0.0
    gen_seconds: float = 0.0
    prompt: str = ""

    @property
    def pipeline_seconds(self) -> float:
        return self.encode_seconds + self.retrieve_seconds + self.gen_seconds

    def as_row(self, scores: SampleScores) -> Dict[str, Any]:
        """Flat row for the predictions CSV."""
        row: Dict[str, Any] = {
            "image_id": self.image_id,
            "reference": self.reference,
            "prediction": self.prediction,
            "top1_score": round(self.top1_score, 6),
            "retrieval_hit_at_1": int(self.retrieval_hit_at_1),
            "retrieval_hit_at_3": int(self.retrieval_hit_at_3),
            "min_new_tokens": self.min_new_tokens,
            "max_new_tokens": self.max_new_tokens,
            "encode_seconds": round(self.encode_seconds, 4),
            "retrieve_seconds": round(self.retrieve_seconds, 4),
            "gen_seconds": round(self.gen_seconds, 3),
            "pipeline_seconds": round(self.pipeline_seconds, 3),
        }
        for i, n in enumerate(self.neighbours, start=1):
            row[f"retrieved_{i}_id"] = n.get("image_id", "")
            row[f"retrieved_{i}_score"] = round(float(n.get("score", 0.0)), 6)
            row[f"retrieved_{i}_caption"] = n.get("caption", "")
        d = asdict(scores)
        d.pop("image_id", None)
        for k, v in d.items():
            row[k] = round(v, 6) if isinstance(v, float) else v
        return row


# ════════════════════════════════════════════════════════════════════
#  Index
# ════════════════════════════════════════════════════════════════════

def resolve_index(adapter: ModelAdapter, cfg: StudyConfig,
                  corpus: Any, rebuild: bool = False) -> RetrievalIndex:
    """
    The index for the encoder being evaluated, built if it is not there.

    Base and fine-tuned write to different directories, and each index
    records which encoder produced it. A stale index of the wrong width
    fails the width check in `RetrievalIndex.search` instead of returning
    quietly wrong neighbours.
    """
    directory = (cfg.paths.index_dir if adapter.trained
                 else cfg.paths.base_index_dir)

    if not rebuild:
        existing = RetrievalIndex.load(directory)
        if existing is not None:
            if existing.encoder != adapter.encoder_tag:
                logger.warning(
                    f"index at {directory} was built by the "
                    f"'{existing.encoder}' encoder but this run is "
                    f"'{adapter.encoder_tag}'; rebuilding."
                )
            elif len(existing) != len(corpus):
                logger.warning(
                    f"index at {directory} holds {len(existing)} vectors but "
                    f"the corpus has {len(corpus)}; rebuilding."
                )
            else:
                return existing

    from .train import build_training_index
    adapter.eval_mode()
    return build_training_index(adapter, cfg, corpus, directory=directory)


# ════════════════════════════════════════════════════════════════════
#  One test case
# ════════════════════════════════════════════════════════════════════

def predict_one(adapter: ModelAdapter, cfg: StudyConfig,
                index: RetrievalIndex, record: Record,
                mode: str = "few_shot",
                generator: Optional[ModelAdapter] = None) -> Prediction:
    """Retrieve, set the length budget, generate.

    `generator` writes the report (default: `adapter`, which always does
    the retrieval). The prompt still carries cfg.top_k neighbours; the
    search fetches METRIC_TOP_K so recall@5 can be scored from the same
    stored predictions.

    Zero-shot is retriever-independent by construction: no retrieval, a
    default length budget. Deriving the budget from retrieved cases (as
    few-shot does) would make "zero-shot" quietly depend on whose index
    was loaded, and the grid reuses one zero-shot run across several
    retrievers.

    Each stage is timed with perf_counter, which is monotonic; time.time
    can step backwards on a clock adjustment and produce a negative
    latency in the middle of a long evaluation.
    """
    generator = generator or adapter

    if mode == "zero_shot":
        neighbours: List[Neighbour] = []
        encode_seconds = retrieve_seconds = 0.0
    else:
        t_encode = time.perf_counter()
        embedding = adapter.encode_images([record.image])[0]
        encode_seconds = time.perf_counter() - t_encode

        t_retrieve = time.perf_counter()
        neighbours = index.search(embedding,
                                  top_k=max(cfg.top_k, METRIC_TOP_K))
        retrieve_seconds = time.perf_counter() - t_retrieve

    prompt_neighbours = neighbours[:cfg.top_k]
    budget: LengthBudget = length_budget(prompt_neighbours,
                                         generator.tokenizer)
    if mode != "zero_shot" and budget.has_signal:
        max_new, min_new = budget.max_new_tokens, budget.min_new_tokens
    else:
        # No retrieval to measure: use the configured default rather than
        # the zeros the budget reports, which would generate nothing.
        max_new = min(DEFAULT_MAX_NEW_TOKENS, LENGTH_CEILING)
        min_new = 0

    prompt = build_prompt(prompt_neighbours, mode=mode)
    t0 = time.perf_counter()
    with generator.generation_weights():
        raw = generator.generate(record.image, prompt,
                                 max_new_tokens=max_new,
                                 min_new_tokens=min_new)
    elapsed = time.perf_counter() - t0

    return Prediction(
        image_id=record.image_id,
        reference=record.caption,
        prediction=clean_generated(raw, prompt),
        neighbours=[n.as_dict() for n in neighbours],
        top1_score=neighbours[0].score if neighbours else 0.0,
        min_new_tokens=min_new,
        max_new_tokens=max_new,
        encode_seconds=encode_seconds,
        retrieve_seconds=retrieve_seconds,
        gen_seconds=elapsed,
        prompt=prompt,
    )


# ════════════════════════════════════════════════════════════════════
#  Incremental prediction store
# ════════════════════════════════════════════════════════════════════
#
# Generating for ROCOv2's 9,000-image test split takes hours, and it is
# done twice (base and fine-tuned). On a cluster whose GPU partition caps
# at 36 hours that can be cut in half by the wall, so each prediction is
# appended to a JSONL as it is produced and completed image ids are
# skipped on the next attempt. The CSV is written at the end from the
# whole set.

def paired_retrieval_metrics(adapter: ModelAdapter,
                             test_set,
                             batch_size: int = 32) -> Dict[str, Any]:
    """
    Image<->text retrieval over the evaluation sample itself.

    Every test image is a query against all test captions (i2t) and
    every caption a query against all test images (t2i); the hit is the
    query's own pair, by position. This is the standard cross-modal
    recall protocol, retriever-only — no generation involved — so it
    isolates what stage 1 bought, where the corpus-based soft recall
    above also depends on what happens to be in the training corpus.
    """
    import numpy as np

    # Plain batching, no DataLoader: 2,500 sequential decodes cost a few
    # minutes next to the embedding passes, and keeping torch out of
    # this function lets its arithmetic be tested off-cluster.
    image_vecs, text_vecs = [], []
    batch: List[Record] = []

    def flush() -> None:
        if not batch:
            return
        image_vecs.append(adapter.encode_images([r.image for r in batch]))
        text_vecs.append(adapter.encode_texts([r.caption for r in batch]))
        batch.clear()

    for i in range(len(test_set)):
        record = test_set[i]
        if record is None:
            continue
        batch.append(record)
        if len(batch) >= batch_size:
            flush()
    flush()
    images = np.concatenate(image_vecs).astype("float32")
    texts = np.concatenate(text_vecs).astype("float32")

    def normalise(m: "np.ndarray") -> "np.ndarray":
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True),
                           1e-12, None)

    sims = normalise(images) @ normalise(texts).T
    n = sims.shape[0]

    def recalls(matrix: "np.ndarray") -> Dict[str, float]:
        # rank of the true pair = how many candidates score strictly
        # higher than it (ties resolved pessimistically).
        own = matrix[np.arange(n), np.arange(n)]
        rank = (matrix > own[:, None]).sum(axis=1)
        return {f"recall_at_{k}": float((rank < k).mean())
                for k in (1, 3, METRIC_TOP_K)} | {
                "median_rank": float(np.median(rank + 1))}

    return {"n": int(n), "i2t": recalls(sims), "t2i": recalls(sims.T)}


def result_suffix(use_finetuned: bool, mode: str) -> str:
    """
    The part of an output filename that says which run produced it.

    The generation mode belongs here as much as the weights do. Without
    it a zero-shot run silently overwrites the few-shot results, and the
    few-shot/zero-shot comparison the paper reports would be a table of
    one run against itself.
    """
    parts = []
    if not use_finetuned:
        parts.append("base")
    if mode != "few_shot":
        parts.append(mode)
    return ("_" + "_".join(parts)) if parts else ""


def partial_path(cfg: StudyConfig, state: str, mode: str = "few_shot") -> str:
    tag = f"{state}_{mode}"
    return os.path.join(cfg.paths.eval_dir,
                        f"predictions_partial_{tag}.jsonl")


def _eval_caps(cfg) -> Dict[str, Optional[int]]:
    """This run's caps, with 0 and None both meaning no cap."""
    return normalise_caps({"train": cfg.max_train_samples,
                           "eval": cfg.max_eval_samples,
                           "index": cfg.max_index_samples})


def caps_file(path: str) -> str:
    """Sidecar recording the caps a partial file was generated under."""
    return path + ".caps.json"


def load_partial(path: str,
                 caps: Optional[Dict[str, Optional[int]]] = None
                 ) -> Dict[str, Prediction]:
    """
    Predictions already generated, by image id. Tolerates a torn tail.

    Resumption is by image id, so a prediction left by a run with
    different sample caps would be kept and scored as though the
    current model had produced it: a smoke run's four captions, written
    by an eight-sample model, silently surviving into the real results.
    `caps` discards the whole partial file when the regime differs.
    """
    out: Dict[str, Prediction] = {}
    if not os.path.isfile(path):
        if caps is not None:
            _write_caps(path, caps)
        return out

    if caps is not None and not _partial_caps_match(path, caps):
        logger.warning(
            f"{path} was generated under different sample caps; those "
            f"predictions came from a different run and are being "
            f"discarded rather than reused.")
        try:
            os.replace(path, path + ".superseded")
        except OSError:
            pass
        _write_caps(path, caps)
        return out
    truncated = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                # A job killed mid-write leaves one incomplete line; the
                # sample is simply regenerated.
                truncated += 1
                continue
            try:
                out[raw["image_id"]] = Prediction(**raw)
            except (KeyError, TypeError):
                truncated += 1
    if truncated:
        logger.warning(f"{truncated} unusable line(s) in {path}; those "
                       f"samples will be regenerated")
    if out:
        logger.info(f"resuming evaluation: {len(out)} prediction(s) already "
                    f"in {path}")
    return out


def _write_caps(path: str, caps: Dict[str, Optional[int]]) -> None:
    """Stamp a partial file's regime, best effort."""
    try:
        os.makedirs(os.path.dirname(caps_file(path)) or ".", exist_ok=True)
        with open(caps_file(path), "w", encoding="utf-8") as f:
            json.dump(dict(caps), f)
    except OSError as exc:
        logger.warning(f"could not stamp {caps_file(path)}: {exc}")


def _partial_caps_match(path: str,
                        caps: Dict[str, Optional[int]]) -> bool:
    """
    Whether a partial file was generated under these caps.

    An unstamped file predates this guard, so it cannot be vouched for:
    it matches only a capped run, never a full one. Regenerating a few
    predictions is cheap; scoring a smoke model's captions as results
    is not.
    """
    side = caps_file(path)
    if not os.path.isfile(side):
        return any(v is not None for v in caps.values())
    try:
        with open(side, encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return caps_match(saved or {}, caps)


def append_partial(path: str, prediction: Prediction) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(prediction)) + "\n")
        f.flush()


# ════════════════════════════════════════════════════════════════════
#  Driver
# ════════════════════════════════════════════════════════════════════

def _write_predictions(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        logger.warning(f"no predictions to write to {path}")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    logger.info(f"predictions written: {path} ({len(rows)} rows)")


def evaluate(cfg: StudyConfig,
             use_finetuned: bool = True,
             plan: Optional[SplitPlan] = None,
             mode: str = "few_shot",
             rebuild_index: bool = False,
             deadline: Optional[Deadline] = None,
             retriever: "Optional[ModelAdapter]" = None,
             generator: "Optional[ModelAdapter]" = None,
             state_tag: Optional[str] = None) -> Dict[str, Any]:
    """
    Evaluate one configuration in one state and write its outputs.

    Returns the aggregate record, also written to the run directory.
    Raises `TimeBudgetExceeded` if the walltime runs out part-way; the
    predictions generated so far are on disk and the next attempt
    continues from them.

    The V3.1 grid passes `retriever` (a loaded adapter whose stage-1
    weights embed and whose index retrieves) and `generator` (a loaded
    adapter whose BASE weights write the report; the same object when
    retriever and generator share a backbone). `state_tag` names the
    cell, e.g. "s1_gen-medgemma", and keys every output file, so grid
    cells never overwrite the classic base/finetuned results.
    """
    from tqdm import tqdm

    set_seed(cfg.seed)
    cfg.paths.ensure()
    state = state_tag or ("finetuned" if use_finetuned else "base")
    claim_run_directory(cfg.paths.run_dir, cfg.name, "evaluate")
    start_heartbeat(cfg.paths.run_dir, cfg.name, f"evaluate [{state}]")

    if plan is None:
        plan = plan_splits(cfg.dataset.hf_name, cfg.hf_cache_dir)
    test_set = load_recordset(cfg, "test", plan, cfg.max_eval_samples,
                              sample_seed=EVAL_SAMPLE_SEED)
    if not len(test_set):
        raise RuntimeError(f"{cfg.name}: the test split is empty")
    corpus = None
    if mode != "zero_shot":
        corpus = load_recordset(cfg, "train", plan, cfg.max_index_samples)
        if not len(corpus):
            raise RuntimeError(
                f"{cfg.name}: no training records to retrieve from")

    if retriever is not None:
        adapter = retriever
    else:
        adapter = build_adapter(cfg, use_finetuned=use_finetuned)
        adapter.load(generator=True)
    if use_finetuned and not adapter.trained:
        raise RuntimeError(
            f"{cfg.name}: asked for fine-tuned results but no checkpoint "
            f"loaded. Refusing to report base-model numbers as fine-tuned."
        )
    generator = generator or adapter
    adapter.eval_mode()

    index = None
    if mode != "zero_shot":
        index = resolve_index(adapter, cfg, corpus, rebuild=rebuild_index)

    deadline = deadline or Deadline()
    partial_file = partial_path(cfg, state, mode)
    done = load_partial(partial_file, _eval_caps(cfg))

    # Which samples still need generating, worked out from the id column
    # alone — no image is decoded to discover it has already been done.
    all_ids = test_set.image_ids()
    pending_indices = [i for i, image_id in enumerate(all_ids)
                       if image_id not in done]

    # Generation is sequential per sample, but decoding the next image
    # need not wait for it: a batch_size of 1 with workers keeps the
    # next images ready while the GPU generates the current caption.
    from torch.utils.data import Subset
    workers = worker_count()
    pending_loader = make_loader(
        Subset(test_set, pending_indices), batch_size=1, shuffle=False,
        num_workers=workers)

    predictions: List[Prediction] = []
    generated = 0
    sample_seconds = 0.0
    logger.info(
        f"{len(pending_indices)} of {len(all_ids)} samples to generate "
        f"({len(done)} already done, {workers} data worker(s))"
    )

    for batch in tqdm(pending_loader, total=len(pending_indices),
                      desc=f"{cfg.name} [{state}]"):
        if not batch:
            continue
        record = batch[0]
        # One sample at a time against the clock: the estimate is the mean
        # of what has been generated in this process, so it adapts to the
        # model rather than assuming a rate.
        if generated >= 3:
            per_sample = sample_seconds / generated
            if not deadline.fits(per_sample * 2):
                logger.warning(
                    f"evaluation stopping with "
                    f"{len(pending_indices) - generated} of "
                    f"{len(pending_indices)} samples left; "
                    f"{len(done) + generated} are saved in {partial_file}."
                )
                finish_heartbeat(
                    "incomplete",
                    f"evaluation [{state}] stopped at "
                    f"{len(done) + generated}/{len(all_ids)}")
                raise TimeBudgetExceeded(
                    stage=3, completed_epochs=len(done) + generated,
                    message=f"evaluation [{state}] incomplete: "
                            f"{len(done) + generated}/{len(all_ids)} "
                            f"samples generated")
        t0 = time.time()
        prediction = predict_one(adapter, cfg, index, record, mode,
                                  generator=generator)
        sample_seconds += time.time() - t0
        generated += 1
        append_partial(partial_file, prediction)
        done[record.image_id] = prediction
        beat(status="evaluating", generated=generated,
             pending=len(pending_indices), already_done=len(done),
             seconds_per_sample=round(sample_seconds / max(1, generated), 2))

    # Reassemble in the test split's own order, so the CSV is stable
    # whatever order the links generated things in.
    for image_id in all_ids:
        prediction = done.get(image_id)
        if prediction is not None:
            predictions.append(prediction)
    if len(predictions) != len(all_ids):
        raise RuntimeError(
            f"{cfg.name}: {len(predictions)} predictions for "
            f"{len(all_ids)} test records — refusing to score a partial "
            f"test set."
        )

    # ---- scoring ----
    # CIDEr is corpus-level, so its document frequencies are built once
    # over this run's references and shared by every sample.
    cider = CiderScorer([p.reference for p in predictions])
    vocabulary = cfg.dataset.term_vocabulary

    samples: List[SampleScores] = []
    for p in predictions:
        s = score_sample(p.prediction, p.reference, p.image_id,
                         vocabulary=vocabulary, cider=cider)
        s.encode_seconds = p.encode_seconds
        s.retrieve_seconds = p.retrieve_seconds
        s.gen_seconds = p.gen_seconds
        samples.append(s)

    bertscore_ran = add_bertscore(
        samples,
        [p.prediction for p in predictions],
        [p.reference for p in predictions],
        model_type=BERTSCORE_MODEL,
        batch_size=BERTSCORE_BATCH_SIZE,
        device=cfg.device,
        num_layers=BERTSCORE_NUM_LAYERS,
    )

    metrics = aggregate(samples)
    r_at_1 = r_at_3 = 0.0
    if mode != "zero_shot":
        retrieved = [[n["caption"] for n in p.neighbours]
                     for p in predictions]
        references = [p.reference for p in predictions]
        r_at_1 = recall_at_k(retrieved, references, 1)
        r_at_3 = recall_at_k(retrieved, references, cfg.top_k)
        for p, caps in zip(predictions, retrieved):
            from .metrics import caption_matches
            hits = [caption_matches(c, p.reference) for c in caps]
            p.retrieval_hit_at_1 = bool(hits[:1] and hits[0])
            p.retrieval_hit_at_3 = any(hits[:cfg.top_k])
        metrics.update({
            "recall_at_1": r_at_1,
            f"recall_at_{cfg.top_k}": r_at_3,
            f"recall_at_{METRIC_TOP_K}": recall_at_k(
                retrieved, references, METRIC_TOP_K),
            "top1_cosine_similarity": top1_similarity(
                [[Neighbour(**{k: v for k, v in n.items()})
                  for n in p.neighbours] for p in predictions]),
        })
        # Paired image<->text retrieval over the test sample itself: the
        # standard cross-modal protocol (hit = the query's own pair),
        # which the soft corpus recall above does not measure.
        metrics["paired_retrieval"] = paired_retrieval_metrics(
            adapter, test_set)
    metrics["bertscore_available"] = bertscore_ran

    # ---- outputs ----
    if state_tag:
        suffix = "_" + state_tag + ("" if mode == "few_shot" else f"_{mode}")
    else:
        suffix = result_suffix(use_finetuned, mode)
    pred_path = (cfg.paths.predictions_csv if not suffix else
                 cfg.paths.predictions_csv.replace(".csv", f"{suffix}.csv"))
    _write_predictions(pred_path,
                       [p.as_row(s) for p, s in zip(predictions, samples)])

    record: Dict[str, Any] = {
        "config": cfg.describe(),
        "state": state,
        "encoder": adapter.encoder_tag,
        "trained": adapter.trained,
        "generation_mode": mode,
        "splits": plan.describe(),
        "n_test": len(all_ids),
        # Zero-shot never builds an index (retriever-independence is the
        # point); len(None) here threw away two finished zero-shot runs
        # on 2026-12-14 at the record-writing step.
        "index": ({"size": len(index), "dim": index.dim,
                   "encoder": index.encoder} if index is not None else None),
        "metrics": metrics,
        "predictions_csv": pred_path,
        "bertscore_model": BERTSCORE_MODEL if bertscore_ran else None,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        # What this evaluation ran on. A smoke eval scores four samples
        # and writes a metrics file indistinguishable in shape from a
        # real one, so make_paper_assets needs this to tell them apart.
        "caps": _eval_caps(cfg),
        "full_run": caps_match(_eval_caps(cfg),
                               normalise_caps(protocol_caps())),
    }
    out = os.path.join(cfg.paths.eval_dir, f"metrics{suffix}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    logger.info(f"metrics written: {out}")

    # The aggregate is written, so the resume journal has served its
    # purpose; leaving it would make a deliberate re-evaluation silently
    # reuse old generations.
    try:
        os.remove(partial_file)
    except OSError:
        pass

    finish_heartbeat("completed", f"evaluation [{state}] scored "
                                  f"{len(predictions)} samples")
    logger.info(
        f"{cfg.name} [{state}]: BLEU-4 {metrics.get('bleu_4', 0):.4f}  "
        f"ROUGE-L {metrics.get('rouge_l_f', 0):.4f}  "
        f"BERTScore-F {metrics.get('bertscore_f', 0):.4f}  "
        f"Clinical F1 {metrics.get('clinical_f1', 0):.4f}  "
        f"R@1 {r_at_1:.4f}  R@{cfg.top_k} {r_at_3:.4f}"
    )
    return record


def evaluate_both(cfg: StudyConfig, plan: Optional[SplitPlan] = None,
                  mode: str = "few_shot",
                  deadline: Optional[Deadline] = None) -> Dict[str, Any]:
    """
    Run the base model and the fine-tuned model over the same test split.

    Each gets its own index from its own encoder, which is what makes the
    delta attributable: a shared index would hold the fine-tuned
    embeddings fixed and measure only the generator.
    """
    if plan is None:
        plan = plan_splits(cfg.dataset.hf_name, cfg.hf_cache_dir)

    base = evaluate(cfg, use_finetuned=False, plan=plan, mode=mode,
                    deadline=deadline)
    finetuned = evaluate(cfg, use_finetuned=True, plan=plan, mode=mode,
                         deadline=deadline)
    suffix = result_suffix(True, mode)

    deltas = {}
    for key, value in finetuned["metrics"].items():
        other = base["metrics"].get(key)
        if isinstance(value, (int, float)) and isinstance(other, (int, float)):
            deltas[key] = value - other

    record = {
        "config": cfg.describe(),
        "generation_mode": mode,
        "base": base["metrics"],
        "finetuned": finetuned["metrics"],
        "delta": deltas,
        "predictions": {
            "base": base["predictions_csv"],
            "finetuned": finetuned["predictions_csv"],
        },
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out = os.path.join(cfg.paths.eval_dir,
                       f"base_vs_finetuned{suffix}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    logger.info(f"base-vs-finetuned comparison written: {out}")
    return record
