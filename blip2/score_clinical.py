#!/usr/bin/env python3
"""
Add RadGraph-XL F1 and RaTEScore to predictions that already exist.

Why this is a separate script rather than part of `evaluate_model.py`:
the `radgraph` package pins `torch==2.2.1`, `transformers==4.39.0` and
`python <3.11`. Installing it into the study environment would downgrade
the stack the four models are trained with, and a scoring dependency is
not a reason to change the experiment. So this runs in its own
environment, reads the prediction CSVs the evaluation already wrote, and
writes the two columns back.

    # once, in a separate environment
    python3 -m venv ~/envs/clinical_metrics
    source ~/envs/clinical_metrics/bin/activate
    pip install radgraph RaTEScore

    # then, per study, on a node with a GPU (CPU works, slower)
    python3 score_clinical.py --root . --metric all

What it does:
  * reads runs/<config>/eval/predictions_test*.csv
  * computes RadGraph-XL F1 and RaTEScore per sample
  * writes the columns back into the same CSV
  * re-aggregates metrics*.json so the new means reach the tables

Both metrics are per-sample, so the run is resumable: a row that already
has a score is skipped unless --force is given. Neither metric is
fabricated when its package is missing — the column stays empty, and
the paper's table shows the cell as pending.

RadGraph-XL: Delbrouck et al., Findings of ACL 2024.
RaTEScore:   Zhao et al., arXiv:2406.16845.

Implemented in full (2026-12-14): RadGraph F1 at the simple, partial
and complete reward levels; hallucination and omission as complements
of RadGraph entity precision/recall, over all entities and over
observations separately; RaTEScore; and a 95% bootstrap CI on every
aggregated column.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("score_clinical")

#: The columns this script owns. radgraph_xl_f1 is the PARTIAL reward
#: level — the variant reported as "RadGraph F1" in the literature —
#: and keeps its historical name so existing tables keep reading it.
RADGRAPH_COLUMN = "radgraph_xl_f1"
RADGRAPH_SIMPLE_COLUMN = "radgraph_simple_f1"
RADGRAPH_COMPLETE_COLUMN = "radgraph_complete_f1"
#: Hallucination = 1 - entity precision; omission = 1 - entity recall,
#: from the RadGraph-XL entity sets. The *_obs variants count only
#: observations (the findings proper): enumerating an extra anatomical
#: structure and fabricating an extra finding are not the same error.
HALLUCINATION_COLUMN = "hallucination_rate_radgraph"
OMISSION_COLUMN = "omission_rate_radgraph"
HALLUCINATION_OBS_COLUMN = "hallucination_obs_radgraph"
OMISSION_OBS_COLUMN = "omission_obs_radgraph"
RATESCORE_COLUMN = "ratescore"

RADGRAPH_COLUMNS = (RADGRAPH_SIMPLE_COLUMN, RADGRAPH_COLUMN,
                    RADGRAPH_COMPLETE_COLUMN, HALLUCINATION_COLUMN,
                    OMISSION_COLUMN, HALLUCINATION_OBS_COLUMN,
                    OMISSION_OBS_COLUMN)
ALL_COLUMNS = RADGRAPH_COLUMNS + (RATESCORE_COLUMN,)

#: Which RadGraph model to annotate with. The XL model is the one the
#: paper reports; `radgraph-xl` is the identifier the package uses.
RADGRAPH_MODEL = "radgraph-xl"

# ════════════════════════════════════════════════════════════════════
#  RadGraph entity arithmetic (pure functions, tested off-cluster)
# ════════════════════════════════════════════════════════════════════

def entity_items(annotation: Optional[Dict[str, Any]],
                 observations_only: bool = False) -> set:
    """
    The comparable entity set of one RadGraph annotation: pairs of
    (normalised tokens, normalised label). Observations are labels
    whose type starts with OBS (radgraph-xl) or "Observation"
    (spelled-out variants).
    """
    items = set()
    for entity in (annotation or {}).get("entities", {}).values():
        tokens = str(entity.get("tokens", "")).strip().lower()
        label = str(entity.get("label", "")).strip().upper()
        if not tokens:
            continue
        if observations_only and not (label.startswith("OBS")
                                      or label.startswith("OBSERVATION")):
            continue
        items.add((tokens, label))
    return items


def error_rates(hyp: set, ref: set) -> Tuple[float, float]:
    """
    (hallucination, omission) between two entity sets.

    hallucination = 1 - precision: the share of generated entities with
    no counterpart in the reference. Nothing generated means nothing
    hallucinated (0.0), by convention — the omission rate, not this one,
    is what punishes empty output. omission = 1 - recall, mirrored.
    """
    overlap = len(hyp & ref)
    hallucination = 0.0 if not hyp else 1.0 - overlap / len(hyp)
    omission = 0.0 if not ref else 1.0 - overlap / len(ref)
    return hallucination, omission

#: Scored in blocks, so a long run reports progress and a crash costs
#: one block rather than the whole split.
BLOCK = 64


# ════════════════════════════════════════════════════════════════════
#  Backends
# ════════════════════════════════════════════════════════════════════

class RadGraphBackend:
    """
    RadGraph-XL entity/relation F1 between a prediction and its
    reference.

    F1RadGraph scores a whole list at once and returns a corpus-level
    score together with per-sample "reward" values; the per-sample
    values are what go in the CSV, because the paper's significance
    tests are paired per sample.
    """

    name = "RadGraph-XL"
    columns = RADGRAPH_COLUMNS

    def __init__(self, model: str = RADGRAPH_MODEL) -> None:
        try:
            from radgraph import F1RadGraph
        except ImportError as exc:
            # An ImportError can mean "not installed" OR "installed but
            # broken against this torch/transformers" — on 2026-12-14
            # pip resolved transformers 5.x next to radgraph 0.1.18 and
            # the import died inside the package while the old message
            # claimed it was missing. Always show the real error.
            raise RuntimeError(
                f"importing radgraph failed: {exc!r}\n"
                "If it is installed, its dependency stack is too new — "
                "radgraph targets the transformers 4.x API. In its own "
                "environment (python<3.11):\n"
                "  pip install radgraph 'torch==2.2.1' "
                "'transformers==4.39.0' 'huggingface_hub==0.23.5' "
                "'numpy==1.26.4' 'tokenizers>=0.15,<0.20'"
            ) from exc

        # reward_level="all" yields the simple, partial and complete
        # rewards in one pass, and the same call returns the entity
        # annotations the hallucination/omission rates are derived
        # from — one model invocation for all seven columns.
        try:
            self.scorer = F1RadGraph(reward_level="all",
                                     model_type=model)
            self.model = model
        except TypeError:
            # Older releases take no model_type and only serve
            # RadGraph-1.0. Scoring with it and calling the result
            # RadGraph-XL in a paper would be wrong, so this stops.
            raise RuntimeError(
                f"the installed radgraph package does not accept "
                f"model_type, so it cannot provide {model}. Upgrade it: "
                f"pip install -U radgraph"
            )
        logger.info(f"RadGraph backend ready ({model}, reward_level=all)")

    def _call(self, hyps: List[str], refs: List[str]):
        """One F1RadGraph pass, validated: (levels, hyp_annots, ref_annots)."""
        result = self.scorer(hyps=hyps, refs=refs)
        # (mean_reward, per-sample rewards, hyp annotations, ref
        # annotations). With reward_level="all" the per-sample rewards
        # carry (simple, partial, complete) — either as one tuple per
        # sample or as three parallel lists, depending on the release.
        if not (isinstance(result, (tuple, list)) and len(result) >= 4):
            raise RuntimeError(
                "F1RadGraph did not return (mean, rewards, hyp_annots, "
                "ref_annots); check the installed radgraph version.")
        rewards, hyp_annots, ref_annots = result[1], result[2], result[3]
        n = len(hyps)
        levels = unpack_level_rewards(rewards, n)
        if len(hyp_annots) != n or len(ref_annots) != n:
            raise RuntimeError(
                f"F1RadGraph returned {len(hyp_annots)}/{len(ref_annots)} "
                f"annotations for {n} pairs")
        return levels, hyp_annots, ref_annots

    def score(self, predictions: Sequence[str],
              references: Sequence[str]) -> Dict[str, List[float]]:
        n = len(predictions)
        # F1RadGraph silently DROPS empty hypotheses from its annotation
        # lists (job 1502852, 2026-12-14: blip2 zero-shot produced 2500
        # empty captions and a whole block vanished, tripping the length
        # check). Empty predictions are a legitimate model result, so
        # they are scored by convention instead: all three F1 levels 0,
        # no hypothesis entities (hallucination 0, omission 1 wherever
        # the reference has entities). The reference annotations needed
        # for the omission rate come from a ref-vs-ref pass.
        nonempty = [i for i in range(n) if str(predictions[i]).strip()]
        empty = [i for i in range(n) if not str(predictions[i]).strip()]
        levels = [[0.0] * n, [0.0] * n, [0.0] * n]
        hyp_annots: List[Any] = [None] * n
        ref_annots: List[Any] = [None] * n
        if nonempty:
            sub_levels, sub_hyp, sub_ref = self._call(
                [str(predictions[i]) for i in nonempty],
                [str(references[i]) for i in nonempty])
            for k, i in enumerate(nonempty):
                for lv in range(3):
                    levels[lv][i] = sub_levels[lv][k]
                hyp_annots[i] = sub_hyp[k]
                ref_annots[i] = sub_ref[k]
        if empty:
            logger.warning(f"    {len(empty)} empty prediction(s) in this "
                           f"block: RadGraph F1 0.0 by convention")
            _, ref_as_hyp, _ = self._call(
                [str(references[i]) for i in empty],
                [str(references[i]) for i in empty])
            for k, i in enumerate(empty):
                ref_annots[i] = ref_as_hyp[k]

        out: Dict[str, List[float]] = {
            RADGRAPH_SIMPLE_COLUMN: levels[0],
            RADGRAPH_COLUMN: levels[1],
            RADGRAPH_COMPLETE_COLUMN: levels[2],
            HALLUCINATION_COLUMN: [], OMISSION_COLUMN: [],
            HALLUCINATION_OBS_COLUMN: [], OMISSION_OBS_COLUMN: [],
        }
        for hyp_annot, ref_annot in zip(hyp_annots, ref_annots):
            hallucination, omission = error_rates(
                entity_items(hyp_annot), entity_items(ref_annot))
            hallucination_obs, omission_obs = error_rates(
                entity_items(hyp_annot, observations_only=True),
                entity_items(ref_annot, observations_only=True))
            out[HALLUCINATION_COLUMN].append(hallucination)
            out[OMISSION_COLUMN].append(omission)
            out[HALLUCINATION_OBS_COLUMN].append(hallucination_obs)
            out[OMISSION_OBS_COLUMN].append(omission_obs)
        return out


def unpack_level_rewards(rewards: Any, n: int) -> List[List[float]]:
    """
    The per-sample (simple, partial, complete) rewards, as three lists
    of length n, from either shape the radgraph releases use:
    one 3-tuple per sample, or three parallel lists.
    """
    if isinstance(rewards, (tuple, list)) and len(rewards) == 3 and \
            all(isinstance(level, (list, tuple)) and len(level) == n
                for level in rewards):
        return [[float(v) for v in level] for level in rewards]
    if isinstance(rewards, (list, tuple)) and len(rewards) == n and \
            all(isinstance(r, (list, tuple)) and len(r) == 3
                for r in rewards):
        return [[float(r[i]) for r in rewards] for i in range(3)]
    raise RuntimeError(
        "F1RadGraph rewards have an unrecognised shape; expected one "
        "(simple, partial, complete) per sample or three parallel "
        "lists. Check the installed radgraph version.")


class RaTEScoreBackend:
    """
    RaTEScore: entity-aware similarity between two radiology texts.

    Scores are already per-sample, which is what `compute_score`
    returns for a pair of equal-length lists.
    """

    name = "RaTEScore"
    column = RATESCORE_COLUMN

    def __init__(self) -> None:
        try:
            from RaTEScore import RaTEScore
        except ImportError as exc:
            raise RuntimeError(
                f"importing RaTEScore failed: {exc!r} — install it "
                f"(pip install RaTEScore), or if it is installed, the "
                f"error above names the incompatible dependency."
            ) from exc
        self.scorer = RaTEScore()
        logger.info("RaTEScore backend ready")

    def score(self, predictions: Sequence[str],
              references: Sequence[str]) -> List[float]:
        # Empty predictions get 0.0 by convention rather than being fed
        # to the model (same guard as the RadGraph backend: blip2
        # zero-shot produced 2500 empty captions on 2026-12-14).
        n = len(predictions)
        nonempty = [i for i in range(n) if str(predictions[i]).strip()]
        out = [0.0] * n
        if not nonempty:
            logger.warning(f"    all {n} predictions in this block are "
                           f"empty: RaTEScore 0.0 by convention")
            return out
        if len(nonempty) < n:
            logger.warning(f"    {n - len(nonempty)} empty prediction(s) "
                           f"in this block: RaTEScore 0.0 by convention")
        scores = self.scorer.compute_score(
            [str(predictions[i]) for i in nonempty],
            [str(references[i]) for i in nonempty])
        if len(scores) != len(nonempty):
            raise RuntimeError(
                f"RaTEScore returned {len(scores)} scores for "
                f"{len(nonempty)} pairs")
        for k, i in enumerate(nonempty):
            out[i] = float(scores[k])
        return out


# ════════════════════════════════════════════════════════════════════
#  CSV round-trip
# ════════════════════════════════════════════════════════════════════

def read_rows(path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        return fieldnames, list(reader)


def write_rows(path: str, fieldnames: Sequence[str],
               rows: Sequence[Dict[str, Any]]) -> None:
    """
    Write via a temporary file and replace, so an interrupted write
    cannot leave a half-truncated predictions file where the original
    was. These files are the only record of the generations.
    """
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames),
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def has_value(row: Dict[str, str], column: str) -> bool:
    value = row.get(column, "")
    if value in ("", None):
        return False
    try:
        return float(value) == float(value)      # not nan
    except (TypeError, ValueError):
        return False


def score_file(path: str, backends: Sequence[Any],
               force: bool = False) -> Dict[str, int]:
    """Add each backend's column to one predictions CSV."""
    fieldnames, rows = read_rows(path)
    if not rows:
        logger.warning(f"  {os.path.basename(path)}: no rows")
        return {}

    counts: Dict[str, int] = {}
    for backend in backends:
        # A backend owns one column (and returns a list) or several
        # (and returns a dict keyed by column) — RadGraph produces its
        # seven columns from one model pass, so they share a backend.
        columns = list(getattr(backend, "columns", None)
                       or [backend.column])
        for column in columns:
            if column not in fieldnames:
                fieldnames.append(column)

        todo = [i for i, r in enumerate(rows)
                if force or not all(has_value(r, c) for c in columns)]
        if not todo:
            logger.info(f"  {backend.name}: all {len(rows)} rows already "
                        f"scored")
            continue

        logger.info(f"  {backend.name}: scoring {len(todo)} of {len(rows)} "
                    f"rows")
        started = time.time()
        done = 0
        for start in range(0, len(todo), BLOCK):
            block = todo[start:start + BLOCK]
            preds = [rows[i].get("prediction", "") or "" for i in block]
            refs = [rows[i].get("reference", "") or "" for i in block]
            try:
                values = backend.score(preds, refs)
            except Exception as exc:               # noqa: BLE001
                # One bad block should not cost the rows already scored,
                # which is why the file is rewritten before re-raising.
                logger.error(f"  {backend.name} failed on block "
                             f"{start // BLOCK}: {exc}")
                write_rows(path, fieldnames, rows)
                raise
            if not isinstance(values, dict):
                values = {columns[0]: values}
            for column in columns:
                for i, value in zip(block, values[column]):
                    rows[i][column] = f"{value:.6f}"
            done += len(block)
            rate = done / max(1e-9, time.time() - started)
            logger.info(f"    {done}/{len(todo)} ({rate:.1f} rows/s)")
            # Written every block, so an interrupted run resumes.
            write_rows(path, fieldnames, rows)
        for column in columns:
            counts[column] = counts.get(column, 0) + done

    write_rows(path, fieldnames, rows)
    return counts


# ════════════════════════════════════════════════════════════════════
#  Re-aggregation
# ════════════════════════════════════════════════════════════════════

def bootstrap_ci(values: List[float], resamples: int = 1000,
                 seed: int = 20261213) -> List[float]:
    """
    Percentile-bootstrap 95% CI of the mean. Fixed seed: the paper's
    intervals must not change between two runs over the same rows.
    """
    import random

    if len(values) < 2:
        return [values[0], values[0]] if values else []
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(resamples))
    low = means[max(0, int(0.025 * resamples) - 1)]
    high = means[min(resamples - 1, int(0.975 * resamples))]
    return [low, high]


def metrics_path_for(predictions_path: str) -> Optional[str]:
    """
    The metrics JSON that belongs to a predictions CSV.

    `predictions_test_base_zero_shot.csv` pairs with
    `metrics_base_zero_shot.json`: same suffix, different stem.
    """
    name = os.path.basename(predictions_path)
    if not name.startswith("predictions_test") or not name.endswith(".csv"):
        return None
    suffix = name[len("predictions_test"):-len(".csv")]
    return os.path.join(os.path.dirname(predictions_path),
                        f"metrics{suffix}.json")


def reaggregate(predictions_path: str) -> bool:
    """
    Recompute the two means in the metrics JSON from the CSV.

    Without this the per-sample columns would exist but nothing that
    reads `metrics*.json` — the collector, the paper's tables — would
    ever see them.
    """
    target = metrics_path_for(predictions_path)
    if not target or not os.path.isfile(target):
        return False

    _, rows = read_rows(predictions_path)
    with open(target, encoding="utf-8") as f:
        record = json.load(f)
    metrics = record.setdefault("metrics", {})

    changed = False
    for column in ALL_COLUMNS:
        values = [float(r[column]) for r in rows if has_value(r, column)]
        if not values:
            continue
        metrics[column] = sum(values) / len(values)
        metrics[f"n_{column}"] = len(values)
        metrics[f"{column}_ci95"] = bootstrap_ci(values)
        changed = True

    if changed:
        record["clinical_metrics_scored"] = time.strftime(
            "%Y-%m-%d %H:%M:%S")
        with open(target, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        logger.info(f"  re-aggregated {os.path.basename(target)}")
    return changed


# ════════════════════════════════════════════════════════════════════

def find_predictions(root: str, pattern: Optional[str]) -> List[str]:
    import glob
    paths = sorted(glob.glob(os.path.join(
        root, "runs", "*", "*", "eval", "predictions_test*.csv")))
    if pattern:
        paths = [p for p in paths if pattern in p]
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Add RadGraph-XL F1 and RaTEScore to existing "
                    "predictions.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--metric", choices=["radgraph", "ratescore", "all"],
                        default="all")
    parser.add_argument("--config", default=None,
                        help="only configurations whose path contains this")
    parser.add_argument("--force", action="store_true",
                        help="re-score rows that already have a value")
    parser.add_argument("--radgraph-model", default=RADGRAPH_MODEL)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    paths = find_predictions(root, args.config)
    if not paths:
        logger.error(f"no predictions found under {root}/runs/*/eval/. "
                     f"Run the evaluation first.")
        return 1

    logger.info(f"{len(paths)} prediction file(s) to score")

    backends: List[Any] = []
    failures: List[str] = []
    if args.metric in ("radgraph", "all"):
        try:
            backends.append(RadGraphBackend(args.radgraph_model))
        except RuntimeError as exc:
            failures.append(f"RadGraph-XL: {exc}")
    if args.metric in ("ratescore", "all"):
        try:
            backends.append(RaTEScoreBackend())
        except RuntimeError as exc:
            failures.append(f"RaTEScore: {exc}")

    for message in failures:
        logger.error(message)
    if not backends:
        logger.error("no scorer is available; nothing was written. The "
                     "affected columns stay empty and the paper's "
                     "tables will show them as pending.")
        return 1

    total: Dict[str, int] = {}
    for path in paths:
        logger.info(f"{os.path.relpath(path, root)}")
        counts = score_file(path, backends, force=args.force)
        for key, value in counts.items():
            total[key] = total.get(key, 0) + value
        reaggregate(path)

    logger.info("")
    for key, value in sorted(total.items()):
        logger.info(f"{key}: {value} rows scored")
    if failures:
        logger.warning(f"{len(failures)} scorer(s) unavailable; those "
                       f"columns were left alone")
    logger.info("Now rebuild the paper's tables: "
                "python3 collect_results.py && python3 make_paper_assets.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
