#!/usr/bin/env python3
"""
Size the job before submitting it: how long each model needs, what GPUs
are free, and how much time there is before the next reservation.

    python3 plan_runtime.py                 # the plan, in a table
    python3 plan_runtime.py --emit sh       # shell assignments for submit_study.sh
    python3 plan_runtime.py --fit 12        # largest --max-train that fits 12 h

Where the time estimate comes from, in order of preference:

1. **Measured.** `runs/*/training_record.json` records the median
   seconds per micro-batch step for each stage, with the first step
   dropped. Step time scales linearly with the split, so even a smoke
   run of eight examples gives a real basis for extrapolation. Run
   `submit_study.sh --smoke-only` first and this becomes measurement
   rather than guesswork.

2. **Estimated.** The table below, which is a prior for one RTX Pro
   6000 and nothing more. It is stated per micro-batch step so it can be
   compared directly against a measured value, and every number it
   produces is labelled `est`.

Split sizes come from the datasets' own metadata, which is a cheap
lookup against the cache and no download.

The output is deliberately pessimistic in one direction: a walltime that
is too short loses the whole run at the point where it was most nearly
finished, so the estimate is multiplied by a safety factor and clamped
to the window actually available.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from medvision.config import (ALL_CONFIGS, DATASETS, MODELS, STAGE1_EPOCHS,
                              STAGE2_EPOCHS)

# ════════════════════════════════════════════════════════════════════
#  Priors — used only until a run has measured the real thing
# ════════════════════════════════════════════════════════════════════

#: Seconds per micro-batch step, forward and backward, on one RTX Pro
#: 6000 in bfloat16. Stage 2's figure includes the per-batch retrieval
#: encode and FAISS search, which stage 2 does for every batch.
#:
#: These are priors, not measurements. They exist so that a plan can be
#: made before any run has happened; the moment one has, the measured
#: value replaces them. Treat a plan built on these as an order of
#: magnitude, not a schedule.
STEP_SECONDS_PRIOR: Dict[str, Dict[int, float]] = {
    "clip":     {1: 0.35, 2: 2.20},   # stage 2 generates with MedGemma 4B
    "blip2":    {1: 0.90, 2: 1.60},
    "llava_ov": {1: 0.30, 2: 0.70},
    "medgemma": {1: 0.70, 2: 1.50},
}

#: Images embedded per second, inference only, for index building.
EMBED_RATE_PRIOR: Dict[str, float] = {
    "clip": 400.0, "blip2": 120.0, "llava_ov": 200.0, "medgemma": 90.0,
}

#: Seconds to generate one caption at evaluation, autoregressive.
GENERATE_SECONDS_PRIOR: Dict[str, float] = {
    "clip": 3.0, "blip2": 2.2, "llava_ov": 1.0, "medgemma": 3.0,
}

#: Validation passes are forward-only, so they cost less than a training
#: step. Half is conservative; the true figure is nearer a third.
VAL_STEP_FACTOR = 0.5

#: Loading weights, building the processor and the first CUDA context,
#: per process. Training is one process; evaluation is two (base and
#: fine-tuned).
STARTUP_SECONDS = 300.0

#: Multiplies the estimate before it becomes a walltime request. A
#: walltime that is too short loses the run at the point where it was
#: nearly finished; one that is too long only costs queue priority.
DEFAULT_SAFETY = 1.5

#: Partitions for interactive sessions and short tests. They are real
#: partitions with real GPUs, so they look like candidates, but placing
#: a multi-day study in one is wrong: the limits are short by design and
#: the capacity is meant to stay free for people waiting at a prompt.
#: Named explicitly with --partition, they are used anyway.
SHORT_PARTITIONS = {"interactive", "test", "debug", "devel", "gputest",
                    "gpuinteractive", "short"}

#: Fallback split sizes, if the dataset metadata cannot be read.
SPLIT_SIZE_FALLBACK: Dict[str, Dict[str, int]] = {
    "mimic": {"train": 200000, "validation": 1500, "test": 3000},
    "roco":  {"train": 60000, "validation": 9000, "test": 9000},
}


# ════════════════════════════════════════════════════════════════════
#  Dataset sizes
# ════════════════════════════════════════════════════════════════════

def split_sizes(dataset_key: str,
                cache_dir: Optional[str] = None) -> Tuple[Dict[str, int], str]:
    """
    Rows per split, from the dataset's own metadata.

    `load_dataset_builder` reads the metadata only — no rows are
    downloaded — so this is cheap even for MIMIC-CXR.
    """
    spec = DATASETS[dataset_key]
    try:
        from datasets import load_dataset_builder
        builder = load_dataset_builder(spec.hf_name, cache_dir=cache_dir)
        info = builder.info
        if not info.splits:
            raise ValueError("no split metadata")
        sizes: Dict[str, int] = {}
        for name, split in info.splits.items():
            n = getattr(split, "num_examples", 0) or 0
            sizes[str(name)] = int(n)
        if not any(sizes.values()):
            raise ValueError("split metadata has no counts")
        return sizes, "metadata"
    except Exception as exc:  # noqa: BLE001
        print(f"  ! could not read {spec.hf_name} split sizes ({exc});"
              f" using fallback figures", file=sys.stderr)
        return dict(SPLIT_SIZE_FALLBACK[dataset_key]), "fallback"


def resolve_roles(sizes: Dict[str, int]) -> Dict[str, int]:
    """Map train/validation/test onto whatever the dataset actually calls them."""
    aliases = {
        "train": ("train", "training"),
        "validation": ("validation", "valid", "val", "dev"),
        "test": ("test", "testing", "eval"),
    }
    out: Dict[str, int] = {}
    lowered = {k.lower(): v for k, v in sizes.items()}
    for role, names in aliases.items():
        for name in names:
            if name in lowered:
                out[role] = lowered[name]
                break
        else:
            out[role] = 0
    # datasets.py holds back 10% of train when a split is missing.
    if out["test"] == 0 and out["train"]:
        out["test"] = int(out["train"] * 0.10)
        out["train"] -= out["test"]
    if out["validation"] == 0 and out["train"]:
        out["validation"] = int(out["train"] * 0.10)
        out["train"] -= out["validation"]
    return out


# ════════════════════════════════════════════════════════════════════
#  Measured step times
# ════════════════════════════════════════════════════════════════════

@dataclass
class Measurement:
    step_seconds: Dict[int, float] = field(default_factory=dict)
    source: str = "prior"
    n_train_measured: int = 0


def measured_step_times(root: str) -> Dict[str, Measurement]:
    """
    Per-model step times from any run that has already happened.

    A smoke run counts: step time is per micro-batch, so eight examples
    measure it as well as eighty thousand do. Only the split size changes
    the total, and that is read separately.
    """
    out: Dict[str, Measurement] = {}
    pattern = os.path.join(root, "runs", "*", "*", "training_record.json")
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as f:
                record = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        config = record.get("config", {}).get("config", "")
        model_key = config.rsplit("_", 1)[0] if "_" in config else ""
        if model_key not in MODELS:
            continue
        entry = out.setdefault(model_key, Measurement())
        for stage_key, stage_no in (("stage1", 1), ("stage2", 2)):
            stage = record.get(stage_key, {})
            seconds = stage.get("median_step_seconds", 0.0) or 0.0
            if seconds > 0:
                # Several runs may exist for one model; the slowest is the
                # safer basis for a walltime.
                entry.step_seconds[stage_no] = max(
                    entry.step_seconds.get(stage_no, 0.0), float(seconds))
                entry.source = "measured"
                entry.n_train_measured = max(entry.n_train_measured,
                                             int(stage.get("n_train", 0) or 0))
    return out


# ════════════════════════════════════════════════════════════════════
#  Cost model
# ════════════════════════════════════════════════════════════════════

@dataclass
class ConfigEstimate:
    model_key: str
    dataset_key: str
    n_train: int
    n_validation: int
    n_test: int
    stage1_hours: float
    stage2_hours: float
    index_hours: float
    eval_hours: float
    basis: str

    @property
    def total_hours(self) -> float:
        return (self.stage1_hours + self.stage2_hours
                + self.index_hours + self.eval_hours
                + 3 * STARTUP_SECONDS / 3600.0)

    @property
    def name(self) -> str:
        return f"{self.model_key}_{self.dataset_key}"


def estimate_config(model_key: str, dataset_key: str, roles: Dict[str, int],
                    measurement: Measurement,
                    max_train: int = 0,
                    max_eval: int = 0) -> ConfigEstimate:
    spec = MODELS[model_key]

    n_train = roles["train"]
    if max_train:
        n_train = min(n_train, max_train)
    n_val = roles["validation"]
    n_test = roles["test"]
    if max_eval:
        n_val = min(n_val, max_eval)
        n_test = min(n_test, max_eval)
    n_corpus = n_train

    step = dict(STEP_SECONDS_PRIOR[model_key])
    step.update(measurement.step_seconds)
    basis = measurement.source

    def stage_hours(stage: int, epochs: int) -> float:
        micro = spec.micro_batch(stage)
        per_step = step[stage]
        train_steps = math.ceil(n_train / micro) if n_train else 0
        val_steps = math.ceil(n_val / micro) if n_val else 0
        per_epoch = (train_steps * per_step
                     + val_steps * per_step * VAL_STEP_FACTOR)
        return epochs * per_epoch / 3600.0

    embed_rate = EMBED_RATE_PRIOR[model_key]
    gen_seconds = GENERATE_SECONDS_PRIOR[model_key]

    # One index after stage 1, then one per evaluated state (base and
    # fine-tuned each build their own, from their own encoder).
    index_hours = 3 * (n_corpus / embed_rate) / 3600.0
    # Evaluation generates for every test image, twice.
    eval_hours = 2 * (n_test * gen_seconds) / 3600.0

    return ConfigEstimate(
        model_key=model_key,
        dataset_key=dataset_key,
        n_train=n_train,
        n_validation=n_val,
        n_test=n_test,
        stage1_hours=stage_hours(1, STAGE1_EPOCHS),
        stage2_hours=stage_hours(2, STAGE2_EPOCHS),
        index_hours=index_hours,
        eval_hours=eval_hours,
        basis=basis,
    )


def floor_hours(model_key: str, dataset_key: str, roles: Dict[str, int],
                max_eval: int = 0) -> float:
    """
    Hours the configuration costs with *no* training at all.

    Index building and evaluation scale with the corpus and the test
    split, not with the number of epochs, so capping `--max-train` can
    never go below this. ROCOv2's 9,000-image test split evaluated twice
    is hours of generation on its own, and if that already exceeds the
    budget then `--max-eval` is the lever, not `--max-train`.
    """
    n_test = roles["test"]
    if max_eval:
        n_test = min(n_test, max_eval)
    gen = GENERATE_SECONDS_PRIOR[model_key]
    return (2 * n_test * gen / 3600.0) + 3 * STARTUP_SECONDS / 3600.0


def largest_max_train(model_key: str, dataset_key: str, roles: Dict[str, int],
                      measurement: Measurement, budget_hours: float,
                      max_eval: int = 0) -> int:
    """
    Largest `--max-train` whose estimate fits `budget_hours`.

    Bisection rather than algebra: the cost is piecewise through the
    ceilings on step counts, and a search is both simpler to read and
    immune to a change in the cost model.
    """
    lo, hi = 0, roles["train"]
    if estimate_config(model_key, dataset_key, roles, measurement,
                       max_train=hi, max_eval=max_eval).total_hours \
            <= budget_hours:
        return hi
    for _ in range(40):
        mid = (lo + hi) // 2
        if mid == lo:
            break
        hours = estimate_config(model_key, dataset_key, roles, measurement,
                                max_train=mid,
                                max_eval=max_eval).total_hours
        if hours <= budget_hours:
            lo = mid
        else:
            hi = mid
    return lo


# ════════════════════════════════════════════════════════════════════
#  What the cluster has right now
# ════════════════════════════════════════════════════════════════════

def _run(cmd: List[str]) -> str:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=30)
        return result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _parse_gres_count(text: str) -> int:
    """`gpu:rtxpro6000:8(IDX:0-7)` -> 8; `(null)` -> 0."""
    if not text or "null" in text:
        return 0
    match = re.search(r":(\d+)(?:\(|$)", text.split("(")[0] + "(")
    if match:
        return int(match.group(1))
    tail = re.findall(r"(\d+)", text)
    return int(tail[0]) if tail else 0


def _parse_cpus_state(text: str) -> Tuple[int, int]:
    """
    sinfo's CPUsState `A/I/O/T` into (idle, total).

    This is the field that actually decides whether a job starts. A node
    can show every GPU free and still refuse the job because another
    allocation took the cores: g126 sat at 8/8 GPUs free and 2/96 CPUs
    free while a four-task array wanting 16 cores waited a day for it.
    """
    parts = (text or "").split("/")
    if len(parts) != 4:
        return 0, 0
    try:
        return int(parts[1]), int(parts[3])
    except ValueError:
        return 0, 0


@dataclass
class NodeState:
    name: str
    partition: str
    state: str
    gpus_total: int = 0
    gpus_used: int = 0
    cpus_idle: int = 0
    cpus_total: int = 0

    @property
    def gpus_free(self) -> int:
        return max(0, self.gpus_total - self.gpus_used)

    @property
    def usable(self) -> bool:
        """
        Whether this node could start a job now.

        SLURM appends a flag character to the compact state, and they do
        not all mean the same thing:

            *  not responding        — counting its GPUs as free would
                                       queue the array behind a dead node
            $  reservation / maintenance
            @  pending reboot
            ^  reboot issued
            %  powering down
            ~  powered down          — SLURM resumes it on demand
            #  powering up now
            -  PLANNED               — held for a pending higher-priority
                                       job, but it still takes backfill

        The first five disqualify a node. `~` and `#` only delay the
        start. `-` is the interesting one: the scheduler intends the
        node for something else later, so a long job will not fit but a
        short one that finishes before then will — which is exactly what
        the short-walltime advice is for. Treating `mix-` as unusable
        made every node on a busy cluster vanish and the free counts
        read zero.
        """
        state = self.state.strip()
        if any(flag in state for flag in ("*", "$", "@", "^", "%")):
            return False
        return state.strip("~#-").lower() in ("idle", "mix")

    @property
    def planned(self) -> bool:
        """Held for a future higher-priority job; backfill still fits."""
        return "-" in self.state

def node_states(gpu_model: str) -> List[NodeState]:
    out: List[NodeState] = []
    raw = _run(["sinfo", "-h", "-N", "-O",
                "NodeHost:40,Partition:40,StateCompact:20,"
                "Gres:60,GresUsed:60,CPUsState:30"])
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        name, partition, state = parts[0], parts[1], parts[2]
        gres, gres_used = parts[3], parts[4]
        cpus_idle, cpus_total = (_parse_cpus_state(parts[5])
                                 if len(parts) > 5 else (0, 0))
        if gpu_model.lower() not in gres.lower():
            continue
        out.append(NodeState(
            name=name, partition=partition.rstrip("*"), state=state,
            gpus_total=_parse_gres_count(gres),
            gpus_used=_parse_gres_count(gres_used),
            cpus_idle=cpus_idle, cpus_total=cpus_total,
        ))
    return out


def partition_limits() -> Dict[str, Dict[str, Any]]:
    """Time limit and priority tier per partition."""
    out: Dict[str, Dict[str, Any]] = {}
    for line in _run(["sinfo", "-h", "-o", "%P %l %p"]).splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].rstrip("*")
        out[name] = {
            "time_limit": parts[1],
            "priority_tier": parts[2] if len(parts) > 2 else "?",
        }
    return out


def parse_slurm_time(text: str) -> Optional[float]:
    """
    A SLURM time limit, in hours. `infinite` and anything unparseable
    return None.

    SLURM's accepted forms, and they are not interchangeable:

        minutes                       "30"          -> 0.5 h
        minutes:seconds               "30:00"       -> 0.5 h
        hours:minutes:seconds         "12:00:00"    -> 12 h
        days-hours                    "1-12"        -> 36 h
        days-hours:minutes            "1-12:30"     -> 36.5 h
        days-hours:minutes:seconds    "3-00:00:00"  -> 72 h

    Without a day part the leading field is *minutes*, with one it is
    hours. Reading a bare "120" as hours rather than two would make a
    two-hour partition look like a five-day one, and the planner would
    conclude that anything fits.
    """
    text = (text or "").strip()
    if not text or text.lower() in ("infinite", "unlimited", "n/a",
                                    "unknown", "none"):
        return None

    days = 0.0
    had_day_part = False
    if "-" in text:
        day_part, _, text = text.partition("-")
        had_day_part = True
        try:
            days = float(day_part)
        except ValueError:
            return None

    bits = [b for b in text.split(":")] if text else ["0"]
    try:
        nums = [float(b) for b in bits]
    except ValueError:
        return None

    if had_day_part:
        # days-hours[:minutes[:seconds]]
        hours = nums[0] if len(nums) > 0 else 0.0
        minutes = nums[1] if len(nums) > 1 else 0.0
        seconds = nums[2] if len(nums) > 2 else 0.0
    elif len(nums) == 1:
        hours, minutes, seconds = 0.0, nums[0], 0.0
    elif len(nums) == 2:
        hours, minutes, seconds = 0.0, nums[0], nums[1]
    else:
        hours, minutes, seconds = nums[0], nums[1], nums[2]

    return days * 24.0 + hours + minutes / 60.0 + seconds / 3600.0


@dataclass
class Reservation:
    name: str
    start: Optional[datetime]
    nodes: str
    state: str


def reservations() -> List[Reservation]:
    """
    Upcoming reservations, which are the schedule a job can actually see.

    A pending higher-priority job is not knowable in advance; a
    reservation is, and it is the thing that takes a node away at a
    known time.
    """
    out: List[Reservation] = []
    raw = _run(["scontrol", "show", "reservation"])
    if not raw or "No reservations" in raw:
        return out
    for block in raw.split("\n\n"):
        if "ReservationName=" not in block:
            continue
        flat = " ".join(block.split())
        fields = dict(re.findall(r"(\w+)=(\S+)", flat))
        start_text = fields.get("StartTime", "")
        start: Optional[datetime] = None
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                start = datetime.strptime(start_text, fmt)
                break
            except ValueError:
                continue
        out.append(Reservation(
            name=fields.get("ReservationName", "?"),
            start=start,
            nodes=fields.get("Nodes", ""),
            state=fields.get("State", ""),
        ))
    return out


def window_hours(node: Optional[str], partition: str,
                 limits: Dict[str, Dict[str, Any]],
                 reserves: List[Reservation]) -> Tuple[Optional[float], str]:
    """
    Hours available before either the partition limit or the next
    reservation that would take the node away.
    """
    reasons: List[str] = []
    limit = None
    info = limits.get(partition)
    if info:
        limit = parse_slurm_time(str(info.get("time_limit", "")))
        if limit is not None:
            reasons.append(f"{partition} limit {info['time_limit']}")

    now = datetime.now()
    soonest: Optional[float] = None
    soonest_name = ""
    for reservation in reserves:
        if reservation.start is None or reservation.start <= now:
            continue
        if node and node not in reservation.nodes and reservation.nodes:
            continue
        hours = (reservation.start - now).total_seconds() / 3600.0
        if hours > 0 and (soonest is None or hours < soonest):
            soonest = hours
            soonest_name = reservation.name

    if soonest is not None:
        reasons.append(f"reservation '{soonest_name}' starts in "
                       f"{soonest:.1f} h")
        limit = soonest if limit is None else min(limit, soonest)

    return limit, "; ".join(reasons) if reasons else "no limit reported"


def format_slurm_time(hours: float) -> str:
    """Hours into SLURM's D-HH:MM:SS, rounded up to the minute."""
    total_minutes = int(math.ceil(max(hours, 1 / 60.0) * 60))
    days, rem = divmod(total_minutes, 24 * 60)
    hrs, mins = divmod(rem, 60)
    return f"{days}-{hrs:02d}:{mins:02d}:00"


# ════════════════════════════════════════════════════════════════════
#  Report
# ════════════════════════════════════════════════════════════════════

def build_plan(args: argparse.Namespace) -> Dict[str, Any]:
    root = os.path.abspath(args.root)
    measurements = measured_step_times(root)

    roles_by_dataset: Dict[str, Dict[str, int]] = {}
    size_source: Dict[str, str] = {}
    for dataset_key in sorted({d for _, d in ALL_CONFIGS}):
        sizes, source = split_sizes(dataset_key, args.hf_cache)
        roles_by_dataset[dataset_key] = resolve_roles(sizes)
        size_source[dataset_key] = source

    estimates: List[ConfigEstimate] = []
    for model_key, dataset_key in ALL_CONFIGS:
        estimates.append(estimate_config(
            model_key, dataset_key, roles_by_dataset[dataset_key],
            measurements.get(model_key, Measurement()),
            max_train=args.max_train, max_eval=args.max_eval))

    # Group the configurations into array tasks the way the run will.
    #
    #   one GPU per task   the task's configurations run in sequence, so
    #                      its wall time is their SUM
    #   several GPUs       they run side by side, one per GPU, so its
    #                      wall time is their MAX
    #
    # Getting this wrong by a factor of four is the difference between
    # "fits in two links" and "fits in eight".
    per_task: Dict[str, float] = {}
    chunk = max(1, args.configs_per_task)
    parallel = args.gpus_per_task > 1
    for start in range(0, len(estimates), chunk):
        group = estimates[start:start + chunk]
        if not group:
            continue
        label = ", ".join(e.name for e in group)
        hours = (max(e.total_hours for e in group) if parallel
                 else sum(e.total_hours for e in group))
        per_task[label] = hours

    gpu_model = args.gres.split(":")[1] if ":" in args.gres else args.gres
    nodes = node_states(gpu_model)
    limits = partition_limits()
    reserves = reservations()

    return {
        "root": root,
        "estimates": estimates,
        "per_task": per_task,
        "roles": roles_by_dataset,
        "size_source": size_source,
        "measurements": measurements,
        "nodes": nodes,
        "limits": limits,
        "reservations": reserves,
        "gpu_model": gpu_model,
    }


def choose_placement(plan: Dict[str, Any], args: argparse.Namespace
                     ) -> Dict[str, Any]:
    """
    Pick the partition and node that fit the work, and a walltime.

    Preference: a partition whose window covers the slowest task, with
    enough free GPUs for the array. Between equals, the one with more
    free GPUs now, so the array starts rather than queues.
    """
    tasks_needed = args.tasks
    slowest = max(plan["per_task"].values()) if plan["per_task"] else 0.0
    wanted = slowest * args.safety

    candidates: List[Dict[str, Any]] = []
    by_partition: Dict[str, List[NodeState]] = {}
    for node in plan["nodes"]:
        by_partition.setdefault(node.partition, []).append(node)

    gpus_per_task = max(1, args.gpus_per_task)
    cpus_per_task = max(1, args.cpus_per_task)

    for partition, members in sorted(by_partition.items()):
        if args.partition and partition != args.partition:
            continue
        if not args.partition and partition.lower() in SHORT_PARTITIONS:
            # Interactive and test partitions are for people at a
            # prompt; a study belongs in a batch partition.
            continue
        usable_nodes = [n for n in members if n.usable]
        free_now = sum(n.gpus_free for n in usable_nodes)
        cpus_now = sum(n.cpus_idle for n in usable_nodes)

        # A task needs BOTH its GPUs and its cores. Counting only GPUs
        # is how a node showing 8/8 free looked ready while 2 idle cores
        # kept a 16-core array waiting a day.
        by_gpu = free_now // gpus_per_task
        by_cpu = cpus_now // cpus_per_task
        startable = min(by_gpu, by_cpu)
        limit, reason = window_hours(None, partition, plan["limits"],
                                     plan["reservations"])
        candidates.append({
            "partition": partition,
            "free_gpus": free_now,
            "free_cpus": cpus_now,
            "startable_tasks": startable,
            "limited_by": ("cpus" if by_cpu < by_gpu
                           else ("gpus" if by_gpu < by_cpu else "both")),
            "usable_nodes": [n.name for n in usable_nodes],
            "window_hours": limit,
            "window_reason": reason,
            "fits": (limit is None or limit >= wanted),
            "starts_now": startable >= 1,
        })

    def rank(c: Dict[str, Any]) -> tuple:
        # Starting at all beats a longer window: a chained run in a
        # partition that can take it now finishes sooner than a perfect
        # fit that waits a day for cores.
        return (0 if c["starts_now"] else 1,
                0 if c["fits"] else 1,
                -c["startable_tasks"],
                -c["free_gpus"])

    candidates.sort(key=rank)
    best = candidates[0] if candidates else None

    window = best["window_hours"] if best else None
    if window is None:
        request = wanted
        clamped = False
        links = 1
    else:
        request = min(wanted, window * 0.98)
        clamped = wanted > window
        # Resume chaining turns a window shorter than the work into more
        # jobs rather than a failure: each link trains until it is nearly
        # out of walltime, saves, and submits the next.
        links = max(1, int(math.ceil(wanted / request))) if request > 0 else 1

    return {
        "candidates": candidates,
        "best": best,
        "slowest_task_hours": slowest,
        "wanted_hours": wanted,
        "request_hours": request,
        "clamped": clamped,
        "links_needed": links,
        "max_chain": args.max_chain,
        "fits_chain": links <= args.max_chain,
        "tasks_needed": tasks_needed,
    }


def print_report(plan: Dict[str, Any], placement: Dict[str, Any],
                 args: argparse.Namespace) -> None:
    measured = [k for k, m in plan["measurements"].items()
                if m.source == "measured"]
    print("══ runtime estimate ══")
    if measured:
        print(f"  measured step times for: {', '.join(sorted(measured))}")
    missing = sorted(set(MODELS) - set(measured))
    if missing:
        print(f"  estimated (no run yet) for: {', '.join(missing)}")
        print("  → run `bash submit_study.sh --smoke-only` first and "
              "re-run this;")
        print("    the smoke run measures step time directly.")
    print()

    for dataset_key, roles in sorted(plan["roles"].items()):
        print(f"  {DATASETS[dataset_key].label}  [{plan['size_source'][dataset_key]}]")
        print(f"    train {roles['train']:,}  validation "
              f"{roles['validation']:,}  test {roles['test']:,}")
    print()

    print(f"  {'configuration':<18} {'basis':<9} {'stage1':>8} {'stage2':>8} "
          f"{'index':>7} {'eval':>7} {'total':>8}")
    for estimate in plan["estimates"]:
        print(f"  {estimate.name:<18} {estimate.basis:<9} "
              f"{estimate.stage1_hours:>7.1f}h {estimate.stage2_hours:>7.1f}h "
              f"{estimate.index_hours:>6.1f}h {estimate.eval_hours:>6.1f}h "
              f"{estimate.total_hours:>7.1f}h")
    print()

    shape = ("side by side on "
             f"{args.gpus_per_task} GPUs" if args.gpus_per_task > 1
             else "in sequence on 1 GPU")
    print(f"  per array task ({args.configs_per_task} configuration(s), "
          f"{shape}):")
    for label, hours in sorted(plan["per_task"].items(),
                               key=lambda kv: -kv[1]):
        print(f"    {hours:>7.1f} h   {label}")
    print(f"  slowest task: {placement['slowest_task_hours']:.1f} h  "
          f"x safety {args.safety} = {placement['wanted_hours']:.1f} h")
    print()

    print(f"══ {plan['gpu_model']} availability ══")
    if not plan["nodes"]:
        print("  (sinfo reported no matching nodes — not on the cluster?)")
    else:
        print(f"  {'node':<10} {'partition':<12} {'state':<10} "
              f"{'GPUs free':>10} {'CPUs free':>10}")
        for node in sorted(plan["nodes"], key=lambda n: (n.name, n.partition)):
            mark = " " if node.usable else "✗"
            print(f"  {mark} {node.name:<8} {node.partition:<12} "
                  f"{node.state:<10} "
                  f"{node.gpus_free:>4}/{node.gpus_total:<5} "
                  f"{node.cpus_idle:>4}/{node.cpus_total:<5}")
        print()
        print("  A node with free GPUs and no free cores cannot take the")
        print("  job: a task needs both.")
    print()

    if plan["reservations"]:
        print("══ reservations ══")
        now = datetime.now()
        for reservation in plan["reservations"]:
            when = "already running"
            if reservation.start and reservation.start > now:
                hours = (reservation.start - now).total_seconds() / 3600.0
                when = f"starts in {hours:.1f} h"
            print(f"  {reservation.name:<22} {reservation.nodes:<18} {when}")
        print()

    print("══ placement ══")
    for candidate in placement["candidates"]:
        window = candidate["window_hours"]
        window_text = f"{window:.1f} h" if window is not None else "unlimited"
        flags = []
        if not candidate["starts_now"]:
            flags.append(f"nothing can start now — short of "
                         f"{candidate['limited_by']}")
        elif candidate["startable_tasks"] < placement["tasks_needed"]:
            flags.append(f"{candidate['startable_tasks']} of "
                         f"{placement['tasks_needed']} task(s) can start now")
        note = f"   ({'; '.join(flags)})" if flags else "   (can start now)"
        print(f"  {candidate['partition']:<12} window {window_text:<12} "
              f"free {candidate['free_gpus']:>2} GPU / "
              f"{candidate['free_cpus']:>3} CPU{note}")
        print(f"               {candidate['window_reason']}")
    print()

    best = placement["best"]
    if not best:
        print("  No partition has the requested GPU. Nothing to submit.")
        return

    print(f"  → partition {best['partition']}, "
          f"--time {format_slurm_time(placement['request_hours'])}")

    if placement["clamped"] and placement["fits_chain"]:
        # Not a problem: the run saves state before the wall and the next
        # link continues from the epoch it reached.
        print(f"    the slowest task needs "
              f"{placement['wanted_hours']:.1f} h and the window is "
              f"{best['window_hours']:.1f} h, so it runs as "
              f"{placement['links_needed']} chained job(s)")
        print(f"    (limit {placement['max_chain']}; each link resumes "
              f"from the saved epoch)")
        elapsed = placement["links_needed"] * placement["request_hours"]
        print(f"    expect roughly {elapsed / 24:.1f} days of wall clock "
              f"plus queue time between links")

    if placement["clamped"] and not placement["fits_chain"]:
        budget = placement["request_hours"]
        print()
        print(f"  ⚠ the slowest task needs ~"
              f"{placement['wanted_hours']:.1f} h, which is "
              f"{placement['links_needed']} chained links of "
              f"{best['window_hours']:.1f} h — more than the limit of "
              f"{placement['max_chain']}.")
        print("    Options:")
        print(f"      · raise the limit: MEDVISION_MAX_CHAIN="
              f"{placement['links_needed']}")
        print("      · cap the splits — the largest that fits:")
        blocked: List[str] = []
        # Iterate the configurations themselves. An earlier version
        # looped over per_task's keys, which became joined labels like
        # "medgemma_mimic, medgemma_roco" when tasks started holding
        # several configurations — so nothing matched a model name and
        # the advice printed an empty list.
        for model_key, dataset_key in sorted(
                ALL_CONFIGS,
                key=lambda c: -next((e.total_hours for e in plan["estimates"]
                                     if e.model_key == c[0]
                                     and e.dataset_key == c[1]), 0.0)):
            roles = plan["roles"][dataset_key]
            # Each task's budget is split across the configurations it
            # owns, unless they run side by side on their own GPUs.
            per_config = max(1, args.configs_per_task)
            share = budget if args.gpus_per_task > 1 else budget / per_config
            base = floor_hours(model_key, dataset_key, roles, args.max_eval)
            name = f"{model_key}_{dataset_key}"
            if base >= share:
                # Evaluation alone overruns, so no training cap helps.
                room = max(share - 3 * STARTUP_SECONDS / 3600.0, 0.0)
                gen = GENERATE_SECONDS_PRIOR[model_key]
                fits_eval = int(room * 3600.0 / (2 * gen)) if gen else 0
                print(f"          {name}: evaluation alone needs "
                      f"{base:.1f} h — add --max-eval {fits_eval:,}")
                blocked.append(name)
                continue
            fitted = largest_max_train(
                model_key, dataset_key, roles,
                plan["measurements"].get(model_key, Measurement()),
                budget_hours=share, max_eval=args.max_eval)
            print(f"          {name}: --max-train {fitted:,}")
        print("      · fewer epochs (STAGE1_EPOCHS / STAGE2_EPOCHS in")
        print("        medvision/config.py) — stage 2 dominates every total")
        print("      · a partition with a longer window, if one exists")
        if blocked:
            print()
            print("    Note: for " + ", ".join(blocked) + " the test split")
            print("    is the binding cost, not training. Capping the test")
            print("    split changes what the reported numbers mean, so")
            print("    decide that deliberately rather than to fit a queue.")
    advise_start_sooner(plan, placement, args)


def advise_start_sooner(plan: Dict[str, Any], placement: Dict[str, Any],
                        args: argparse.Namespace) -> None:
    """
    What to change so the job starts sooner, in order of effect.

    Two levers dominate, and neither is obvious from squeue:

    * **Cores.** A task needs its GPUs *and* its cores. A node can sit
      with every GPU idle and still refuse the job. Asking for fewer
      cores is often the difference between starting now and starting
      tomorrow — at the cost of data workers, which is a real but
      recoverable loss.

    * **Walltime.** The scheduler backfills short jobs into the gaps
      ahead of a large reservation. A three-day request cannot fit an
      eighteen-hour gap; a twelve-hour one can, repeatedly. Resume
      chaining is what makes that safe: the work continues in the next
      link instead of being lost, so a short walltime costs queue
      round-trips rather than progress.
    """
    best = placement["best"]
    if not best:
        return

    cpus = max(1, args.cpus_per_task)
    gpus = max(1, args.gpus_per_task)
    if best["starts_now"] and \
            best["startable_tasks"] >= placement["tasks_needed"]:
        print(f"    everything requested can start now "
              f"({best['free_gpus']} GPU / {best['free_cpus']} CPU free)")
        return

    print()
    print("  ── starting sooner ──")
    print(f"    asking for {gpus} GPU and {cpus} core(s) per task; "
          f"{best['free_gpus']} GPU and {best['free_cpus']} core(s) are "
          f"free in {best['partition']}")

    if best["free_cpus"] < cpus and best["free_gpus"] >= gpus:
        fits = max(1, best["free_cpus"])
        print(f"    · cores are the constraint, not GPUs. "
              f"CPUS={fits} would let a task start now.")
        print("      Fewer cores means fewer data workers and a slower "
              "epoch, but a slow epoch beats a queued one.")
    elif best["free_gpus"] < gpus:
        print("    · GPUs are the constraint; nothing to trim but the wait.")

    window = best["window_hours"]
    if window:
        for shorter in (12, 24):
            if shorter < window * 0.9:
                print(f"    · TIME={shorter:02d}:00:00 backfills into gaps a "
                      f"{window:.0f} h request cannot. Chaining continues "
                      f"the work, so nothing is lost.")
                break

    if placement["tasks_needed"] > 1:
        print(f"    · a narrower array starts earlier: each task waits for "
              f"its own {gpus} GPU and {cpus} core(s), so fewer tasks "
              f"means less to wait for.")


def emit_shell(plan: Dict[str, Any], placement: Dict[str, Any]) -> None:
    """Assignments for submit_study.sh to eval."""
    best = placement["best"]
    if not best:
        print("PLAN_OK=0")
        return
    print("PLAN_OK=1")
    print(f"PLAN_PARTITION={best['partition']}")
    print(f"PLAN_TIME={format_slurm_time(placement['request_hours'])}")
    print(f"PLAN_FREE_GPUS={best['free_gpus']}")
    print(f"PLAN_CLAMPED={1 if placement['clamped'] else 0}")
    print(f"PLAN_LINKS={placement['links_needed']}")
    print(f"PLAN_FITS_CHAIN={1 if placement['fits_chain'] else 0}")
    best = placement["best"]
    print(f"PLAN_FREE_CPUS={best['free_cpus'] if best else 0}")
    print(f"PLAN_STARTABLE={best['startable_tasks'] if best else 0}")
    print(f"PLAN_SLOWEST_HOURS={placement['slowest_task_hours']:.2f}")
    # A node is deliberately not emitted: pinning is what stalled the
    # first submission, and any node in the partition will do.
    print("PLAN_NODELIST=")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Estimate runtime, check GPUs, and size the walltime.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--gres", default=os.environ.get(
        "GRES", "gpu:rtxpro6000:1"))
    parser.add_argument("--partition", default=os.environ.get("PARTITION", ""),
                        help="restrict to this partition; default considers all")
    parser.add_argument("--tasks", type=int, default=4,
                        help="array tasks wanted")
    parser.add_argument("--configs-per-task", type=int, default=2,
                        help="configurations each array task owns")
    parser.add_argument("--cpus-per-task", type=int,
                        default=int(os.environ.get("CPUS", 4)),
                        help="cores each task asks for; this is often what "
                             "actually keeps a job queued")
    parser.add_argument("--gpus-per-task", type=int, default=1,
                        help="GPUs per task; more than one means the "
                             "task's configurations run side by side")
    parser.add_argument("--max-chain", type=int,
                        default=int(os.environ.get("MEDVISION_MAX_CHAIN", 12)),
                        help="resume links allowed before giving up")
    parser.add_argument("--safety", type=float, default=DEFAULT_SAFETY)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-eval", type=int, default=0)
    parser.add_argument("--hf-cache", default=os.environ.get("HF_HOME"))
    parser.add_argument("--fit", type=float, default=0.0, metavar="HOURS",
                        help="print the largest --max-train fitting this budget")
    parser.add_argument("--emit", choices=["sh"], default=None,
                        help="emit shell assignments instead of a report")
    args = parser.parse_args()

    plan = build_plan(args)
    placement = choose_placement(plan, args)

    if args.fit:
        print(f"largest --max-train fitting {args.fit:.1f} h per task "
              f"(two datasets each):")
        for model_key in sorted(MODELS):
            for dataset_key in sorted({d for m, d in ALL_CONFIGS
                                       if m == model_key}):
                fitted = largest_max_train(
                    model_key, dataset_key, plan["roles"][dataset_key],
                    plan["measurements"].get(model_key, Measurement()),
                    budget_hours=args.fit / 2.0, max_eval=args.max_eval)
                print(f"  {model_key}_{dataset_key:<8} --max-train {fitted:,}")
        return 0

    if args.emit == "sh":
        emit_shell(plan, placement)
        return 0

    print_report(plan, placement, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
