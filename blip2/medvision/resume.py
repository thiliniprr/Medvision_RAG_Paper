# medvision/resume.py
"""
Stop cleanly before the walltime ends, and pick up where you left off.

Roihu's `gpumedium` caps at 36 hours. The study needs considerably more
than that per configuration, so a run has to survive being cut into
pieces. The alternative — a job killed at the wall — loses everything
since the last checkpoint at exactly the point where the most work had
been done.

The contract:

  * Before each epoch, training asks whether the next one fits in the
    time left. The estimate is the measured duration of the epoch just
    finished, plus a margin, because the first epoch of a process pays
    for weight loading and CUDA setup that later ones do not.
  * If it does not fit, the epoch is not started. State is written and
    the process exits with `EXIT_INCOMPLETE`, which the orchestrator
    treats as "submit the next link in the chain", not as a failure.
  * On the next start, state is read back and the loop continues from
    the epoch after the last completed one, with the optimizer and
    scheduler restored. Without restoring those, resuming would reset
    the learning-rate schedule and the Adam moments every 36 hours,
    which is a different experiment from the one being reported.

What is deliberately *not* resumed: a partially completed epoch. An
epoch is the unit of work, so a cut mid-epoch repeats that epoch. Data
order is seeded, so the repeat is the same work rather than a different
pass over the data.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

#: Exit code meaning "ran out of time, state saved, more to do". Chosen
#: outside the range the shell and Python use for real failures so the
#: orchestrator can tell the two apart.
EXIT_INCOMPLETE = 42

#: Multiplier on the measured epoch time when asking whether the next
#: epoch fits. Epochs vary with batch composition and filesystem
#: contention, and overrunning the wall costs the whole epoch.
EPOCH_MARGIN = 1.25

#: Time set aside at the end for saving a checkpoint, writing the record
#: and flushing logs. Saving a CLIP optimizer state is a few hundred MB.
SHUTDOWN_SECONDS = 420.0


class TimeBudgetExceeded(Exception):
    """Raised to unwind out of training when the walltime is nearly up."""

    def __init__(self, stage: int, completed_epochs: int, message: str = ""):
        self.stage = stage
        self.completed_epochs = completed_epochs
        super().__init__(message or (
            f"stage {stage}: stopping after epoch {completed_epochs}, "
            f"not enough walltime left for another"))


# ════════════════════════════════════════════════════════════════════
#  The deadline
# ════════════════════════════════════════════════════════════════════

@dataclass
class Deadline:
    """
    When this process must be finished, and whether work still fits.

    `at` is an absolute unix time. It comes from the job's own remaining
    walltime where SLURM reports it, so a requeued link in a chain gets
    the right budget without being told.
    """
    at: Optional[float] = None
    shutdown_seconds: float = SHUTDOWN_SECONDS

    @property
    def unlimited(self) -> bool:
        return self.at is None

    @property
    def seconds_left(self) -> float:
        if self.at is None:
            return float("inf")
        return self.at - time.time() - self.shutdown_seconds

    def fits(self, seconds: float) -> bool:
        """Whether a unit of work of this duration still fits."""
        if self.at is None:
            return True
        return self.seconds_left >= seconds

    def describe(self) -> str:
        if self.at is None:
            return "no walltime limit"
        left = self.seconds_left
        return (f"{left / 3600.0:.2f} h of usable walltime left "
                f"(reserving {self.shutdown_seconds / 60:.0f} min to save)")


def deadline_from_environment(explicit_seconds: float = 0.0) -> Deadline:
    """
    Work out the deadline from the job, or from an explicit budget.

    `--time-budget` wins when given. Otherwise SLURM is asked how long
    this job has left, which is what makes a chained run self-sizing.
    """
    if explicit_seconds and explicit_seconds > 0:
        return Deadline(at=time.time() + explicit_seconds)

    remaining = _slurm_seconds_left()
    if remaining is not None:
        return Deadline(at=time.time() + remaining)
    return Deadline(at=None)


def _slurm_seconds_left() -> Optional[float]:
    """
    Seconds of walltime this job has left, via `squeue`.

    `scontrol show job` also carries it, but squeue's `%L` field is one
    value and one parse. Returns None off a cluster, or when the job has
    no limit.
    """
    import subprocess

    # The end time as exported by run_study.sh. On Roihu, Python runs
    # inside the python-pytorch container, which has no Slurm client:
    # squeue below fails, the job believes it has no walltime limit,
    # cannot stop cleanly to chain, and is killed at TIMEOUT. That is
    # what happened to clip_mimic on 2026-12-12. The batch script runs
    # on the host, where scontrol works, so it reads the end time there.
    for name in ("MEDVISION_JOB_END_UNIX", "SLURM_JOB_END_TIME"):
        value = os.environ.get(name, "").strip()
        if value.isdigit() and int(value) > 0:
            left = float(int(value) - time.time())
            logger.info(f"{name}: {left / 3600.0:.2f} h of walltime left")
            return max(left, 0.0)

    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")
    if not job_id:
        return None
    try:
        result = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-O", "TimeLeft"],
            capture_output=True, text=True, timeout=20)
        if result.returncode != 0:
            return None
        text = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None

    seconds = parse_duration(text)
    if seconds is None:
        return None
    logger.info(f"SLURM reports {text} of walltime left for job {job_id}")
    return seconds


def parse_duration(text: str) -> Optional[float]:
    """
    SLURM's TimeLeft into seconds.

    Forms: `D-HH:MM:SS`, `HH:MM:SS`, `MM:SS`, and `UNLIMITED`/`INVALID`.
    Note this is *not* the same grammar as a partition time limit, where
    a bare number means minutes — here every form has a colon.
    """
    text = (text or "").strip()
    if not text or text.upper() in ("UNLIMITED", "INVALID", "NOT_SET", "N/A"):
        return None
    days = 0.0
    if "-" in text:
        day_part, _, text = text.partition("-")
        try:
            days = float(day_part)
        except ValueError:
            return None
    bits = text.split(":")
    try:
        nums = [float(b) for b in bits]
    except ValueError:
        return None
    if len(nums) == 1:
        h, m, s = 0.0, 0.0, nums[0]
    elif len(nums) == 2:
        h, m, s = 0.0, nums[0], nums[1]
    else:
        h, m, s = nums[0], nums[1], nums[2]
    return days * 86400.0 + h * 3600.0 + m * 60.0 + s


# ════════════════════════════════════════════════════════════════════
#  Persisted state
# ════════════════════════════════════════════════════════════════════

@dataclass
class StageState:
    """Where one training stage got to."""
    stage: int
    epochs_completed: int = 0
    best_epoch: int = -1
    best_val_loss: float = float("inf")
    median_step_seconds: float = 0.0
    last_epoch_seconds: float = 0.0
    history: List[Dict[str, Any]] = field(default_factory=list)
    seconds_spent: float = 0.0
    finished: bool = False


@dataclass
class RunState:
    """
    The whole configuration's progress, across however many jobs.

    `links` counts how many jobs have worked on it, which is the number
    that tells a returning person whether chaining is behaving.
    """
    config: str = ""
    stage1: StageState = field(default_factory=lambda: StageState(stage=1))
    stage2: StageState = field(default_factory=lambda: StageState(stage=2))
    index_built: bool = False
    promoted: bool = False
    links: int = 0
    job_ids: List[str] = field(default_factory=list)

    #: The sample caps the run was trained under: train, eval, index,
    #: with None meaning the full split. This is what distinguishes a
    #: smoke run from the real thing, and it has to be part of the
    #: state, because everything else about them is identical. A smoke
    #: run finishes 8 samples through all 20 epochs and records
    #: `complete` entirely truthfully; without the caps recorded here,
    #: the next full run reads that state, believes the configuration is
    #: trained, and exits in four seconds reporting success.
    caps: Dict[str, Optional[int]] = field(
        default_factory=lambda: {"train": None, "eval": None, "index": None})
    #: 0 and None both mean "no cap" — see normalise_caps.

    def stage(self, number: int) -> StageState:
        return self.stage1 if number == 1 else self.stage2

    @property
    def complete(self) -> bool:
        return self.stage1.finished and self.stage2.finished and self.promoted

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def state_path(run_dir: str) -> str:
    return os.path.join(run_dir, "resume_state.json")


def normalise_caps(caps: Optional[Dict[str, Optional[int]]]
                   ) -> Dict[str, Optional[int]]:
    """
    One spelling for "no cap".

    `--max-train` and its siblings are `type=int, default=0`, where 0
    documents itself as "all of it", so a full run arrives here as
    `{train: 0, eval: 0, index: 0}` while a state file written before
    caps existed defaults to `{train: None, ...}`. Both mean the same
    run, and conflating them cost a day: a full run recorded
    `full_run: false`, every genuine result was refused by
    make_paper_assets as "not a full run", and two consecutive full
    runs discarded each other's resume state as a regime change.

    0 and None therefore both become None here, and every comparison
    and record goes through this function.
    """
    source = caps or {}
    out: Dict[str, Optional[int]] = {}
    for key in ("train", "eval", "index"):
        value = source.get(key)
        out[key] = None if not value else int(value)
    return out


def set_aside_optimizer_state(run_dir: str, config_name: str = "") -> None:
    """
    Move saved optimizer state out of the way when its run is discarded.

    Discarding the state file is not enough on its own. AdamW's saved
    moments live in `resume_optimizer_stage*.pt`, and if a run poisoned
    its weights with NaN then every moment in that file is NaN too. A
    later run that restores it computes its first update from NaN
    moments and writes NaN into every trainable weight before it has
    seen a single batch — which is exactly what happened to BLIP-2 on
    2026-12-11: two runs resumed a poisoned file, reported NaN at step
    3 with both the image and the text embeddings non-finite, and were
    stopped by the loss guard.

    The files are renamed rather than deleted, so a post-mortem can
    still open them and confirm the moments are NaN.
    """
    import glob

    for path in sorted(glob.glob(os.path.join(
            run_dir, "resume_optimizer_stage*.pt"))):
        try:
            os.replace(path, path + ".superseded")
            logger.warning(
                f"{config_name}: {os.path.basename(path)} belonged to the "
                f"discarded run and was set aside as "
                f"{os.path.basename(path)}.superseded; restoring its "
                f"optimizer moments would carry that run's state into "
                f"this one")
        except OSError as exc:
            logger.warning(f"{config_name}: could not set aside {path}: "
                           f"{exc}")


def caps_match(saved: Dict[str, Optional[int]],
               wanted: Dict[str, Optional[int]]) -> bool:
    """Whether saved progress was made under the caps now in force."""
    return normalise_caps(saved) == normalise_caps(wanted)


def describe_caps(caps: Dict[str, Optional[int]]) -> str:
    """`full` or `train<=8, eval<=4`, for a log line."""
    parts = [f"{k}<={v}" for k, v in sorted(normalise_caps(caps).items())
             if v is not None]
    return ", ".join(parts) if parts else "full"


def load_state(run_dir: str, config_name: str,
               caps: Optional[Dict[str, Optional[int]]] = None) -> RunState:
    """
    Read saved progress, or start fresh. Never fails on a bad file.

    `caps` is the sample caps this run will use. Progress made under
    different caps is discarded: a smoke run's state would otherwise
    satisfy a full run, which is how eight samples come to stand in for
    a whole study.
    """
    wanted = normalise_caps(caps)
    path = state_path(run_dir)
    if not os.path.isfile(path):
        return RunState(config=config_name, caps=dict(wanted))
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            f"resume state at {path} is unreadable ({exc}); starting this "
            f"configuration from the beginning."
        )
        return RunState(config=config_name, caps=dict(wanted))

    def stage_from(data: Dict[str, Any], number: int) -> StageState:
        data = data or {}
        return StageState(
            stage=number,
            epochs_completed=int(data.get("epochs_completed", 0) or 0),
            best_epoch=int(data.get("best_epoch", -1) or -1),
            best_val_loss=float(data.get("best_val_loss", float("inf"))),
            median_step_seconds=float(data.get("median_step_seconds", 0.0)),
            last_epoch_seconds=float(data.get("last_epoch_seconds", 0.0)),
            history=list(data.get("history", []) or []),
            seconds_spent=float(data.get("seconds_spent", 0.0)),
            finished=bool(data.get("finished", False)),
        )

    saved_caps = normalise_caps(raw.get("caps"))
    if not caps_match(saved_caps, wanted):
        logger.warning(
            f"{config_name}: saved progress was made with "
            f"{describe_caps(saved_caps)} but this run uses "
            f"{describe_caps(wanted)}; that progress does not apply here "
            f"and is being discarded. Training starts from the beginning "
            f"and will overwrite the checkpoints under {run_dir}.")
        set_aside_optimizer_state(run_dir, config_name)
        return RunState(config=config_name, caps=dict(wanted))

    state = RunState(
        config=raw.get("config", config_name),
        stage1=stage_from(raw.get("stage1", {}), 1),
        stage2=stage_from(raw.get("stage2", {}), 2),
        index_built=bool(raw.get("index_built", False)),
        promoted=bool(raw.get("promoted", False)),
        links=int(raw.get("links", 0) or 0),
        job_ids=list(raw.get("job_ids", []) or []),
        caps=dict(saved_caps),
    )
    logger.info(
        f"resuming {state.config}: stage 1 at epoch "
        f"{state.stage1.epochs_completed}"
        f"{' (done)' if state.stage1.finished else ''}, stage 2 at epoch "
        f"{state.stage2.epochs_completed}"
        f"{' (done)' if state.stage2.finished else ''}, "
        f"link {state.links + 1}"
    )
    return state


def save_state(run_dir: str, state: RunState) -> None:
    """
    Write progress, atomically.

    A job killed at the wall while writing this file would otherwise
    leave truncated JSON, and the next link would start from scratch —
    losing exactly the work the file exists to protect.
    """
    os.makedirs(run_dir, exist_ok=True)
    path = state_path(run_dir)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(state.as_dict(), f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


# ════════════════════════════════════════════════════════════════════
#  Optimizer and scheduler
# ════════════════════════════════════════════════════════════════════

def optimizer_path(run_dir: str, stage: int) -> str:
    return os.path.join(run_dir, f"resume_optimizer_stage{stage}.pt")


def save_optimizer(run_dir: str, stage: int, optimizer: Any,
                   scheduler: Any) -> None:
    """
    Save optimizer and scheduler state so a resume continues the schedule.

    Without this, every 36-hour link would restart the warmup and reset
    Adam's moments, which is a different optimisation trajectory from the
    one the results claim.
    """
    import torch

    os.makedirs(run_dir, exist_ok=True)
    payload = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    path = optimizer_path(run_dir, stage)
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)
    logger.info(f"  optimizer state saved: {path}")


def load_optimizer(run_dir: str, stage: int, optimizer: Any,
                   scheduler: Any) -> bool:
    """Restore optimizer and scheduler. Returns whether anything was found."""
    import torch

    path = optimizer_path(run_dir, stage)
    if not os.path.isfile(path):
        return False
    try:
        payload = torch.load(path, map_location="cpu")
        optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and payload.get("scheduler") is not None:
            scheduler.load_state_dict(payload["scheduler"])
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"could not restore optimizer state from {path} ({exc}); "
            f"continuing with a fresh optimizer, which restarts the "
            f"learning-rate schedule for this stage."
        )
        return False
    logger.info(f"  optimizer and scheduler restored from {path}")
    return True


# ════════════════════════════════════════════════════════════════════
#  Heartbeat
# ════════════════════════════════════════════════════════════════════
#
# `resume_state.json` is written once per epoch, and an epoch can run for
# hours. Between two writes there is no way to tell a job that is
# working from one that died — a wall kill, an OOM kill, a node failure
# and a hung dataloader all look identical: a log that stopped.
#
# The heartbeat is a small file rewritten every few seconds with where
# the run has got to. Its *modification time* is the useful part: if it
# is two minutes old the job is alive, and if it is two hours old it
# stopped two hours ago, at the step the file names. Nothing has to be
# running for that to be readable afterwards.

#: Seconds between writes. Often enough to be a liveness signal, rare
#: enough not to be a write per training step on a shared filesystem.
HEARTBEAT_INTERVAL = 20.0

_heartbeat_path: Optional[str] = None
_heartbeat_fields: Dict[str, Any] = {}
_heartbeat_last: float = 0.0
_heartbeat_started: float = 0.0


def heartbeat_path(run_dir: str) -> str:
    return os.path.join(run_dir, "heartbeat.json")


#: How long a heartbeat may go unwritten before its process is assumed
#: dead. Beats land every HEARTBEAT_INTERVAL inside a loop, but a model
#: load or a validation pass is quiet for minutes, so this is generous.
#: It is only the fallback: Slurm is asked first.
HEARTBEAT_STALE_AFTER = 900.0


class RunDirectoryBusy(RuntimeError):
    """Another live process is already working in this run directory."""


def _slurm_job_state(job_id: str) -> Optional[str]:
    """
    What Slurm says about a job, or None if it cannot say.

    Asking Slurm rather than guessing from timestamps is what keeps
    resume chaining working: a chained link starts seconds after its
    predecessor was killed, so the predecessor's heartbeat is still
    fresh, and a staleness test alone would refuse the very chaining
    the design depends on. A job that Slurm no longer lists as running
    is finished, however recently it wrote.
    """
    if not job_id:
        return None
    import subprocess

    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", str(job_id), "-o", "%T"],
            capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        # squeue exits non-zero for a job it has already forgotten,
        # which means the job is not running.
        return "GONE"
    state = (out.stdout or "").strip().splitlines()
    return (state[0].strip().upper() if state else "GONE")


def _process_alive(pid: int) -> bool:
    """Whether a pid exists, asked only about the local node."""
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    return True


def claim_run_directory(run_dir: str, config: str, phase: str) -> None:
    """
    Refuse to start if another live process owns this run directory.

    This is the guard for the failure of 2026-12-11 to 12. A gated
    study array (job 3862065) was left queued, started twenty hours
    later when nodes freed up, and ran all eight configurations into
    the same `runs/<config>/` directories as the per-configuration jobs
    already working there. Nothing objected. Both processes read and
    wrote one `resume_state.json`, so each resumed the other's epochs,
    and because the caps matched neither state file looked wrong. Every
    one of the eight directories ended up with two to four writers and
    the whole study's output had to be thrown away.

    Interleaved training is not a crash; it produces a plausible
    `training_record.json` assembled from two different weight
    trajectories, which is far worse than a failure for a paper that
    claims one controlled protocol.

    The owner is identified from `heartbeat.json`. Slurm decides
    whether it is alive, falling back to a pid check on the same node
    and then to heartbeat staleness. Set MEDVISION_FORCE_CLAIM=1 to
    override, which is for the case where you know the other job is
    gone and Slurm cannot be reached.
    """
    existing = read_heartbeat(run_dir)
    if not existing:
        return

    mine_job = os.environ.get("SLURM_JOB_ID", "")
    mine_task = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    their_job = str(existing.get("job_id") or "")
    their_task = str(existing.get("array_task") or "")
    their_pid = existing.get("pid")
    their_node = str(existing.get("node") or "")
    their_status = str(existing.get("status") or "")

    # Our own earlier record in this same job: nothing to refuse.
    if their_job and their_job == mine_job and their_task == mine_task:
        return
    if not their_job and their_pid and int(their_pid) == os.getpid():
        return

    if their_status in ("completed", "failed", "incomplete", "cancelled"):
        return

    if os.environ.get("MEDVISION_FORCE_CLAIM") == "1":
        logger.warning(
            f"{config}: MEDVISION_FORCE_CLAIM=1 — taking {run_dir} from "
            f"job {their_job or '?'} (pid {their_pid}) without checking")
        return

    state = _slurm_job_state(their_job)
    # None means Slurm could not be asked, which is not the same as the
    # job being gone. Inside the python-pytorch container there is no
    # squeue, and treating None as "gone" let the smoke array of
    # 2026-12-13 walk into all eight directories the real jobs were
    # using. Without an answer from Slurm, the heartbeat decides: a job
    # that stops cleanly writes its status (handled above), and one
    # that died stops beating and goes stale.
    if state == "GONE" and their_job:
        alive = False
    elif state is not None:
        alive = state in ("RUNNING", "PENDING", "COMPLETING", "CONFIGURING",
                          "RESIZING", "SUSPENDED")
    elif their_node and their_node == (
            os.environ.get("SLURMD_NODENAME", "") or _hostname()):
        alive = _process_alive(their_pid)
    else:
        age = time.time() - float(existing.get("updated_unix") or 0.0)
        alive = age < HEARTBEAT_STALE_AFTER

    if not alive:
        logger.info(
            f"{config}: {run_dir} was last used by job "
            f"{their_job or '?'} (pid {their_pid}, {their_status}), which "
            f"is no longer running; continuing")
        return

    raise RunDirectoryBusy(
        f"{config}: {run_dir} is already being written by job "
        f"{their_job or '?'}"
        + (f" task {their_task}" if their_task else "")
        + f" on {their_node or 'an unknown node'} (pid {their_pid}, "
        f"status {their_status or 'unknown'}, last beat "
        f"{existing.get('updated', 'unknown')}).\n"
        f"Two processes in one run directory share resume_state.json, so "
        f"each resumes the other's epochs and the resulting checkpoints "
        f"and training_record.json come from two different weight "
        f"trajectories. That is unusable, so this run stops instead.\n"
        f"Cancel the other job (scancel {their_job or '<job>'}), or if it "
        f"is already gone and Slurm cannot confirm it, re-run with "
        f"MEDVISION_FORCE_CLAIM=1.")


def read_heartbeat(run_dir: str) -> Dict[str, Any]:
    """The last heartbeat written in this directory, or {}."""
    path = heartbeat_path(run_dir)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def start_heartbeat(run_dir: str, config: str, phase: str) -> None:
    """Begin reporting liveness for this process."""
    global _heartbeat_path, _heartbeat_fields, _heartbeat_last
    global _heartbeat_started

    _heartbeat_path = heartbeat_path(run_dir)
    _heartbeat_started = time.time()
    _heartbeat_last = 0.0
    _heartbeat_fields = {
        "config": config,
        "phase": phase,
        "pid": os.getpid(),
        "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "array_task": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "node": os.environ.get("SLURMD_NODENAME", "") or _hostname(),
        "status": "starting",
    }
    beat(force=True)


def _hostname() -> str:
    try:
        import socket
        return socket.gethostname()
    except Exception:  # noqa: BLE001
        return ""


def beat(force: bool = False, **fields: Any) -> None:
    """
    Record progress, at most every HEARTBEAT_INTERVAL seconds.

    Safe to call every step: the rate limit is here, not at the call
    sites, so a training loop does not need to count. Never raises — a
    status file that cannot be written must not stop a run that is
    otherwise fine.
    """
    global _heartbeat_last

    if _heartbeat_path is None:
        return
    if fields:
        _heartbeat_fields.update(fields)

    now = time.time()
    if not force and (now - _heartbeat_last) < HEARTBEAT_INTERVAL:
        return
    _heartbeat_last = now

    payload = dict(_heartbeat_fields)
    payload["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    payload["updated_unix"] = now
    payload["elapsed_seconds"] = round(now - _heartbeat_started, 1)

    try:
        temporary = _heartbeat_path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(temporary, _heartbeat_path)
    except OSError:
        pass


def finish_heartbeat(status: str, detail: str = "") -> None:
    """
    Write the final state, so a stopped run says why it stopped.

    The distinction that matters afterwards: `completed` and
    `incomplete` were written deliberately; anything else means the
    process went away without getting here, and the file's age says
    when.
    """
    beat(force=True, status=status, detail=detail)
