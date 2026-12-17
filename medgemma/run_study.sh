#!/bin/bash
#SBATCH --job-name=medvision_v3
#SBATCH --output=slurm_logs/medvision_v3_%A_%a.out
#SBATCH --error=slurm_logs/medvision_v3_%A_%a.err
#
# Resources are NOT set here: they differ per cluster and are passed on
# the sbatch command line by submit_study.sh, from sites/<site>.sh.
# Directives in this file would silently win over a site profile, which
# is how a TCSC-specific --partition=small once sent a job to a
# partition with no GPU.
#
# ════════════════════════════════════════════════════════════════════
#  MedVision V3 — all 8 configurations (4 models x 2 datasets)
# ════════════════════════════════════════════════════════════════════
#
#  Usage
#    sbatch run_study.sh checkenv               # does this node work at all
#    sbatch run_study.sh smoke                  # every code path, tiny
#    sbatch run_study.sh all                    # train + evaluate all 8
#    sbatch run_study.sh train medgemma mimic   # one configuration
#    sbatch run_study.sh eval  all              # evaluate what is trained
#    bash   run_study.sh collect                # gather results, no GPU
#
#  Phases:  checkenv | smoke | train | eval | zeroshot | all
#           collect | paper | prefetch
#  Models:  all | clip | blip2 | llava_ov | medgemma
#  Datasets: all | mimic | roco
#
#  Pinning to a node (g126 is in the large,longrun partitions):
#    sbatch --nodelist=g126 run_study.sh all
#
#  As a 4-task array, one model per GPU — use submit_study.sh, which
#  also queues the dependent collect job:
#    bash submit_study.sh
#
#  Inside an array task, the model is taken from SLURM_ARRAY_TASK_ID
#  when no model is named on the command line (0=clip, 1=blip2,
#  2=llava_ov, 3=medgemma); each task runs both datasets for its model.
#
#  The shebang is the first line and the SBATCH block follows it. A
#  comment above the shebang makes sbatch ignore the directives, which
#  silently sent an earlier job to the default partition with no GPU.
# ════════════════════════════════════════════════════════════════════

set -uo pipefail

# ── Locate the study, wherever this was launched from ───────────────
#
# Under sbatch the script is copied to /var/spool/slurmd/job<N>/slurm_script,
# so BASH_SOURCE points into a directory the job cannot write to. That
# produced "mkdir: cannot create directory '/var/spool/slurmd/...':
# Permission denied" twice. Each candidate is tested for the package
# before being accepted.

# A last-resort location, used only when nothing else resolves. The
# site profile's own value is preferred but is not yet loaded at this
# point — the profile lives inside the study this is trying to find.
CLUSTER_FALLBACK="${MEDVISION_FALLBACK:-/scratch/<TCSC_ACCOUNT>/MNTP/MedVision_V2}"

_has_study() {
    [[ -n "${1:-}" && -f "$1/medvision/config.py" && -f "$1/train_model.py" ]]
}

BASE_DIR=""
SCRIPT_PATH="${BASH_SOURCE[0]:-$0}"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" 2>/dev/null && pwd || echo "")"

for candidate in "${MEDVISION_ROOT:-}" "${SLURM_SUBMIT_DIR:-}" \
                 "$SCRIPT_DIR" "$PWD" "$CLUSTER_FALLBACK"; do
    if _has_study "$candidate"; then
        BASE_DIR="$candidate"
        break
    fi
done

if [[ -z "$BASE_DIR" ]]; then
    echo "ERROR: could not find the MedVision V3 package." >&2
    echo "  Tried: MEDVISION_ROOT='${MEDVISION_ROOT:-}'," >&2
    echo "         SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-}'," >&2
    echo "         script dir='$SCRIPT_DIR', PWD='$PWD'," >&2
    echo "         fallback='$CLUSTER_FALLBACK'" >&2
    echo "  Set MEDVISION_ROOT to the directory holding medvision/." >&2
    exit 1
fi

cd "$BASE_DIR" || exit 1
mkdir -p slurm_logs runs runs_smoke logs

# ── Console capture ─────────────────────────────────────────────────
#
# SLURM already writes this job's output, but a chained run spreads it
# across one file per link, each named after a job id nobody remembers.
# Everything is therefore also appended, with timestamps, to one file
# that survives the chain:
#
#     logs/console.log
#
# Timestamps are the point: when a job is killed at the walltime or
# loses its node, nothing writes a final line — the log just ends. The
# last timestamp is then the only record of when it stopped.
MASTER_LOG="${MEDVISION_CONSOLE_LOG:-$BASE_DIR/logs/console.log}"
mkdir -p "$(dirname "$MASTER_LOG")"

if [[ -z "${MEDVISION_NO_TEE:-}" ]]; then
    # Line-buffered so a `tail -f` keeps up, and unbuffered on the awk
    # side for the same reason.
    exec > >(
        while IFS= read -r line; do
            printf '%s %s\n' "$(date '+%F %T')" "$line"
        done | tee -a "$MASTER_LOG"
    ) 2>&1
    # The writer is a background process; give it a moment to drain so
    # the last lines of a run are not lost at exit.
    trap 'sleep 0.3' EXIT
fi

# ── Site profile ────────────────────────────────────────────────────
#
# Everything cluster-specific — partitions, GPU type, how Python is
# activated, where the cache lives — comes from sites/<site>.sh.
MEDVISION_SITE="${MEDVISION_SITE:-tcsc}"
SITE_FILE="$BASE_DIR/sites/${MEDVISION_SITE}.sh"
if [[ ! -f "$SITE_FILE" ]]; then
    echo "ERROR: no site profile at $SITE_FILE" >&2
    echo "  Available: $(find "$BASE_DIR/sites" -maxdepth 1 -name '*.sh' \
        -not -name '_*' -exec basename {} .sh \; 2>/dev/null \
        | sort | tr '\n' ' ')" >&2
    echo "  Set MEDVISION_SITE to one of them." >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$SITE_FILE"
# Site-neutral helpers: CUDA library paths, the torch import check.
# shellcheck disable=SC1091
source "$BASE_DIR/sites/_common.sh"

# ── Environment ─────────────────────────────────────────────────────
#
# An environment file is sourced first, if one is named, so it can set
# HF_HOME and the token before anything below depends on them. `set -a`
# exports whatever it defines. The token itself is never read here —
# medvision/config.py resolves that, including $HOME/.hf_token.
if [[ -n "${MEDVISION_ENV_FILE:-}" ]]; then
    if [[ -f "$MEDVISION_ENV_FILE" ]]; then
        echo "sourcing environment file: $MEDVISION_ENV_FILE"
        set -a
        # shellcheck disable=SC1090
        source "$MEDVISION_ENV_FILE"
        set +a
    else
        echo "ERROR: MEDVISION_ENV_FILE='$MEDVISION_ENV_FILE' does not exist." >&2
        exit 1
    fi
fi

export HF_HOME="${HF_HOME:-$SITE_HF_HOME}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Keep datasets' own cache next to the model cache rather than in $HOME.
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"

# The site profile knows how Python is activated here: a conda env on
# TCSC, a module or venv on Roihu's ARM GPU nodes.
# `set -u` is lifted across this call. It runs third-party shell code —
# CSC's profile, Lmod's `module` function, a venv's activate script —
# and any unset variable any of them reads would kill this script with
# a single cryptic line. Our own code keeps -u.
set +u
site_activate_python
activate_rc=$?
set -u

# The job's end time, read here on the host because Python runs inside
# a container with no Slurm client (see resume._slurm_seconds_left).
if [[ -n "${SLURM_JOB_ID:-}" && -z "${MEDVISION_JOB_END_UNIX:-}" ]]; then
    _end="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null \
            | grep -o 'EndTime=[^ ]*' | head -1 | cut -d= -f2)"
    if [[ -n "$_end" && "$_end" != "Unknown" ]]; then
        MEDVISION_JOB_END_UNIX="$(date -d "$_end" +%s 2>/dev/null || true)"
        [[ -n "$MEDVISION_JOB_END_UNIX" ]] && export MEDVISION_JOB_END_UNIX
    fi
    unset _end
fi

# One directory per submitted job: every path a run writes lives under
# runs/<config>/$MEDVISION_RUN_ID/. A chained follow-on job inherits
# the id through its export list and continues the same run; any other
# job gets a directory of its own. See medvision/config.py (Paths).
if [[ -z "${MEDVISION_RUN_ID:-}" ]]; then
    MEDVISION_RUN_ID="$(date +%Y%m%d_%H%M%S)_job${SLURM_JOB_ID:-local$$}"
fi
export MEDVISION_RUN_ID
echo "run id: $MEDVISION_RUN_ID"
if [[ $activate_rc -ne 0 ]]; then
    echo "ERROR: could not activate the Python environment for" \
         "$SITE_NAME." >&2
    exit 1
fi

PYTHON="${PYTHON:-python3}"

# A pip-installed PyTorch keeps its CUDA runtime inside site-packages
# and does not always find its own way back to it. V1 did this too; its
# version located the directory by importing torch, which cannot work
# when the missing library is what stops torch importing.
medvision_prepare_libraries

# Fail here, once, rather than inside each of eight configurations.
if ! medvision_check_torch; then
    echo >&2
    echo "Not starting: every configuration would fail the same way." >&2
    exit 1
fi

# How many GPUs this job holds, and therefore how many configurations
# can run side by side. A site that holds a whole node defines this;
# one GPU per job is the default.
GPUS_PER_JOB="${MEDVISION_GPUS_PER_JOB:-${SITE_GPUS_PER_JOB:-1}}"

# Bind a process to one GPU. Sites on NUMA machines override this to
# pin the CPU side too; everywhere else, setting the device is enough.
if ! declare -F site_gpu_run >/dev/null; then
    site_gpu_run() {
        local g=$1; shift
        CUDA_VISIBLE_DEVICES=$g "$@"
    }
fi

# ── Split caps ──────────────────────────────────────────────────────
#
# plan_runtime.py works out the largest splits that fit the available
# window; these carry its answer into the actual runs. Without them the
# plan would be advice with no way to act on it. 0 or unset means the
# whole split.
CAP_ARGS=()
[[ -n "${MAX_TRAIN:-}" && "${MAX_TRAIN}" != "0" ]] \
    && CAP_ARGS+=(--max-train "$MAX_TRAIN")
[[ -n "${MAX_EVAL:-}" && "${MAX_EVAL}" != "0" ]] \
    && CAP_ARGS+=(--max-eval "$MAX_EVAL")
[[ -n "${MAX_INDEX:-}" && "${MAX_INDEX}" != "0" ]] \
    && CAP_ARGS+=(--max-index "$MAX_INDEX")

# ── Token for the gated repositories ───────────────────────────────
#
# MedGemma is gated. The token is read from the environment or from
# $HF_HOME/token and is never written into this file: a literal here
# would both commit a credential and override whichever token actually
# has access, which is what caused a run of 401s.

# Resolution order and the file names searched live in
# medvision/config.py, and this asks that code rather than reimplementing
# it, so bash and Python can never disagree about which token is in use.
# Set HF_TOKEN_FILE to name the file explicitly; otherwise an `hf_token`
# file beside the study, in $PWD or in $HOME is found on its own.
#
# The token is exported so that huggingface_hub's own implicit
# authentication sees it too — not every code path in transformers goes
# through our loader. It is never echoed.

TOKEN_SOURCE="$($PYTHON -c \
    'from medvision.config import describe_token_source as d; print(d())' \
    2>/dev/null || echo 'could not be determined')"

if [[ -z "${HF_TOKEN:-}" ]]; then
    _resolved="$($PYTHON -c \
        'from medvision.config import hf_token; print(hf_token() or "")' \
        2>/dev/null || true)"
    if [[ -n "$_resolved" ]]; then
        export HF_TOKEN="$_resolved"
    fi
    unset _resolved
fi

_token_present() {
    [[ -n "${HF_TOKEN:-}" ]]
}

# ── Arguments ───────────────────────────────────────────────────────
# A read-only listing of which array task owns which configurations,
# printed by submit_study.sh so the mapping shown is the mapping used.
if [[ "${1:-}" == "--list-tasks" ]]; then
    "$PYTHON" -c "
import os
from medvision.config import ALL_CONFIGS
per = int(os.environ.get('MEDVISION_CONFIGS_PER_TASK') or
          os.environ.get('SITE_CONFIGS_PER_TASK') or 2)
for t in range((len(ALL_CONFIGS) + per - 1) // per):
    names = ['%s_%s' % c for c in ALL_CONFIGS[t * per:(t + 1) * per]]
    print('task %d: %s' % (t, ', '.join(names)))
" 2>/dev/null
    exit 0
fi

PHASE="${1:-all}"
# `prefetch` takes the flags prefetch_cache.py takes, e.g.
#   bash run_study.sh prefetch --models
# Defaults to --all when none are given.
PREFETCH_ARGS=()
if [[ "$PHASE" == "prefetch" ]]; then
    shift || true
    PREFETCH_ARGS=("$@")
fi
MODEL_ARG="${2:-all}"
DATASET_ARG="${3:-all}"

ALL_MODELS=(clip blip2 llava_ov medgemma)
ALL_DATASETS=(mimic roco)

case "$MODEL_ARG" in
    all) MODELS=("${ALL_MODELS[@]}") ;;
    clip|blip2|llava_ov|medgemma) MODELS=("$MODEL_ARG") ;;
    blip) MODELS=(blip2) ;;
    llava) MODELS=(llava_ov) ;;
    *) echo "ERROR: unknown model '$MODEL_ARG'." >&2
       echo "  Choose from: all ${ALL_MODELS[*]}" >&2; exit 1 ;;
esac

# In an array task with no model named, the task id selects the work.
# Three shapes are supported, and which is in use is read from the array
# width and the GPUs held rather than configured twice:
#
#   4 tasks, 1 GPU   one MODEL per task, both datasets   (TCSC)
#   8 tasks, 1 GPU   one CONFIGURATION per task
#   2 tasks, 4 GPUs  four CONFIGURATIONS per task, side by side (Roihu)
#
# The configuration order comes from medvision.config.ALL_CONFIGS, so
# bash and Python cannot disagree about which task runs what — the same
# reason the token and the walltime are resolved in Python.
PAIRS=()        # "model dataset" entries this task is to run

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && "$MODEL_ARG" == "all" ]]; then
    _idx="${SLURM_ARRAY_TASK_ID}"
    _count="${SLURM_ARRAY_TASK_COUNT:-${#ALL_MODELS[@]}}"
    _per_task="${MEDVISION_CONFIGS_PER_TASK:-${SITE_CONFIGS_PER_TASK:-1}}"

    if [[ "$GPUS_PER_JOB" -gt 1 ]]; then
        # Whole-node: this task takes a contiguous slice of the 8.
        mapfile -t PAIRS < <("$PYTHON" -c "
import sys
from medvision.config import ALL_CONFIGS
task, per = int(sys.argv[1]), int(sys.argv[2])
chunk = ALL_CONFIGS[task * per:(task + 1) * per]
if not chunk:
    sys.exit(1)
for model, dataset in chunk:
    print('%s %s' % (model, dataset))
" "$_idx" "$_per_task" 2>/dev/null)
        if [[ ${#PAIRS[@]} -eq 0 ]]; then
            echo "ERROR: array task $_idx has no configurations." >&2
            echo "  With $_per_task per task the array must be" \
                 "0-$(( (8 + _per_task - 1) / _per_task - 1 ))." >&2
            exit 1
        fi
        # Validate what came back. If the lookup printed anything other
        # than known pairs — a stray warning on stdout, the wrong
        # interpreter — the loop below would cheerfully launch jobs for
        # configurations that do not exist.
        for _entry in "${PAIRS[@]}"; do
            read -r _m _d <<< "$_entry"
            if ! printf '%s\n' "${ALL_MODELS[@]}" | grep -qx "$_m" \
               || ! printf '%s\n' "${ALL_DATASETS[@]}" | grep -qx "$_d"; then
                echo "ERROR: the configuration lookup returned" \
                     "'$_entry', which is not a known model/dataset." >&2
                echo "  Models: ${ALL_MODELS[*]}" >&2
                echo "  Datasets: ${ALL_DATASETS[*]}" >&2
                echo "  Check that '$PYTHON' is the study's interpreter" \
                     "and prints nothing extra on stdout." >&2
                exit 1
            fi
        done
        unset _entry _m _d
        echo "array task $_idx -> ${#PAIRS[@]} configuration(s) on" \
             "$GPUS_PER_JOB GPU(s): ${PAIRS[*]}"
    elif [[ "$_count" -gt ${#ALL_MODELS[@]} ]]; then
        _pair="$("$PYTHON" -c "
import sys
from medvision.config import ALL_CONFIGS
i = int(sys.argv[1])
if not 0 <= i < len(ALL_CONFIGS):
    sys.exit(1)
print('%s %s' % ALL_CONFIGS[i])
" "$_idx" 2>/dev/null)"
        if [[ -z "$_pair" ]]; then
            echo "ERROR: array task id $_idx has no configuration." >&2
            echo "  An 8-wide array must be 0-7." >&2
            exit 1
        fi
        read -r _m _d <<< "$_pair"
        MODELS=("$_m")
        DATASET_ARG="$_d"
        echo "array task $_idx -> configuration ${_m}_${_d}"
        unset _pair _m _d
    else
        if (( _idx < 0 || _idx >= ${#ALL_MODELS[@]} )); then
            echo "ERROR: array task id $_idx has no model." >&2
            echo "  A ${#ALL_MODELS[@]}-wide array must be" \
                 "0-$(( ${#ALL_MODELS[@]} - 1 ))" \
                 "for models: ${ALL_MODELS[*]}" >&2
            exit 1
        fi
        MODELS=("${ALL_MODELS[$_idx]}")
        echo "array task $_idx -> model ${MODELS[0]}, both datasets"
    fi
    unset _idx _count _per_task
fi

case "$DATASET_ARG" in
    all) DATASETS=("${ALL_DATASETS[@]}") ;;
    mimic|roco) DATASETS=("$DATASET_ARG") ;;
    xray) DATASETS=(mimic) ;;
    *) echo "ERROR: unknown dataset '$DATASET_ARG'." >&2
       echo "  Choose from: all ${ALL_DATASETS[*]}" >&2; exit 1 ;;
esac

# ── Banner ──────────────────────────────────────────────────────────
echo "════════════════════════════════════════════════════════════════"
echo " MedVision V3"
echo "   phase       : $PHASE"
echo "   models      : ${MODELS[*]}"
echo "   datasets    : ${DATASETS[*]}"
echo "   site        : $SITE_NAME ($MEDVISION_SITE)"
echo "   base dir    : $BASE_DIR"
echo "   python env  : ${CONDA_DEFAULT_ENV:-${MEDVISION_PYTHON_SETUP:-<module>}}"
echo "   python      : $($PYTHON -c 'import sys; print(sys.version.split()[0])' 2>/dev/null || echo '?')"
echo "   HF_HOME     : $HF_HOME"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "   job         : ${SLURM_ARRAY_JOB_ID:-?} task" \
         "${SLURM_ARRAY_TASK_ID} on $(hostname)"
else
    echo "   job         : ${SLURM_JOB_ID:-<interactive>} on $(hostname)"
fi
echo "   started     : $(date '+%Y-%m-%d %H:%M:%S')"
if [[ ${#CAP_ARGS[@]} -gt 0 ]]; then
    echo "   SPLIT CAPS  : ${CAP_ARGS[*]}"
    echo "                 (not the full splits — the results are of a subset)"
else
    echo "   splits      : full"
fi
if _token_present; then
    echo "   HF token    : from $TOKEN_SOURCE"
else
    echo "   HF token    : MISSING — MedGemma and CLIP+MedGemma will fail"
    echo "                 searched the HF_* environment variables, then"
    echo "                 \$HF_HOME/token and hf_token beside the study,"
    echo "                 in \$PWD and in \$HOME."
    echo "                 Set HF_TOKEN_FILE=/path/to/hf_token to be explicit."
fi
echo "════════════════════════════════════════════════════════════════"
echo

if [[ "$PHASE" != "collect" ]]; then
    nvidia-smi --query-gpu=name,memory.total,memory.used \
               --format=csv,noheader 2>/dev/null \
        || echo "no GPU visible to nvidia-smi"
    echo
fi

# ── Run one command, capturing its real exit status ────────────────
#
# Each step writes two files: *_console.log here, which is this script's
# capture of stdout and stderr, and the driver's own structured log
# (logs/train.log, logs/eval_*.log) written by Python. They are kept
# apart deliberately — pointing both at one path wrote every line twice.
#
# `if cmd | tail -5; then` tests tail's status, not cmd's, so a crashed
# run reported OK. And `$?` after a completed `if` is the if's status,
# not the command's. This form is what finally worked.

FAILED=()
PASSED=()
INCOMPLETE=()

# medvision/resume.py's EXIT_INCOMPLETE. A step that exits with this ran
# out of walltime having saved its state; it is not a failure and the
# work is not lost. The chain picks it up.
EXIT_INCOMPLETE=42

medvision_log_banner() {
    # Who is about to write, and from which job. If two of these appear
    # with overlapping timestamps and different job ids, two processes
    # are sharing one run directory and whatever they produce is void.
    printf '\n═══ %s │ %s │ job %s │ host %s │ pid %s ═══\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "${1:-step}" \
        "${SLURM_JOB_ID:-none}${SLURM_ARRAY_TASK_ID:+_${SLURM_ARRAY_TASK_ID}}" \
        "$(hostname -s)" "$$"
}

run_step() {
    local label="$1"; shift
    local log="$1"; shift
    local started rc elapsed

    echo "────────────────────────────────────────────────────────────"
    echo "▶ $label"
    echo "  log: $log"
    mkdir -p "$(dirname "$log")"
    started=$(date +%s)

    # Append, never truncate. A configuration legitimately runs across
    # several links (resume chaining allows up to MEDVISION_MAX_CHAIN),
    # and `>` meant each link erased the previous link's console output.
    # On 2026-12-11 that hid four processes writing to one run
    # directory: train.log appends and kept all four headers, while
    # train_console.log showed one, because the last writer had
    # truncated it. The banner makes concurrent or successive writers
    # visible in the file itself.
    medvision_log_banner "$label" >> "$log"
    "$@" >> "$log" 2>&1 && rc=0 || rc=$?

    elapsed=$(( $(date +%s) - started ))
    if [[ $rc -eq 0 ]]; then
        echo "  ✓ $label (${elapsed}s)"
        PASSED+=("$label")
    elif [[ $rc -eq $EXIT_INCOMPLETE ]]; then
        echo "  ⏸ $label INCOMPLETE — out of walltime, state saved" \
             "(${elapsed}s)"
        grep -E "INCOMPLETE|stopping" "$log" | tail -4 | sed 's/^/  | /'
        INCOMPLETE+=("$label")
    else
        echo "  ✗ $label FAILED (exit $rc, ${elapsed}s)"
        echo "  ── last 25 lines of $log ──"
        tail -25 "$log" | sed 's/^/  | /'
        FAILED+=("$label")
    fi
    echo
    return $rc
}

# ── Phases ──────────────────────────────────────────────────────────

do_smoke() {
    local m="$1" d="$2"
    run_step "smoke train $m/$d" "runs_smoke/${m}_${d}/${MEDVISION_RUN_ID}/logs/smoke_train_console.log" \
        "$PYTHON" train_model.py --model "$m" --dataset "$d" --smoke \
            --root "$BASE_DIR" || return 1
    run_step "smoke eval $m/$d (both)" "runs_smoke/${m}_${d}/${MEDVISION_RUN_ID}/logs/smoke_eval_console.log" \
        "$PYTHON" evaluate_model.py --model "$m" --dataset "$d" --smoke \
            --both --root "$BASE_DIR" || return 1
    return 0
}

do_train() {
    local m="$1" d="$2"
    run_step "train $m/$d" "runs/${m}_${d}/${MEDVISION_RUN_ID}/logs/train_console.log" \
        "$PYTHON" train_model.py --model "$m" --dataset "$d" \
            --root "$BASE_DIR" "${CAP_ARGS[@]+"${CAP_ARGS[@]}"}"
}

# V3.1: evaluate one stage-1 retriever's whole grid row on one dataset —
# few-shot with each of its generators, plus the zero-shot cell it owns.
# eval_grid.py finds the newest finished stage-1 run itself, so this
# does not depend on MEDVISION_RUN_ID matching the training job.
do_evalgrid() {
    local m="$1" d="$2"
    run_step "grid-evaluate $m/$d (stage-1 retriever, base generators)" \
        "logs/evalgrid_${m}_${d}_console.log" \
        "$PYTHON" eval_grid.py --retriever "$m" --dataset "$d" \
            --root "$BASE_DIR"
}

do_eval() {
    local m="$1" d="$2"
    run_step "evaluate $m/$d (base + finetuned, few-shot)" \
        "runs/${m}_${d}/${MEDVISION_RUN_ID}/logs/eval_both_console.log" \
        "$PYTHON" evaluate_model.py --model "$m" --dataset "$d" --both \
            --root "$BASE_DIR" "${CAP_ARGS[@]+"${CAP_ARGS[@]}"}"
}

# Zero-shot is the ablation the few-shot numbers are measured against:
# the same model and the same test split, with the retrieved captions
# left out of the prompt. It is a separate step because it doubles the
# generation cost, and the headline results do not depend on it.
do_eval_zeroshot() {
    local m="$1" d="$2"
    run_step "evaluate $m/$d (base + finetuned, zero-shot)" \
        "runs/${m}_${d}/${MEDVISION_RUN_ID}/logs/eval_zeroshot_console.log" \
        "$PYTHON" evaluate_model.py --model "$m" --dataset "$d" --both \
            --mode zero_shot --root "$BASE_DIR" \
            "${CAP_ARGS[@]+"${CAP_ARGS[@]}"}"
}

# ── Running several configurations at once ──────────────────────────
#
# A job holding four GH200s should be doing four things. Each
# configuration gets one GPU, pinned with site_gpu_run so its data
# workers sit on that GPU's own Grace cores rather than reaching across
# the interconnect for every batch. The exit codes are collected
# individually, so one configuration running out of walltime does not
# look like another one failing.

run_pairs_parallel() {
    local phase="$1"; shift
    local -a pairs=("$@")
    local -a pids=() labels=() logs=()
    local i=0 gpu rc overall=0

    echo "────────────────────────────────────────────────────────────"
    echo "▶ ${#pairs[@]} configuration(s) across $GPUS_PER_JOB GPU(s)"
    echo

    for entry in "${pairs[@]}"; do
        read -r m d <<< "$entry"
        gpu=$(( i % GPUS_PER_JOB ))
        local log="runs/${m}_${d}/logs/${phase}_console.log"
        mkdir -p "$(dirname "$log")"
        echo "  gpu $gpu  <-  ${m}_${d}   (log: $log)"
        medvision_log_banner "$phase ${m}_${d} gpu $gpu" >> "$log"

        if [[ "$phase" == "train" ]]; then
            site_gpu_run "$gpu" "$PYTHON" train_model.py \
                --model "$m" --dataset "$d" --root "$BASE_DIR" \
                "${CAP_ARGS[@]+"${CAP_ARGS[@]}"}" >> "$log" 2>&1 &
        elif [[ "$phase" == "eval" ]]; then
            site_gpu_run "$gpu" "$PYTHON" evaluate_model.py \
                --model "$m" --dataset "$d" --both --root "$BASE_DIR" \
                "${CAP_ARGS[@]+"${CAP_ARGS[@]}"}" >> "$log" 2>&1 &
        else
            site_gpu_run "$gpu" "$PYTHON" train_model.py \
                --model "$m" --dataset "$d" --smoke --root "$BASE_DIR" \
                >> "$log" 2>&1 &
        fi
        pids+=($!)
        labels+=("$phase ${m}_${d}")
        logs+=("$log")
        i=$(( i + 1 ))
    done
    echo

    for i in "${!pids[@]}"; do
        rc=0
        wait "${pids[$i]}" || rc=$?
        if [[ $rc -eq 0 ]]; then
            echo "  ✓ ${labels[$i]}"
            PASSED+=("${labels[$i]}")
        elif [[ $rc -eq $EXIT_INCOMPLETE ]]; then
            echo "  ⏸ ${labels[$i]} INCOMPLETE — out of walltime, state saved"
            INCOMPLETE+=("${labels[$i]}")
        else
            echo "  ✗ ${labels[$i]} FAILED (exit $rc)"
            echo "  ── last 20 lines of ${logs[$i]} ──"
            tail -20 "${logs[$i]}" | sed 's/^/  | /'
            FAILED+=("${labels[$i]}")
            overall=1
        fi
    done
    echo
    return $overall
}

do_checkenv() {
    run_step "environment check" "slurm_logs/checkenv_console.log" \
        "$PYTHON" check_env.py
}

do_prefetch() {
    # Run through this phase rather than by hand, because it is this
    # script that exports HF_HOME, HF_DATASETS_CACHE, NLTK_DATA and the
    # token. Sourcing the site profile in a shell activates the venv but
    # leaves the cache paths unset, and the caches are tens of
    # gigabytes: unset means $HOME, which is quota'd on CSC. Running it
    # here also guarantees the login node fills exactly the paths the
    # jobs will later read.
    echo "  HF_HOME     : $HF_HOME"
    echo "  NLTK_DATA   : ${NLTK_DATA:-<unset>}"
    run_step "prefetch caches" "slurm_logs/prefetch_console.log" \
        "$PYTHON" prefetch_cache.py "${PREFETCH_ARGS[@]:---all}"
    run_step "prefetch check" "slurm_logs/prefetch_check_console.log" \
        "$PYTHON" prefetch_cache.py --check
}

do_collect() {
    run_step "collect results" "runs/collect_console.log" \
        "$PYTHON" collect_results.py --root "$BASE_DIR"
    # The paper's tables and figures are derived from what collection
    # just wrote, so they are rebuilt here rather than left to be
    # remembered. Partial results give partial tables, with the missing
    # cells marked; that is the intended state mid-study.
    do_paper
}

do_paper() {
    run_step "paper assets" "runs/paper_assets_console.log" \
        "$PYTHON" make_paper_assets.py --root "$BASE_DIR"
    # RadGraph-XL and RaTEScore are deliberately NOT run here: the
    # radgraph package pins torch 2.2.1 and python <3.11, so it lives in
    # its own environment and is driven by score_clinical.py. The tables
    # above mark those columns pending until it has run.
    if [ ! -s "$BASE_DIR/runs/.clinical_scored" ]; then
        echo "  note: RadGraph-XL F1 and RaTEScore are not computed yet."
        echo "        In a separate environment with 'pip install"
        echo "        radgraph RaTEScore', run:"
        echo "            python3 score_clinical.py --root $BASE_DIR"
        echo "        then re-run this phase to fill those columns."
    fi
}

# When the array handed this task a slice of configurations, they run
# side by side on the job's GPUs. Otherwise the loops below run the
# selected models and datasets one at a time on the single GPU.
if [[ ${#PAIRS[@]} -gt 0 ]]; then
    case "$PHASE" in
        smoke)
            run_pairs_parallel smoke "${PAIRS[@]}" || true
            ;;
        train)
            run_pairs_parallel train "${PAIRS[@]}" || true
            ;;
        eval)
            run_pairs_parallel eval "${PAIRS[@]}" || true
            ;;
        all)
            run_pairs_parallel train "${PAIRS[@]}" || true
            # Only the configurations that finished training are scored;
            # one still chaining would otherwise be evaluated half-trained.
            ready=()
            for entry in "${PAIRS[@]}"; do
                read -r m d <<< "$entry"
                if printf '%s\n' "${PASSED[@]:-}" \
                        | grep -qx "train ${m}_${d}"; then
                    ready+=("$entry")
                fi
            done
            if [[ ${#ready[@]} -gt 0 ]]; then
                run_pairs_parallel eval "${ready[@]}" || true
            else
                echo "  no configuration finished training in this job"
                echo
            fi
            ;;
        checkenv)
            do_checkenv || true
            ;;
        collect)
            do_collect || true
            ;;
        prefetch)
            do_prefetch || true
            ;;
        paper)
            do_paper || true
            ;;
        *)
            echo "ERROR: unknown phase '$PHASE'." >&2
            exit 1
            ;;
    esac
    if [[ "$PHASE" == "all" || "$PHASE" == "eval" ]]; then
        if [[ ${#INCOMPLETE[@]} -eq 0 && ${#FAILED[@]} -eq 0 ]]; then
            do_collect || true
        else
            echo "  deferring collection until the chain finishes"
            echo
        fi
    fi
else

case "$PHASE" in
    checkenv)
        do_checkenv || true
        ;;
    smoke)
        for m in "${MODELS[@]}"; do
            for d in "${DATASETS[@]}"; do do_smoke "$m" "$d" || true; done
        done
        ;;
    train)
        for m in "${MODELS[@]}"; do
            for d in "${DATASETS[@]}"; do do_train "$m" "$d" || true; done
        done
        ;;
    eval)
        for m in "${MODELS[@]}"; do
            for d in "${DATASETS[@]}"; do do_eval "$m" "$d" || true; done
        done
        do_collect || true
        ;;
    evalgrid)
        for m in "${MODELS[@]}"; do
            for d in "${DATASETS[@]}"; do do_evalgrid "$m" "$d" || true; done
        done
        ;;
    zeroshot)
        for m in "${MODELS[@]}"; do
            for d in "${DATASETS[@]}"; do
                do_eval_zeroshot "$m" "$d" || true
            done
        done
        do_collect || true
        ;;
    all)
        for m in "${MODELS[@]}"; do
            for d in "${DATASETS[@]}"; do
                do_train "$m" "$d"
                rc=$?
                if [[ $rc -eq 0 ]]; then
                    do_eval "$m" "$d" || true
                elif [[ $rc -eq $EXIT_INCOMPLETE ]]; then
                    # Training has more epochs to run. Evaluating now
                    # would report a half-trained model as the result.
                    echo "  not evaluating $m/$d yet: training continues" \
                         "in the next link"
                    echo
                else
                    echo "  skipping evaluation of $m/$d: training failed"
                    echo
                fi
            done
        done
        # Collection is pointless until the chain finishes.
        if [[ ${#INCOMPLETE[@]} -eq 0 ]]; then
            do_collect || true
        else
            echo "  deferring collection: ${#INCOMPLETE[@]} step(s) continue"
            echo
        fi
        ;;
    collect)
        do_collect || true
        ;;
    prefetch)
        do_prefetch || true
        ;;
    paper)
        do_paper || true
        ;;
    *)
        echo "ERROR: unknown phase '$PHASE'." >&2
        echo "  Choose from: checkenv smoke train eval zeroshot all" \
             "collect paper prefetch" >&2
        exit 1
        ;;
esac

fi

# ── Chaining ────────────────────────────────────────────────────────
#
# A GPU partition that caps at 36 hours cannot hold the whole study, so a
# step that ran out of walltime submits the next link itself, with the
# same arguments, depending on this job. Each link continues from the
# saved epoch, so the chain is one run cut into pieces rather than
# several runs.
#
# MEDVISION_CHAIN counts the links; MEDVISION_MAX_CHAIN stops a bug from
# queueing jobs forever. A chain that hits the limit says so rather than
# ending quietly.

CHAIN="${MEDVISION_CHAIN:-1}"
MAX_CHAIN="${MEDVISION_MAX_CHAIN:-12}"

maybe_chain() {
    [[ ${#INCOMPLETE[@]} -gt 0 ]] || return 0
    [[ -n "${SLURM_JOB_ID:-}" ]] || {
        echo " not chaining: not running under SLURM."
        echo " Re-run the same command to continue."
        return 0
    }
    if ! command -v sbatch >/dev/null 2>&1; then
        echo " not chaining: sbatch is not on PATH."
        return 0
    fi
    if [[ "$CHAIN" -ge "$MAX_CHAIN" ]]; then
        echo " ✗ chain limit reached ($CHAIN/$MAX_CHAIN) with work left."
        echo "   Raise MEDVISION_MAX_CHAIN, or cap the splits so a link"
        echo "   finishes: bash submit_study.sh --plan"
        return 1
    fi

    local -a flags=(
        --job-name="${SLURM_JOB_NAME:-medvision_v3}"
        --partition="${SLURM_JOB_PARTITION:-$SITE_PARTITION}"
        --gres="${MEDVISION_GRES:-$SITE_GRES}"
        --cpus-per-task="${SLURM_CPUS_PER_TASK:-$SITE_CPUS}"
        --time="${MEDVISION_TIME:-$SITE_TIME}"
        --dependency="afterany:${SLURM_JOB_ID}"
        --output="slurm_logs/chain${CHAIN}_%A_%a.out"
        --error="slurm_logs/chain${CHAIN}_%A_%a.err"
    )
    [[ -n "${SITE_MEM:-}" ]] && flags+=(--mem="$SITE_MEM")
    [[ -n "${SITE_ACCOUNT:-}" ]] && flags+=(--account="$SITE_ACCOUNT")

    # Only this task continues, not the whole array: the other tasks
    # either finished or are chaining themselves.
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        flags+=(--array="${SLURM_ARRAY_TASK_ID}")
    fi

    local export_list="MEDVISION_SITE=$MEDVISION_SITE"
    export_list+=",MEDVISION_CHAIN=$((CHAIN + 1))"
    export_list+=",MEDVISION_MAX_CHAIN=$MAX_CHAIN"
    [[ -n "${MEDVISION_ENV_FILE:-}" ]] \
        && export_list+=",MEDVISION_ENV_FILE=$MEDVISION_ENV_FILE"
    [[ -n "${MEDVISION_PYTHON_SETUP:-}" ]] \
        && export_list+=",MEDVISION_PYTHON_SETUP=$MEDVISION_PYTHON_SETUP"
    [[ -n "${MAX_TRAIN:-}" ]] && export_list+=",MAX_TRAIN=$MAX_TRAIN"
    [[ -n "${MAX_EVAL:-}" ]] && export_list+=",MAX_EVAL=$MAX_EVAL"
    [[ -n "${MAX_INDEX:-}" ]] && export_list+=",MAX_INDEX=$MAX_INDEX"
    [[ -n "${HF_HOME:-}" ]] && export_list+=",HF_HOME=$HF_HOME"
    # Same run id -> same runs/<config>/<id>/ directory: the follow-on
    # link resumes this run instead of starting a stranger beside it.
    export_list+=",MEDVISION_RUN_ID=$MEDVISION_RUN_ID"
    [[ -n "${MEDVISION_STAGE1_ONLY:-}" ]] \
        && export_list+=",MEDVISION_STAGE1_ONLY=$MEDVISION_STAGE1_ONLY"
    if [[ "${SITE_EXPORT_MODE:-all}" == "all" ]]; then
        export_list="ALL,$export_list"
    else
        # Roihu: the login node is x86 and the GPU node is ARM, so the
        # whole environment must not cross.
        export_list="HOME,PATH,$export_list"
        [[ -n "${SITE_EXPORT_EXTRA:-}" ]] \
            && export_list+=",$SITE_EXPORT_EXTRA"
    fi
    flags+=(--export="$export_list")

    local out
    out="$(sbatch "${flags[@]}" "$BASE_DIR/run_study.sh" \
            "$PHASE" "$MODEL_ARG" "$DATASET_ARG" 2>&1)"
    if [[ $? -ne 0 ]]; then
        echo " ✗ could not submit the next link: $out"
        return 1
    fi
    echo " → chained link $((CHAIN + 1))/$MAX_CHAIN: ${out##* }"
    echo "   it starts when this job ends and continues from the saved epoch"
    return 0
}

# ── Summary ─────────────────────────────────────────────────────────
echo "════════════════════════════════════════════════════════════════"
echo " finished: $(date '+%Y-%m-%d %H:%M:%S')   link $CHAIN/$MAX_CHAIN"
echo " succeeded: ${#PASSED[@]}"
for s in "${PASSED[@]:-}"; do [[ -n "$s" ]] && echo "   ✓ $s"; done
if [[ ${#INCOMPLETE[@]} -gt 0 ]]; then
    echo " incomplete (walltime, state saved): ${#INCOMPLETE[@]}"
    for s in "${INCOMPLETE[@]:-}"; do [[ -n "$s" ]] && echo "   ⏸ $s"; done
fi
echo " failed: ${#FAILED[@]}"
for s in "${FAILED[@]:-}"; do [[ -n "$s" ]] && echo "   ✗ $s"; done

chain_rc=0
if [[ ${#INCOMPLETE[@]} -gt 0 ]]; then
    echo
    maybe_chain || chain_rc=1
fi
echo "════════════════════════════════════════════════════════════════"

# An unfinished-but-chained run is a success: the next link is queued.
[[ ${#FAILED[@]} -eq 0 && $chain_rc -eq 0 ]] || exit 1
exit 0
