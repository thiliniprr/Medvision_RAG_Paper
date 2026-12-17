# sites/roihu.sh — CSC Roihu (GH200)
#
# Follows the environment already working for the RadImageNet jobs in
# MedCapVQA_V2/Medgemma_RadImageNet/roihu/rad_roihu_env.sh: the same
# module, the same caches under $MNTP, the same offline flags on compute
# nodes, the same token file.
#
# Four things differ from TCSC and each one breaks a job outright:
#
#   1. --account is mandatory; a job without it is rejected.
#   2. The GPU nodes are ARM (GH200) while the login node and CPU nodes
#      are x86. An environment built on x86 will not run on a GPU node,
#      and exporting the login node's whole environment carries x86
#      module paths across. SITE_EXPORT_MODE is therefore "explicit".
#      Build and submit from roihu-gpu.csc.fi.
#   3. gpumedium caps at 36 hours against 7 days in TCSC's large, so the
#      study does not fit in one job — hence the resume chaining.
#   4. Compute nodes have no internet. Caches are filled on the login
#      node and the job runs offline, exactly as the RadImageNet jobs do.
#
# Every SITE_* variable here is read by the script that sources this
# file, never by this file, so shellcheck cannot see the use.
# shellcheck shell=bash
# shellcheck disable=SC2034

SITE_NAME="CSC Roihu (GH200)"

# ── Project and paths ───────────────────────────────────────────────
PROJECT="${PROJECT:-<CSC_PROJECT>}"
MNTP="${MNTP:-/scratch/$PROJECT/MNTP}"

SITE_ACCOUNT="$PROJECT"
SITE_STUDY_FALLBACK="$MNTP/MedVision_V3"
SITE_HF_HOME="$MNTP/cache/huggingface"

# ── Scheduler ───────────────────────────────────────────────────────
# gputest   15 min, 1-2 nodes  — the environment check and the smoke run
# gpumedium 36 h, 1 node, 1-4 GPUs
# gpularge  36 h, 4+ GPUs, needs a scalability test
SITE_PARTITION="gpumedium"
SITE_SMOKE_PARTITION="gputest"
SITE_TIME="36:00:00"              # the gpumedium ceiling
SITE_SMOKE_TIME="00:15:00"        # the gputest ceiling
SITE_NODELIST=""

# A whole node: four GH200s and all 288 Grace cores, running four
# configurations side by side rather than one GPU at a time. The GPU
# efficiency report showed 1-14% CPU against 17-92% GPU on single-GPU
# jobs — a whole node's worth of cores paying for one image decoder.
SITE_GPUS_PER_JOB="${MEDVISION_GPUS_PER_JOB:-4}"
SITE_GRES="gpu:gh200:${SITE_GPUS_PER_JOB}"
SITE_CPUS="$(( SITE_GPUS_PER_JOB * 72 ))"
SITE_MEM=""                       # 212 GiB per reserved GPU; do not pass --mem

# A CPU-only partition for the collect job, if the project has one.
# Left empty, the collect job sits in SITE_PARTITION and reserves a
# single GPU it does not use, because a GPU partition here refuses a
# job that names no --gres at all. Set this to a CPU partition name
# (see `sinfo -s`) to stop reserving that GPU.
SITE_CPU_PARTITION="${MEDVISION_CPU_PARTITION:-}"

# Two jobs of four configurations each, rather than eight of one.
SITE_ARRAY="0-1"
SITE_CONFIGS_PER_TASK="$SITE_GPUS_PER_JOB"

# GH200 carries 96 GiB of HBM3e per GPU, so the micro-batches sized for
# a smaller card leave the tensor cores idle between data batches.
#
# Stage 1 stays at 1. Its contrastive negatives are the other examples
# in the micro-batch, so scaling it would give the configurations run
# here a different objective from the ones already trained on TCSC at
# scale 1 — and the comparison between all 8 is the point of the study.
# A faster card is not worth making the runs incomparable.
SITE_MICRO_SCALE="${MEDVISION_MICRO_SCALE:-1}"

# Stage 2 is where the hours are, and scaling it is mathematically
# neutral: no in-batch negatives, and gradient accumulation divides by
# exactly as much, so the gradient and the schedule are unchanged.
#
# Held at 1 after a smoke run: at 2, MedGemma stage 2 on MIMIC-CXR ran
# out of memory in `lm_head`, both as the medgemma configuration and as
# the CLIP pipeline's generator. Gemma3's 262k vocabulary makes the
# logits tensor several GB per micro-batch before cross-entropy upcasts
# it to float32, and 96 GiB does not absorb that at micro-batch 8 with
# MIMIC's long reports. The same configurations passed on ROCOv2, whose
# captions are far shorter — so the binding constraint is sequence
# length, not the card.
#
# Lower to 0.5 if stage 2 still runs out; raise to 2 only if every
# configuration's smoke run passes.
SITE_MICRO_SCALE_STAGE2="${MEDVISION_MICRO_SCALE_STAGE2:-1}"

# 72 cores per GPU are available; image decode is the bottleneck, so a
# good fraction of them should be decoding. Four configurations share
# one node's host memory, and each worker holds PREFETCH_FACTOR
# micro-batches of decoded images, so this is well short of 72 on
# purpose. Raise it if the GPUs still show gaps; lower it if the host
# runs out of memory.
SITE_WORKERS="${MEDVISION_WORKERS:-32}"

# Only these cross from the x86 login node to the ARM compute node.
SITE_EXPORT_MODE="explicit"
SITE_EXPORT_EXTRA="CSC_ENV_INIT_NON_INTERACTIVE=yes"

# ── Python ──────────────────────────────────────────────────────────
#
# The module and venv the RadImageNet jobs use. MEDVISION_PYTHON_SETUP
# overrides the lot; MEDVISION_VENV just points at a different venv.
#
# rad_venv already carries transformers, peft and the MedGemma stack
# built for aarch64, which is why it is the default here. What it may
# lack — faiss, bert_score — is exactly what
# `submit_study.sh --site=roihu --check-env` reports, in 15 minutes on a
# real GH200, before anything long is queued.
SITE_PYTORCH_MODULE="${MEDVISION_PYTORCH_MODULE:-python-pytorch/2.13}"
SITE_VENV="${MEDVISION_VENV:-/projappl/$PROJECT/rad_venv}"

site_activate_python() {
    # CSC's environment is not initialised in a non-interactive shell
    # unless asked, and without it `module` does not exist.
    #
    # Two traps here, and the first one is silent:
    #
    #   zz-csc-env.sh reads $PS1 to decide whether the shell is
    #   interactive. Under `set -u` an unset PS1 is a fatal error, and
    #   because the file is *sourced*, that kills the calling script
    #   with one line of output and no further explanation:
    #       zz-csc-env.sh: line 9: PS1: unbound variable
    #   So PS1 is given an empty value — which is also the honest answer
    #   for a non-interactive shell — and `set -u` is lifted across the
    #   source in case the file reads anything else unset.
    #
    #   Second, an interactive login shell has already run this file, so
    #   it is only sourced when `module` is actually missing. Re-running
    #   it on a login node is at best wasted work.
    if ! command -v module >/dev/null 2>&1 \
       && [[ -f /etc/profile.d/zz-csc-env.sh ]]; then
        export CSC_ENV_INIT_NON_INTERACTIVE=yes
        : "${PS1:=}"
        local restore_u=0
        [[ $- == *u* ]] && restore_u=1
        set +u
        # shellcheck disable=SC1091
        source /etc/profile.d/zz-csc-env.sh
        [[ $restore_u -eq 1 ]] && set -u
    else
        export CSC_ENV_INIT_NON_INTERACTIVE=yes
    fi

    if [[ -n "${MEDVISION_PYTHON_SETUP:-}" ]]; then
        echo "activating python: $MEDVISION_PYTHON_SETUP"
        eval "$MEDVISION_PYTHON_SETUP" || {
            echo "ERROR: MEDVISION_PYTHON_SETUP failed." >&2
            return 1
        }
    elif command -v module >/dev/null 2>&1; then
        module purge 2>/dev/null
        if ! module load "$SITE_PYTORCH_MODULE" 2>/dev/null; then
            echo "ERROR: module load $SITE_PYTORCH_MODULE failed." >&2
            echo "  Set MEDVISION_PYTORCH_MODULE, or" \
                 "MEDVISION_PYTHON_SETUP for something else entirely." >&2
            return 1
        fi
        echo "loaded module: $SITE_PYTORCH_MODULE"
        if [[ -f "$SITE_VENV/bin/activate" ]]; then
            # shellcheck disable=SC1091
            source "$SITE_VENV/bin/activate"
            echo "activated venv: $SITE_VENV"
        else
            echo "no venv at $SITE_VENV; using the module's python" \
                 "(set MEDVISION_VENV if that is wrong)"
        fi
    else
        echo "WARNING: no 'module' command; using whatever python3" \
             "resolves to." >&2
    fi

    # ── Runtime settings, as the RadImageNet jobs set them ──────────
    export WANDB_MODE=disabled
    export TOKENIZERS_PARALLELISM=false      # required with data workers
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export NLTK_DATA="${NLTK_DATA:-$MNTP/cache/nltk_data}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
    export MEDVISION_WORKERS="${MEDVISION_WORKERS:-$SITE_WORKERS}"
    export MEDVISION_MICRO_SCALE="${MEDVISION_MICRO_SCALE:-$SITE_MICRO_SCALE}"
    export MEDVISION_MICRO_SCALE_STAGE2="${MEDVISION_MICRO_SCALE_STAGE2:-$SITE_MICRO_SCALE_STAGE2}"

    # Compute nodes have no internet: everything must already be in the
    # caches filled on the login node. Without this a job spends its
    # first minutes timing out against huggingface.co and then fails.
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
    fi
    umask 077
    return 0
}

# Run a command on one GPU, bound to that GPU's Grace CPU node when
# numactl reports one NUMA node per GPU. Taken from rad_roihu_env.sh:
# on a Grace-Hopper node, memory bandwidth is the scarce resource and an
# unbound process reaches across the interconnect for every batch.
site_gpu_run() {
    local g=$1; shift
    if command -v numactl >/dev/null 2>&1 \
       && [[ "$(numactl -H 2>/dev/null \
                | grep -cE 'node [0-9]+ cpus: [0-9]')" -ge 4 ]]; then
        CUDA_VISIBLE_DEVICES=$g numactl --cpunodebind="$g" --preferred="$g" \
            "$@"
    else
        CUDA_VISIBLE_DEVICES=$g "$@"
    fi
}
