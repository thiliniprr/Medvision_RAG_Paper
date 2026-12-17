# sites/tcsc.sh — Tampere University TCSC cluster
#
# Sourced by run_study.sh and submit_study.sh. Everything cluster-specific
# lives in a file like this one, so moving the study to another machine is
# a --site flag rather than edits in five places.
#
# Every SITE_* variable here is read by the script that sources this
# file, never by this file, so shellcheck cannot see the use.
# shellcheck shell=bash
# shellcheck disable=SC2034

SITE_NAME="TCSC (Tampere University)"

# ── Scheduler ───────────────────────────────────────────────────────
SITE_PARTITION="large"            # g126 sits in large,longrun — not small
SITE_GRES="gpu:rtxpro6000:1"
SITE_CPUS="4"
SITE_MEM="128G"
SITE_TIME="3-00:00:00"
SITE_SMOKE_TIME="02:00:00"
SITE_ACCOUNT=""                   # TCSC does not require one
SITE_ARRAY="0-3"                  # one task per model, both datasets each
SITE_NODELIST=""                  # pinning only stalls the queue
SITE_GPUS_PER_JOB=1               # one GPU per array task
SITE_CONFIGS_PER_TASK=2           # both datasets for one model, in sequence
SITE_MICRO_SCALE=1
SITE_WORKERS=""                   # derived from --cpus-per-task

# TCSC compute nodes share the login node's architecture, so inheriting
# the whole environment is safe and convenient.
SITE_EXPORT_MODE="all"

# ── Filesystem ──────────────────────────────────────────────────────
SITE_STUDY_FALLBACK="/scratch/<TCSC_ACCOUNT>/MNTP/MedVision_V2"
SITE_HF_HOME="/scratch/<TCSC_ACCOUNT>/MNTP/cache/huggingface"

# ── Python ──────────────────────────────────────────────────────────
site_activate_python() {
    local env_name="${MEDVISION_CONDA_ENV:-MedVQA_slurm}"

    if ! command -v conda >/dev/null 2>&1; then
        echo "WARNING: conda not on PATH; using whatever python3 resolves to." >&2
        return 0
    fi
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    if ! conda env list | awk '{print $1}' | grep -qx "$env_name"; then
        echo "ERROR: conda environment '$env_name' does not exist." >&2
        echo "  Available: $(conda env list | awk 'NR>2{printf "%s ", $1}')" >&2
        echo "  Set MEDVISION_CONDA_ENV to the right one." >&2
        return 1
    fi
    conda activate "$env_name"
    echo "activated conda environment: $env_name"
}
