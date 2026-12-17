#!/bin/bash
# ════════════════════════════════════════════════════════════════════
#  Queue the study on g126 as a 4-task array, one model per GPU
# ════════════════════════════════════════════════════════════════════
#
#  Four array tasks, each taking one GPU and running both datasets for
#  its model, then one dependent job that gathers the results once all
#  four have finished:
#
#    task 0  CLIP+MedGemma        on MIMIC-CXR and ROCOv2
#    task 1  BLIP-2 OPT-2.7B      on MIMIC-CXR and ROCOv2
#    task 2  LLaVA-OneVision 0.5B on MIMIC-CXR and ROCOv2
#    task 3  MedGemma 4B-IT       on MIMIC-CXR and ROCOv2
#
#  Wall-clock is then the slowest model's two configurations rather than
#  all eight in sequence.
#
#  Usage
#    bash submit_study.sh --site=roihu --check-env   # confirm the node first
#    bash submit_study.sh --site=roihu --auto        # then run it
#    bash submit_study.sh --auto       # size the walltime and place it
#    bash submit_study.sh --fit-now    # ... and shrink it to start NOW
#    bash submit_study.sh --plan       # just the estimate; submit nothing
#    bash submit_study.sh              # smoke first, then the study
#    bash submit_study.sh --any-node   # any node with the GPU, not just g126
#    bash submit_study.sh --nodes      # what is free right now; submit nothing
#    bash submit_study.sh --why        # why your jobs are still queued
#    bash submit_study.sh --no-smoke   # straight to the study
#    bash submit_study.sh --smoke-only # just the smoke array
#    bash submit_study.sh --dry-run    # print the sbatch commands only
#
#  Re-running only part of the study, after a failure or a code fix:
#    bash submit_study.sh --site=roihu --no-smoke \
#         --only="clip:mimic clip:roco blip2:roco medgemma:roco"
#  Each named configuration goes as its own independent job rather than
#  as an array task, because configurations that are at different stages
#  need different walltimes and must not wait on each other. Resume
#  state is per configuration, so a run whose stage 1 already finished
#  picks up at stage 2 and reuses its index.
#
#  Overridable:
#    MEDVISION_SITE=tcsc|roihu        (or --site=NAME)
#    PARTITION  NODELIST  TIME  MEM  CPUS  GRES  ARRAY  ACCOUNT
#    MEDVISION_ENV_FILE=/path/to/env
#    MEDVISION_PYTHON_SETUP="module load pytorch"
#    MAX_TRAIN=20000  MAX_EVAL=2000   (the caps --plan recommends)
#    MEDVISION_MAX_CHAIN=12           (links before the chain gives up)
#
#  A job pinned with NODELIST waits for that one node even when
#  equivalent GPUs sit idle elsewhere. Prefer --any-node unless there is
#  a reason to need a specific machine.
# ════════════════════════════════════════════════════════════════════

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# ── Site profile ────────────────────────────────────────────────────
#
# Everything cluster-specific lives in sites/<site>.sh, so moving the
# study between machines is this one flag. An explicit environment
# variable still overrides whatever the profile says.
MEDVISION_SITE="${MEDVISION_SITE:-tcsc}"
for _a in "$@"; do
    case "$_a" in
        --site=*) MEDVISION_SITE="${_a#--site=}" ;;
    esac
done
unset _a

SITE_FILE="$SCRIPT_DIR/sites/${MEDVISION_SITE}.sh"
if [[ ! -f "$SITE_FILE" ]]; then
    echo "ERROR: no site profile at $SITE_FILE" >&2
    echo "  Available: $(find "$SCRIPT_DIR/sites" -maxdepth 1 -name '*.sh' \
        -exec basename {} .sh \; 2>/dev/null | sort | tr '\n' ' ')" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$SITE_FILE"
export MEDVISION_SITE

PARTITION_WAS_SET="${PARTITION:+1}"
PARTITION="${PARTITION:-$SITE_PARTITION}"
SMOKE_PARTITION="${SMOKE_PARTITION:-${SITE_SMOKE_PARTITION:-$PARTITION}}"
NODELIST="${NODELIST-$SITE_NODELIST}"
TIME="${TIME:-$SITE_TIME}"
SMOKE_TIME="${SMOKE_TIME:-$SITE_SMOKE_TIME}"
MEM="${MEM-$SITE_MEM}"
CPUS="${CPUS:-$SITE_CPUS}"
GRES="${GRES:-$SITE_GRES}"
ARRAY="${ARRAY:-$SITE_ARRAY}"
ACCOUNT="${ACCOUNT:-$SITE_ACCOUNT}"

DRY_RUN=0
# Smoke is opt-in (--smoke). It cost a day of results when it came
# along by default on 2026-12-13 and wrote into the real run folders.
RUN_SMOKE=0
RUN_STUDY=1
ONLY_CONFIGS=""
REPORT_ONLY=0
WHY_ONLY=0
AUTO=0
FIT_NOW=0
PLAN_ONLY=0
CHECK_ENV_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --no-smoke)   RUN_SMOKE=0 ;;
        --smoke)      RUN_SMOKE=2 ;;   # also smoke-test with --only
        --smoke-only) RUN_STUDY=0 ;;
        --dry-run)    DRY_RUN=1 ;;
        --nodes)      REPORT_ONLY=1 ;;
        --why)        WHY_ONLY=1 ;;
        --site=*)     ;;   # already handled above
        --check-env)  CHECK_ENV_ONLY=1 ;;
        # Size the walltime from measured step times, pick a partition
        # with a window long enough and GPUs free, and drop the node pin.
        --auto)       AUTO=1; NODELIST="" ;;
        # Size the request down to what is idle right now, and shorten
        # the walltime so the scheduler can backfill it. Chaining makes
        # the short walltime safe: the work continues in the next link.
        --fit-now)    AUTO=1; FIT_NOW=1; NODELIST="" ;;
        --plan)       PLAN_ONLY=1 ;;
        # "$arg", not "$1": this loop iterates over "$@", so $1 is still
        # the script's first argument whatever is being parsed now.
        --only=*)     ONLY_CONFIGS="${arg#*=}" ;;
        # Pinning to one node is what makes a job wait for that node
        # even when equivalent GPUs are free elsewhere, and it is what
        # "Nodes required for job are DOWN, DRAINED or reserved for jobs
        # in higher priority partitions" means. This asks for the GPU
        # type instead and lets SLURM place it.
        --any-node)   NODELIST="" ;;
        --help|-h)    sed -n '2,36p' "${BASH_SOURCE[0]:-$0}"; exit 0 ;;
        *) echo "unknown option '$arg'; see --help" >&2; exit 1 ;;
    esac
done

[[ $RUN_SMOKE -eq 2 ]] && RUN_SMOKE=1

mkdir -p slurm_logs runs

# ── What is actually available ──────────────────────────────────────
#
# A job can sit in PD forever for reasons squeue states only tersely.
# The two that matter here:
#
#   "Nodes required for job are DOWN, DRAINED or reserved for jobs in
#    higher priority partitions"
#       the NODELIST pin cannot be satisfied from this partition. Either
#       the node is drained, or another partition it belongs to has a
#       higher priority tier and holds it. Drop the pin (--any-node) or
#       submit to that other partition.
#
#   "Dependency"
#       normal: the job is waiting for the one it was chained to.

GPU_MODEL="${GRES#gpu:}"
GPU_MODEL="${GPU_MODEL%%:*}"

node_table() {
    # One line per node-partition pair, so a node in two partitions
    # appears twice — which is exactly what the priority question needs.
    # sinfo's own header is kept, because it is the only thing that lines
    # up with sinfo's own column padding.
    sinfo -N -O 'NodeHost:.10,Partition:.14,StateCompact:.10,Gres:.26,GresUsed:.30' \
        2>/dev/null \
        || sinfo -N -o '%n %P %t %G' 2>/dev/null
}

report_nodes() {
    echo "── partitions (higher tier wins a contested node) ──"
    printf '  %-14s %-6s %-14s %s\n' PARTITION TIER TIMELIMIT NODES
    sinfo -h -o '%P %p %l %D' 2>/dev/null | while read -r part tier limit count; do
        printf '  %-14s %-6s %-14s %s\n' "$part" "$tier" "$limit" "$count"
    done
    echo

    echo "── nodes with $GPU_MODEL ──"
    local table rows
    table="$(node_table)"
    if [[ -z "$table" ]]; then
        echo "  (sinfo returned nothing — check: sinfo -N -o '%N %P %t %G')"
    else
        printf '%s\n' "$table" | head -1 | sed 's/^/  /'
        rows="$(printf '%s\n' "$table" | tail -n +2 | grep -i "$GPU_MODEL")"
        if [[ -n "$rows" ]]; then
            printf '%s\n' "$rows" | sed 's/^/  /'
        else
            echo "  (no node reports $GPU_MODEL — is GRES='$GRES' right?)"
        fi
    fi
    echo
    echo "  State codes: idle=free, mix=partly used, alloc=full,"
    echo "               drain/drng=draining, down, resv=reserved,"
    echo "               maint=maintenance. Anything after a * is"
    echo "               unreachable. Only idle and mix can take a job now."
    echo

    echo "── your queue ──"
    squeue -u "${USER:-$(whoami)}" -o '%.12i %.10P %.12j %.3t %.10M %.6D %R' 2>/dev/null \
        | sed 's/^/  /' || echo "  (squeue unavailable)"
}


# ── Preflight ───────────────────────────────────────────────────────
#
# Each of these has cost a queue wait before. Checking them takes
# seconds and they all fail the same way three hours in.

fail=0

if [[ ! -f medvision/config.py || ! -f train_model.py ]]; then
    echo "ERROR: run this from the study root (the directory with medvision/)." >&2
    exit 1
fi

if ! command -v sbatch >/dev/null 2>&1; then
    echo "ERROR: sbatch is not on PATH — run this on the cluster, not locally." >&2
    exit 1
fi

# ── Environment check ───────────────────────────────────────────────
#
# A short GPU job that imports torch on a real compute node and reports
# the architecture, CUDA state, library versions and gated-repo access.
# On Roihu this is the fastest way to find out that an x86 environment
# cannot run on an ARM GH200 — 15 minutes in gputest rather than hours
# into a training job.
if [[ $CHECK_ENV_ONLY -eq 1 ]]; then
    echo "── environment check on $SITE_NAME ──"
    check_flags=(
        --partition="$SMOKE_PARTITION"
        --gres="$GRES"
        --cpus-per-task="$CPUS"
        --time="${CHECK_TIME:-$SITE_SMOKE_TIME}"
        --job-name=medvision_envcheck
        --output="slurm_logs/envcheck_%j.out"
        --error="slurm_logs/envcheck_%j.err"
    )
    [[ -n "$MEM" ]] && check_flags+=(--mem="$MEM")
    [[ -n "$ACCOUNT" ]] && check_flags+=(--account="$ACCOUNT")
    [[ -n "$NODELIST" ]] && check_flags+=(--nodelist="$NODELIST")

    if [[ "${SITE_EXPORT_MODE:-all}" == "all" ]]; then
        check_export="ALL"
    else
        check_export="HOME,PATH"
    fi
    check_export+=",MEDVISION_SITE=$MEDVISION_SITE"
    [[ -n "${SITE_EXPORT_EXTRA:-}" ]] && check_export+=",$SITE_EXPORT_EXTRA"
    [[ -n "${MEDVISION_ENV_FILE:-}" ]] \
        && check_export+=",MEDVISION_ENV_FILE=$MEDVISION_ENV_FILE"
    [[ -n "${MEDVISION_PYTHON_SETUP:-}" ]] \
        && check_export+=",MEDVISION_PYTHON_SETUP=$MEDVISION_PYTHON_SETUP"
    [[ -n "${HF_HOME:-}" ]] && check_export+=",HF_HOME=$HF_HOME"
    check_flags+=(--export="$check_export")

    echo "  partition $SMOKE_PARTITION, $GRES, ${CHECK_TIME:-$SITE_SMOKE_TIME}"
    out="$(sbatch "${check_flags[@]}" "$SCRIPT_DIR/run_study.sh" \
            checkenv all all 2>&1)"
    rc=$?
    if [[ $rc -ne 0 ]]; then
        echo "  ✗ submission failed: $out" >&2
        exit 1
    fi
    job="${out##* }"
    echo "  ✓ job $job"
    echo
    echo "  watch it:  tail -f slurm_logs/envcheck_${job}.out"
    echo "  then:      bash submit_study.sh --site=$MEDVISION_SITE --auto"
    exit 0
fi

# ── Why is it still waiting? ────────────────────────────────────────
#
# squeue states the reason in two words. The useful question is what
# would change it, and that depends on the start estimate, the priority,
# and how the request compares with what is actually free.
if [[ $WHY_ONLY -eq 1 ]]; then
    me="${USER:-$(whoami)}"

    echo "── your queue ──"
    squeue -u "$me" -o '%.14i %.9P %.11j %.2t %.19S %.11l %.6D %R' 2>/dev/null \
        | sed 's/^/  /'
    echo
    echo "  ST: PD pending, R running.  The column before the time limit"
    echo "  is SLURM's estimated start — N/A means it cannot estimate one"
    echo "  yet, which for a dependent job simply means its predecessor"
    echo "  has not run."
    echo

    echo "── what each pending job is waiting for ──"
    squeue -h -u "$me" -t PD -o '%i|%r|%S|%l|%D|%b|%c|%m' 2>/dev/null \
    | while IFS='|' read -r jid reason start limit nodes gres cpus mem; do
        echo "  job $jid"
        echo "    reason:    $reason"
        echo "    estimate:  ${start:-unknown}"
        echo "    asks for:  ${nodes} node(s), ${gres:-no gres}," \
             "${cpus} cpu(s), ${mem:-default} mem, for $limit"
        case "$reason" in
            Resources)
                echo "    → schedulable; it is queued behind other work."
                echo "      A shorter --time is the lever: the backfill"
                echo "      scheduler slots short jobs into gaps that a"
                echo "      multi-day job can never fit into."
                ;;
            Priority)
                echo "    → other jobs outrank it. Check your fairshare"
                echo "      below; a shorter, smaller job still starts"
                echo "      sooner."
                ;;
            Dependency)
                echo "    → waiting for the job it was chained to. It"
                echo "      cannot be backfilled at all until that one"
                echo "      finishes, so a chain costs two queue waits."
                ;;
            *DOWN*|*DRAINED*|*reserved*)
                echo "    → the node(s) it is pinned to cannot take it."
                echo "      Submit without --nodelist."
                ;;
            QOSMaxJobs*|AssocMaxJobs*|*Limit*)
                echo "    → an account or QOS limit, not a resource one."
                ;;
        esac
        echo
    done

    echo "── free right now ──"
    report_nodes
    echo

    if command -v sshare >/dev/null 2>&1; then
        echo "── your fairshare ──"
        sshare -U -u "$me" -o Account,User,RawUsage,EffectvUsage,FairShare \
            2>/dev/null | sed 's/^/  /'
        echo "  A FairShare near 0 means recent heavy use is holding your"
        echo "  priority down; it recovers over days, and smaller jobs"
        echo "  consume less of it."
        echo
    fi
    if command -v sprio >/dev/null 2>&1; then
        echo "── priority of your pending jobs ──"
        sprio -u "$me" 2>/dev/null | head -12 | sed 's/^/  /'
        echo
    fi

    echo "════════════════════════════════════════════════════════════════"
    echo " What actually moves a job up the queue, in order of effect:"
    echo
    echo " 1. Ask for less time. Resume chaining means a short walltime"
    echo "    costs nothing but a few extra links:"
    echo "      TIME=08:00:00 bash submit_study.sh --site=$MEDVISION_SITE \\"
    echo "          --auto --no-smoke"
    echo
    echo " 2. Do not chain the smoke job to the study. Submitted"
    echo "    separately they queue at the same time instead of one"
    echo "    after the other:"
    echo "      bash submit_study.sh --smoke-only      # short, starts soon"
    echo "      bash submit_study.sh --no-smoke        # queues in parallel"
    echo
    echo " 3. Do not pin a node:   --any-node"
    echo
    echo " 4. Offer more partitions, if the node is in several:"
    echo "      PARTITION=longrun,large bash submit_study.sh --no-smoke"
    echo
    echo " 5. Ask for less memory and fewer cpus than a whole node, so"
    echo "    the job fits beside something already running."
    echo "════════════════════════════════════════════════════════════════"
    exit 0
fi

if [[ $PLAN_ONLY -eq 1 ]]; then
    # Survey every partition unless the caller named one.
    exec python3 plan_runtime.py --root "$SCRIPT_DIR" --gres "$GRES" \
        ${PARTITION_WAS_SET:+--partition "$PARTITION"} \
        ${MAX_TRAIN:+--max-train "$MAX_TRAIN"} \
        ${MAX_EVAL:+--max-eval "$MAX_EVAL"} \
        --configs-per-task "${SITE_CONFIGS_PER_TASK:-2}" \
        --gpus-per-task "${SITE_GPUS_PER_JOB:-1}" \
        --cpus-per-task "$CPUS" \
        --max-chain "${MEDVISION_MAX_CHAIN:-12}" \
        --tasks "${SITE_GPUS_PER_JOB:-4}"
fi

if [[ $REPORT_ONLY -eq 1 ]]; then
    report_nodes
    echo
    echo "To stop waiting on one specific node:   bash submit_study.sh --any-node"
    echo "To submit to a different partition:     PARTITION=longrun bash submit_study.sh"
    exit 0
fi


echo "── preflight ──"

# The environment file, if the token comes from one.
if [[ -n "${MEDVISION_ENV_FILE:-}" ]]; then
    if [[ -f "$MEDVISION_ENV_FILE" ]]; then
        echo "  ✓ environment file: $MEDVISION_ENV_FILE"
        set -a
        # shellcheck disable=SC1090
        source "$MEDVISION_ENV_FILE"
        set +a
    else
        echo "  ✗ MEDVISION_ENV_FILE='$MEDVISION_ENV_FILE' does not exist"
        fail=1
    fi
fi

# The token. Resolved by the package, so this agrees with what the job
# will see. Never printed.
TOKEN_SOURCE="$(python3 -c \
    'from medvision.config import describe_token_source as d; print(d())' \
    2>/dev/null || echo "not found")"
if [[ "$TOKEN_SOURCE" == "not found" ]]; then
    echo "  ✗ no HuggingFace token found — MedGemma and CLIP+MedGemma will 401"
    echo "      expected \$HOME/.hf_token, or set HF_TOKEN / HF_TOKEN_FILE"
    fail=1
else
    echo "  ✓ HuggingFace token: from $TOKEN_SOURCE"
fi

# The partition must exist and must contain the node.
if ! sinfo -h -p "$PARTITION" -o '%P' >/dev/null 2>&1; then
    echo "  ✗ partition '$PARTITION' not found by sinfo"
    fail=1
else
    if [[ -n "$NODELIST" ]]; then
        if sinfo -h -p "$PARTITION" -N -o '%N' 2>/dev/null \
                | tr ',' '\n' | grep -qx "$NODELIST"; then
            echo "  ✓ $NODELIST is in partition $PARTITION"
        else
            echo "  ! could not confirm $NODELIST is in partition" \
                 "$PARTITION — check with: sinfo -N -n $NODELIST -o '%N %P'"
        fi

        # Being in the partition is not the same as being usable from
        # it. A pinned job whose node is drained, reserved, or held by a
        # higher-priority partition sits in PD indefinitely, which is
        # how the first submission of this study stalled.
        NODE_STATE="$(sinfo -h -n "$NODELIST" -p "$PARTITION" -o '%t' 2>/dev/null \
                 | head -1 | tr -d ' *~#$@')"
        case "$NODE_STATE" in
            idle|mix)
                echo "  ✓ $NODELIST state '$NODE_STATE' — can accept a job"
                ;;
            alloc|comp)
                echo "  ! $NODELIST state '$NODE_STATE' — fully allocated;" \
                     "the job will queue until it frees up"
                echo "      --any-node would take any free $GPU_MODEL node"
                ;;
            "")
                echo "  ! could not read $NODELIST's state in $PARTITION"
                ;;
            *)
                echo "  ✗ $NODELIST state '$NODE_STATE' — not usable from" \
                     "$PARTITION (drained, down, reserved, or held by a"
                echo "      higher-priority partition). A pinned job will" \
                     "wait indefinitely."
                echo "      Run: bash submit_study.sh --nodes"
                echo "      Then either drop the pin with --any-node, or" \
                     "submit to the partition that holds the node."
                fail=1
                ;;
        esac
    else
        echo "  · no node pinned — SLURM will place the job on any" \
             "$GPU_MODEL node in $PARTITION"
    fi
fi

# A walltime longer than the partition allows is rejected at submission,
# which is cheap, but the message is easier to read here.
PART_LIMIT="$(sinfo -h -p "$PARTITION" -o '%l' 2>/dev/null | head -1 | tr -d ' ')"
if [[ -n "$PART_LIMIT" && "$PART_LIMIT" != "infinite" ]]; then
    if [[ $AUTO -eq 1 ]]; then
        echo "  · partition $PARTITION time limit: $PART_LIMIT" \
             "(auto-sizing may choose another partition below)"
    else
        echo "  · partition $PARTITION time limit: $PART_LIMIT" \
             "(requesting $TIME)"
    fi
fi

# Static checks, which do not need a GPU.
if bash verify_sync.sh --check > /tmp/medvision_preflight.$$ 2>&1; then
    echo "  ✓ static checks pass"
else
    echo "  ! static checks reported something:"
    grep -E '✗|!' /tmp/medvision_preflight.$$ | sed 's/^/      /'
fi
rm -f /tmp/medvision_preflight.$$

# ── Auto-sizing ─────────────────────────────────────────────────────
#
# plan_runtime.py extrapolates from the median step time recorded by any
# previous run — a smoke run is enough — multiplies by a safety factor,
# and clamps to whatever window the partition and the next reservation
# leave. It emits shell assignments rather than being parsed here, so
# there is one implementation of the arithmetic.
if [[ $AUTO -eq 1 ]]; then
    echo
    echo "── auto-sizing ──"
    PLAN_OK=0
    PLAN_PARTITION=""
    PLAN_TIME=""
    PLAN_FREE_GPUS=0
    PLAN_CLAMPED=0
    PLAN_LINKS=1
    PLAN_FITS_CHAIN=1
    PLAN_FREE_CPUS=0
    PLAN_STARTABLE=0
    PLAN_SLOWEST_HOURS=0
    plan_out="$(python3 plan_runtime.py --root "$SCRIPT_DIR" \
        --gres "$GRES" ${PARTITION_WAS_SET:+--partition "$PARTITION"} \
        ${MAX_TRAIN:+--max-train "$MAX_TRAIN"} \
        ${MAX_EVAL:+--max-eval "$MAX_EVAL"} \
        --configs-per-task "${SITE_CONFIGS_PER_TASK:-2}" \
        --gpus-per-task "${SITE_GPUS_PER_JOB:-1}" \
        --cpus-per-task "$CPUS" \
        --max-chain "${MEDVISION_MAX_CHAIN:-12}" \
        --tasks "${SITE_GPUS_PER_JOB:-4}" --emit sh 2>/dev/null)"
    if [[ -n "$plan_out" ]]; then
        eval "$plan_out"
    fi

    if [[ "$PLAN_OK" != "1" ]]; then
        echo "  ✗ could not build a plan — no node offers $GRES"
        echo "      run: bash submit_study.sh --plan"
        fail=1
    else
        PARTITION="$PLAN_PARTITION"
        TIME="$PLAN_TIME"
        echo "  ✓ partition $PARTITION, --time $TIME"
        echo "    slowest task ~${PLAN_SLOWEST_HOURS} h; free now:" \
             "$PLAN_FREE_GPUS GPU, $PLAN_FREE_CPUS core(s)"
        if [[ "$PLAN_STARTABLE" -eq 0 ]]; then
            echo "    ! nothing can start immediately — the array will queue"
            echo "      --fit-now trims the request so a task can start"
        else
            echo "    $PLAN_STARTABLE task(s) can start immediately"
        fi
        # A window shorter than the work is normal where the partition
        # caps at 36 hours: the run saves state before the wall and
        # chains. It is only a problem when it would take more links
        # than the chain allows.
        if [[ $FIT_NOW -eq 1 ]]; then
            # Cores are usually what keeps a job queued: a node can sit
            # with every GPU idle and still refuse it.
            if [[ "$PLAN_FREE_CPUS" -ge 1 && "$PLAN_FREE_CPUS" -lt "$CPUS" ]]; then
                echo "  · trimming cores $CPUS -> $PLAN_FREE_CPUS so a task" \
                     "can start now (fewer data workers)"
                CPUS="$PLAN_FREE_CPUS"
            fi
            # A short request backfills into gaps a long one cannot.
            fit_time="${FIT_TIME:-12:00:00}"
            echo "  · shortening the walltime to $fit_time for backfill;" \
                 "chaining continues the work"
            TIME="$fit_time"
        fi

        if [[ "$PLAN_CLAMPED" == "1" && "$PLAN_FITS_CHAIN" == "1" ]]; then
            echo "  · longer than one job: ~$PLAN_LINKS chained link(s)," \
                 "each resuming from the saved epoch"
        elif [[ "$PLAN_CLAMPED" == "1" ]]; then
            echo "  ✗ this would need ~$PLAN_LINKS chained links, over the" \
                 "limit of ${MEDVISION_MAX_CHAIN:-12}."
            echo "      Either raise it:  MEDVISION_MAX_CHAIN=$PLAN_LINKS"
            echo "      or cap the splits: bash submit_study.sh --plan"
            fail=1
        fi
    fi
fi

if [[ $fail -ne 0 ]]; then
    echo
    echo "Not submitting. Fix the ✗ items above." >&2
    exit 1
fi
echo

# ── Submit ──────────────────────────────────────────────────────────

# The collect job aggregates JSON and CSV into results/: no GPU, no
# model, a couple of minutes. Getting there took three corrections,
# all from the same mistake of hand-writing its flags instead of
# deriving them from the site:
#
#   * A GPU partition on CSC refuses a job with no --gres at all
#     ("Jobs to gpu partitions must be submitted with
#     --gres=gpu:<gputype>:<count>"), so a CPU-only job still has to
#     name one GPU to sit in gpumedium. A site that declares a CPU
#     partition uses it instead and reserves nothing.
#   * --account is mandatory on CSC and these submissions omitted it.
#   * --mem=16G was hardcoded, which Roihu rejects: it allocates
#     memory per reserved GPU, which is why SITE_MEM is empty there.
#
# Derived once here and used by both collect submissions below.
collect_args=(--cpus-per-task=2 --time=00:30:00)
if [[ -n "${SITE_CPU_PARTITION:-}" ]]; then
    collect_args+=(--partition="$SITE_CPU_PARTITION")
else
    collect_args+=(--partition="$PARTITION")
    [[ -n "$GRES" ]] && collect_args+=(--gres="${GRES%:*}:1")
fi
# Only where the site accepts it; 16G is ample for reading result files.
[[ -n "$MEM" ]] && collect_args+=(--mem=16G)
[[ -n "$ACCOUNT" ]] && collect_args+=(--account="$ACCOUNT")

sbatch_common=(
    --partition="$PARTITION"
    --gres="$GRES"
    --cpus-per-task="$CPUS"
)
# CSC allocates memory per reserved GPU, so passing --mem there fights
# the scheduler rather than helping it; the site profile leaves it empty.
[[ -n "$MEM" ]] && sbatch_common+=(--mem="$MEM")
# Mandatory on CSC; absent on TCSC.
[[ -n "$ACCOUNT" ]] && sbatch_common+=(--account="$ACCOUNT")
[[ -n "$NODELIST" ]] && sbatch_common+=(--nodelist="$NODELIST")
# The environment file is passed through so each task sources the same one.
# What the job needs in its environment. On TCSC the compute nodes match
# the login node, so inheriting everything is safe. On Roihu the login
# node is x86 and the GPU node is ARM, and exporting the whole
# environment carries x86 module paths onto the GPU node — so only named
# variables cross.
if [[ "${SITE_EXPORT_MODE:-all}" == "all" ]]; then
    export_list="ALL"
else
    export_list="HOME,PATH"
fi
export_list+=",MEDVISION_SITE=$MEDVISION_SITE"
[[ -n "${SITE_EXPORT_EXTRA:-}" ]] && export_list+=",$SITE_EXPORT_EXTRA"
[[ -n "${MEDVISION_ENV_FILE:-}" ]] \
    && export_list+=",MEDVISION_ENV_FILE=$MEDVISION_ENV_FILE"
[[ -n "${MEDVISION_PYTHON_SETUP:-}" ]] \
    && export_list+=",MEDVISION_PYTHON_SETUP=$MEDVISION_PYTHON_SETUP"
[[ -n "${MEDVISION_MAX_CHAIN:-}" ]] \
    && export_list+=",MEDVISION_MAX_CHAIN=$MEDVISION_MAX_CHAIN"
# A micro-batch scale given on the command line has to reach the compute
# node, or the site default silently wins and the run is not the one
# that was asked for. Stage 1's scale decides the contrastive negative
# count, so a silent change there would make configurations
# incomparable.
[[ -n "${MEDVISION_STAGE1_ONLY:-}" ]] \
    && export_list+=",MEDVISION_STAGE1_ONLY=$MEDVISION_STAGE1_ONLY"
[[ -n "${MEDVISION_MICRO_SCALE:-}" ]] \
    && export_list+=",MEDVISION_MICRO_SCALE=$MEDVISION_MICRO_SCALE"
[[ -n "${MEDVISION_MICRO_SCALE_STAGE2:-}" ]] \
    && export_list+=",MEDVISION_MICRO_SCALE_STAGE2=$MEDVISION_MICRO_SCALE_STAGE2"
[[ -n "${HF_HOME:-}" ]] && export_list+=",HF_HOME=$HF_HOME"
[[ -n "${MAX_TRAIN:-}" ]] && export_list+=",MAX_TRAIN=$MAX_TRAIN"
[[ -n "${MAX_EVAL:-}" ]]  && export_list+=",MAX_EVAL=$MAX_EVAL"
[[ -n "${MAX_INDEX:-}" ]] && export_list+=",MAX_INDEX=$MAX_INDEX"
sbatch_common+=(--export="$export_list")

# This function's stdout is captured by its callers, so everything meant
# for the reader goes to stderr and only the job id is printed. Mixing
# the two swallowed the --dry-run output entirely.
submit() {
    local description="$1"; shift
    echo "▶ $description" >&2
    if [[ $DRY_RUN -eq 1 ]]; then
        printf '  would run: sbatch %s\n' "$*" >&2
        printf 'PENDING'
        return 0
    fi
    local out rc
    out="$(sbatch "$@" 2>&1)"
    rc=$?
    if [[ $rc -ne 0 ]]; then
        echo "  ✗ submission failed: $out" >&2
        return 1
    fi
    # "Submitted batch job 1234567"
    local id="${out##* }"
    echo "  ✓ job $id" >&2
    printf '%s' "$id"
}

SMOKE_ID=""
if [[ $RUN_SMOKE -eq 1 ]]; then
    SMOKE_ID="$(submit "smoke: 4-task array, 8 examples per configuration" \
        "${sbatch_common[@]}" \
        --job-name=medvision_smoke \
        --partition="$SMOKE_PARTITION" \
        --array="$ARRAY" \
        --time="$SMOKE_TIME" \
        --output="slurm_logs/smoke_%A_%a.out" \
        --error="slurm_logs/smoke_%A_%a.err" \
        run_study.sh smoke all all)" || exit 1
fi

# ── a named subset: one job per configuration ──────────────────────
# Four configurations left at four different stages is not an array:
# clip:roco needs stage 2 only, medgemma:roco needs everything, and
# giving them one shared walltime would either waste an allocation or
# truncate the long one. Independent jobs also mean one failure does
# not hold up the other three.
SUBSET_IDS=()
if [[ -n "$ONLY_CONFIGS" && $RUN_STUDY -eq 1 ]]; then
    # One configuration needs one GPU, not the node. The site's GRES and
    # CPU count are sized for SITE_CONFIGS_PER_TASK configurations run
    # side by side; asking for all of them here would leave three GPUs
    # idle per job and queue four jobs behind 16 GPUs' worth of request.
    subset_gres="${GRES%:*}:1"
    subset_cpus="$CPUS"
    per_job="${SITE_GPUS_PER_JOB:-1}"
    if [[ "$per_job" -gt 1 ]]; then
        subset_cpus=$(( CPUS / per_job ))
        [[ "$subset_cpus" -lt 1 ]] && subset_cpus=1
    fi
    subset_common=()
    for flag in "${sbatch_common[@]}"; do
        case "$flag" in
            --gres=*)           subset_common+=("--gres=$subset_gres") ;;
            --cpus-per-task=*)  subset_common+=("--cpus-per-task=$subset_cpus") ;;
            *)                  subset_common+=("$flag") ;;
        esac
    done
    echo "  one GPU per configuration: $subset_gres, $subset_cpus cpus" >&2

    for pair in $ONLY_CONFIGS; do
        model="${pair%%:*}"
        dataset="${pair##*:}"
        if [[ "$model" == "$pair" || -z "$dataset" ]]; then
            echo "ERROR: --only takes model:dataset pairs, got '$pair'" >&2
            echo "  e.g. --only=\"clip:mimic medgemma:roco\"" >&2
            exit 1
        fi
        # One job per configuration at a time. Per-run directories make
        # a second job harmless to the first, but it would still burn
        # GPU-hours training the same thing twice. squeue runs on the
        # login node, where it works; MEDVISION_ALLOW_DUPLICATE=1
        # overrides for a deliberate second run.
        if [[ "${MEDVISION_ALLOW_DUPLICATE:-}" != "1" ]] \
               && command -v squeue >/dev/null 2>&1; then
            dup="$(squeue --me -h -n "mv_${model}_${dataset}" -o "%i %T" \
                       2>/dev/null || true)"
            if [[ -n "$dup" ]]; then
                echo "ERROR: a job for ${model}:${dataset} is already" >&2
                echo "  queued or running:" >&2
                echo "  $dup" >&2
                echo "  scancel it first, or set" >&2
                echo "  MEDVISION_ALLOW_DUPLICATE=1 to submit anyway." >&2
                exit 1
            fi
        fi
        subset_time="$TIME"
        # Per-configuration walltime override, e.g.
        # TIME_clip_mimic=12:00:00
        var="TIME_${model}_${dataset}"
        [[ -n "${!var:-}" ]] && subset_time="${!var}"
        id="$(submit "$model on $dataset (own job, ${subset_time})" \
            "${subset_common[@]}" \
            --job-name="mv_${model}_${dataset}" \
            --time="$subset_time" \
            --output="slurm_logs/${model}_${dataset}_%j.out" \
            --error="slurm_logs/${model}_${dataset}_%j.err" \
            run_study.sh all "$model" "$dataset")" || exit 1
        [[ -n "$id" && "$id" != "PENDING" ]] && SUBSET_IDS+=("$id")
    done

    if [[ ${#SUBSET_IDS[@]} -gt 0 ]]; then
        deps="$(IFS=:; echo "${SUBSET_IDS[*]}")"
        submit "collect: gather what exists once these finish" \
            "${collect_args[@]}" \
            --job-name=medvision_collect \
            --dependency="afterany:$deps" \
            --output="slurm_logs/collect_%j.out" \
            --error="slurm_logs/collect_%j.err" \
            run_study.sh collect >/dev/null || true
    fi

    echo >&2
    echo "  note: each job trains, then evaluates its configuration." >&2
    RUN_STUDY=0
fi

STUDY_ID=""
if [[ $RUN_STUDY -eq 1 ]]; then
    study_args=(
        "${sbatch_common[@]}"
        --job-name=medvision_v3
        --array="$ARRAY"
        --time="$TIME"
        --output="slurm_logs/study_%A_%a.out"
        --error="slurm_logs/study_%A_%a.err"
    )
    # The study waits for the smoke array, so a configuration that cannot
    # even load its weights does not burn three days of GPU to find out.
    if [[ -n "$SMOKE_ID" ]]; then
        study_args+=(--dependency="afterok:$SMOKE_ID")
        echo "  (the study waits for the smoke array to succeed)" >&2
    fi
    STUDY_ID="$(submit "study: train + evaluate, one model per task" \
        "${study_args[@]}" run_study.sh all all all)" || exit 1

    if [[ -n "$STUDY_ID" ]]; then
        submit "collect: gather all 8 into results/" \
            "${collect_args[@]}" \
            --job-name=medvision_collect \
            --dependency="afterany:$STUDY_ID" \
            --output="slurm_logs/collect_%j.out" \
            --error="slurm_logs/collect_%j.err" \
            run_study.sh collect >/dev/null || true
    fi
fi

echo
echo "════════════════════════════════════════════════════════════════"
echo " site: $SITE_NAME"
echo " queued on ${NODELIST:-any node} in partition $PARTITION"
[[ -n "$ACCOUNT" ]] && echo " account: $ACCOUNT"
if [[ -n "$ONLY_CONFIGS" ]]; then
    echo "   subset: one independent job per configuration"
    echo "   $ONLY_CONFIGS"
else
    echo "   array $ARRAY, ${SITE_CONFIGS_PER_TASK:-2} configuration(s) per task"
fi
if [[ -n "$ONLY_CONFIGS" ]]; then
    echo "   per job: ${subset_gres:-$GRES}, ${subset_cpus:-$CPUS} cpus${MEM:+, $MEM}"
else
    if [[ "${SITE_GPUS_PER_JOB:-1}" -gt 1 ]]; then
        echo "   each task runs them side by side, one per GPU"
    else
        echo "   each task runs them in sequence on its one GPU"
    fi
    echo "   per task: $GRES, $CPUS cpus${MEM:+, $MEM}"
    MEDVISION_CONFIGS_PER_TASK="${SITE_CONFIGS_PER_TASK:-2}" \
        "$SCRIPT_DIR/run_study.sh" --list-tasks 2>/dev/null \
        | sed 's/^/   /' || true
fi
echo
echo " watch:   squeue -u \$USER"
if [[ -n "$ONLY_CONFIGS" ]]; then
    echo " logs:    tail -f slurm_logs/*_*.out"
else
    echo " logs:    tail -f slurm_logs/study_*_0.out"
fi
echo " results: results/summary.md  (written by the collect job)"
echo "════════════════════════════════════════════════════════════════"
