#!/bin/bash
# ════════════════════════════════════════════════════════════════════
#  Submit the V3.1 GRID EVALUATION for blip2's two datasets.
#
#  Each job evaluates this folder's fine-tuned stage-1 retriever with
#  BASE generators (few-shot top-3 vs zero-shot), plus paired i2t/t2i
#  recall@1/3/5, on the protocol's seeded 2,500-report test sample.
#  Run AFTER stage 1 has finished (grep "stage 1: .*done" in the run's
#  train.log); the job picks the newest finished stage-1 run itself.
#
#  Usage:  bash eval_submit.sh
# ════════════════════════════════════════════════════════════════════
set -eu
cd "$(dirname "$0")"
set +u; source "sites/roihu.sh"; set -u
mkdir -p slurm_logs logs
for d in mimic roco; do
    if squeue --me -h -n "eg_blip2_${d}" -o %i 2>/dev/null | grep -q .; then
        echo "a grid-eval job for blip2:${d} is already queued; skipping" >&2
        continue
    fi
    sbatch --export=ALL,MEDVISION_SITE=roihu \
        ${SITE_ACCOUNT:+--account="$SITE_ACCOUNT"} \
        --partition="$SITE_PARTITION" \
        --gres="${SITE_GRES%:*}:1" --time=08:00:00 \
        --job-name="eg_blip2_${d}" \
        --output="slurm_logs/evalgrid_${d}_%j.out" \
        --error="slurm_logs/evalgrid_${d}_%j.err" \
        run_study.sh evalgrid blip2 ${d}
done
