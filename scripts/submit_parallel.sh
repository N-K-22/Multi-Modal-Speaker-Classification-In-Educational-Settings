#!/bin/bash
# FASTEST route: encoders -> { concat+attention models || feature ablation over N GPUs || denoise ablation over N GPUs } -> report.
#   bash slurm/submit_parallel.sh [allocation]          e.g.  bash slurm/submit_parallel.sh mylab
#   NSHARDS=16 bash slurm/submit_parallel.sh mylab      # more parallel ablation tasks (default 8)
#   SMOKE=1 bash slurm/submit_parallel.sh mylab         # tiny end-to-end test (separate output folder)
# Safe to run again after a failure: finished stages/runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
A=(); [ -n "${1:-}" ] && A=(-A "$1")
N="${NSHARDS:-8}"
J1=$(sbatch --parsable "${A[@]}" -J mm_prep --export=ALL,STAGE=prep slurm/job.slurm)
J2=$(sbatch --parsable "${A[@]}" -J mm_train --dependency=afterok:$J1 --export=ALL,STAGE=train slurm/job.slurm)
J3=$(sbatch --parsable "${A[@]}" -J mm_ablate -t 1-00:00:00 --dependency=afterok:$J1 --array=0-$((N-1)) \
      --export=ALL,STAGE=ablation,NUM_SHARDS=$N slurm/job.slurm)
J5=$(sbatch --parsable "${A[@]}" -J mm_dnprep --dependency=afterok:$J1 --export=ALL,STAGE=denoise_prep slurm/job.slurm)
J6=$(sbatch --parsable "${A[@]}" -J mm_denoise -t 1-00:00:00 --dependency=afterok:$J5 --array=0-$((N-1)) \
      --export=ALL,STAGE=denoise,NUM_SHARDS=$N slurm/job.slurm)
J4=$(sbatch --parsable "${A[@]}" --dependency=afterany:$J2:$J3:$J6 slurm/report.slurm)
echo "submitted: prep=$J1 train=$J2 ablation_array=$J3 (x$N) denoise_prep=$J5 denoise_array=$J6 (x$N) report=$J4"
echo "watch: squeue -u $USER      logs: slurm-*.out and \$OUT_ROOT/logs      results: ./final_results"