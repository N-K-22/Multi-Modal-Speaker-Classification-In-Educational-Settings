#!/bin/bash
#SBATCH -J mm_report
#SBATCH -p standard
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o slurm-%x-%j.out
# Builds the paper-ready ablation .txt from all finished runs + the best-models summary (CPU only).
set -uo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/env.sh" || exit 1
cd "$DATA_ROOT"
SA=""; [ "${SMOKE:-0}" = "1" ] && SA="--max-samples 48 --epochs 1 --seeds 42"
python "$PROJECT_DIR/scripts/ablation_study.py" --label "$LABEL" --out-root "$OUT_ROOT" --report-only \
       -f "$OUT_ROOT/logs/ablation_report.log" $SA ${ABL_ARGS:-}; rc=$?
python "$PROJECT_DIR/scripts/ablation_denoise.py" --label "$DENOISE_LABEL" --out-root "$OUT_ROOT" --report-only \
       -f "$OUT_ROOT/logs/denoise_report.log" $SA ${ABL_ARGS:-}; rc2=$?
[ $rc -eq 0 ] && rc=$rc2
python "$PROJECT_DIR/scripts/run_all.py" --stages summary --out-root "$OUT_ROOT"
export_results
[ $rc -eq 2 ] && echo "[REPORT] some ablation runs are missing - re-run slurm/submit_parallel.sh (finished work is skipped)"
exit $rc
