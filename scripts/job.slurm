#!/bin/bash
#SBATCH -J mm_pipeline
#SBATCH -p gpu
#SBATCH --gres=gpu:2
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 3-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
#SBATCH -o slurm-%x-%j.out
# Everything in ONE job:   sbatch [-A <allocation>] slurm/job.slurm
# (3 days is the maximum for Rivanna's gpu partition. If it is not enough the job re-queues itself and RESUMES.)
# Used by slurm/submit_parallel.sh with STAGE=prep|train|ablation|denoise_prep|denoise. STAGE=full runs everything.
set -uo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/env.sh" || exit 1
cd "$DATA_ROOT"
STAGE="${STAGE:-full}"
SM=""; SA=""; SD=""     # SA = ablation_study smoke args, SD = ablation_denoise smoke args
[ "${SMOKE:-0}" = "1" ] && SM="--smoke" && SA="--max-samples 48 --epochs 1 --seeds 42" && SD="$SA --encoder-epochs 1"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
case "$STAGE" in
  full)     ARGS=(python "$PROJECT_DIR/run.py" --out-root "$OUT_ROOT" --label "$LABEL" $SM ${EXTRA_ARGS:-}) ;;
  prep)     ARGS=(python "$PROJECT_DIR/run.py" --out-root "$OUT_ROOT" --stages dataset encoders $SM ${EXTRA_ARGS:-}) ;;
  train)    ARGS=(python "$PROJECT_DIR/run.py" --out-root "$OUT_ROOT" --stages concat attention $SM ${EXTRA_ARGS:-}) ;;
  ablation) ARGS=(python "$PROJECT_DIR/scripts/ablation_study.py" --label "$LABEL" --out-root "$OUT_ROOT"
                  --shard "$SHARD" --num-shards "${NUM_SHARDS:-1}" -f "$OUT_ROOT/logs/ablation_shard_${SHARD}.log" $SA ${ABL_ARGS:-}) ;;
  denoise_prep) ARGS=(python "$PROJECT_DIR/scripts/ablation_denoise.py" --out-root "$OUT_ROOT" --prepare-encoders
                  --label "$DENOISE_LABEL" -f "$OUT_ROOT/logs/denoise_prep.log" $SD ${ABL_ARGS:-}) ;;
  denoise)  ARGS=(python "$PROJECT_DIR/scripts/ablation_denoise.py" --label "$DENOISE_LABEL" --out-root "$OUT_ROOT"
                  --shard "$SHARD" --num-shards "${NUM_SHARDS:-1}" -f "$OUT_ROOT/logs/denoise_shard_${SHARD}.log" $SD ${ABL_ARGS:-}) ;;
  *) echo "unknown STAGE=$STAGE"; exit 1 ;;
esac

echo "[SLURM] $(date) job=$SLURM_JOB_ID stage=$STAGE node=$(hostname) restarts=${SLURM_RESTART_COUNT:-0}"
echo "[SLURM] GPUs allocated: ${SLURM_GPUS_ON_NODE:-unknown}"
echo "[SLURM] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "[SLURM] cmd: ${ARGS[*]}"

PID=0
requeue() {   # ~10 min before the time limit: stop cleanly and let Slurm start the job again (stages resume)
  echo "[SLURM] time limit approaching -> requeue"
  kill -TERM "$PID" 2>/dev/null; sleep 15
  [ "${SLURM_RESTART_COUNT:-0}" -lt 8 ] && scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap requeue USR1

rc=1
for attempt in 1 2 3; do                 # transient failures (OOM, node hiccup) -> retry; finished work is skipped
  "${ARGS[@]}" & PID=$!
  wait $PID; rc=$?
  [ $rc -eq 0 ] && break
  echo "[SLURM] attempt $attempt failed (exit $rc) - retrying in 30 s"; sleep 30
done
[ $rc -eq 0 ] && [ "$STAGE" = "full" ] && export_results
echo "[SLURM] $(date) finished stage=$STAGE exit=$rc"
exit $rc
