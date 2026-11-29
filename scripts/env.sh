# Sourced by every job. Edit only if your paths differ. Works on UVA Rivanna/Afton.
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"           # folder that contains run.py  (submit from here)
[ -f "$PROJECT_DIR/run.py" ] || { echo "[ENV] run.py not found in $PROJECT_DIR - submit jobs from the project root"; return 1; }
DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR}"                             # folder that contains ed_wav/ and labeled_data/
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$USER}"
OUT_ROOT="${OUT_ROOT:-$SCRATCH_ROOT/mm_outputs}"                   # manifest, cache, checkpoints, best_models, ablation
LABEL="${LABEL:-multimodal_ablation}"                              # name of the feature-ablation .txt report
DENOISE_LABEL="${DENOISE_LABEL:-denoise_ablation}"                 # name of the denoise-ablation .txt report
VENV="${VENV:-$SCRATCH_ROOT/mm_env}"
[ "${SMOKE:-0}" = "1" ] && OUT_ROOT="${OUT_ROOT}_smoke" && LABEL="${LABEL}_smoke" && DENOISE_LABEL="${DENOISE_LABEL}_smoke"   # smoke tests never touch real results
export PROJECT_DIR DATA_ROOT SCRATCH_ROOT OUT_ROOT LABEL DENOISE_LABEL VENV

module purge
module load miniforge 2>/dev/null || module load anaconda 2>/dev/null || module load python 2>/dev/null || \
  { echo "[ENV] no python module found (run: module spider python)"; return 1; }
source "$VENV/bin/activate" || { echo "[ENV] venv $VENV missing - run: bash slurm/setup_env.sh"; return 1; }

export HF_HOME="${HF_HOME:-$SCRATCH_ROOT/hf_cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1          # compute nodes: use the pre-downloaded models
export USE_TF=0 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$OUT_ROOT/logs"

# copy the small, important results to the project folder (scratch is purged after 90 idle days)
export_results() {
  local dst="$PROJECT_DIR/final_results"; mkdir -p "$dst"
  for d in best_models ablation results logs; do [ -d "$OUT_ROOT/$d" ] && cp -a "$OUT_ROOT/$d" "$dst/"; done
  echo "[ENV] results copied to $dst"
}