#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=1:30:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# Cross-image DeepStack resample-patching evaluation using frozen baseline probes.
# Usage, from the checkout root:
#   [LIMIT=...] [SPLIT_SEED=0] [CONDITIONS=...] sbatch -J q3vl_e004_resample \
#     research/experiments/continual-injection/run_e004_resample.sh [tag]
set -euo pipefail
SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/jacktaylor}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models/qwen3vl" || { echo "$REPO is not a VLViz checkout with models/qwen3vl"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }

TAG=${1:-e004_resample_s0}
SPLIT_SEED=${SPLIT_SEED:-0}
PROBES=${PROBES:-$SCRATCH/vlviz_runs/qwen3vl_8b/baseline/e002_base_s0/probes.pt}
MEAN_PATH=${MEAN_PATH:-$SCRATCH/vlviz_runs/qwen3vl_8b/baseline/e002_means_s0/ds_means.pt}
CONDITIONS=${CONDITIONS:-none,patch_ds0,patch_ds1,patch_ds2,patch_ds_all,mean_ds_all,zero_ds_all}
SITES=${SITES:-pre.0,pre.1,pre.2,llm.0,llm.1,llm.2,llm.3,llm.4,llm.5,llm.9,llm.14,llm.18,llm.23,llm.27,llm.32,llm.36}
OUT_DIR="$SCRATCH/vlviz_runs/qwen3vl_8b/resample_patch/$TAG"

echo "sha $(git -C "$REPO" rev-parse HEAD)  tag $TAG  split_seed $SPLIT_SEED  limit ${LIMIT:-none}  out $OUT_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
cd "$TMPDIR"

SECONDS=0
"$REPO/models/qwen3vl/.venv/bin/python" \
  "$REPO/research/experiments/continual-injection/resample_patch.py" \
  --adapter "$REPO/models/qwen3vl/adapter.py:make" \
  --arg "mean_path=$MEAN_PATH" \
  --probes "$PROBES" \
  --out "$OUT_DIR" \
  --split test \
  --split-seed "$SPLIT_SEED" \
  --conditions "$CONDITIONS" \
  --sites "$SITES" \
  ${LIMIT:+--limit "$LIMIT"}
echo "== resample_patch ($TAG) done in $SECONDS s"
