#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# Compute train-split DeepStack injection mean vectors and verify mean_ds* conditions via vlviz check.
# usage, from the checkout root:
#   [SPLIT_SEED=0] [LIMIT=...] sbatch -J q3vl_e002_means \
#     research/experiments/continual-injection/run_ds_means.sh [tag]
set -euo pipefail
SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/jacktaylor}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models/qwen3vl" || { echo "$REPO is not a VLViz checkout with models/qwen3vl"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
TAG=${1:-e002_means_s0}
SPLIT_SEED=${SPLIT_SEED:-0}
OUT_DIR="$SCRATCH/vlviz_runs/qwen3vl_8b/baseline/$TAG"
echo "sha $(git -C "$REPO" rev-parse HEAD)  tag $TAG  split_seed $SPLIT_SEED  limit ${LIMIT:-none}  out $OUT_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
cd "$TMPDIR"
SECONDS=0
"$REPO/models/qwen3vl/.venv/bin/python" \
  "$REPO/research/experiments/continual-injection/compute_ds_means.py" \
  --adapter "$REPO/models/qwen3vl/adapter.py:make" \
  --out "$OUT_DIR" \
  --split-seed "$SPLIT_SEED" \
  ${LIMIT:+--limit "$LIMIT"}
echo "== compute_ds_means ($TAG) done in $SECONDS s"
SECONDS=0
"$REPO/models/qwen3vl/.venv/bin/vlviz" check \
  --adapter "$REPO/models/qwen3vl/adapter.py:make" \
  --arg "mean_path=$OUT_DIR/ds_means.pt"
echo "== vlviz check with mean_path ($TAG) done in $SECONDS s"
