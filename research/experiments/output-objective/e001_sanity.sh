#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
echo "sha $(git -C "$REPO" rev-parse HEAD)  e001_sanity"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
cd "$TMPDIR"
"$REPO/models/hidream_o1/.venv/bin/python" \
  "$REPO/research/experiments/output-objective/e001_sanity.py" \
  "$REPO" \
  "$SCRATCH/vlviz_runs/output_objective/e001_sanity.json"
