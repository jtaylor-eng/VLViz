#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:45:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# Audit H1 closure: cache 4 sites of SigLIP-224px to $TMPDIR and fit detail-only MLP vs ridge.
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
echo "sha $(git -C "$REPO" rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
VLVIZ=$REPO/models/prismatic/.venv/bin/vlviz
PY=$REPO/models/prismatic/.venv/bin/python
SITES=vit.13,vit.26,llm.0,llm.16
cd "$TMPDIR"
"$VLVIZ" cache --adapter "$REPO/models/prismatic/adapter.py:make" --arg model_id=siglip-224px+7b \
  --sites "$SITES" --out "$TMPDIR/cache" --split-seed 0
"$PY" "$REPO/research/experiments/readouts-v2/detail_mlp_check.py" \
  --cache "$TMPDIR/cache/prismatic_siglip_224px" \
  --out "$SCRATCH/vlviz_runs/prismatic_siglip_224px/baseline/v2_detail_mlp_check.json" \
  --sites "$SITES"
