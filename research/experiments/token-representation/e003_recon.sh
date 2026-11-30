#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0:20:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# e003 visual dense reconstructions (vlviz recon) on identical COCO test images for both routes.
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
echo "sha $(git -C "$REPO" rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
VLVIZ=$REPO/models/janus_pro/.venv/bin/vlviz
OUT_ROOT=${OUT_ROOT:-$SCRATCH/vlviz_runs/token_representation_recon}
IMAGES=${IMAGES:-0,1,2,3}
cd "$TMPDIR"
echo "== recon route=siglip (images=$IMAGES)"
"$VLVIZ" recon --adapter "$REPO/models/janus_pro/adapter.py:make" --arg route=siglip \
  --run "$SCRATCH/vlviz_runs/janus_pro_7b_siglip/baseline/v2_s0" \
  -o "$OUT_ROOT/siglip" --images "$IMAGES" --depths 0,0.25,0.5,0.75,1
echo "== recon route=vq (images=$IMAGES)"
"$VLVIZ" recon --adapter "$REPO/models/janus_pro/adapter.py:make" --arg route=vq \
  --run "$SCRATCH/vlviz_runs/janus_pro_7b_vq/baseline/v2_s0" \
  -o "$OUT_ROOT/vq" --images "$IMAGES" --depths 0,0.25,0.5,0.75,1
echo "== recon done"
