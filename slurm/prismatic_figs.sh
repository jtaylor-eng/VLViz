#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:15:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# Per-image figures (vlviz recon, vlviz tokenmap; test images 0 and 1) from the protocol's
# mid run of each Prismatic checkpoint. One job for several checkpoints, because the debug
# QOS runs two jobs per user. Output: vlviz_runs/encoder_prior_figs/<model name>/*.png
# usage, from the checkout root: sbatch -J ep_figs slurm/prismatic_figs.sh <model_id> [<model_id> ...]
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models/prismatic" || { echo "$REPO is not a VLViz checkout; cd to it before sbatch"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
echo "sha $(git -C "$REPO" rev-parse HEAD)  args $*"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
cd "$TMPDIR"
for id in "$@"; do
  name=prismatic_$(echo "${id%+7b}" | sed 's/[^a-z0-9]\+/_/g')  # same rule as adapter.make
  run=$SCRATCH/vlviz_runs/$name/baseline/p_mid
  test -f "$run/probes.pt" || { echo "skip $id: no $run/probes.pt"; continue; }
  for cmd in recon tokenmap; do
    "$REPO/models/prismatic/.venv/bin/vlviz" $cmd --adapter "$REPO/models/prismatic/adapter.py:make" \
      --arg model_id="$id" --run "$run" -o "$SCRATCH/vlviz_runs/encoder_prior_figs/$name"
  done
done
