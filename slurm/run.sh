#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# usage: sbatch -J <name> [-p nextgen -t H:MM:SS] slurm/run.sh <model dir under models/> [vlviz run args]
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$SCRATCH/VLViz}}  # submit from the checkout root (one checkout per branch)
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout; cd to it before sbatch"; exit 1; }
MODEL=$1
shift
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
echo "sha $(git -C "$REPO" rev-parse HEAD)  model $MODEL  args $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
cd "$TMPDIR"
CMD=${CMD:-run}  # other subcommands: sbatch --export=ALL,CMD=recon ... slurm/run.sh <model> <args>
OUT=()
[ "$CMD" = run ] && OUT=(--out "$SCRATCH/vlviz_runs")
"$REPO/models/$MODEL/.venv/bin/vlviz" "$CMD" --adapter "$REPO/models/$MODEL/adapter.py:make" "${OUT[@]}" "$@"
