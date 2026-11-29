#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# Train text-only tuned-lens translators (`vlviz textlens`) for any VLViz adapter.
# Uses captions_train2017.json by default (disjoint from COCO val2017 across all split seeds).
# Output: <runs>/<adapter.name>/baseline/<tag>/{lens.pt, lens.json}.
# usage, from the checkout root:
#   [LIMIT=300] [PRESET=14] [WD=1e-2] sbatch -J tl_<name> [-p nextgen -t 2:00:00] \
#     slurm/textlens.sh <model dir under models/> <tag> [vlviz textlens args, e.g. --arg model_id=...]
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout; cd to it before sbatch"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
MODEL=$1
TAG=$2
shift 2
PRESET=${PRESET:-14}
WD=${WD:-1e-2}
echo "sha $(git -C "$REPO" rev-parse HEAD)  model $MODEL  tag $TAG  preset $PRESET  wd $WD  limit ${LIMIT:-none}  args $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
cd "$TMPDIR"
SECONDS=0
"$REPO/models/$MODEL/.venv/bin/vlviz" textlens \
  --adapter "$REPO/models/$MODEL/adapter.py:make" \
  --out-dir "$SCRATCH/vlviz_runs" --tag "$TAG" \
  --site-preset "$PRESET" --lrs 1e-4,3e-4,1e-3,3e-3 --wd "$WD" \
  ${LIMIT:+--limit "$LIMIT"} "$@"
echo "== textlens $MODEL ($TAG) done in $SECONDS s"
