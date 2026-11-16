#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# readouts-v2 e005: cache a few sites of one Prismatic checkpoint on the node's local disk
# (`vlviz cache`, about 37 GB for 5 sites at 224 px, gone with the job), then fit the offline
# probes on it (research/experiments/readouts-v2/e005_fit.py: ridge, MLP, prior control,
# lstsq and L-BFGS logistic). Output: <model>/baseline/<tag>/{fit.json, cache_meta.json}.
# usage, from the checkout root: [LIMIT=300] sbatch -J rv2_e005_<m> slurm/cache_fit.sh <model_id> <sites> <tag> [e005_fit.py args]
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models/prismatic" || { echo "$REPO is not a VLViz checkout; cd to it before sbatch"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
ID=$1 SITES=$2 TAG=$3
shift 3
echo "sha $(git -C "$REPO" rev-parse HEAD)  model $ID  sites $SITES  tag $TAG  limit ${LIMIT:-none}  fit args $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
name=prismatic_$(echo "${ID%+7b}" | sed 's/[^a-z0-9]\+/_/g')  # same rule as adapter.make
CACHE=${CACHE:-$TMPDIR/cache}
OUT=$SCRATCH/vlviz_runs/$name/baseline/$TAG
VENV=$REPO/models/prismatic/.venv/bin
cd "$TMPDIR"
df -h "$TMPDIR" | tail -1
SECONDS=0
"$VENV/vlviz" cache --adapter "$REPO/models/prismatic/adapter.py:make" --arg "model_id=$ID" --sites "$SITES" --out "$CACHE" ${LIMIT:+--limit "$LIMIT"}
echo "== cache done in $SECONDS s: $(du -sh "$CACHE/$name" | cut -f1)"
mkdir -p "$OUT"
cp "$CACHE/$name/meta.json" "$OUT/cache_meta.json"
SECONDS=0
"$VENV/python" "$REPO/research/experiments/readouts-v2/e005_fit.py" --cache "$CACHE/$name" --out "$OUT/fit.json" "$@"
echo "== fit done in $SECONDS s"
