#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# Frozen protocol v2: one single-pass `vlviz run` per split seed for any VLViz adapter.
#   semantic: mask labels (background excluded), L-BFGS logistic regression (L2 in 1e-1..1e-4)
#   dense:    ridge (lambda in 1e-6..1.0), deterministic nominal patch size, R2 mean/detail split
#   lens:     logit lens + text-trained lens (<runs>/<adapter.name>/baseline/<LENS_TAG>/lens.pt)
#   sites:    --site-preset 14 (0/25/50/75/100% non-lens stage + 9 evenly spaced lens sites)
# Output: <runs>/<adapter.name>/<condition>/<tag>_s<seed>/{metrics.csv, manifest.json, probes.pt}.
# usage, from the checkout root:
#   [LIMIT=300] [PRESET=14] [LENS_TAG=v2_lens] [TEXT_LENS=/path/to/lens.pt] \
#     sbatch -J v2_<name> [-p nextgen -t 2:00:00] \
#     slurm/protocol_v2.sh <model dir under models/> <tag> <seeds, comma separated> [vlviz run args, e.g. --arg model_id=...]
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout; cd to it before sbatch"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
MODEL=$1
TAG=$2
SEEDS=${3//,/ }
shift 3
PRESET=${PRESET:-14}
LENS_TAG=${LENS_TAG:-v2_lens}
echo "sha $(git -C "$REPO" rev-parse HEAD)  model $MODEL  tag $TAG  seeds $SEEDS  preset $PRESET  lens ${TEXT_LENS:-$LENS_TAG}  limit ${LIMIT:-none}  args $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
LENS_ARGS=(--lens-mode logit,text --text-lens-tag "$LENS_TAG")
if [ -n "${TEXT_LENS:-}" ]; then
  LENS_ARGS=(--lens-mode logit,text --text-lens "$TEXT_LENS")
elif [ "$LENS_TAG" = none ]; then
  LENS_ARGS=(--lens-mode logit)
fi
cd "$TMPDIR"
for seed in $SEEDS; do
  echo "== $MODEL tag ${TAG}_s${seed} split seed $seed"
  SECONDS=0
  "$REPO/models/$MODEL/.venv/bin/vlviz" run \
    --adapter "$REPO/models/$MODEL/adapter.py:make" \
    --out "$SCRATCH/vlviz_runs" --tag "${TAG}_s${seed}" --split-seed "$seed" \
    --site-preset "$PRESET" --readouts semantic,dense,lens \
    --labels mask --background exclude --semantic-solver logistic --l2s 1e-1,1e-2,1e-3,1e-4 \
    "${LENS_ARGS[@]}" ${LIMIT:+--limit "$LIMIT"} "$@"
  echo "== $MODEL tag ${TAG}_s${seed} done in $SECONDS s"
done
