#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# readouts-v2 protocol (e007): one `vlviz run` per (model, split seed), a single pass over train.
#   semantic: mask labels (background excluded), multinomial logistic regression by L-BFGS on the
#             labelled train tokens, L2 in {1e-1, 1e-2, 1e-3, 1e-4} chosen per site on val;
#             rows include the within-image score and the label-only oracles
#   dense:    ridge (lambda on val), R2 split into patch-mean and within-cell detail
#   lens:     logit lens and the text-trained lens of `vlviz textlens`
#             (<model>/baseline/<LENS_TAG>/lens.pt, trained on split seed 0's train captions)
#   sites:    the 14-site subset of the v1 protocol (Prismatic: read from the v1 p_mid manifest)
# Output: <runs>/<model>/baseline/<tag>_s<seed>/{metrics.csv, manifest.json, probes.pt}.
# No --resume (the run is one pass). Host memory: the labelled train tokens of all sites,
# about 14 GB at 256 image tokens and 32 GB at 576.
# usage, from the checkout root:
#   [LIMIT=300] [LENS_TAG=v2_e006] sbatch -J rv2_e007 [-p nextgen -t 2:00:00] slurm/protocol_v2.sh <tag> <seeds, comma separated> <model_id | llava15> [...] [-- vlviz run args]
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models/prismatic" || { echo "$REPO is not a VLViz checkout; cd to it before sbatch"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
TAG=$1
SEEDS=${2//,/ }
shift 2
LENS_TAG=${LENS_TAG:-v2_e006}
echo "sha $(git -C "$REPO" rev-parse HEAD)  tag $TAG  seeds $SEEDS  lens $LENS_TAG  limit ${LIMIT:-none}  args $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
IDS=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do IDS+=("$1"); shift; done
[ $# -gt 0 ] && shift
name_of() { if [ "$1" = llava15 ]; then echo llava15_7b; else echo "prismatic_$(echo "${1%+7b}" | sed 's/[^a-z0-9]\+/_/g')"; fi; }  # same rule as adapter.make
for id in "${IDS[@]}"; do  # fail in the first seconds, not after the first model
  name=$(name_of "$id")
  test -f "$SCRATCH/vlviz_runs/$name/baseline/$LENS_TAG/lens.pt" || { echo "no text lens for $id ($LENS_TAG)"; exit 1; }
  [ "$id" = llava15 ] || test -f "$SCRATCH/vlviz_runs/$name/baseline/p_mid/manifest.json" || { echo "no v1 p_mid manifest for $id"; exit 1; }
done
cd "$TMPDIR"
for id in "${IDS[@]}"; do
  name=$(name_of "$id")
  if [ "$id" = llava15 ]; then
    model=llava15; args=(); sites=vit.0,vit.6,vit.12,vit.17,vit.23,llm.0,llm.4,llm.8,llm.12,llm.16,llm.20,llm.24,llm.28,llm.32
  else
    model=prismatic; args=(--arg "model_id=$id")
    sites=$("$REPO/models/prismatic/.venv/bin/python" -c "import json, sys; print(','.join(json.load(open(sys.argv[1]))['sites']))" "$SCRATCH/vlviz_runs/$name/baseline/p_mid/manifest.json")
  fi
  for seed in $SEEDS; do
    echo "== $id split seed $seed: sites $sites"
    SECONDS=0
    "$REPO/models/$model/.venv/bin/vlviz" run --adapter "$REPO/models/$model/adapter.py:make" "${args[@]}" --out "$SCRATCH/vlviz_runs" \
      --tag "${TAG}_s${seed}" --split-seed "$seed" --sites "$sites" --readouts semantic,dense,lens \
      --labels mask --background exclude --semantic-solver logistic --l2s 1e-1,1e-2,1e-3,1e-4 \
      --lens-mode logit,text --text-lens "$SCRATCH/vlviz_runs/$name/baseline/$LENS_TAG/lens.pt" ${LIMIT:+--limit "$LIMIT"} "$@"
    echo "== $id split seed $seed done in $SECONDS s"
  done
done
