#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# readouts-v2 e006: per model, train tuned-lens translators on text (`vlviz textlens`: the LLM
# alone on the COCO captions of the train-split images), then score them at the image positions
# of the test split next to the v1 tuned lens and the logit lens (`vlviz rescore` of one v1 run:
# Prismatic baseline/p_mid, LLaVA the base run; the lens_logit and lens_text rows do not depend
# on which v1 run is read). Output: <model>/baseline/<tag>/{lens.pt, lens.json} and
# <model>/baseline/<tag>_rs_<v1 tag>/metrics.csv. Several models per job (debug QOS: two jobs per user).
# usage, from the checkout root: [LIMIT=300] sbatch -J rv2_e006 slurm/textlens.sh <tag> <model_id | llava15> [...] [-- vlviz textlens args]
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models/prismatic" || { echo "$REPO is not a VLViz checkout; cd to it before sbatch"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
TAG=$1
shift
echo "sha $(git -C "$REPO" rev-parse HEAD)  tag $TAG  limit ${LIMIT:-none}  args $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
SITES=llm.0,llm.4,llm.8,llm.12,llm.16,llm.20,llm.24,llm.28  # the LLM sites of the v1 runs below the final one
IDS=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do IDS+=("$1"); shift; done
[ $# -gt 0 ] && shift
cd "$TMPDIR"
for id in "${IDS[@]}"; do
  if [ "$id" = llava15 ]; then
    model=llava15; args=(); name=llava15_7b; run=$SCRATCH/vlviz_runs/$name/baseline
  else
    model=prismatic; args=(--arg "model_id=$id")
    name=prismatic_$(echo "${id%+7b}" | sed 's/[^a-z0-9]\+/_/g')  # same rule as adapter.make
    run=$SCRATCH/vlviz_runs/$name/baseline/p_mid
  fi
  test -f "$run/probes.pt" || { echo "no v1 run with probes at $run"; exit 1; }
  vlviz=$REPO/models/$model/.venv/bin/vlviz
  lens=$SCRATCH/vlviz_runs/$name/baseline/$TAG/lens.pt
  echo "== $id: textlens -> $lens"
  SECONDS=0
  "$vlviz" textlens --adapter "$REPO/models/$model/adapter.py:make" "${args[@]}" --sites "$SITES" --out "$lens" ${LIMIT:+--limit "$LIMIT"} "$@"
  echo "== $id textlens done in $SECONDS s"
  SECONDS=0
  "$vlviz" rescore --adapter "$REPO/models/$model/adapter.py:make" "${args[@]}" --runs "$run" --out "$SCRATCH/vlviz_runs" \
    --prefix "${TAG}_rs_" --lens-mode tuned,logit,text --text-lens "$lens" ${LIMIT:+--limit "$LIMIT"}
  echo "== $id rescore done in $SECONDS s"
done
