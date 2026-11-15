#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# readouts-v2 e003: score the v1 probes again on the test split (`vlviz rescore`): the v1
# rows plus the within-image, oracle, dense mean/detail rows and the logit lens. Reads every
# v1 run of a model that kept probes.pt (Prismatic: baseline/p_*; LLaVA: the base run), writes
# <model>/baseline/v2_rs_<tag>. Several models per job, because the debug QOS runs two jobs per user.
# usage, from the checkout root: sbatch -J rv2_rs slurm/rescore_v1.sh <model_id | llava15> [...] [-- vlviz rescore args]
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models/prismatic" || { echo "$REPO is not a VLViz checkout; cd to it before sbatch"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
echo "sha $(git -C "$REPO" rev-parse HEAD)  args $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
IDS=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do IDS+=("$1"); shift; done
[ $# -gt 0 ] && shift
cd "$TMPDIR"
for id in "${IDS[@]}"; do
  if [ "$id" = llava15 ]; then
    model=llava15; args=(); runs=$SCRATCH/vlviz_runs/llava15_7b/baseline
  else
    model=prismatic; args=(--arg "model_id=$id")
    name=prismatic_$(echo "${id%+7b}" | sed 's/[^a-z0-9]\+/_/g')  # same rule as adapter.make
    runs=$(ls "$SCRATCH"/vlviz_runs/"$name"/baseline/p_*/probes.pt | xargs -n1 dirname | paste -sd,)
  fi
  test -n "$runs" || { echo "no v1 runs with probes for $id"; exit 1; }
  echo "== $id: $runs"
  SECONDS=0
  "$REPO/models/$model/.venv/bin/vlviz" rescore --adapter "$REPO/models/$model/adapter.py:make" "${args[@]}" \
    --runs "$runs" --out "$SCRATCH/vlviz_runs" --prefix v2_rs_ "$@"
  echo "== $id done in $SECONDS s"
done
