#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models/internvl35_flash" || { echo "bad REPO=$REPO"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
echo "sha $(git -C "$REPO" rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
VLVIZ="$REPO/models/internvl35_flash/.venv/bin/vlviz"
PY="$REPO/models/internvl35_flash/.venv/bin/python"
ADAPTER="$REPO/models/internvl35_flash/adapter.py:make"
cd "$TMPDIR"

for mode in force_256 force_64 router; do
  echo "=== vlviz check mode=$mode ==="
  "$VLVIZ" check --adapter "$ADAPTER" --arg "mode=$mode"
done

echo "=== router verification on 50 COCO test images ==="
"$PY" "$REPO/research/experiments/token-compression/e001_check.py" \
  --adapter-file "$REPO/models/internvl35_flash/adapter.py" \
  --out "$SCRATCH/vlviz_runs/internvl35_8b_flash/e001_router_probe.json" \
  --limit 50
echo "=== e001_check PASSED ==="
