#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0:45:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout"; exit 1; }
if [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
fi
echo "sha $(git -C "$REPO" rev-parse HEAD)  e006_subspace  limit=${LIMIT:-none}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=${VLVIZ_DATA:-$SCRATCH/vlviz_data} PYTHONUNBUFFERED=1
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "$REPO/models/internvl35_flash/.venv/bin/python" ]; then
    PYTHON_BIN="$REPO/models/internvl35_flash/.venv/bin/python"
  else
    PYTHON_BIN="$SCRATCH/wt/vlviz/token-compression/models/internvl35_flash/.venv/bin/python"
  fi
fi
RUNS_ROOT=${RUNS_ROOT:-$SCRATCH/vlviz_runs/internvl35_8b_flash}
ROUTE_LOG=${ROUTE_LOG:-$RUNS_ROOT/router/v2_router_s0/route_log.jsonl}
OUT=${OUT:-$RUNS_ROOT/e006_subspace.json}
cd "${TMPDIR:-/tmp}"
SECONDS=0
"$PYTHON_BIN" "$REPO/research/experiments/token-compression/e006_subspace.py" \
  --adapter "$REPO/models/internvl35_flash/adapter.py:make" \
  --runs-root "$RUNS_ROOT" \
  --route-log "$ROUTE_LOG" \
  --verify-csv-dir "$RUNS_ROOT" \
  --out "$OUT" \
  --split-seed 0 --patch 14 ${LIMIT:+--limit "$LIMIT"} "$@"
echo "== e006_subspace done in $SECONDS s"
