#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=gpu-exp
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1:30:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# e002: Full 1,000-image activation canonicalization audit across all 9 LLM sites on Pitzer V100-32GB.
# Submit from the checkout root:
#   sbatch -J cc_e002_audit research/experiments/compression-canonicalization/e002_canonicalize_audit.sh
set -euo pipefail

SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$SCRATCH/wt/vlviz/compression-canonicalization}}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout"; exit 1; }
if [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
fi

SHA=$(git -C "$REPO" rev-parse HEAD)
echo "sha $SHA  host $(hostname)  e002_canonicalize_audit  limit=${LIMIT:-all}  dtype=${DTYPE:-float16}"

if [ "${MOCK:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
  if [ "$GPU_MEM_MIB" -lt 30000 ]; then
    echo "ERROR: GPU has only ${GPU_MEM_MIB} MiB (<30000 MiB); refusing to run InternVL3.5-8B-Flash on 16GB V100!" >&2
    exit 3
  fi
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=${HF_HOME:-$SCRATCH/hf}
export VLVIZ_DATA=${VLVIZ_DATA:-$SCRATCH/vlviz_data}
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN=${PYTHON_BIN:-$SCRATCH/venvs/vlviz_pitzer_v100/bin/python}
test -x "$PYTHON_BIN" || { echo "missing python: $PYTHON_BIN"; exit 1; }

RUNS_ROOT=${RUNS_ROOT:-$SCRATCH/vlviz_runs/internvl35_8b_flash}
OUT=${OUT:-$SCRATCH/vlviz_runs/compression_canonicalization/e002_canonicalize_audit.json}
REF_JSON="$REPO/research/experiments/token-compression/e006_subspace.json"

WORKDIR=${TMPDIR:-/tmp}
cd "$WORKDIR"
SECONDS=0

EXTRA_ARGS=()
if [ "${MOCK:-0}" = "1" ]; then
  EXTRA_ARGS+=(--mock --n-boot "${N_BOOT:-100}" --n-jack-blocks "${N_JACK:-5}")
else
  EXTRA_ARGS+=(--runs-root "$RUNS_ROOT" --n-boot "${N_BOOT:-1000}" --n-jack-blocks "${N_JACK:-20}")
fi
if [ -n "${LIMIT:-}" ]; then
  EXTRA_ARGS+=(--limit "$LIMIT")
fi

"$PYTHON_BIN" "$REPO/research/experiments/compression-canonicalization/canonicalize_audit.py" \
  --adapter "$REPO/models/internvl35_flash/adapter.py:make" \
  --dtype "${DTYPE:-float16}" \
  --ref-json "$REF_JSON" \
  --out "$OUT" \
  --split-seed 0 \
  --patch 14 \
  "${EXTRA_ARGS[@]}" \
  "$@"

echo "== e002_canonicalize_audit done in ${SECONDS}s =="
