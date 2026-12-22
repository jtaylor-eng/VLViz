#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=gpu-exp
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=2:30:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# e005 Track B1+B2: Qwen3-VL-2B full ~987-pair DeepStack resample-patching replication + B2 recovery dissection.
# Submit from checkout root:
#   sbatch -J mr_e005_qwen3_2b research/experiments/mechanistic-replication/e005_qwen3_2b_full.sh
set -euo pipefail

SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/jacktaylor}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$SCRATCH/wt/vlviz/mechanistic-replication}}
test -d "$REPO/models/qwen3vl" || { echo "$REPO is not a VLViz checkout"; exit 1; }
if [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
fi

SHA=$(git -C "$REPO" rev-parse HEAD)
echo "sha $SHA  host $(hostname)  e005_qwen3_2b_full  limit=${LIMIT:-none}  dtype=${DTYPE:-float16}"

if [ "${MOCK:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
  if [ "$GPU_MEM_MIB" -lt 30000 ]; then
    echo "ERROR: GPU has only ${GPU_MEM_MIB} MiB (<30000 MiB); expected V100-32GB on gpu-exp!" >&2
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

BASE_PROBES=${BASE_PROBES:-$SCRATCH/vlviz_runs/qwen3vl_2b/baseline/ii_v2_s0/probes.pt}
OUT_DIR=${OUT_DIR:-$SCRATCH/vlviz_runs/mechanistic_replication/e005_qwen3_2b_full}

WORKDIR=${TMPDIR:-/tmp}
cd "$WORKDIR"
SECONDS=0

EXTRA_ARGS=()
if [ "${MOCK:-0}" = "1" ]; then
  EXTRA_ARGS+=(--mock)
fi
if [ -n "${LIMIT:-}" ]; then
  EXTRA_ARGS+=(--limit "$LIMIT")
fi

"$PYTHON_BIN" "$REPO/research/experiments/mechanistic-replication/e005_qwen3_2b_full.py" \
  --adapter "$REPO/models/qwen3vl/adapter.py:make" \
  --base-probes "$BASE_PROBES" \
  --dtype "${DTYPE:-float16}" \
  --split-seed 0 \
  --out-dir "$OUT_DIR" \
  "${EXTRA_ARGS[@]}" \
  "$@"

echo "== e005_qwen3_2b_full done in ${SECONDS}s =="
