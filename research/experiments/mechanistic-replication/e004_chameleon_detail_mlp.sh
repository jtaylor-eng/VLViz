#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=gpu-exp
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2:45:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# e004 Track A2: Full Chameleon-7B 2048-GELU MLP nonlinear detail control across vq.0, vq_quant, llm.0, 8, 16, 32.
# Submit from checkout root:
#   sbatch -J mr_e004_cham_mlp research/experiments/mechanistic-replication/e004_chameleon_detail_mlp.sh
set -euo pipefail

SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/jacktaylor}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$SCRATCH/wt/vlviz/mechanistic-replication}}
test -d "$REPO/models/chameleon" || { echo "$REPO is not a VLViz checkout"; exit 1; }
if [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
fi

SHA=$(git -C "$REPO" rev-parse HEAD)
echo "sha $SHA  host $(hostname)  e004_chameleon_detail_mlp  limit=${LIMIT:-none}  dtype=${DTYPE:-float16}  fp32_from=${FP32_FROM:-12}"

if [ "${MOCK:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
  if [ "$GPU_MEM_MIB" -lt 30000 ]; then
    echo "ERROR: GPU has only ${GPU_MEM_MIB} MiB (<30000 MiB); refusing to run Chameleon-7B on 16GB V100!" >&2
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

REF_CSV=${REF_CSV:-$SCRATCH/vlviz_runs/chameleon_7b/baseline/sm_v2_s0/metrics.csv}
OUT=${OUT:-$SCRATCH/vlviz_runs/mechanistic_replication/e004_chameleon_detail_mlp.json}

# Choose cache directory with >= 220 GB free (prefer $TMPDIR NVMe, fall back to scratch temp dir with cleanup)
WORKDIR=${TMPDIR:-/tmp}
if [ "${MOCK:-0}" = "1" ]; then
  CACHE_DIR="${CACHE_DIR:-$WORKDIR/cham_mlp_mock_$$}"
  CLEAN_CACHE=1
else
  AVAIL_GB=$(df -BG "$WORKDIR" | awk 'NR==2 {gsub("G","",$4); print $4}')
  echo "TMPDIR ($WORKDIR) available: ${AVAIL_GB} GB"
  if [ "${AVAIL_GB:-0}" -ge 220 ]; then
    CACHE_DIR="${CACHE_DIR:-$WORKDIR/cham_mlp_cache_${SLURM_JOB_ID:-$$}}"
    CLEAN_CACHE=1
  else
    CACHE_DIR="${CACHE_DIR:-$SCRATCH/tmp_cham_mlp_${SLURM_JOB_ID:-$$}}"
    CLEAN_CACHE=1
  fi
fi
cleanup() {
  if [ "${CLEAN_CACHE:-0}" = "1" ] && [ -n "${CACHE_DIR:-}" ] && [ -d "$CACHE_DIR" ]; then
    rm -rf "$CACHE_DIR"
  fi
}
trap cleanup EXIT
echo "using CACHE_DIR=$CACHE_DIR"

cd "$WORKDIR"
SECONDS=0

EXTRA_ARGS=()
if [ "${MOCK:-0}" = "1" ]; then
  EXTRA_ARGS+=(--mock)
fi
if [ -n "${LIMIT:-}" ]; then
  EXTRA_ARGS+=(--limit "$LIMIT")
fi

"$PYTHON_BIN" "$REPO/research/experiments/mechanistic-replication/e004_chameleon_detail_mlp.py" \
  --adapter "$REPO/models/chameleon/adapter.py:make" \
  --cache-dir "$CACHE_DIR" \
  --ref-csv "$REF_CSV" \
  --dtype "${DTYPE:-float16}" \
  --fp32-from "${FP32_FROM:-12}" \
  --split-seed 0 \
  --out "$OUT" \
  "${EXTRA_ARGS[@]}" \
  "$@"

echo "== e004_chameleon_detail_mlp done in ${SECONDS}s =="
