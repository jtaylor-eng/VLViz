#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=gpu-exp
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:30:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# e003 Track A1: Full Chameleon-7B 4-way causal VQ decomposition (8,192-code lookup + 32-layer self-only LLM).
# Submit from checkout root:
#   sbatch -J mr_e003_cham_vqdecomp research/experiments/mechanistic-replication/e003_chameleon_vq_decomp.sh
set -euo pipefail

SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/jacktaylor}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$SCRATCH/wt/vlviz/mechanistic-replication}}
test -d "$REPO/models/chameleon" || { echo "$REPO is not a VLViz checkout"; exit 1; }
if [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
fi

SHA=$(git -C "$REPO" rev-parse HEAD)
echo "sha $SHA  host $(hostname)  e003_chameleon_vq_decomp  limit=${LIMIT:-none}  dtype=${DTYPE:-float16}  fp32_from=${FP32_FROM:-12}"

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

PROBES=${PROBES:-$SCRATCH/vlviz_runs/chameleon_7b/baseline/sm_v2_s0/probes.pt}
REF_CSV=${REF_CSV:-$SCRATCH/vlviz_runs/chameleon_7b/baseline/sm_v2_s0/metrics.csv}
OUT=${OUT:-$SCRATCH/vlviz_runs/mechanistic_replication/e003_chameleon_vq_decomp.json}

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

"$PYTHON_BIN" "$REPO/research/experiments/mechanistic-replication/e003_chameleon_vq_decomp.py" \
  --adapter "$REPO/models/chameleon/adapter.py:make" \
  --v2-probes "$PROBES" \
  --ref-csv "$REF_CSV" \
  --dtype "${DTYPE:-float16}" \
  --fp32-from "${FP32_FROM:-12}" \
  --split-seed 0 \
  --out "$OUT" \
  "${EXTRA_ARGS[@]}" \
  "$@"

echo "== e003_chameleon_vq_decomp done in ${SECONDS}s =="
