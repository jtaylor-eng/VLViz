#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=gpudebug-exp
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0:45:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# e002 Track B: Qwen3-VL-2B & Qwen3-VL-8B fp16 parity, resample-patch (out-of-place deepstack fix), and B2 hook smoke on Pitzer V100-32GB.
# Submit from checkout root:
#   sbatch -J mr_e002_qwen3 research/experiments/mechanistic-replication/e002_qwen3vl_smoke.sh
set -euo pipefail

SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/jacktaylor}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$SCRATCH/wt/vlviz/mechanistic-replication}}
test -d "$REPO/models/qwen3vl" || { echo "$REPO is not a VLViz checkout"; exit 1; }
if [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
fi

SHA=$(git -C "$REPO" rev-parse HEAD)
echo "sha $SHA  host $(hostname)  e002_qwen3vl_smoke  limit=${LIMIT:-50}  dtype=${DTYPE:-float16}"

if [ "${MOCK:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
  if [ "$GPU_MEM_MIB" -lt 30000 ]; then
    echo "ERROR: GPU has only ${GPU_MEM_MIB} MiB (<30000 MiB); refusing to run Qwen3-VL-8B on 16GB V100!" >&2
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

PROBES_2B=${PROBES_2B:-$SCRATCH/vlviz_runs/qwen3vl_2b/baseline/ii_v2_s0/probes.pt}
REF_CSV_2B=${REF_CSV_2B:-$SCRATCH/vlviz_runs/qwen3vl_2b/baseline/ii_v2_s0/metrics.csv}
PROBES_8B=${PROBES_8B:-$SCRATCH/vlviz_runs/qwen3vl_8b/baseline/e002_base_s0/probes.pt}
MEANS_8B=${MEANS_8B:-$SCRATCH/vlviz_runs/qwen3vl_8b/baseline/e002_means_s0/ds_means.pt}
REF_CSV_8B=${REF_CSV_8B:-$SCRATCH/vlviz_runs/qwen3vl_8b/baseline/e002_base_s0/metrics.csv}
REF_RP_8B=${REF_RP_8B:-$SCRATCH/vlviz_runs/qwen3vl_8b/resample_patch/e004_resample_s0/metrics.csv}
OUT_DIR=${OUT_DIR:-$SCRATCH/vlviz_runs/mechanistic_replication/e002_qwen3vl_smoke}

WORKDIR=${TMPDIR:-/tmp}
cd "$WORKDIR"
SECONDS=0

EXTRA_ARGS=()
if [ "${MOCK:-0}" = "1" ]; then
  EXTRA_ARGS+=(--mock)
fi

"$PYTHON_BIN" "$REPO/research/experiments/mechanistic-replication/e002_qwen3vl_smoke.py" \
  --adapter "$REPO/models/qwen3vl/adapter.py:make" \
  --resample-mod "$REPO/research/experiments/continual-injection/resample_patch.py" \
  --probes-2b "$PROBES_2B" \
  --ref-csv-2b "$REF_CSV_2B" \
  --probes-8b "$PROBES_8B" \
  --means-8b "$MEANS_8B" \
  --ref-csv-8b "$REF_CSV_8B" \
  --ref-resample-8b "$REF_RP_8B" \
  --dtype "${DTYPE:-float16}" \
  --split-seed 0 \
  --limit "${LIMIT:-50}" \
  --out-dir "$OUT_DIR" \
  "${EXTRA_ARGS[@]}" \
  "$@"

echo "== e002_qwen3vl_smoke done in ${SECONDS}s =="
