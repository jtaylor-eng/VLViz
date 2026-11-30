#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=0:55:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# e003 detail-MLP control on Janus-Pro-7B VQ route:
# Tests (1) pre-quant vq.0 vs post-quant single-code vq.2 & llm.0 (nonlinear unpacking vs spatial context)
# and (2) llm.8 peak vs llm.30 final (whether late LLM layers erase or nonlinearly re-encode detail).
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
echo "sha $(git -C "$REPO" rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
VLVIZ=$REPO/models/janus_pro/.venv/bin/vlviz
PY=$REPO/models/janus_pro/.venv/bin/python
SITES=${SITES:-vq.0,vq.2,llm.0,llm.8,llm.30}
OUT_JSON=${OUT_JSON:-$SCRATCH/vlviz_runs/janus_pro_7b_vq/baseline/v2_detail_mlp_check.json}
cd "$TMPDIR"
df -h "$TMPDIR"
echo "== caching sites: $SITES (limit=${LIMIT:-none})"
"$VLVIZ" cache --adapter "$REPO/models/janus_pro/adapter.py:make" --arg route=vq \
  --sites "$SITES" --out "$TMPDIR/cache" --split-seed 0 ${LIMIT:+--limit "$LIMIT"}
echo "== fitting detail ridge + 2048-unit GELU MLP"
"$PY" "$REPO/research/experiments/readouts-v2/detail_mlp_check.py" \
  --cache "$TMPDIR/cache/janus_pro_7b_vq" \
  --out "$OUT_JSON" \
  --sites "$SITES"
