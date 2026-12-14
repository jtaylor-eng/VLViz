#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=0:55:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# e004 symmetric detail-MLP control on Janus-Pro-7B SigLIP route:
# Tests whether fine-tuned SigLIP-384px discards within-cell detail even nonlinearly at vit.24 & llm.*.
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
SITES=${SITES:-vit.12,vit.24,llm.0,llm.8,llm.30}
OUT_JSON=${OUT_JSON:-$SCRATCH/vlviz_runs/janus_pro_7b_siglip/baseline/v2_detail_mlp_check.json}
cd "$TMPDIR"
df -h "$TMPDIR"
echo "== caching sites: $SITES (limit=${LIMIT:-none})"
"$VLVIZ" cache --adapter "$REPO/models/janus_pro/adapter.py:make" --arg route=siglip \
  --sites "$SITES" --out "$TMPDIR/cache" --split-seed 0 ${LIMIT:+--limit "$LIMIT"}
echo "== fitting detail ridge + 2048-unit GELU MLP"
"$PY" "$REPO/research/experiments/readouts-v2/detail_mlp_check.py" \
  --cache "$TMPDIR/cache/janus_pro_7b_siglip" \
  --out "$OUT_JSON" \
  --sites "$SITES"
