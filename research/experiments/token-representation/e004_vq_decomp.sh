#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0:45:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# e004 mechanistic decomposition of Janus-Pro-7B VQ's llm.0 -> llm.8 dense rebound:
# exact 16,384-code lookup E[Y|c_i] vs LLM self-only attention (zero image-to-image mixing)
# vs LlamaGen native vq.decode ceiling (all on exact split_seed=0, patch=9).
set -euo pipefail
SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
echo "sha $(git -C "$REPO" rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLVIZ_DATA=$SCRATCH/vlviz_data PYTHONUNBUFFERED=1
PY=$REPO/models/janus_pro/.venv/bin/python
SITES=${SITES:-llm.0,llm.4,llm.8,llm.30}
OUT_JSON=${OUT_JSON:-$SCRATCH/vlviz_runs/janus_pro_7b_vq/baseline/v2_vq_decomp.json}
V2_PROBES=${V2_PROBES:-$SCRATCH/vlviz_runs/janus_pro_7b_vq/baseline/v2_s0/probes.pt}
cd "$TMPDIR"
"$PY" "$REPO/research/experiments/token-representation/vq_decomp.py" \
  --adapter "$REPO/models/janus_pro/adapter.py:make" \
  --sites "$SITES" \
  --split-seed 0 \
  --v2-probes "$V2_PROBES" \
  --out "$OUT_JSON" \
  ${LIMIT:+--limit "$LIMIT"}
