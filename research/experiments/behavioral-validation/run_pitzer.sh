#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=gpudebug-exp
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# Causal-behavioral validation runner on OSC Pitzer (V100-32GB via gpudebug-exp / gpu-exp).
# Usage from checkout root:
#   sbatch -J bv_<tag> [-p gpu-exp -t 3:00:00] \
#     research/experiments/behavioral-validation/run_pitzer.sh \
#     <model: qwen3vl|internvl35_flash|mono_internvl> <out_tag> <conditions_csv> [extra eval_behavioral.py args...]
set -euo pipefail

SCRATCH=/fs/scratch/PAS2836/jacktaylor
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout; cd to it before sbatch"; exit 1; }
test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }

MODEL=$1
OUT_TAG=$2
CONDITIONS=$3
shift 3

SHA=$(git -C "$REPO" rev-parse HEAD)
echo "sha $SHA  host $(hostname)  model $MODEL  tag $OUT_TAG  conditions $CONDITIONS  extra $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=$SCRATCH/hf
export VLVIZ_DATA=$SCRATCH/vlviz_data
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$REPO/research/experiments/behavioral-validation"
OUT_DIR="$SCRATCH/vlviz_runs/behavioral_validation/$OUT_TAG"
COCO_VQA_JSON="$SCRIPT_DIR/coco_vqa_s0.json"
DEFAULT_VENV_ROOT="$SCRATCH/wt/vlviz/behavioral-validation"
if [ -x "$REPO/models/$MODEL/.venv/bin/python" ]; then
  PYTHON="$REPO/models/$MODEL/.venv/bin/python"
elif [ -n "${VENV_ROOT:-}" ] && [ -x "$VENV_ROOT/models/$MODEL/.venv/bin/python" ]; then
  PYTHON="$VENV_ROOT/models/$MODEL/.venv/bin/python"
else
  PYTHON="$DEFAULT_VENV_ROOT/models/$MODEL/.venv/bin/python"
fi
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"

test -x "$PYTHON" || { echo "missing venv python: $PYTHON"; exit 1; }
test -f "$COCO_VQA_JSON" || { echo "missing COCO VQA json: $COCO_VQA_JSON"; exit 1; }

"$PYTHON" -c '
import torch
cc = torch.cuda.get_device_capability(0)
archs = torch.cuda.get_arch_list()
print(f"torch={torch.__version__} device={torch.cuda.get_device_name(0)} cc={cc} archs={archs}", flush=True)
tag = f"sm_{cc[0]}{cc[1]}"
assert any(tag in a for a in archs), f"torch {torch.__version__} lacks {tag} kernel support: {archs}"
'

WORKDIR=${TMPDIR:-/tmp}
cd "$WORKDIR"
SECONDS=0
"$PYTHON" "$SCRIPT_DIR/eval_behavioral.py" \
  --repo "$REPO" \
  --model "$MODEL" \
  --conditions "$CONDITIONS" \
  --data-root "$VLVIZ_DATA" \
  --coco-vqa-json "$COCO_VQA_JSON" \
  --out-dir "$OUT_DIR" \
  "$@"
echo "== DONE $MODEL $OUT_TAG in ${SECONDS}s =="
