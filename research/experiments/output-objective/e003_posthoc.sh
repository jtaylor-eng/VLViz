#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# Post-hoc diagnostics on e002 oo_v2_s0 runs:
#   hidream_o1: (1) cross-lens rescore with Qwen unembed + Qwen oo_v2_tl,
#               (2) cross-lens rescore with native unembed + Qwen oo_v2_tl,
#               (3) vlviz recon (images 0,1 at depths 0,0.5,0.75,0.89,1),
#               (4) logit-entropy & NLL diagnostic (text vs image).
#   qwen3vl:    (1) vlviz recon (images 0,1 at depths 0,0.5,0.75,0.89,1),
#               (2) logit-entropy & NLL diagnostic (text vs image).
# usage: [LIMIT=2] sbatch -J oo_e003_posthoc_<model> research/experiments/output-objective/e003_posthoc.sh <hidream_o1|qwen3vl>
set -euo pipefail
SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/jacktaylor}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
test -d "$REPO/models" || { echo "$REPO is not a VLViz checkout"; exit 1; }
if [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  test -z "$(git -C "$REPO" status --porcelain)" || { echo "dirty tree in $REPO"; exit 1; }
fi
MODEL=$1
RUNS=${RUNS:-$SCRATCH/vlviz_runs}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export VLVIZ_DATA=${VLVIZ_DATA:-$SCRATCH/vlviz_data}
export PYTHONUNBUFFERED=1

echo "sha $(git -C "$REPO" rev-parse HEAD)  model $MODEL  limit ${LIMIT:-none}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

VLVIZ="$REPO/models/$MODEL/.venv/bin/vlviz"
PY="$REPO/models/$MODEL/.venv/bin/python"
ADAPTER="$REPO/models/$MODEL/adapter.py:make"
DIAG="$REPO/research/experiments/output-objective/e003_logit_diag.py"

cd "${TMPDIR:-/tmp}"

if [ "$MODEL" = "hidream_o1" ]; then
  HD_RUN="$RUNS/hidream_o1_8b/baseline/oo_v2_s0"
  QWEN_LENS="$RUNS/qwen3vl_8b/baseline/oo_v2_tl/lens.pt"
  echo "== [1/4] rescore hidream_o1 (unembed_from=qwen + qwen oo_v2_tl)"
  SECONDS=0
  "$VLVIZ" rescore --adapter "$ADAPTER" --arg unembed_from=qwen \
    --runs "$HD_RUN" --out "$RUNS" --prefix qwenlens_ \
    --lens-mode logit,text --text-lens "$QWEN_LENS" ${LIMIT:+--limit "$LIMIT"}
  echo "== [1/4] done in $SECONDS s"

  echo "== [2/4] rescore hidream_o1 (native unembed + qwen oo_v2_tl)"
  SECONDS=0
  "$VLVIZ" rescore --adapter "$ADAPTER" \
    --runs "$HD_RUN" --out "$RUNS" --prefix qwenlens_ \
    --lens-mode logit,text --text-lens "$QWEN_LENS" ${LIMIT:+--limit "$LIMIT"}
  echo "== [2/4] done in $SECONDS s"

  echo "== [3/4] recon hidream_o1 oo_v2_s0"
  SECONDS=0
  "$VLVIZ" recon --adapter "$ADAPTER" --run "$HD_RUN" \
    -o "$HD_RUN/recon" --images 0,1 --depths 0,0.5,0.75,0.89,1
  echo "== [3/4] done in $SECONDS s"

  echo "== [4/4] logit_diag hidream_o1"
  SECONDS=0
  "$PY" "$DIAG" --adapter "$ADAPTER" --out "$HD_RUN/logit_diag.json" --n-images 20 --n-captions 50
  echo "== [4/4] done in $SECONDS s"

elif [ "$MODEL" = "qwen3vl" ]; then
  QWEN_RUN="$RUNS/qwen3vl_8b/baseline/oo_v2_s0"
  echo "== [1/2] recon qwen3vl oo_v2_s0"
  SECONDS=0
  "$VLVIZ" recon --adapter "$ADAPTER" --run "$QWEN_RUN" \
    -o "$QWEN_RUN/recon" --images 0,1 --depths 0,0.5,0.75,0.89,1
  echo "== [1/2] done in $SECONDS s"

  echo "== [2/2] logit_diag qwen3vl"
  SECONDS=0
  "$PY" "$DIAG" --adapter "$ADAPTER" --out "$QWEN_RUN/logit_diag.json" --n-images 20 --n-captions 50
  echo "== [2/2] done in $SECONDS s"
else
  echo "unknown model: $MODEL" >&2
  exit 2
fi
