#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=2:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/logs/%x_%j.log
# Run two frozen-protocol v2 conditions sequentially in one <=2 h job (respecting max_jobs_in_flight=4).
# Usage: LENS_TAG=e002_tl sbatch -J q3vl_e003_m12 research/experiments/continual-injection/run_e003_pair.sh mean_ds1 mean_ds2 [vlviz run args...]
set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
TAG_PREFIX=${TAG_PREFIX:-e003}
COND1=$1
COND2=$2
shift 2
for COND in "$COND1" "$COND2"; do
  echo "=== [run_e003_pair] starting condition=$COND tag=${TAG_PREFIX}_${COND} ==="
  REPO="$REPO" bash "$REPO/slurm/protocol_v2.sh" qwen3vl "${TAG_PREFIX}_${COND}" 0 --condition "$COND" "$@"
done
