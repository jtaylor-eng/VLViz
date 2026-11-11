#!/bin/bash
# The frozen probe protocol for one (model, condition): three runs that cover the
# learning-rate grids, to be merged per site on val with `vlviz select`.
#   8 epochs, cosine decay, val scored after epochs 4 and 8 (best checkpoint kept per site),
#   semantic LR {1e-3, 3e-3, 1e-2}, lens LR {1e-4, 3e-4, 1e-3}, no weight decay,
#   shuffled-label control on, dense (ridge, LR-free) in the middle run only.
# usage, from the checkout root on the login node:
#   SBATCH_OPTS="-p nextgen -t 2:00:00" slurm/protocol.sh <model dir> <tag prefix> [vlviz run args]
# e.g. slurm/protocol.sh prismatic p --arg model_id=siglip-224px+7b --sites vit.0,vit.12,llm.0,llm.32
# Prints the three job ids. Tags are <prefix>_lo, <prefix>_mid, <prefix>_hi.
set -euo pipefail
MODEL=$1
PREFIX=$2
shift 2
COMMON="--epochs 8 --decay --val-at 4 --control --resume"
run() { # name, readouts, lr_probe, lr_lens, rest
  local name=$1 readouts=$2 lrp=$3 lrl=$4
  shift 4
  sbatch --parsable -J "${MODEL}_${PREFIX}_${name}" ${SBATCH_OPTS:-} slurm/run.sh "$MODEL" $COMMON \
    --readouts "$readouts" --lr-probe "$lrp" --lr-lens "$lrl" --tag "${PREFIX}_${name}" "$@"
}
run lo semantic,lens 1e-3 1e-4 "$@"
run mid semantic,dense,lens 3e-3 3e-4 "$@"
run hi semantic,lens 1e-2 1e-3 "$@"
