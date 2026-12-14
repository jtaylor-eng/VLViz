#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/scratch/PAS2836/jacktaylor/vlviz_runs/atlas_s0/logs/%x_%j.log
set -euo pipefail

SCRATCH=/fs/scratch/PAS2836/jacktaylor
ATLAS_DIR=$SCRATCH/vlviz_runs/atlas_s0
SCRIPT=$ATLAS_DIR/rescore_atlas.py
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLVIZ_DATA=$SCRATCH/vlviz_data
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "Host: $(hostname)  JobID: ${SLURM_JOB_ID:-local}  Batch: ${1:-none}"

# Each entry: "id|worktree|model_dir|run_rel|extra_args"
run_one() {
  local id="$1"
  local wt="$2"
  local mdir="$3"
  local run_rel="$4"
  local extra="${5:-}"
  local out_json="$ATLAS_DIR/models/${id}.json"
  if [ -n "${LIMIT:-}" ]; then
    out_json="$ATLAS_DIR/smoke/${id}_lim${LIMIT}.json"
  fi
  echo "=== START $id (wt=$wt model=$mdir run=$run_rel extra='$extra' limit=${LIMIT:-none}) ==="
  SECONDS=0
  cd "$TMPDIR"
  # shellcheck disable=SC2086
  "$wt/models/$mdir/.venv/bin/python" "$SCRIPT" \
    --adapter "$wt/models/$mdir/adapter.py:make" \
    --run "$SCRATCH/vlviz_runs/$run_rel" \
    --out "$out_json" \
    ${LIMIT:+--limit "$LIMIT"} \
    $extra
  echo "=== DONE $id in ${SECONDS}s ==="
}

VMAIN=$SCRATCH/VLViz
W=$SCRATCH/wt/vlviz

case "${1:-}" in
  smoke)
    LIMIT=${LIMIT:-20}
    run_one llava15_7b "$VMAIN" llava15 "llava15_7b/baseline/v2_e007_s0" ""
    ;;
  b1_pris1)
    run_one prismatic_clip_224px   "$VMAIN" prismatic "prismatic_clip_224px/baseline/v2_e007_s0"   "--arg model_id=clip-224px+7b"
    run_one prismatic_siglip_224px "$VMAIN" prismatic "prismatic_siglip_224px/baseline/v2_e007_s0" "--arg model_id=siglip-224px+7b"
    run_one prismatic_dinov2_224px "$VMAIN" prismatic "prismatic_dinov2_224px/baseline/v2_e007_s0" "--arg model_id=dinov2-224px+7b"
    run_one prismatic_in1k_224px   "$VMAIN" prismatic "prismatic_in1k_224px/baseline/v2_e007_s0"   "--arg model_id=in1k-224px+7b"
    ;;
  b2_pris2_llava)
    run_one prismatic_one_stage         "$VMAIN" prismatic "prismatic_one_stage/baseline/v2_e007_s0"         "--arg model_id=one-stage+7b"
    run_one prismatic_full_ft_one_stage "$VMAIN" prismatic "prismatic_full_ft_one_stage/baseline/v2_e007_s0" "--arg model_id=full-ft-one-stage+7b"
    run_one llava15_7b                  "$VMAIN" llava15   "llava15_7b/baseline/v2_e007_s0"                  ""
    ;;
  b3_ii)
    run_one mini_internvl_2b "$W/input-integration" mini_internvl "mini_internvl_2b/baseline/v2_s0" ""
    run_one mono_internvl_2b "$W/input-integration" mono_internvl "mono_internvl_2b/baseline/v2_s0" ""
    run_one qwen3vl_2b       "$W/input-integration" qwen3vl       "qwen3vl_2b/baseline/ii_v2_s0"    "--arg model_id=Qwen/Qwen3-VL-2B-Instruct"
    run_one neo2b            "$W/input-integration" neo2b         "neo2b/baseline/ii_v2_s0"         ""
    ;;
  b4_oo)
    run_one qwen3vl_8b    "$W/output-objective" qwen3vl    "qwen3vl_8b/baseline/oo_v2_s0"    ""
    run_one hidream_o1_8b "$W/output-objective" hidream_o1 "hidream_o1_8b/baseline/oo_v2_s0" ""
    ;;
  b5_janus)
    run_one janus_pro_7b_siglip "$W/token-representation" janus_pro "janus_pro_7b_siglip/baseline/v2_s0" "--arg route=siglip"
    run_one janus_pro_7b_vq     "$W/token-representation" janus_pro "janus_pro_7b_vq/baseline/v2_s0"     "--arg route=vq"
    ;;
  b6_ivl35)
    run_one internvl35_8b_f256   "$W/token-compression" internvl35_flash "internvl35_8b_flash/force_256/v2_f256_s0" "--arg mode=router"
    run_one internvl35_8b_f64    "$W/token-compression" internvl35_flash "internvl35_8b_flash/force_64/v2_f64_s0"   "--arg mode=router"
    run_one internvl35_8b_router "$W/token-compression" internvl35_flash "internvl35_8b_flash/router/v2_router_s0"  "--arg mode=router"
    ;;
  b7_cham)
    run_one chameleon_7b "$W/sequence-mixing" chameleon "chameleon_7b/baseline/sm_v2_s0" ""
    ;;
  *)
    echo "Unknown batch: ${1:-}" >&2
    exit 2
    ;;
esac
