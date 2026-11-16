#!/bin/bash
# Fetch e008 outputs into ./agg/<model>/v2_e008_s0/ (aggregate rows, manifest, per-L2 fit record)
# and the per-L2 fit record of the matching e007 seed-0 run into ./agg/<model>/v2_e007_s0/fit.json.
# Runs without a manifest are skipped. Run from anywhere on the desktop.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
R=/fs/scratch/PAS2836/jacktaylor/vlviz_runs
PY=/fs/scratch/PAS2836/jacktaylor/wt/vlviz_prismatic_preemptive/readouts-v2/models/llava15/.venv/bin/python
agg() { ssh ascend-agent "awk -F, 'NR==1 {for (i=1;i<=NF;i++) if (\$i==\"token_idx\") c=i; print; next} \$c==-1' $1"; }
for model in llava15_7b prismatic_full_ft_one_stage; do
  run=$model/baseline/v2_e008_s0
  ssh ascend-agent "test -f $R/$run/metrics.csv && test -f $R/$run/manifest.json" || { echo "skip $run (incomplete)"; continue; }
  mkdir -p "$here/agg/$model/v2_e008_s0"
  agg "$R/$run/metrics.csv" > "$here/agg/$model/v2_e008_s0/metrics_agg.csv"
  ssh ascend-agent "cat $R/$run/manifest.json" > "$here/agg/$model/v2_e008_s0/manifest.json"
  ssh ascend-agent "$PY - $R/$run" < "$here/e008_fitinfo.py" > "$here/agg/$model/v2_e008_s0/fit.json"
  ssh ascend-agent "$PY - $R/$model/baseline/v2_e007_s0" < "$here/e008_fitinfo.py" > "$here/agg/$model/v2_e007_s0/fit.json"
  echo "$model $(wc -l < "$here/agg/$model/v2_e008_s0/metrics_agg.csv") rows"
done
