#!/bin/bash
# Fetch e007 outputs into ./agg/<model>/v2_e007_s<seed>/: the aggregate rows (token_idx = -1) and
# the manifest of every finished v2 protocol run. Runs without a manifest (still running, or
# killed) are skipped. Run from anywhere on the desktop.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
R=/fs/scratch/PAS2836/jacktaylor/vlviz_runs
agg() { ssh ascend-agent "awk -F, 'NR==1 {for (i=1;i<=NF;i++) if (\$i==\"token_idx\") c=i; print; next} \$c==-1' $1"; }
for run in $(ssh ascend-agent "cd $R && ls -d */baseline/v2_e007_s[0-9] 2>/dev/null"); do
  model=${run%%/*}; tag=${run##*/}
  ssh ascend-agent "test -f $R/$run/metrics.csv && test -f $R/$run/manifest.json" || { echo "skip $run (incomplete)"; continue; }
  mkdir -p "$here/agg/$model/$tag"
  agg "$R/$run/metrics.csv" > "$here/agg/$model/$tag/metrics_agg.csv"
  ssh ascend-agent "cat $R/$run/manifest.json" > "$here/agg/$model/$tag/manifest.json"
  echo "$model $tag $(wc -l < "$here/agg/$model/$tag/metrics_agg.csv") rows"
done
