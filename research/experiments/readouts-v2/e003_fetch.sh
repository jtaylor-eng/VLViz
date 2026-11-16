#!/bin/bash
# Fetch the aggregate rows (token_idx = -1) and manifests of the rescored v1 runs (e003) into
# ./agg/<model>/<tag>/, plus the LLaVA base run's v1 aggregates. Run from anywhere on the desktop.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
R=/fs/scratch/PAS2836/jacktaylor/vlviz_runs
# the token_idx column is found from the header (the LLaVA base run predates the tag column)
agg() { ssh ascend-agent "awk -F, 'NR==1 {for (i=1;i<=NF;i++) if (\$i==\"token_idx\") c=i; print; next} \$c==-1' $1"; }
for run in $(ssh ascend-agent "cd $R && ls -d prismatic_*/baseline/v2_rs_p_* llava15_7b/baseline/v2_rs_ 2>/dev/null"); do
  model=${run%%/*}; tag=${run##*/}
  ssh ascend-agent "test -f $R/$run/metrics.csv" || { echo "skip $run (no metrics.csv)"; continue; }
  mkdir -p "$here/agg/$model/$tag"
  agg "$R/$run/metrics.csv" > "$here/agg/$model/$tag/metrics_agg.csv"
  ssh ascend-agent "cat $R/$run/manifest.json" > "$here/agg/$model/$tag/manifest.json"
  echo "$model $tag $(wc -l < "$here/agg/$model/$tag/metrics_agg.csv") rows"
done
if [ -d "$here/agg/llava15_7b" ]; then
  mkdir -p "$here/agg/llava15_7b/v1_base"
  agg "$R/llava15_7b/baseline/metrics.csv" > "$here/agg/llava15_7b/v1_base/metrics_agg.csv"
fi
