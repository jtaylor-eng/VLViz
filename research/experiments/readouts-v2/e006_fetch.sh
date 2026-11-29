#!/bin/bash
# Fetch e006 outputs into ./agg/<model>/: the text lens's choice file (v2_e006/lens.json) and the
# aggregate rows (token_idx = -1) plus manifest of the rescore with three lens modes
# (v2_e006_rs_<v1 tag>/). Models whose job has not finished are skipped. Run from anywhere on the desktop.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
R=/fs/scratch/PAS2836/jacktaylor/vlviz_runs
agg() { ssh ascend-agent "awk -F, 'NR==1 {for (i=1;i<=NF;i++) if (\$i==\"token_idx\") c=i; print; next} \$c==-1' $1"; }
for run in $(ssh ascend-agent "cd $R && ls -d prismatic_*/baseline/v2_e006_rs_p_mid llava15_7b/baseline/v2_e006_rs_ 2>/dev/null"); do
  model=${run%%/*}; tag=${run##*/}
  ssh ascend-agent "test -f $R/$run/metrics.csv && test -f $R/$model/baseline/v2_e006/lens.json" || { echo "skip $run (incomplete)"; continue; }
  mkdir -p "$here/agg/$model/$tag" "$here/agg/$model/v2_e006"
  agg "$R/$run/metrics.csv" > "$here/agg/$model/$tag/metrics_agg.csv"
  ssh ascend-agent "cat $R/$run/manifest.json" > "$here/agg/$model/$tag/manifest.json"
  ssh ascend-agent "cat $R/$model/baseline/v2_e006/lens.json" > "$here/agg/$model/v2_e006/lens.json"
  echo "$model $tag $(wc -l < "$here/agg/$model/$tag/metrics_agg.csv") rows"
done
