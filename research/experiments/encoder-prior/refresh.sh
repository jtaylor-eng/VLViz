#!/bin/bash
# Pull every finished protocol run of this direction from OSC scratch and rebuild the
# selections and CSV figures. CPU only, idempotent; run it at every wake.
#   runs/<model>/<tag>/metrics.csv   full per-token CSV (gitignored)
#   agg/<model>/<tag>/               aggregate rows (token_idx = -1) + manifest (committed)
#   agg/<model>/selected.csv         `vlviz select` over the runs present, aggregate rows
#   agg/<model>/select_counts.json   runs merged and how many sites picked each
#   figures/*.png                    depth curves and token heatmaps over all models present
# A run is finished when its folder has metrics.csv and no ckpt.pt.
# usage: research/experiments/encoder-prior/refresh.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
VLVIZ=$(git -C "$HERE" rev-parse --show-toplevel)/models/prismatic/.venv/bin/vlviz
REMOTE=/fs/scratch/PAS2836/jacktaylor/vlviz_runs
cd "$HERE"
mkdir -p figures

finished=$(ssh ascend-agent "cd $REMOTE && for d in prismatic_*/baseline/p_*; do [ -f \$d/metrics.csv ] && [ ! -f \$d/ckpt.pt ] && echo \$d; done; true")
for d in $finished; do
  model=${d%%/*} tag=${d##*/}
  [ -f "runs/$model/$tag/metrics.csv" ] && continue
  mkdir -p "runs/$model/$tag" "agg/$model/$tag"
  ssh ascend-agent "cat $REMOTE/$d/metrics.csv" > "runs/$model/$tag/metrics.csv.part"
  ssh ascend-agent "cat $REMOTE/$d/manifest.json" > "agg/$model/$tag/manifest.json"
  mv "runs/$model/$tag/metrics.csv.part" "runs/$model/$tag/metrics.csv"
  awk -F, 'NR==1 || $11==-1' "runs/$model/$tag/metrics.csv" > "agg/$model/$tag/metrics_agg.csv"
  echo "fetched $model/$tag ($(wc -l < "runs/$model/$tag/metrics.csv") rows)"
done

selected=()
for m in runs/prismatic_*; do
  [ -d "$m" ] || continue
  model=${m#runs/}
  "$VLVIZ" select "$m"/p_*/metrics.csv -o "$m/selected.csv" > "agg/$model/select_counts.json"
  awk -F, 'NR==1 || $11==-1' "$m/selected.csv" > "agg/$model/selected.csv"
  selected+=("$m/selected.csv")
done
[ ${#selected[@]} -gt 0 ] || { echo "no finished runs"; exit 0; }
cat agg/*/select_counts.json

"$VLVIZ" curves "${selected[@]}" --stages llm -o figures/curves_llm.png
"$VLVIZ" curves "${selected[@]}" --stages vit -o figures/curves_vit.png
"$VLVIZ" heatmap "${selected[@]}" --readout dense --metric r2 --scale-stage llm -o figures/heatmap_dense_r2.png
"$VLVIZ" heatmap "${selected[@]}" --readout lens --metric topk_hit --scale-stage llm -o figures/heatmap_lens_top5.png
ls -la figures
