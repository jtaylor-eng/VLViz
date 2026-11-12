#!/usr/bin/env python3
"""Report tables: checkpoint x normalized depth {0, 25, 50, 75, 100%} per stage, one table per
readout, from agg/<model>/selected.csv (test split, aggregate rows). Stdlib only.
usage: summary.py            (run in research/experiments/encoder-prior)
"""
import csv
from pathlib import Path

MODELS = [("clip_224px", "CLIP ViT-L 224"), ("siglip_224px", "SigLIP so400m 224"),
          ("dinov2_224px", "DINOv2 ViT-L 224"), ("in1k_224px", "IN1K ViT-L 224"),
          ("one_stage", "CLIP ViT-L 336, frozen"), ("full_ft_one_stage", "CLIP ViT-L 336, fine-tuned")]
READOUTS = [("semantic", "macro_f1", "Semantic macro-F1", "{:.3f}"), ("control", "macro_f1", "Shuffled-label control macro-F1", "{:.3f}"),
            ("dense", "r2", "Dense R2", "{:.3f}"), ("lens", "topk_hit", "Lens top-5 token hit", "{:.3f}"),
            ("lens", "obj_hit", "Lens object hit", "{:.3f}"), ("lens", "kl", "Lens KL", "{:.3f}")]
DEPTHS = [0, 0.25, 0.5, 0.75, 1]

tables = {}
for key, _ in MODELS:
    rows, depth = {}, {}
    for r in csv.DictReader(open(Path("agg") / f"prismatic_{key}" / "selected.csv")):
        if r["split"] == "test" and r["token_idx"] == "-1":
            rows[r["site"], r["readout"], r["metric"]] = float(r["value"])
            depth.setdefault(r["stage"], {})[r["site"]] = float(r["depth_norm"])
    pick = {st: [min(d, key=lambda s: abs(d[s] - x)) for x in DEPTHS] for st, d in depth.items()}
    tables[key] = rows, pick

for readout, metric, title, fmt in READOUTS:
    stages = ["llm"] if readout == "lens" else ["vit", "llm"]
    print(f"\n**{title}** (test)\n")
    print("| checkpoint | " + " | ".join(f"{st} {int(x * 100)}%" for st in stages for x in DEPTHS) + " |")
    print("|---|" + "---|" * (5 * len(stages)))
    for key, name in MODELS:
        rows, pick = tables[key]
        cells = []
        for st in stages:
            for s in pick[st]:
                v = rows.get((s, readout, metric))
                cells.append("" if v is None else (f"{v:.0e}" if 0 < abs(v) < 5e-4 else fmt.format(v)))
        print(f"| {name} | " + " | ".join(cells) + " |")
print("\nSites at each depth: " + "; ".join(f"{name}: {', '.join(tables[key][1]['vit'])}" for key, name in MODELS)
      + "; LLM for all: " + ", ".join(tables[MODELS[0][0]][1]["llm"]) + ".")
