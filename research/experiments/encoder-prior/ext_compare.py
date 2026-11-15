#!/usr/bin/env python3
"""e004: compare a checkpoint's p_ext run with p_lo/p_mid/p_hi (stdlib only).
Prints sites won on val (semantic by macro-F1, lens by KL, llm.32 excluded for the lens
because its KL is 0 in every run), the per-site val values, and the largest change in the
selected test table between two selected.csv files.
usage: ext_compare.py agg/<model> [old_selected.csv]
"""
import csv
import sys
from pathlib import Path

TAGS = ["p_ext", "p_lo", "p_mid", "p_hi"]


def load(path):
    return {(r["split"], r["site"], r["readout"], r["metric"]): float(r["value"])
            for r in csv.DictReader(open(path)) if r["token_idx"] == "-1"}


def key(s):
    return (s.split(".")[0] != "vit", int(s.split(".")[1]))


d = Path(sys.argv[1])
runs = {t: load(d / t / "metrics_agg.csv") for t in TAGS if (d / t / "metrics_agg.csv").exists()}
sites = sorted({k[1] for k in runs["p_lo"]}, key=key)
print(d.name, "runs:", " ".join(runs))
for readout, metric, best in (("semantic", "macro_f1", max), ("lens", "kl", min)):
    won = dict.fromkeys(runs, 0)
    print(f"\n{readout} val {metric}\n| site | " + " | ".join(runs) + " | winner |")
    print("|---|" + "---|" * (len(runs) + 1))
    for s in sites:
        v = {t: r["val", s, readout, metric] for t, r in runs.items() if ("val", s, readout, metric) in r}
        if not v or (readout == "lens" and s == "llm.32"):
            continue
        w = best(v, key=v.get)
        won[w] += 1
        print(f"| {s} | " + " | ".join(f"{v[t]:.4f}" for t in runs) + f" | {w} |")
    print("sites won:", won)
if len(sys.argv) > 2:
    old, new = load(sys.argv[2]), load(d / "selected.csv")
    print("\nselected test table, old -> new (cells that differ)")
    worst = {}
    for k in sorted(new, key=lambda k: (key(k[1]), k[2], k[3])):
        if k[0] != "test" or k not in old or old[k] == new[k]:
            continue
        print(f"{k[1]} {k[2]} {k[3]}: {old[k]:.4f} -> {new[k]:.4f} ({new[k] - old[k]:+.4f})")
        worst[k[2], k[3]] = max(worst.get((k[2], k[3]), 0), abs(new[k] - old[k]))
    print("max abs change per readout/metric:", {f"{a}.{b}": round(v, 4) for (a, b), v in worst.items()} or "none")
