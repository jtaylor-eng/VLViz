"""e008: the L2-floor and iteration-cap control against the e007 seed-0 run of the same model
(test split), with the checks behind predictions (a) to (e). Written before the jobs ran.
Reads ./agg/<model>/{v2_e008_s0, v2_e007_s0}/{metrics_agg.csv, fit.json} (e008_fetch.sh).
Writes ./e008_summary.json and prints markdown. usage: python3 e008_tables.py"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
MODELS = ["llava15_7b", "prismatic_full_ft_one_stage"]
FLOOR_CAPPED = {"llava15_7b": ["llm.0", "llm.8", "llm.16", "llm.32"]}  # prediction (a)


def rows(path):
    with open(path, newline="") as f:
        return {(r["split"], r["site"], r["readout"], r["metric"]): float(r["value"]) for r in csv.DictReader(f)}


summary = {}
for model in MODELS:
    d8, d7 = HERE / "agg" / model / "v2_e008_s0", HERE / "agg" / model / "v2_e007_s0"
    if not (d8 / "metrics_agg.csv").exists():
        continue
    new, old = rows(d8 / "metrics_agg.csv"), rows(d7 / "metrics_agg.csv")
    fit8, fit7 = json.loads((d8 / "fit.json").read_text()), json.loads((d7 / "fit.json").read_text())
    per = {}
    for s in sorted(fit8, key=lambda s: int(s.split(".")[1])):
        g = lambda r, m, split="test": r[(split, s, "semantic", m)]  # noqa: E731
        e = {}
        for tag, r in (("e007", old), ("e008", new)):
            e[tag] = {"macro_f1": g(r, "macro_f1"), "margin": g(r, "within_acc") - g(r, "within_major"), "val_f1": g(r, "macro_f1", "val"), "l2": g(r, "l2", "val")}
        e["d_f1"], e["d_margin"] = e["e008"]["macro_f1"] - e["e007"]["macro_f1"], e["e008"]["margin"] - e["e007"]["margin"]
        e["fit_e007"], e["fit_e008"], e["val_f1_per_l2"] = fit7[s]["fit"], fit8[s]["fit"], fit8[s]["val_f1"]
        e["d_loss_first3"] = [b["train_loss"] - a["train_loss"] for a, b in zip(fit7[s]["fit"][:3], fit8[s]["fit"][:3])]
        e["d_loss_1e-4"] = fit8[s]["fit"][3]["train_loss"] - fit7[s]["fit"][3]["train_loss"]
        per[s] = e
    summary[model] = per

for model, per in summary.items():
    print(f"\n### {model}")
    print("| site | F1 e007 (L2) | F1 e008 (L2) | delta | margin e007 | margin e008 | delta | val F1 at 1e-1 / 1e-2 / 1e-3 / 1e-4 / 1e-5 | iterations e008 | iterations e007 | train loss at 1e-4: 600 cap -> 2000 cap |")
    print("|---|" + "---|" * 10)
    for s, e in per.items():
        print(f"| {s} | {e['e007']['macro_f1']:.3f} ({e['e007']['l2']:g}) | {e['e008']['macro_f1']:.3f} ({e['e008']['l2']:g}) | {e['d_f1']:+.3f} | {e['e007']['margin']:+.3f} | {e['e008']['margin']:+.3f} | {e['d_margin']:+.3f} | "
              + " / ".join(f"{v:.4f}" for v in e["val_f1_per_l2"]) + " | " + " / ".join(str(f["iters"]) for f in e["fit_e008"]) + " | " + " / ".join(str(f["iters"]) for f in e["fit_e007"])
              + f" | {e['fit_e007'][3]['train_loss']:.4f} -> {e['fit_e008'][3]['train_loss']:.4f} |")

pairs = [(m, s, e) for m, per in summary.items() for s, e in per.items()]
P = {"n_pairs": len(pairs)}
P["a_llava_floor_sites_within_0p01"] = sum(abs(summary["llava15_7b"][s]["d_f1"]) <= 0.010 for s in FLOOR_CAPPED["llava15_7b"]) if "llava15_7b" in summary else None
P["b_margin_within_0p01"] = sum(abs(e["d_margin"]) <= 0.010 for _, _, e in pairs)
P["b_max_abs_d_margin"] = max((abs(e["d_margin"]) for _, _, e in pairs), default=None)
P["c_chose_1e-5"] = sum(e["e008"]["l2"] == 1e-5 for _, _, e in pairs)
P["d_first3_within_1e-3"] = sum(abs(x) <= 1e-3 for _, _, e in pairs for x in e["d_loss_first3"])
P["d_max_abs"] = max((abs(x) for _, _, e in pairs for x in e["d_loss_first3"]), default=None)
P["e_1e-4_below_cap"] = sum(e["fit_e008"][3]["iters"] < 2000 for _, _, e in pairs)
P["e_1e-4_loss_lower_by_0p005"] = sum(e["d_loss_1e-4"] < -0.005 for _, _, e in pairs)
P["rule_f1_up_by_0p01"] = {m: sum(e["d_f1"] > 0.010 for e in per.values()) for m, per in summary.items()}
P["max_abs_d_f1"] = max((abs(e["d_f1"]) for _, _, e in pairs), default=None)
print("\n### predictions")
print(json.dumps(P, indent=1))
(HERE / "e008_summary.json").write_text(json.dumps({"models": summary, "predictions": P}, indent=1))
