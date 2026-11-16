"""e004: closed-form lstsq probe vs the v1 logistic probe (v1 per-site selection, rescored in e003).
Reads ./agg/<model>/{v2_e004_lstsq/metrics_agg.csv, v2_rs_selected.csv}; prints markdown and
writes ./e004_summary.json. usage: python3 e004_tables.py"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
MODELS = ["prismatic_clip_224px", "prismatic_dinov2_224px"]


def table(path, split):
    with open(path, newline="") as f:
        return {(r["site"], r["metric"]): float(r["value"]) for r in csv.DictReader(f)
                if r["token_idx"] == "-1" and r["split"] == split and r["readout"] == "semantic"}


summary = {}
for model in MODELS:
    new = table(HERE / "agg" / model / "v2_e004_lstsq" / "metrics_agg.csv", "test")
    val = table(HERE / "agg" / model / "v2_e004_lstsq" / "metrics_agg.csv", "val")
    v1 = table(HERE / "agg" / model / "v2_rs_selected.csv", "test")
    sites = sorted({s for s, _ in new}, key=lambda s: (s.split(".")[0] != "vit", int(s.split(".")[1])))
    print(f"\n### {model}\n\n| site | v1 F1 | lstsq F1 | delta | v1 acc | lstsq acc | v1 within - major | lstsq within - major | lambda | balanced |\n|---|" + "---|" * 9)
    per = {}
    for s in sites:
        d = new[s, "macro_f1"] - v1[s, "macro_f1"]
        wm_new = new[s, "within_acc"] - new[s, "within_major"]
        wm_v1 = v1[s, "within_acc"] - v1[s, "within_major"]
        per[s] = {"v1_f1": v1[s, "macro_f1"], "lstsq_f1": new[s, "macro_f1"], "delta_f1": d, "v1_acc": v1[s, "acc"], "lstsq_acc": new[s, "acc"],
                  "v1_within_minus_major": wm_v1, "lstsq_within_minus_major": wm_new, "lambda": val[s, "lambda"], "balanced": val[s, "balanced"]}
        print(f"| {s} | {v1[s, 'macro_f1']:.3f} | {new[s, 'macro_f1']:.3f} | {d:+.3f} | {v1[s, 'acc']:.3f} | {new[s, 'acc']:.3f} | {wm_v1:+.3f} | {wm_new:+.3f} | {val[s, 'lambda']:g} | {int(val[s, 'balanced'])} |")
    llm = [s for s in sites if s.startswith("llm.")]
    lams = sorted({val[s, "lambda"] for s in sites})
    summary[model] = {
        "sites": per,
        "a_sites_within_0p03": sum(abs(p["delta_f1"]) <= 0.03 for p in per.values()),
        "b_sites_not_worse_0p03": sum(p["delta_f1"] >= -0.03 for p in per.values()),
        "c_sites_worse_0p05": sum(p["delta_f1"] < -0.05 for p in per.values()),
        "d_llm_sites_balanced": sum(per[s]["balanced"] == 1 for s in llm),
        "e_sites_lambda_interior": sum(1e-5 < p["lambda"] < 10 for p in per.values()),
        "f_within_minus_major_llm32": {"v1": per["llm.32"]["v1_within_minus_major"], "lstsq": per["llm.32"]["lstsq_within_minus_major"]},
        "delta_f1_llm_min": min(per[s]["delta_f1"] for s in llm), "delta_f1_llm_max": max(per[s]["delta_f1"] for s in llm),
        "lambdas_chosen": lams,
    }
print("\n### predictions\n| model | (a) |d| <= 0.03 | (b) d >= -0.03 | (c) d < -0.05 | (d) balanced, LLM sites | (e) lambda interior | (f) within - major llm.32, v1 / lstsq |\n|---|---|---|---|---|---|---|")
for model, s in summary.items():
    f = s["f_within_minus_major_llm32"]
    print(f"| {model} | {s['a_sites_within_0p03']}/14 | {s['b_sites_not_worse_0p03']}/14 | {s['c_sites_worse_0p05']}/14 | {s['d_llm_sites_balanced']}/9 | {s['e_sites_lambda_interior']}/14 | {f['v1']:.3f} / {f['lstsq']:.3f} |")
(HERE / "e004_summary.json").write_text(json.dumps(summary, indent=1))
