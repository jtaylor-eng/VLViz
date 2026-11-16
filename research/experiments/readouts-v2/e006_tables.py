"""e006: text-trained lens vs the logit lens and the v1 tuned lens at image positions (test split).
Reads ./agg/<model>/v2_e006/lens.json and ./agg/<model>/v2_e006_rs_<v1 tag>/metrics_agg.csv
(e006_fetch.sh). Models not fetched yet are listed as missing. Writes ./e006_summary.json and
prints markdown. usage: python3 e006_tables.py"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
MODELS = ["prismatic_clip_224px", "prismatic_siglip_224px", "prismatic_dinov2_224px", "prismatic_in1k_224px", "prismatic_one_stage", "prismatic_full_ft_one_stage", "llava15_7b"]
MODES = ["lens", "lens_logit", "lens_text"]
NAME = {"lens": "tuned (v1)", "lens_logit": "logit", "lens_text": "text"}
order = lambda s: int(s.split(".")[1])  # noqa: E731

summary, missing = {}, []
for model in MODELS:
    d = HERE / "agg" / model
    runs = sorted(d.glob("v2_e006_rs_*/metrics_agg.csv"))
    if not runs or not (d / "v2_e006" / "lens.json").exists():
        missing.append(model)
        continue
    with open(runs[0], newline="") as f:
        T = {(r["site"], r["readout"], r["metric"]): float(r["value"]) for r in csv.DictReader(f) if r["split"] == "test" and r["readout"] in MODES}
    L = json.loads((d / "v2_e006" / "lens.json").read_text())
    sites = sorted({k[0] for k in T}, key=order)
    lens_sites = L["sites"]
    chosen = L["chosen"]
    s = {"sites": sites, "logit_val_kl": L["logit_val_kl"], "chosen": chosen}
    for metric in ("topk_hit", "topk_hit_ctrl", "obj_hit", "kl"):
        s[metric] = {m: {x: T.get((x, m, metric)) for x in sites} for m in MODES}
    hit = s["topk_hit"]
    best = {m: max(lens_sites, key=lambda x: hit[m][x]) for m in MODES}  # sites below the final one
    lr8 = [x for x in lens_sites if chosen[x]["epoch"] == L["epochs"]]
    s["pred"] = {
        "a_text_minus_logit_llm16": hit["lens_text"]["llm.16"] - hit["lens_logit"]["llm.16"],
        "b_sites_text_kl_below_logit": sum(chosen[x]["val_kl"] < L["logit_val_kl"][x] for x in lens_sites),
        "c_text_max_minus_llm0": max(hit["lens_text"][x] for x in lens_sites) - hit["lens_text"]["llm.0"],
        "d_text_llm0": hit["lens_text"]["llm.0"],
        "e_text_best_minus_tuned_best": hit["lens_text"][best["lens_text"]] - hit["lens"][best["lens"]],
        "f_sites_best_epoch_last": len(lr8),
        "best_site": best,
    }
    summary[model] = s
    print(f"\n### {model}\n| site | " + " | ".join(f"top-5 {NAME[m]}" for m in MODES) + " | " + " | ".join(f"shuffled-label ctrl {NAME[m]}" for m in MODES) + " | text-position val KL logit | val KL text lens | LR | epoch |")
    print("|---|" + "---|" * 10)
    for x in sites:
        c = chosen.get(x)
        row = [f"{hit[m][x]:.3f}" for m in MODES] + [f"{s['topk_hit_ctrl'][m][x]:.3f}" for m in MODES]
        row += [f"{L['logit_val_kl'][x]:.2f}", f"{c["val_kl"]:.3f}", f"{c['lr']:g}", str(c["epoch"])] if c else ["", "", "", ""]
        print(f"| {x} | " + " | ".join(row) + " |")

print("\n### predictions\n| model | (a) text - logit, llm.16 | (b) sites with text KL < logit KL (of 8) | (c) text max - llm.0 | (d) text llm.0 | (e) text best - tuned best | (f) sites with best epoch = 8 | best site text / logit / tuned |\n|---|---|---|---|---|---|---|---|")
for model, s in summary.items():
    p = s["pred"]
    b = p["best_site"]
    print(f"| {model} | {p['a_text_minus_logit_llm16']:+.3f} | {p['b_sites_text_kl_below_logit']} | {p['c_text_max_minus_llm0']:.3f} | {p['d_text_llm0']:.3f} | {p['e_text_best_minus_tuned_best']:+.3f} | {p['f_sites_best_epoch_last']} | {b['lens_text']} / {b['lens_logit']} / {b['lens']} |")
if missing:
    print("\nmissing (job not finished or not fetched): " + ", ".join(missing))
(HERE / "e006_summary.json").write_text(json.dumps({"models": summary, "missing": missing}, indent=1))
