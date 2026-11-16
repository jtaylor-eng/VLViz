"""e007: the v2 protocol per model, site and split seed (test split), against the v1 probes
rescored in e003, with the checks behind predictions (a) to (h).
Reads ./agg/<model>/v2_e007_s<seed>/{metrics_agg.csv, manifest.json} (e007_fetch.sh),
./agg/<model>/v2_rs_selected.csv (e003) and ./e005_summary.json. Seeds not fetched yet are
left out; across-seed columns appear once a model has two or more seeds.
Writes ./e007_summary.json and prints markdown. usage: python3 e007_tables.py"""
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).parent
MODELS = ["prismatic_clip_224px", "prismatic_siglip_224px", "prismatic_dinov2_224px", "prismatic_in1k_224px", "prismatic_one_stage", "prismatic_full_ft_one_stage", "llava15_7b"]
PRISMATIC = MODELS[:6]
P224 = MODELS[:4]
order = lambda s: (s.split(".")[0] != "vit", int(s.split(".")[1]))  # noqa: E731


def rows(path):
    with open(path, newline="") as f:
        return {(r["split"], r["site"], r["readout"], r["metric"]): float(r["value"]) for r in csv.DictReader(f)}


def spread(xs):
    return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else None)


E005 = json.loads((HERE / "e005_summary.json").read_text())
runs, v1 = {}, {}
for model in MODELS:
    for d in sorted((HERE / "agg" / model).glob("v2_e007_s[0-9]")):
        runs.setdefault(model, {})[int(d.name[-1])] = (rows(d / "metrics_agg.csv"), json.loads((d / "manifest.json").read_text()))
    v1[model] = rows(HERE / "agg" / model / "v2_rs_selected.csv")

summary = {}
for model, by_seed in runs.items():
    seeds = sorted(by_seed)
    sites = sorted({k[1] for k in by_seed[seeds[0]][0]}, key=order)
    llm = [s for s in sites if s.startswith("llm.")]
    g = lambda seed, site, readout, metric, split="test": by_seed[seed][0].get((split, site, readout, metric))  # noqa: E731
    o = lambda site, readout, metric: v1[model].get(("test", site, readout, metric))  # noqa: E731
    per_site = {}
    for s in sites:
        e = {"v1": {"macro_f1": o(s, "semantic", "macro_f1"), "oracle_macro_f1": o(s, "semantic", "oracle_macro_f1"), "within_minus_major": o(s, "semantic", "within_acc") - o(s, "semantic", "within_major"), "r2": o(s, "dense", "r2"), "tuned_top5": o(s, "lens", "topk_hit")}, "seeds": {}}
        for seed in seeds:
            e["seeds"][seed] = {
                "macro_f1": g(seed, s, "semantic", "macro_f1"), "acc": g(seed, s, "semantic", "acc"),
                "oracle_macro_f1": g(seed, s, "semantic", "oracle_macro_f1"), "oracle_acc": g(seed, s, "semantic", "oracle_acc"),
                "within_acc": g(seed, s, "semantic", "within_acc"), "within_major": g(seed, s, "semantic", "within_major"), "within_chance": g(seed, s, "semantic", "within_chance"),
                "within_minus_major": g(seed, s, "semantic", "within_acc") - g(seed, s, "semantic", "within_major"),
                "l2": g(seed, s, "semantic", "l2", "val"), "grad_max": g(seed, s, "semantic", "grad_max", "train"), "lbfgs_iters": g(seed, s, "semantic", "lbfgs_iters", "train"),
                "r2": g(seed, s, "dense", "r2"), "r2_mean": g(seed, s, "dense", "r2_mean"), "r2_detail": g(seed, s, "dense", "r2_detail"), "lambda": g(seed, s, "dense", "lambda", "val"),
                "logit_top5": g(seed, s, "lens_logit", "topk_hit"), "text_top5": g(seed, s, "lens_text", "topk_hit"),
                "logit_ctrl": g(seed, s, "lens_logit", "topk_hit_ctrl"), "text_ctrl": g(seed, s, "lens_text", "topk_hit_ctrl"),
            }
        for m in ("macro_f1", "within_acc", "within_minus_major", "r2", "r2_mean", "r2_detail", "logit_top5", "text_top5"):
            xs = [e["seeds"][seed][m] for seed in seeds if e["seeds"][seed][m] is not None]
            if xs:
                e[m + "_mean"], e[m + "_std"] = spread(xs)
        per_site[s] = e
    summary[model] = {"seeds": seeds, "sites": sites, "llm_sites": llm, "per_site": per_site, "walltime_s": {seed: by_seed[seed][1]["walltime_s"] for seed in seeds}, "peak_gpu_gb": {seed: by_seed[seed][1]["peak_gpu_gb"] for seed in seeds}, "n_tokens": by_seed[seeds[0]][1].get("patch")}

f3 = lambda x: "" if x is None else f"{x:.3f}"  # noqa: E731
s3 = lambda x: "" if x is None else f"{x:+.3f}"  # noqa: E731
for model, S in summary.items():
    multi = len(S["seeds"]) > 1
    seed = S["seeds"][0]
    print(f"\n### {model} (seeds {S['seeds']}; columns are seed {seed}" + (", then mean and std over seeds" if multi else "") + ")")
    print("| site | v1 F1 (box) | v1 within - major | v2 F1 (mask) | v2 oracle F1 | v2 within acc | v2 major | v2 within - major | L2 | max abs grad | iters | R2 | R2 mean | R2 detail | logit top-5 | text top-5 | v1 tuned top-5 |" + (" F1 mean (std) | within - major mean (std) | R2 mean mean (std) | R2 detail mean (std) | logit mean (std) | text mean (std) |" if multi else ""))
    print("|---|" + "---|" * (22 if multi else 16))
    for s in S["sites"]:
        e = S["per_site"][s]
        r = e["seeds"][seed]
        cells = [f3(e["v1"]["macro_f1"]), s3(e["v1"]["within_minus_major"]), f3(r["macro_f1"]), f3(r["oracle_macro_f1"]), f3(r["within_acc"]), f3(r["within_major"]), s3(r["within_minus_major"]), f"{r['l2']:g}", f"{r['grad_max']:.0e}", f"{r['lbfgs_iters']:.0f}", f3(r["r2"]), f3(r["r2_mean"]), f3(r["r2_detail"]), f3(r["logit_top5"]), f3(r["text_top5"]), f3(e["v1"]["tuned_top5"])]
        if multi:
            cells += [f"{e[m + '_mean']:.3f} ({e[m + '_std']:.3f})" if m + "_mean" in e else "" for m in ("macro_f1", "within_minus_major", "r2_mean", "r2_detail", "logit_top5", "text_top5")]
        print(f"| {s} | " + " | ".join(cells) + " |")

# ---- predictions
P = {}
# (a) across-seed std of macro-F1 at the LLM sites
stds = {m: {s: S["per_site"][s].get("macro_f1_std") for s in S["llm_sites"]} for m, S in summary.items() if len(S["seeds"]) >= 3}
P["a_f1_std_llm"] = {"models_with_3_seeds": len(stds), "max": max((v for d in stds.values() for v in d.values()), default=None), "pairs_over_0p015": sum(v > 0.015 for d in stds.values() for v in d.values()), "by_model_max": {m: max(d.values()) for m, d in stds.items()}}
# (b) r2_mean at llm.0, mean over the fetched seeds
P["b_r2_mean_llm0"] = {m: summary[m]["per_site"]["llm.0"]["r2_mean_mean"] for m in ("prismatic_siglip_224px", "prismatic_clip_224px") if m in summary}
P["b_n_seeds"] = {m: len(summary[m]["seeds"]) for m in ("prismatic_siglip_224px", "prismatic_clip_224px") if m in summary}
# (c) 224 px ordering by within_acc at llm.0 (mean over the fetched seeds)
wa = {m: summary[m]["per_site"]["llm.0"]["within_acc_mean"] for m in P224 if m in summary}
P["c_within_acc_llm0"] = wa
P["c_order"] = sorted(wa, key=wa.get, reverse=True)
P["c_within_minus_major_llm0"] = {m: summary[m]["per_site"]["llm.0"]["within_minus_major_mean"] for m in P224 if m in summary}
P["c_f1_llm0"] = {m: summary[m]["per_site"]["llm.0"]["macro_f1_mean"] for m in P224 if m in summary}
# (d) seed-0 mask-label macro-F1 against the e005 offline logistic fit at the shared sites
d = {}
for m in ("prismatic_clip_224px", "prismatic_siglip_224px", "prismatic_dinov2_224px"):
    if m in summary and 0 in summary[m]["seeds"]:
        for s, v in E005[m]["sites"].items():
            ref = v["semantic_mask"]
            run = summary[m]["per_site"][s]["seeds"][0]
            d[f"{m}|{s}"] = {"e005_f1": ref["logistic_f1"], "e007_f1": run["macro_f1"], "delta": run["macro_f1"] - ref["logistic_f1"], "e005_l2": ref["logistic_l2"], "e007_l2": run["l2"]}
P["d_vs_e005"] = d
P["d_pairs_within_0p01"] = sum(abs(v["delta"]) <= 0.01 for v in d.values())
P["d_max_abs_delta"] = max((abs(v["delta"]) for v in d.values()), default=None)
# (e) seed-0 ridge R2 against the e003 selected value, clip 224
if "prismatic_clip_224px" in summary:
    S = summary["prismatic_clip_224px"]
    e = {s: S["per_site"][s]["seeds"][0]["r2"] - S["per_site"][s]["v1"]["r2"] for s in S["sites"]}
    P["e_r2_delta_clip"] = e
    P["e_max_abs_delta"] = max(abs(v) for v in e.values())
    P["e_max_abs_delta_all_models"] = {m: max(abs(T["per_site"][s]["seeds"][T["seeds"][0]]["r2"] - T["per_site"][s]["v1"]["r2"]) for s in T["sites"]) for m, T in summary.items() if T["seeds"][0] == 0}
# (f) seed-0 lens pattern: text above logit at llm.16, logit above text at llm.24
P["f_lens"] = {m: {"text_minus_logit_llm16": S["per_site"]["llm.16"]["seeds"][0]["text_top5"] - S["per_site"]["llm.16"]["seeds"][0]["logit_top5"], "logit_minus_text_llm24": S["per_site"]["llm.24"]["seeds"][0]["logit_top5"] - S["per_site"]["llm.24"]["seeds"][0]["text_top5"]} for m, S in summary.items() if 0 in S["seeds"]}
P["f_models_both"] = sum(v["text_minus_logit_llm16"] > 0 and v["logit_minus_text_llm24"] > 0 for v in P["f_lens"].values())
# (g) within-image margin at llm.32, every Prismatic model and seed
P["g_margin_llm32"] = {m: {seed: summary[m]["per_site"]["llm.32"]["seeds"][seed]["within_minus_major"] for seed in summary[m]["seeds"]} for m in PRISMATIC if m in summary}
gv = [v for dd in P["g_margin_llm32"].values() for v in dd.values()]
P["g_range"] = [min(gv), max(gv)]
P["g_in_band"] = sum(0.10 <= v <= 0.20 for v in gv)
P["g_total"] = len(gv)
# (h) cost
P["h_walltime_min"] = {m: {seed: S["walltime_s"][seed] / 60 for seed in S["seeds"]} for m, S in summary.items()}
P["total_run_gpu_h"] = sum(w for S in summary.values() for w in S["walltime_s"].values()) / 3600

print("\n### predictions")
print("(a)", json.dumps(P["a_f1_std_llm"]))
print("(b) r2_mean llm.0:", {k: round(v, 3) for k, v in P["b_r2_mean_llm0"].items()}, "seeds", P["b_n_seeds"])
print("(c) within_acc llm.0:", {k: round(v, 3) for k, v in wa.items()}, "order", P["c_order"])
print("    within - major llm.0:", {k: round(v, 3) for k, v in P["c_within_minus_major_llm0"].items()}, " F1:", {k: round(v, 3) for k, v in P["c_f1_llm0"].items()})
print(f"(d) pairs within 0.01: {P['d_pairs_within_0p01']} of {len(d)}; max abs delta {P['d_max_abs_delta']:.4f}")
for k, v in d.items():
    print(f"    {k}: e005 {v['e005_f1']:.4f} (L2 {v['e005_l2']:g})  e007 {v['e007_f1']:.4f} (L2 {v['e007_l2']:g})  {v['delta']:+.4f}")
print(f"(e) clip max abs R2 delta vs e003: {P.get('e_max_abs_delta'):.2e}; all models: " + ", ".join(f"{m} {v:.1e}" for m, v in P.get("e_max_abs_delta_all_models", {}).items()))
print(f"(f) models with text > logit at llm.16 and logit > text at llm.24: {P['f_models_both']} of {len(P['f_lens'])}")
for m, v in P["f_lens"].items():
    print(f"    {m}: llm.16 text - logit {v['text_minus_logit_llm16']:+.3f}, llm.24 logit - text {v['logit_minus_text_llm24']:+.3f}")
print(f"(g) margin at llm.32 in [0.10, 0.20]: {P['g_in_band']} of {P['g_total']}; range {P['g_range'][0]:+.3f} to {P['g_range'][1]:+.3f}")
print("    ", {m: {s: round(v, 3) for s, v in dd.items()} for m, dd in P["g_margin_llm32"].items()})
print("(h) walltime min:", {m: {s: round(v, 1) for s, v in dd.items()} for m, dd in P["h_walltime_min"].items()}, f"; sum of runs {P['total_run_gpu_h']:.2f} GPU-h")
(HERE / "e007_summary.json").write_text(json.dumps({"models": summary, "predictions": P}, indent=1))
