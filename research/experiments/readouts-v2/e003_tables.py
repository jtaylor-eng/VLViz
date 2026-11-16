"""e003: apply the v1 per-site selection to the rescored v1 probes and print the tables.
Reads ../encoder-prior/agg/<model>/{<tag>/metrics_agg.csv, selected.csv} (v1) and
./agg/<model>/v2_rs_<tag>/metrics_agg.csv (e003_fetch.sh). Writes ./agg/<model>/v2_rs_selected.csv
and ./e003_summary.json; prints markdown. usage: python3 e003_tables.py"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
V1 = HERE.parent / "encoder-prior" / "agg"
GROUP = {"semantic": "semantic", "control": "semantic", "lens": "lens", "lens_logit": "lens", "dense": "dense"}
SIGN = {"semantic": ("semantic", "macro_f1"), "lens": ("lens", "kl"), "dense": ("dense", "mse")}  # identifies the winning run
MODELS = ["prismatic_clip_224px", "prismatic_siglip_224px", "prismatic_dinov2_224px", "prismatic_in1k_224px", "prismatic_one_stage", "prismatic_full_ft_one_stage"]


def rows(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["token_idx"] == "-1"]


def table(rs, split="test"):
    return {(r["site"], r["readout"], r["metric"]): float(r["value"]) for r in rs if r["split"] == split}


summary, cols = {}, None
for model in MODELS + ["llava15_7b"]:
    out = HERE / "agg" / model
    if model == "llava15_7b":  # one v1 run (the pre-protocol base run): nothing to select
        if not (out / "v2_rs_" / "metrics_agg.csv").exists():
            continue
        v1 = {"": table(rows(out / "v1_base" / "metrics_agg.csv"))}
        new = {"": rows(out / "v2_rs_" / "metrics_agg.csv")}
        sites = sorted({k[0] for k in v1[""]}, key=lambda s: (s.split(".")[0] != "vit", int(s.split(".")[1])))
        chosen = {(s, g): "" for s in sites for g in SIGN}
    else:
        tags = sorted(p.name for p in (V1 / model).iterdir() if p.name.startswith("p_"))
        v1 = {t: table(rows(V1 / model / t / "metrics_agg.csv")) for t in tags}
        sel = table(rows(V1 / model / "selected.csv"))
        new = {t: rows(out / f"v2_rs_{t}" / "metrics_agg.csv") for t in tags if (out / f"v2_rs_{t}" / "metrics_agg.csv").exists()}
        if set(new) != set(tags):
            print(f"{model}: rescored runs missing: {sorted(set(tags) - set(new))}; skipped")
            continue
        chosen = {}
        for (site, readout, metric), v in sel.items():
            for g, sign in SIGN.items():
                if (readout, metric) == sign:
                    match = [t for t in tags if v1[t].get((site, readout, metric)) == v]
                    assert match, (model, site, g)
                    chosen[(site, g)] = match[0]
        sites = sorted({k[0] for k in sel}, key=lambda s: (s.split(".")[0] != "vit", int(s.split(".")[1])))
    # 1. do the rescored rows reproduce v1? (dense r2 changes definition: own-mean SST)
    worst = {}
    for t, rs in new.items():
        for k, v in table(rs).items():
            if k in v1[t] and k[1:] != ("dense", "r2"):
                name = f"{k[1]}/{k[2]}"
                worst[name] = max(worst.get(name, 0.0), abs(v - v1[t][k]))
    # 2. selected rows
    kept = [dict(r, tag="v2_rs_selected") for t, rs in new.items() for r in rs if chosen.get((r["site"], GROUP[r["readout"]])) == t]
    with open(out / "v2_rs_selected.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0]))
        w.writeheader()
        w.writerows(kept)
    T = table(kept)
    summary[model] = {"reproduction_max_abs_delta": worst, "chosen": {f"{s}/{g}": t for (s, g), t in chosen.items()}, "test": {"|".join(k): v for k, v in T.items()}}
    llm = [s for s in sites if s.startswith("llm.")]
    vit_last = [s for s in sites if s.startswith("vit.")][-1]
    show = [vit_last] + [s for s in llm if int(s.split(".")[1]) % 8 == 0]
    get = lambda s, r, m: T.get((s, r, m), float("nan"))  # noqa: E731
    print(f"\n### {model}\nreproduction of v1 test rows, max |delta|: " + ", ".join(f"{k} {v:.2g}" for k, v in sorted(worst.items())))
    print("\n| site | macro-F1 | oracle F1 | acc | oracle acc | within acc | within major | within chance | R2 | mean share | R2 mean | R2 detail | tuned top-5 | logit top-5 | tuned obj | logit obj |")
    print("|---|" + "---|" * 15)
    for s in show:
        vals = [get(s, "semantic", m) for m in ("macro_f1", "oracle_macro_f1", "acc", "oracle_acc", "within_acc", "within_major", "within_chance")]
        vals += [get(s, "dense", m) for m in ("r2", "var_mean_frac", "r2_mean", "r2_detail")]
        vals += [get(s, "lens", "topk_hit"), get(s, "lens_logit", "topk_hit"), get(s, "lens", "obj_hit"), get(s, "lens_logit", "obj_hit")]
        print(f"| {s} | " + " | ".join("" if v != v else f"{v:.3f}" for v in vals) + " |")
    # prediction inputs
    early = [s for s in llm if int(s.split(".")[1]) <= 16]
    last = llm[-1]
    summary[model]["pred"] = {
        "a_max_logit_top5_llm0_16": max(get(s, "lens_logit", "topk_hit") for s in early),
        "b_max_r2_detail_llm": max(get(s, "dense", "r2_detail") for s in llm),
        "c_within_minus_chance_last": get(last, "semantic", "within_acc") - get(last, "semantic", "within_chance"),
        "d_within_minus_major_last": get(last, "semantic", "within_acc") - get(last, "semantic", "within_major"),
    }
print("\n### predictions\n| model | (a) max logit top-5, llm.0-16 | (b) max R2 detail, LLM | (c) within - chance, last | (d) within - major, last |\n|---|---|---|---|---|")
for model, s in summary.items():
    p = s["pred"]
    print(f"| {model} | {p['a_max_logit_top5_llm0_16']:.4f} | {p['b_max_r2_detail_llm']:.3f} | {p['c_within_minus_chance_last']:.3f} | {p['d_within_minus_major_last']:.3f} |")
(HERE / "e003_summary.json").write_text(json.dumps(summary, indent=1))
