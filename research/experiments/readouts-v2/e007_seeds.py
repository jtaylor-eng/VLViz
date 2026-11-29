"""e007, three split seeds: one row per model (mean and std over seeds, test split), the label-only
baselines per seed, and how much of the across-seed spread is shared by all models (the split)
against specific to a model. Reads ./e007_summary.json (e007_tables.py). Prints markdown.
usage: python3 e007_seeds.py"""
import json
import statistics as st
from pathlib import Path

S = json.loads((Path(__file__).parent / "e007_summary.json").read_text())["models"]
ms = lambda xs: f"{st.mean(xs):.3f} ({st.stdev(xs):.3f})" if len(xs) > 1 else f"{xs[0]:.3f}"  # noqa: E731
sms = lambda xs: f"{st.mean(xs):+.3f} ({st.stdev(xs):.3f})" if len(xs) > 1 else f"{xs[0]:+.3f}"  # noqa: E731

print("| model | seeds | F1 llm.32 (oracle) | within - major llm.0 | within - major llm.32 | margin range, LLM sites (seed means) | R2 mean llm.0 | R2 detail llm.0 | detail max, LLM sites | logit lens peak | text lens llm.16 | max std over LLM sites: F1, margin | L2 at floor, cap hit (of 14 x seeds) |")
print("|---|" + "---|" * 12)
for m, T in S.items():
    P, seeds, llm = T["per_site"], [str(s) for s in T["seeds"]], T["llm_sites"]
    v = lambda site, k: [P[site]["seeds"][s][k] for s in seeds]  # noqa: E731
    peak = max(llm, key=lambda s: P[s]["logit_top5_mean"])
    floor = sum(P[s]["seeds"][k]["l2"] == 1e-4 for s in T["sites"] for k in seeds)
    cap = sum(P[s]["seeds"][k]["lbfgs_iters"] >= 600 for s in T["sites"] for k in seeds)
    margins = [P[s]["within_minus_major_mean"] for s in llm]
    print(f"| {m.replace('prismatic_', '')} | {len(seeds)} | {ms(v('llm.32', 'macro_f1'))} ({st.mean(v('llm.32', 'oracle_macro_f1')):.3f}) | {sms(v('llm.0', 'within_minus_major'))} | {sms(v('llm.32', 'within_minus_major'))} | {min(margins):+.3f} to {max(margins):+.3f} | {ms(v('llm.0', 'r2_mean'))} | {ms(v('llm.0', 'r2_detail'))} | "
          f"{max(P[s]['r2_detail_mean'] for s in llm):.3f} | {ms(v(peak, 'logit_top5'))} at {peak} | {ms(v('llm.16', 'text_top5'))} | {max(P[s].get('macro_f1_std') or 0 for s in llm):.4f}, {max(P[s].get('within_minus_major_std') or 0 for s in llm):.4f} | {floor}, {cap} of {14 * len(seeds)} |")

print("\nLabel-only baselines per split seed (test, mask labels), range over models:")
for k in sorted({s for T in S.values() for s in T["seeds"]}):
    rows = [T["per_site"]["llm.0"]["seeds"][str(k)] for T in S.values() if k in T["seeds"]]
    print(f"- seed {k} ({len(rows)} models): oracle macro-F1 {min(r['oracle_macro_f1'] for r in rows):.3f} to {max(r['oracle_macro_f1'] for r in rows):.3f}, within-image majority {min(r['within_major'] for r in rows):.3f} to {max(r['within_major'] for r in rows):.3f}, within-image chance {min(r['within_chance'] for r in rows):.3f} to {max(r['within_chance'] for r in rows):.3f}")

# Shared against model-specific spread: at each LLM depth, subtract the seed's mean over models
# (the split effect) and take the std of what is left, over seeds, per model.
full = [m for m, T in S.items() if len(T["seeds"]) == 3]
print(f"\nAcross-seed std at the LLM sites, raw and after removing each seed's mean over the {len(full)} models with 3 seeds:")
for metric in ("macro_f1", "within_minus_major"):
    raw, res = [], []
    for site in S[full[0]]["llm_sites"]:
        x = {m: [S[m]["per_site"][site]["seeds"][k][metric] for k in ("0", "1", "2")] for m in full}
        seed_mean = [st.mean(x[m][i] for m in full) for i in range(3)]
        for m in full:
            raw.append(st.stdev(x[m]))
            res.append(st.stdev([x[m][i] - seed_mean[i] for i in range(3)]))
    print(f"- {metric}: raw median {st.median(raw):.4f}, max {max(raw):.4f}, pairs over 0.015: {sum(r > 0.015 for r in raw)} of {len(raw)}; residual median {st.median(res):.4f}, max {max(res):.4f}, pairs over 0.015: {sum(r > 0.015 for r in res)} of {len(res)}")
