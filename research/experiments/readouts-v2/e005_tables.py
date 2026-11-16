"""e005: tables and prediction inputs from the offline fits (slurm/cache_fit.sh -> fit.json).
Reads ./agg/<model>/<tag>/fit.json (fetch: `ssh ascend-agent cat <run>/fit.json`), the e003
selected rows (./agg/<model>/v2_rs_selected.csv: v1 ridge and v1 probe) and the e004 rows.
Prints markdown, writes ./e005_summary.json. usage: python3 e005_tables.py [tag, default v2_e005]"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "v2_e005"
MODELS = ["prismatic_siglip_224px", "prismatic_clip_224px", "prismatic_dinov2_224px"]


def table(path, split="test"):
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {(r["site"], r["readout"], r["metric"]): float(r["value"]) for r in csv.DictReader(f) if r["token_idx"] == "-1" and r["split"] == split}


f3 = lambda v: "" if v is None or v != v else f"{v:.3f}"  # noqa: E731
summary = {}
for model in MODELS:
    path = HERE / "agg" / model / TAG / "fit.json"
    if not path.exists():
        print(f"{model}: no {path.name}")
        continue
    fit = json.loads(path.read_text())
    v1 = table(HERE / "agg" / model / "v2_rs_selected.csv")
    e4 = table(HERE / "agg" / model / "v2_e004_lstsq" / "metrics_agg.csv")
    S = summary[model] = {"sites": {}, "prior": {st: {k: p[k] for k in ("r2", "r2_mean", "r2_detail", "lr")} for st, p in fit["prior"].items()}, "walltime_s": fit.get("walltime_s"), "peak_gpu_gb": fit.get("peak_gpu_gb")}
    print(f"\n### {model}  (fit {fit.get('walltime_s')} s, peak {fit.get('peak_gpu_gb')} GB)\n")
    print("prior control (cell + class list): " + "; ".join(f"{st}: R2 {p['r2']:.3f}, mean {p['r2_mean']:.3f}, detail {p['r2_detail']:.3f}" for st, p in fit["prior"].items()))
    print("\n| site | v1 ridge R2 (e003) | ridge R2 | ridge mean | ridge detail | MLP R2 | MLP mean | MLP detail | MLP - ridge detail | MLP LR / best epoch |\n|---|" + "---|" * 9)
    for s, r in fit["sites"].items():
        if "ridge" not in r or "mlp" not in r:
            continue
        rd, ml = r["ridge"], r["mlp"]
        ep = ml["per_lr"][str(ml["lr"])]
        S["sites"][s] = {"ridge": {k: rd[k] for k in ("r2", "r2_mean", "r2_detail")}, "mlp": {k: ml[k] for k in ("r2", "r2_mean", "r2_detail")}, "v1_ridge_r2": v1.get((s, "dense", "r2")),
                         "mlp_minus_ridge_detail": ml["r2_detail"] - rd["r2_detail"], "mlp_epoch": ep["best_epoch"], "mlp_epochs_run": ep["epochs_run"], "mlp_epoch_cap": ml["epoch_cap"]}
        print(f"| {s} | {f3(v1.get((s, 'dense', 'r2')))} | {rd['r2']:.3f} | {rd['r2_mean']:.3f} | {rd['r2_detail']:.3f} | {ml['r2']:.3f} | {ml['r2_mean']:.3f} | {ml['r2_detail']:.3f} | {ml['r2_detail'] - rd['r2_detail']:+.3f} | {ml['lr']:g} / {ep['best_epoch']} of {ep['epochs_run']} |")
    for kind in ("box", "mask"):
        print(f"\nsemantic, {kind} labels\n\n| site | v1 F1 | e004 lstsq F1 | lstsq F1 (fit, lambda) | lstsq plain F1 | logistic F1 (L2) | logistic - lstsq | logistic - v1 | within - major: lstsq / plain / logistic | L-BFGS iters, max abs grad |\n|---|" + "---|" * 9)
        for s, r in fit["sites"].items():
            q = r.get(f"semantic_{kind}")
            if not q:
                continue
            ls, pl, lg = q["lstsq"], q["lstsq_plain"], q["logistic"]
            wm = lambda x: x["within_acc"] - x["within_major"]  # noqa: E731
            best = lg["per_l2"][str(lg["l2"])]
            ref = v1.get((s, "semantic", "macro_f1")) if kind == "box" else None
            old = e4.get((s, "semantic", "macro_f1")) if kind == "box" else None
            S["sites"].setdefault(s, {})[f"semantic_{kind}"] = {
                "v1_f1": ref, "e004_lstsq_f1": old, "lstsq_f1": ls["macro_f1"], "lstsq_fit": ls["fit"], "lstsq_lambda": ls["lambda"], "lstsq_plain_f1": pl["macro_f1"],
                "logistic_f1": lg["macro_f1"], "logistic_l2": lg["l2"], "logistic_minus_lstsq": lg["macro_f1"] - ls["macro_f1"], "logistic_minus_v1": None if ref is None else lg["macro_f1"] - ref,
                "within_minus_major": {"lstsq": wm(ls), "lstsq_plain": wm(pl), "logistic": wm(lg)}, "logistic_acc": lg["acc"], "lstsq_acc": ls["acc"],
                "lbfgs_iters": best["iters"], "lbfgs_grad_max": best["grad_max"], "lbfgs_converged": best["grad_max"] <= 1e-5, "val_f1_per_l2": {k: v["val_macro_f1"] for k, v in lg["per_l2"].items()},
            }  # fmt: skip
            print(f"| {s} | {f3(ref)} | {f3(old)} | {ls['macro_f1']:.3f} ({ls['fit']}, {ls['lambda']:g}) | {pl['macro_f1']:.3f} | {lg['macro_f1']:.3f} ({lg['l2']:g}) | {lg['macro_f1'] - ls['macro_f1']:+.3f} | {'' if ref is None else f'{lg['macro_f1'] - ref:+.3f}'} | {wm(ls):+.3f} / {wm(pl):+.3f} / {wm(lg):+.3f} | {best['iters']}, {best['grad_max']:.1e} |")
(HERE / "e005_summary.json").write_text(json.dumps(summary, indent=1))
