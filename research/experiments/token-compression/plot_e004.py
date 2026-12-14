"""Generate e004 router-stratification, projector-alignment, and per-class F1 figure."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "e004_stratify.json"
OUT_FIG = HERE / "figures/e004_router_stratification.png"

SITES = ["llm.0", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36"]


def _ci_arrays(boot: dict, metric: str, key: str):
    means = np.array([boot[s][metric][key]["mean"] for s in SITES])
    lo = np.array([boot[s][metric][key]["lo95"] for s in SITES])
    hi = np.array([boot[s][metric][key]["hi95"] for s in SITES])
    return means, lo, hi


def main() -> None:
    d = json.loads(DATA_PATH.read_text())
    boot = d["bootstrap"]
    pc = d["per_class_llm14"]
    x = np.arange(len(SITES))

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=160)
    fig.suptitle(
        "InternVL3.5-8B-Flash (e004): Per-Tile Router Stratification, Projector Alignment & Thin-Class F1",
        fontsize=13, fontweight="bold", y=0.98,
    )

    # Panel A: Dense r2_mean drop (force_64 - force_256) on crop_r64 vs crop_r256
    ax = axes[0, 0]
    m64, lo64, hi64 = _ci_arrays(boot, "dense_r2_mean", "f64_minus_f256_on_crop_r64")
    m256, lo256, hi256 = _ci_arrays(boot, "dense_r2_mean", "f64_minus_f256_on_crop_r256")
    ax.plot(x, m64, color="#2ca02c", marker="o", lw=2.0, label="crop_r64 (2,140 tiles router compressed)")
    ax.fill_between(x, lo64, hi64, color="#2ca02c", alpha=0.18)
    ax.plot(x, m256, color="#d62728", marker="^", ls="--", lw=2.0, label="crop_r256 (1,071 tiles router kept)")
    ax.fill_between(x, lo256, hi256, color="#d62728", alpha=0.18)
    ax.axhline(0.0, color="#666666", lw=0.9, ls=":")
    ax.set_title("A. Dense r2_mean Drop (force_64 - force_256, 95% CI)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES, fontsize=8.5)
    ax.set_ylabel("Δ r2_mean (higher = less loss)")
    ax.set_ylim(-0.155, 0.015)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right", framealpha=0.92)
    ax.annotate(
        "llm.0 adv: +0.0157\n[+0.0065, +0.0251]",
        xy=(0, m64[0]), xytext=(0.9, -0.055),
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
    )

    # Panel B: Tile-level local semantic margin drop (force_64 - force_256)
    ax = axes[0, 1]
    m64, lo64, hi64 = _ci_arrays(boot, "sem_tile_margin", "f64_minus_f256_on_crop_r64")
    m256, lo256, hi256 = _ci_arrays(boot, "sem_tile_margin", "f64_minus_f256_on_crop_r256")
    ax.plot(x, m64, color="#2ca02c", marker="o", lw=2.0, label="crop_r64 (router compressed)")
    ax.fill_between(x, lo64, hi64, color="#2ca02c", alpha=0.18)
    ax.plot(x, m256, color="#d62728", marker="^", ls="--", lw=2.0, label="crop_r256 (router kept)")
    ax.fill_between(x, lo256, hi256, color="#d62728", alpha=0.18)
    ax.axhline(0.0, color="#666666", lw=0.9, ls=":")
    ax.set_title("B. Tile-Level Local Semantic Margin Drop (95% CI)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES, fontsize=8.5)
    ax.set_ylabel("Δ (tile_within_acc - tile_within_major)")
    ax.set_ylim(-0.036, 0.030)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower left", framealpha=0.92)
    ax.text(
        0.52, 0.07,
        "Advantage (r64 - r256):\n+0.017 to +0.023\n(95% CI > 0 at 9/9 sites)",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9),
    )

    # Panel C: Single-probe router gap vs branch-specific probes & frozen lenses
    ax = axes[1, 0]
    c256_r2, lo1, hi1 = _ci_arrays(boot, "dense_r2_mean", "ctx_rtr_minus_f256_on_crop_r256")
    c64_r2, lo2, hi2 = _ci_arrays(boot, "dense_r2_mean", "ctx_rtr_minus_f64_on_crop_r64")
    c64_acc, lo3, hi3 = _ci_arrays(boot, "sem_acc", "ctx_rtr_minus_f64_on_crop_r64")
    c256_tl, _, _ = _ci_arrays(boot, "lens_text_top5", "ctx_rtr_minus_f256_on_crop_r256")
    c256_ll, _, _ = _ci_arrays(boot, "lens_logit_top5", "ctx_rtr_minus_f256_on_crop_r256")
    ax.plot(x, c64_r2, color="#9467bd", marker="s", lw=2.0, label="router - f64 on crop_r64 (dense r2_mean)")
    ax.fill_between(x, lo2, hi2, color="#9467bd", alpha=0.14)
    ax.plot(x, c256_r2, color="#1f77b4", marker="o", lw=2.0, label="router - f256 on crop_r256 (dense r2_mean)")
    ax.fill_between(x, lo1, hi1, color="#1f77b4", alpha=0.14)
    ax.plot(x, c64_acc, color="#ff7f0e", marker="^", ls="--", lw=1.7, label="router - f64 on crop_r64 (sem_acc)")
    ax.plot(x, c256_tl, color="#2ca02c", marker="d", ls=":", lw=1.6, label="router - f256 on crop_r256 (shared text-lens)")
    ax.plot(x, c256_ll, color="#333333", ls="-.", lw=1.2, label="router - f256 on crop_r256 (frozen logit-lens)")
    ax.axhline(0.0, color="#666666", lw=0.9, ls=":")
    ax.set_title("C. Projector Subspace Mismatch (llm.0) -> LLM Alignment", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES, fontsize=8.5)
    ax.set_ylabel("router probe - branch-matched probe")
    ax.set_ylim(-0.135, 0.025)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    # Panel D: Per-class llm.14 F1 drop grouped by token thinning ratio (s256/s64)
    ax = axes[1, 1]
    all_cls = sorted(set(pc["force_256"]) | set(pc["force_64"]) | set(pc["router"]))
    buckets = {"Thin / Small\n(s256/s64 >= 5.0\nor dropped, n=12)": [], "Intermediate\n(4.3 <= ratio < 5.0,\nn=21)": [], "Large / Compact\n(ratio < 4.3,\nn=47)": []}
    keys = list(buckets.keys())
    for cls in all_cls:
        f256 = pc["force_256"].get(cls, {"f1": 0.0, "support": 0})
        f64 = pc["force_64"].get(cls, {"f1": 0.0, "support": 0})
        rtr = pc["router"].get(cls, {"f1": 0.0, "support": 0})
        ratio = f256["support"] / f64["support"] if f64["support"] > 0 else float("inf")
        df64 = f64["f1"] - f256["f1"]
        drtr = rtr["f1"] - f256["f1"]
        if ratio >= 5.0:
            buckets[keys[0]].append((df64, drtr))
        elif ratio >= 4.3:
            buckets[keys[1]].append((df64, drtr))
        else:
            buckets[keys[2]].append((df64, drtr))

    bx = np.arange(len(keys))
    w = 0.34
    f64_means = [statistics.mean(v[0] for v in buckets[k]) for k in keys]
    rtr_means = [statistics.mean(v[1] for v in buckets[k]) for k in keys]
    f64_se = [statistics.stdev(v[0] for v in buckets[k]) / np.sqrt(len(buckets[k])) for k in keys]
    rtr_se = [statistics.stdev(v[1] for v in buckets[k]) / np.sqrt(len(buckets[k])) for k in keys]

    b1 = ax.bar(bx - w / 2, f64_means, width=w, yerr=f64_se, capsize=4, color="#d62728", alpha=0.85, label="force_64 - force_256")
    b2 = ax.bar(bx + w / 2, rtr_means, width=w, yerr=rtr_se, capsize=4, color="#2ca02c", alpha=0.85, label="router - force_256")
    ax.axhline(0.0, color="#666666", lw=0.9)
    for bars, ses in ((b1, f64_se), (b2, rtr_se)):
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            if h < 0:
                y_txt = h - se - 0.006
                va = "top"
            else:
                y_txt = h + se + 0.005
                va = "bottom"
            ax.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{h:+.3f}", ha="center", va=va, fontsize=8.2, fontweight="bold")
    ax.set_title("D. Per-Class llm.14 F1 Drop by Coverage Thinning (80 classes)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels(keys, fontsize=8.3)
    ax.set_ylabel("Mean Δ class F1 (± SE)")
    ax.set_ylim(-0.268, 0.045)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right", framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    print(f"wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
