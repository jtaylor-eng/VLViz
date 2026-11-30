"""Generate e005 3-seed depth-curve and paired compression-delta figure."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT_FIG = HERE / "figures/e005_multiseed_curves.png"

SITES = [
    "vit.0", "vit.6", "vit.12", "vit.18", "vit.24",
    "llm.0", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36",
]
LLM_SITES = SITES[5:]


def load_agg(path: Path) -> dict[tuple[str, str, str, str], float]:
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["token_idx"] == "-1":
                out[(r["split"], r["site"], r["readout"], r["metric"])] = float(r["value"])
    return out


def get_val(d: dict, site: str, key: str) -> float:
    if key == "r2_mean":
        return d[("test", site, "dense", "r2_mean")]
    if key == "norm_r2":
        return d[("test", site, "dense", "r2")] / d[("test", site, "dense", "var_mean_frac")]
    if key == "r2_detail":
        return d[("test", site, "dense", "r2_detail")]
    if key == "f1":
        return d[("test", site, "semantic", "macro_f1")]
    if key == "margin":
        return d[("test", site, "semantic", "within_acc")] - d[("test", site, "semantic", "within_major")]
    if key == "tl_top5":
        return d[("test", site, "lens_text", "topk_hit")]
    if key == "ll_top5":
        return d[("test", site, "lens_logit", "topk_hit")]
    if key == "tl_ctrl":
        return d[("test", site, "lens_text", "topk_hit_ctrl")]
    raise KeyError(key)


def seed_stats(runs: list[dict], sites: list[str], key: str) -> tuple[np.ndarray, np.ndarray]:
    arr = np.array([[get_val(r, s, key) for s in sites] for r in runs])
    return arr.mean(axis=0), arr.std(axis=0, ddof=1)


def paired_delta_stats(runs_a: list[dict], runs_b: list[dict], sites: list[str], key: str) -> tuple[np.ndarray, np.ndarray]:
    arr_a = np.array([[get_val(r, s, key) for s in sites] for r in runs_a])
    arr_b = np.array([[get_val(r, s, key) for s in sites] for r in runs_b])
    diff = arr_b - arr_a
    return diff.mean(axis=0), diff.std(axis=0, ddof=1)


def main() -> None:
    f256 = [
        load_agg(ROOT / "runs/e003/v2_f256_s0/metrics.csv"),
        load_agg(ROOT / "runs/e005/v2_f256_s1/metrics.csv"),
        load_agg(ROOT / "runs/e005/v2_f256_s2/metrics.csv"),
    ]
    f64 = [
        load_agg(ROOT / "runs/e003/v2_f64_s0/metrics.csv"),
        load_agg(ROOT / "runs/e005/v2_f64_s1/metrics.csv"),
        load_agg(ROOT / "runs/e005/v2_f64_s2/metrics.csv"),
    ]
    rtr_s0 = load_agg(ROOT / "runs/e003/v2_router_s0/metrics.csv")

    x_all = np.arange(len(SITES))
    x_llm = np.arange(len(LLM_SITES))

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=160)
    fig.suptitle(
        "InternVL3.5-8B-Flash (e005, 3 COCO val2017 Split Seeds, patch=14): Reproducible 3-Way Readout Dissociation",
        fontsize=12.8, fontweight="bold", y=0.98,
    )

    # Panel A: Dense recovery (3-seed mean ± std)
    ax = axes[0, 0]
    m256, s256 = seed_stats(f256, SITES, "r2_mean")
    m64, s64 = seed_stats(f64, SITES, "r2_mean")
    mrtr = np.array([get_val(rtr_s0, s, "r2_mean") for s in SITES])
    ax.plot(x_all, m256, color="#1f77b4", marker="o", ms=4.5, lw=2.0, label="force_256 (3-seed mean ± std)")
    ax.fill_between(x_all, m256 - s256, m256 + s256, color="#1f77b4", alpha=0.20)
    ax.plot(x_all, m64, color="#d62728", ls="--", marker="^", ms=4.5, lw=2.0, label="force_64 (3-seed mean ± std)")
    ax.fill_between(x_all, m64 - s64, m64 + s64, color="#d62728", alpha=0.20)
    ax.plot(x_all, mrtr, color="#2ca02c", ls=":", marker="s", ms=3.8, lw=1.6, label="router (seed 0, 61.3% tokens)")
    ax.axvline(4.5, color="#555555", ls="--", lw=1.0, alpha=0.7)
    ax.text(4.65, 0.94, "ViT -> LLM", fontsize=8.3, color="#444444")
    ax.set_title("A. Dense Pixel Recovery (r2_mean across 3 seeds)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_all)
    ax.set_xticklabels(SITES, rotation=45, ha="right", fontsize=8.0)
    ax.set_ylabel("r2_mean (test split)")
    ax.set_ylim(0.28, 1.06)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left", framealpha=0.92)

    # Panel B: Semantic local margin & macro-F1 (3-seed mean ± std)
    ax = axes[0, 1]
    m256, s256 = seed_stats(f256, SITES, "margin")
    m64, s64 = seed_stats(f64, SITES, "margin")
    mrtr = np.array([get_val(rtr_s0, s, "margin") for s in SITES])
    ax.plot(x_all, m256, color="#1f77b4", marker="o", ms=4.5, lw=2.0, label="force_256 margin (3-seed)")
    ax.fill_between(x_all, m256 - s256, m256 + s256, color="#1f77b4", alpha=0.18)
    ax.plot(x_all, m64, color="#d62728", ls="--", marker="^", ms=4.5, lw=2.0, label="force_64 margin (3-seed)")
    ax.fill_between(x_all, m64 - s64, m64 + s64, color="#d62728", alpha=0.18)
    ax.plot(x_all, mrtr, color="#2ca02c", ls=":", marker="s", ms=3.8, lw=1.6, label="router margin (seed 0)")
    ax.axhline(0.0, color="#777777", lw=0.8)
    ax.axvline(4.5, color="#555555", ls="--", lw=1.0, alpha=0.7)
    ax.set_title("B. Local Semantic Margin (within_acc − within_major)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_all)
    ax.set_xticklabels(SITES, rotation=45, ha="right", fontsize=8.0)
    ax.set_ylabel("Margin over image-majority oracle")
    ax.set_ylim(-0.20, 0.20)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right", framealpha=0.92)
    f1_256_m, f1_256_s = seed_stats(f256, ["llm.14"], "f1")
    f1_64_m, f1_64_s = seed_stats(f64, ["llm.14"], "f1")
    dm_14, ds_14 = paired_delta_stats(f256, f64, ["llm.14"], "margin")
    df1_14, df1_s = paired_delta_stats(f256, f64, ["llm.14"], "f1")
    box_txt = (
        "Paired Δ at llm.14 (3 seeds):\n"
        f"  margin:   {dm_14[0]:+.4f} ± {ds_14[0]:.4f}\n"
        f"  macro-F1: {df1_14[0]:+.4f} ± {df1_s[0]:.4f}\n"
        f"  (f256 {f1_256_m[0]:.3f} -> f64 {f1_64_m[0]:.3f})"
    )
    ax.text(
        0.37, 0.44, box_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
        family="monospace", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92),
    )

    # Panel C: Verbalizability (text lens & logit lens, 3-seed mean ± std)
    ax = axes[1, 0]
    t256, ts256 = seed_stats(f256, LLM_SITES, "tl_top5")
    t64, ts64 = seed_stats(f64, LLM_SITES, "tl_top5")
    l256, ls256 = seed_stats(f256, LLM_SITES, "ll_top5")
    l64, ls64 = seed_stats(f64, LLM_SITES, "ll_top5")
    ctrl, _ = seed_stats(f64, LLM_SITES, "tl_ctrl")
    ax.plot(x_llm, t256, color="#1f77b4", marker="o", ms=5.0, lw=2.0, label="force_256 text-lens (3-seed)")
    ax.fill_between(x_llm, t256 - ts256, t256 + ts256, color="#1f77b4", alpha=0.18)
    ax.plot(x_llm, t64, color="#d62728", ls="--", marker="^", ms=5.0, lw=2.0, label="force_64 text-lens (3-seed)")
    ax.fill_between(x_llm, t64 - ts64, t64 + ts64, color="#d62728", alpha=0.18)
    ax.plot(x_llm, l256, color="#1f77b4", ls=":", marker="o", ms=3.5, lw=1.4, alpha=0.8, label="force_256 logit-lens")
    ax.plot(x_llm, l64, color="#d62728", ls="-.", marker="^", ms=3.5, lw=1.4, alpha=0.8, label="force_64 logit-lens")
    ax.plot(x_llm, ctrl, color="#666666", ls=":", lw=1.2, label="shuffled-class ctrl")
    ax.set_title("C. Per-Token Verbalizability (top-5 hit, 3-seed mean ± std)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_llm)
    ax.set_xticklabels(LLM_SITES, fontsize=8.5)
    ax.set_ylabel("Per-token top-5 hit")
    ax.set_ylim(-0.005, 0.245)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.92)

    # Panel D: Paired within-seed compression delta (force_64 - force_256, mean ± std)
    ax = axes[1, 1]
    specs = [
        ("r2_mean", "#d62728", "-", "o", "Dense Δ r2_mean"),
        ("norm_r2", "#ff7f0e", "--", "s", "Dense Δ (r2 / vmf)"),
        ("r2_detail", "#8c564b", ":", "v", "Dense Δ r2_detail"),
        ("margin", "#1f77b4", "-", "^", "Semantic Δ local margin"),
        ("f1", "#17becf", "--", "x", "Semantic Δ macro-F1"),
        ("tl_top5", "#2ca02c", "-", "D", "Text-lens Δ top-5 hit"),
        ("ll_top5", "#9467bd", "--", "P", "Logit-lens Δ top-5 hit"),
    ]
    ax.axhline(0.0, color="#333333", lw=1.0)
    for key, col, ls, mk, lbl in specs:
        dm, ds = paired_delta_stats(f256, f64, LLM_SITES, key)
        ax.plot(x_llm, dm, color=col, ls=ls, marker=mk, ms=4.5, lw=1.8, label=lbl)
        ax.fill_between(x_llm, dm - ds, dm + ds, color=col, alpha=0.14)
    ax.set_title("D. Paired Compression Effect (force_64 − force_256, 3-seed ± std)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_llm)
    ax.set_xticklabels(LLM_SITES, fontsize=8.5)
    ax.set_ylabel("Paired Δ metric (force_64 minus force_256)")
    ax.set_ylim(-0.160, 0.045)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, loc="lower right", framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160)
    print(f"wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
