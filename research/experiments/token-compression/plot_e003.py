"""Generate e003 depth-curve figure comparing force_256, router, and force_64 on InternVL3.5-8B-Flash."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs/e003"
OUT_FIG = Path(__file__).resolve().parent / "figures/e003_depth_curves.png"

SITES = [
    "vit.0", "vit.6", "vit.12", "vit.18", "vit.24",
    "llm.0", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36",
]
LLM_SITES = SITES[5:]
LLM_DEPTHS = [int(s.split(".")[1]) for s in LLM_SITES]


def load_agg(path: Path) -> dict[tuple[str, str, str, str], float]:
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["token_idx"] == "-1":
                out[(r["split"], r["site"], r["readout"], r["metric"])] = float(r["value"])
    return out


def main() -> None:
    conds = {
        "force_256": (load_agg(RUNS / "v2_f256_s0/metrics.csv"), "#1f77b4", "-", "o", "force_256 (256 tok/tile)"),
        "router": (load_agg(RUNS / "v2_router_s0/metrics.csv"), "#2ca02c", "-", "s", "router (61.3% tok, 51.7% comp)"),
        "force_64": (load_agg(RUNS / "v2_f64_s0/metrics.csv"), "#d62728", "--", "^", "force_64 (64 tok/tile)"),
    }

    x_all = np.arange(len(SITES))
    x_llm = np.arange(len(LLM_SITES))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    fig.suptitle(
        "InternVL3.5-8B-Flash (COCO val2017 test, seed 0, patch=14): 4x Token Compression vs Readout Type",
        fontsize=13, fontweight="bold", y=0.98,
    )

    # Panel A: Dense recovery (r2_mean & oracle-normalized r2 / var_mean_frac)
    ax = axes[0, 0]
    for name, (d, col, ls, mk, lbl) in conds.items():
        r2m = [d[("test", s, "dense", "r2_mean")] for s in SITES]
        nr2 = [d[("test", s, "dense", "r2")] / d[("test", s, "dense", "var_mean_frac")] for s in SITES]
        ax.plot(x_all, r2m, color=col, linestyle=ls, marker=mk, markersize=4.5, lw=1.8, label=f"{lbl} — r2_mean")
        ax.plot(x_all, nr2, color=col, linestyle=":", marker=mk, markersize=3.0, lw=1.2, alpha=0.65)
    ax.axvline(4.5, color="#555555", ls="--", lw=1.0, alpha=0.7)
    ax.text(4.65, 0.94, "ViT -> LLM", fontsize=8.5, color="#444444")
    ax.set_title("A. Dense Pixel Recovery (solid: r2_mean; dotted: r2 / vmf)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_all)
    ax.set_xticklabels(SITES, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("R² (test split, patch=14)")
    ax.set_ylim(0.25, 1.10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left", framealpha=0.9)

    # Panel B: Semantic local margin & macro-F1
    ax = axes[0, 1]
    for name, (d, col, ls, mk, lbl) in conds.items():
        mrg = [d[("test", s, "semantic", "within_acc")] - d[("test", s, "semantic", "within_major")] for s in SITES]
        ax.plot(x_all, mrg, color=col, linestyle=ls, marker=mk, markersize=4.5, lw=1.8, label=lbl)
    ax.axhline(0.0, color="#888888", ls="-", lw=0.8, alpha=0.6)
    ax.axvline(4.5, color="#555555", ls="--", lw=1.0, alpha=0.7)
    ax.set_title("B. Local Semantic Margin (within_acc - within_major)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_all)
    ax.set_xticklabels(SITES, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Margin over image-majority oracle")
    ax.set_ylim(-0.20, 0.20)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right", framealpha=0.9)

    # Inset-like secondary annotation for macro_f1 peak
    f1_txt = (
        "Peak macro-F1 (llm.14):\n"
        f"  force_256: {conds['force_256'][0][('test','llm.14','semantic','macro_f1')]:.3f} (oracle 0.588)\n"
        f"  router:    {conds['router'][0][('test','llm.14','semantic','macro_f1')]:.3f} (oracle 0.597)\n"
        f"  force_64:  {conds['force_64'][0][('test','llm.14','semantic','macro_f1')]:.3f} (oracle 0.606)"
    )
    ax.text(0.39, 0.38, f1_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            family="monospace", bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.90, edgecolor="#cccccc"))

    # Panel C: Per-token Verbalizability (text lens & logit lens top-5 hit)
    ax = axes[1, 0]
    for name, (d, col, ls, mk, lbl) in conds.items():
        t5 = [d[("test", s, "lens_text", "topk_hit")] for s in LLM_SITES]
        l5 = [d[("test", s, "lens_logit", "topk_hit")] for s in LLM_SITES]
        ax.plot(x_llm, t5, color=col, linestyle=ls, marker=mk, markersize=5.0, lw=1.9, label=f"{name} text-lens")
        ax.plot(x_llm, l5, color=col, linestyle=":", marker=mk, markersize=3.5, lw=1.3, alpha=0.75, label=f"{name} logit-lens")
    ctrl = [conds["force_256"][0][("test", s, "lens_text", "topk_hit_ctrl")] for s in LLM_SITES]
    ax.plot(x_llm, ctrl, color="#777777", linestyle="-.", lw=1.1, label="text-lens ctrl (shuffled)")
    ax.set_title("C. Per-Token Verbalizability (top-5 hit; solid: text-lens, dotted: logit)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_llm)
    ax.set_xticklabels(LLM_SITES, fontsize=8.5)
    ax.set_ylabel("Per-token top-5 hit")
    ax.set_ylim(-0.005, 0.255)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, ncol=2, loc="upper right", framealpha=0.9)

    # Panel D: Direct compression delta (force_64 - force_256) across LLM depth
    ax = axes[1, 1]
    d256 = conds["force_256"][0]
    d64 = conds["force_64"][0]
    drtr = conds["router"][0]

    delta_r2m = [d64[("test", s, "dense", "r2_mean")] - d256[("test", s, "dense", "r2_mean")] for s in LLM_SITES]
    delta_nr2 = [
        d64[("test", s, "dense", "r2")] / d64[("test", s, "dense", "var_mean_frac")]
        - d256[("test", s, "dense", "r2")] / d256[("test", s, "dense", "var_mean_frac")]
        for s in LLM_SITES
    ]
    delta_r2d = [d64[("test", s, "dense", "r2_detail")] - d256[("test", s, "dense", "r2_detail")] for s in LLM_SITES]
    delta_mrg = [
        (d64[("test", s, "semantic", "within_acc")] - d64[("test", s, "semantic", "within_major")])
        - (d256[("test", s, "semantic", "within_acc")] - d256[("test", s, "semantic", "within_major")])
        for s in LLM_SITES
    ]
    delta_t5 = [d64[("test", s, "lens_text", "topk_hit")] - d256[("test", s, "lens_text", "topk_hit")] for s in LLM_SITES]
    delta_l5 = [d64[("test", s, "lens_logit", "topk_hit")] - d256[("test", s, "lens_logit", "topk_hit")] for s in LLM_SITES]

    ax.axhline(0.0, color="#333333", lw=1.0)
    ax.plot(x_llm, delta_r2m, color="#d62728", marker="o", lw=2.0, label="Dense Δ r2_mean")
    ax.plot(x_llm, delta_nr2, color="#ff7f0e", marker="s", ls="--", lw=1.7, label="Dense Δ (r2 / vmf)")
    ax.plot(x_llm, delta_r2d, color="#8c564b", marker="v", ls=":", lw=1.6, label="Dense Δ r2_detail")
    ax.plot(x_llm, delta_mrg, color="#1f77b4", marker="^", lw=2.0, label="Semantic Δ local margin")
    ax.plot(x_llm, delta_t5, color="#2ca02c", marker="D", lw=2.0, label="Text-lens Δ top-5 hit")
    ax.plot(x_llm, delta_l5, color="#9467bd", marker="P", ls="--", lw=1.5, label="Logit-lens Δ top-5 hit")
    ax.set_title("D. Compression Effect (force_64 − force_256) Across LLM Depth", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_llm)
    ax.set_xticklabels(LLM_SITES, fontsize=8.5)
    ax.set_ylabel("Δ metric (force_64 minus force_256)")
    ax.set_ylim(-0.155, 0.045)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right", ncol=2, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160)
    print(f"wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
