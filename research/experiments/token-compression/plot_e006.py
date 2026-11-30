"""Generate e006 projector-subspace alignment, zero-shot transfer, and pure context-spillover figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "e006_subspace.json"
OUT_FIG = HERE / "figures/e006_subspace_alignment.png"

SITES = ["llm.0", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36"]


def _ci(boot: dict, metric: str, key: str):
    m = np.array([boot[s][metric][key]["mean"] for s in SITES])
    lo = np.array([boot[s][metric][key]["lo95"] for s in SITES])
    hi = np.array([boot[s][metric][key]["hi95"] for s in SITES])
    return m, lo, hi


def main() -> None:
    d = json.loads(DATA_PATH.read_text())
    wg = d["weight_geometry"]
    ag = d["activation_geometry"]
    boot = d["bootstrap"]
    x = np.arange(len(SITES))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4), dpi=160)
    fig.suptitle(
        "InternVL3.5-8B-Flash (e006): Orthogonal Projector Injection (mlp1 vs mlp2), LLM Subspace Alignment & Pure Context Spillover",
        fontsize=12.4, fontweight="bold", y=0.98,
    )

    # Panel A: Weight-space & Activation-space alignment + norm ratio
    ax = axes[0, 0]
    w_dcm = np.array([wg[s]["force_256_vs_force_64"]["dense_cell_mean_cos"] for s in SITES])
    w_sem = np.array([wg[s]["force_256_vs_force_64"]["sem_frob_cos"] for s in SITES])
    a_cos = np.array([ag["pool256_vs_f64_all"][s]["cos_ln"] for s in SITES])
    a_nrm = np.array([ag["pool256_vs_f64_all"][s]["norm_ratio_mean"] for s in SITES])

    l1 = ax.plot(x, w_dcm, color="#d62728", marker="o", lw=2.1, label="Dense cell-mean probe cos (W_256 vs W_64)")
    l2 = ax.plot(x, w_sem, color="#1f77b4", marker="s", lw=2.1, label="Semantic probe Frob cos (W_256 vs W_64)")
    l3 = ax.plot(x, a_cos, color="#2ca02c", marker="^", ls="--", lw=2.0, label="Activation cos_ln (2x2-pool f256 vs f64)")
    ax.set_ylabel("Cosine similarity")
    ax.set_ylim(-0.06, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(SITES, fontsize=8.5)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    l4 = ax2.plot(x, a_nrm, color="#9467bd", marker="D", ls=":", lw=1.9, label="Activation L2 norm ratio (f64 / pool_f256)")
    ax2.set_ylabel("Norm ratio (f64 / pool_f256)", color="#9467bd")
    ax2.tick_params(axis="y", labelcolor="#9467bd")
    ax2.set_ylim(0.8, 4.5)

    lines = l1 + l2 + l3 + l4
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, fontsize=7.5, loc="center right", bbox_to_anchor=(0.99, 0.45), framealpha=0.92)
    ax.set_title("A. Progressive Cross-Branch Alignment (llm.0 -> llm.36)", fontsize=10.5, fontweight="bold")
    ax.annotate(
        "llm.0:\nW_dense cos = +0.0006\nW_sem cos = +0.0857\nnorm ratio = 4.10x",
        xy=(0, 0.005), xytext=(4.25, 0.16),
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )

    # Panel B: Zero-shot cross-branch probe transfer collapse
    ax = axes[0, 1]
    t_s_256, lo_s1, hi_s1 = _ci(boot, "sem_acc", "transfer_w256_on_f64_minus_w64_on_f64")
    t_s_64, lo_s2, hi_s2 = _ci(boot, "sem_acc", "transfer_w64_on_f256_minus_w256_on_f256")
    t_d_64, lo_d2, hi_d2 = _ci(boot, "r2_mean", "transfer_w64_on_f256_minus_w256_on_f256")
    t_d_256, lo_d1, hi_d1 = _ci(boot, "r2_mean", "transfer_w256_on_f64_minus_w64_on_f64")

    ax.axhline(0.0, color="#444444", lw=0.9, ls=":")
    ax.plot(x, t_s_256, color="#1f77b4", marker="o", lw=2.1, label="Sem acc: W_256(f64) − W_64(f64)")
    ax.fill_between(x, lo_s1, hi_s1, color="#1f77b4", alpha=0.15)
    ax.plot(x, t_s_64, color="#17becf", marker="s", ls="--", lw=1.8, label="Sem acc: W_64(f256) − W_256(f256)")
    ax.fill_between(x, lo_s2, hi_s2, color="#17becf", alpha=0.14)
    ax.plot(x, t_d_64, color="#ff7f0e", marker="^", lw=2.0, label="Dense r2_m: W_64(f256) − W_256(f256)")
    ax.fill_between(x, lo_d2, hi_d2, color="#ff7f0e", alpha=0.14)
    # Plot W_256(f64) dense transfer from llm.14 onward (off-scale at llm.0..llm.9: -2403, -13.8, -2.37)
    ax.plot(x[3:], t_d_256[3:], color="#d62728", marker="D", ls="-.", lw=2.0, label="Dense r2_m: W_256(f64) − W_64(f64) (llm.14+)")
    ax.fill_between(x[3:], lo_d1[3:], hi_d1[3:], color="#d62728", alpha=0.14)

    ax.set_title("B. Zero-Shot Cross-Branch Probe Transfer Gap (95% CI)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES, fontsize=8.5)
    ax.set_ylabel("Transfer probe − Matched probe")
    ax.set_ylim(-0.64, 0.15)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", framealpha=0.92)
    ax.text(
        0.025, 0.97,
        "Off-scale W_256(f64) dense r2_m:  llm.0 -2403.3 | llm.5 -13.78 | llm.9 -2.37\n"
        "Late sem acc W_256(f64) beats W_64(f64):  llm.32 +0.0029 | llm.36 +0.0045 [+0.0003,+0.0087]",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.94),
    )

    # Panel C: Dense r2_mean decomposition (Probe Mismatch vs Pure Cross-Tile Context Spillover)
    ax = axes[1, 0]
    tot_256, _, _ = _ci(boot, "r2_mean", "crop_r256_total_rtr_minus_f256")
    ctx_256, lo_c256, hi_c256 = _ci(boot, "r2_mean", "crop_r256_pure_ctx_w256")
    tot_64, _, _ = _ci(boot, "r2_mean", "crop_r64_total_rtr_minus_f64")
    ctx_64, lo_c64, hi_c64 = _ci(boot, "r2_mean", "crop_r64_pure_ctx_w64")
    ctx_th, lo_th, hi_th = _ci(boot, "r2_mean", "thumb_r256_pure_ctx_w256")

    ax.axhline(0.0, color="#444444", lw=0.9, ls=":")
    ax.plot(x, tot_64, color="#9467bd", ls=":", marker="s", ms=4.0, lw=1.6, alpha=0.8, label="crop_r64 total (W_rtr(rtr) − W_64(f64))")
    ax.plot(x, tot_256, color="#1f77b4", ls=":", marker="o", ms=4.0, lw=1.6, alpha=0.8, label="crop_r256 total (W_rtr(rtr) − W_256(f256))")
    ax.plot(x, ctx_64, color="#2ca02c", marker="^", lw=2.2, label="crop_r64 PURE spillover (W_64 fixed)")
    ax.fill_between(x, lo_c64, hi_c64, color="#2ca02c", alpha=0.18)
    ax.plot(x, ctx_256, color="#1f77b4", marker="o", lw=2.2, label="crop_r256 PURE spillover (W_256 fixed)")
    ax.fill_between(x, lo_c256, hi_c256, color="#1f77b4", alpha=0.18)
    ax.plot(x, ctx_th, color="#d62728", ls="--", marker="v", lw=1.9, label="thumb_r256 PURE spillover (last in causal seq)")
    ax.fill_between(x, lo_th, hi_th, color="#d62728", alpha=0.15)
    ax.set_title("C. Dense r2_mean: Probe Mismatch vs Pure Attention Spillover", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES, fontsize=8.5)
    ax.set_ylabel("Δ r2_mean (router minus force_*)")
    ax.set_ylim(-0.130, 0.015)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4, loc="lower right", framealpha=0.92)

    # Panel D: Semantic accuracy decomposition on crop_r64 & crop_r256 (explaining e004's +0.0090!)
    ax = axes[1, 1]
    s_tot_64, _, _ = _ci(boot, "sem_acc", "crop_r64_total_rtr_minus_f64")
    s_ctx_64, lo_sc64, hi_sc64 = _ci(boot, "sem_acc", "crop_r64_pure_ctx_w64")
    s_mis_64, lo_sm64, hi_sm64 = _ci(boot, "sem_acc", "crop_r64_probe_mismatch_on_f64")
    s_ctx_256, lo_sc256, hi_sc256 = _ci(boot, "sem_acc", "crop_r256_pure_ctx_w256")
    s_ctx_th, lo_scth, hi_scth = _ci(boot, "sem_acc", "thumb_r256_pure_ctx_w256")

    ax.axhline(0.0, color="#444444", lw=0.9, ls=":")
    ax.plot(x, s_tot_64, color="#9467bd", ls=":", marker="s", ms=4.5, lw=1.7, label="crop_r64 total: W_rtr(rtr) − W_64(f64)")
    ax.plot(x, s_mis_64, color="#ff7f0e", ls="--", marker="D", ms=4.5, lw=2.0, label="crop_r64 probe effect: W_rtr(f64) − W_64(f64)")
    ax.fill_between(x, lo_sm64, hi_sm64, color="#ff7f0e", alpha=0.14)
    ax.plot(x, s_ctx_64, color="#2ca02c", marker="^", lw=2.2, label="crop_r64 PURE spillover (W_64 fixed)")
    ax.fill_between(x, lo_sc64, hi_sc64, color="#2ca02c", alpha=0.18)
    ax.plot(x, s_ctx_256, color="#1f77b4", marker="o", lw=1.9, label="crop_r256 PURE spillover (W_256 fixed)")
    ax.fill_between(x, lo_sc256, hi_sc256, color="#1f77b4", alpha=0.15)
    ax.plot(x, s_ctx_th, color="#d62728", ls="-.", marker="v", lw=1.7, label="thumb_r256 PURE spillover (W_256 fixed)")
    ax.fill_between(x, lo_scth, hi_scth, color="#d62728", alpha=0.12)
    ax.set_title("D. Semantic Acc: Pure Spillover vs Probe Sample-Size Effect", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES, fontsize=8.5)
    ax.set_ylabel("Δ sem_acc")
    ax.set_ylim(-0.050, 0.016)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right", framealpha=0.92)
    ax.annotate(
        "Late +0.0090 is probe\nsample-size (+0.0079),\nnot spillover (+0.0000)",
        xy=(8, s_tot_64[8]), xytext=(5.1, -0.020),
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160)
    print(f"wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
