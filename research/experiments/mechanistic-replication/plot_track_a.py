#!/usr/bin/env python3
"""Generate Track A synthesis figure: Chameleon-7B vs Janus-Pro-7B VQ causal decomposition & nonlinear detail control."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
JANUS_AGG = ROOT.parent / "token-representation/agg/janus_pro_7b_vq"


def plot_track_a() -> None:
    e003 = json.loads((DATA / "e003_chameleon_vq_decomp.json").read_text())
    e004 = json.loads((DATA / "e004_chameleon_detail_mlp_partial.json").read_text())
    e007 = json.loads((DATA / "e007_chameleon_llm32_mlp.json").read_text())
    janus_vq = json.loads((JANUS_AGG / "v2_vq_decomp.json").read_text())
    janus_mlp = json.loads((JANUS_AGG / "v2_detail_mlp_check.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=180)
    plt.rcParams.update({"font.size": 9.3})

    # ---- Panel A: Chameleon-7B Causal vs Self-Only Attention Decomposition ----
    ax = axes[0]
    sites = ["llm.0", "llm.4", "llm.8", "llm.12", "llm.16", "llm.32"]
    xs = [int(s.split(".")[1]) for s in sites]
    causal_det = [e003["ref_causal_ascend_bf16"][s]["r2_detail"] for s in sites]
    self_det = [e003["llm_self_only"][s]["r2_detail"] for s in sites]
    causal_mean = [e003["ref_causal_ascend_bf16"][s]["r2_mean"] for s in sites]
    self_mean = [e003["llm_self_only"][s]["r2_mean"] for s in sites]
    cb_det = e003["codebook_lookup"]["per_component_alpha"]["r2_detail"]
    cb_mean = e003["codebook_lookup"]["per_component_alpha"]["r2_mean"]

    ax.plot(xs, causal_det, color="#d62728", ls="-", marker="o", lw=2.3, ms=5.5, label="Full causal LLM (r2_detail)")
    ax.plot(xs, self_det, color="#1f77b4", ls="-", marker="s", lw=2.2, ms=5.0, label="Self-only LLM, 0 img attn (r2_detail)")
    ax.axhline(cb_det, color="#1f77b4", ls="--", lw=1.3, alpha=0.8, label=f"8,192-code E[Y|c_i] detail ({cb_det:.3f})")

    ax.plot(xs, causal_mean, color="#d62728", ls="-.", marker="^", lw=1.6, ms=4.5, alpha=0.72, label="Full causal LLM (r2_mean)")
    ax.plot(xs, self_mean, color="#1f77b4", ls=":", marker="^", lw=1.6, ms=4.5, alpha=0.72, label="Self-only LLM (r2_mean)")
    ax.axhline(cb_mean, color="#666666", ls=":", lw=1.1, alpha=0.75)

    ax.fill_between(xs[:5], self_det[:5], causal_det[:5], color="#d62728", alpha=0.11)
    ax.annotate(
        "Causal img-img attn:\n100.2%-103.2% of rebound\n(llm.16: 0.344 vs 0.056)",
        xy=(16, 0.3442),
        xytext=(2.5, 0.145),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.1),
        fontsize=7.7,
        color="#a51c1c",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#e0b4b4"),
    )
    ax.annotate(
        "llm.32 drop\n(0.116)",
        xy=(32, 0.1160),
        xytext=(24.8, 0.255),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
        fontsize=7.8,
        color="#a51c1c",
        fontweight="bold",
    )
    ax.set_title("A. Chameleon-7B Causal VQ Decomposition", fontweight="bold")
    ax.set_xlabel("LLM layer")
    ax.set_ylabel("Test R² (COCO val2017, 1,024k tokens)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(-1.0, 33.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.9, loc="upper center", frameon=True, framealpha=0.93, bbox_to_anchor=(0.48, 0.87))

    # ---- Panel B: Cross-Model Nonlinear Detail Control (Chameleon-7B vs Janus-Pro-7B VQ) ----
    ax = axes[1]
    stages = ["vq.0\n(pre-quant)", "vq_quant\n(post-quant)", "llm.0\n(input)", "Mid-LLM\npeak", "Final LLM\n(32 / 30)"]
    x = np.arange(len(stages))
    w = 0.20

    cham_ridge = [
        e004["sites"]["vq.0"]["detail_ridge"]["r2_detail"],
        e004["sites"]["vq_quant"]["detail_ridge"]["r2_detail"],
        e004["sites"]["llm.0"]["detail_ridge"]["r2_detail"],
        e004["sites"]["llm.16"]["detail_ridge"]["r2_detail"],
        e007["detail_ridge"]["r2_detail"],
    ]
    cham_mlp = [
        e004["sites"]["vq.0"]["detail_mlp"]["r2_detail"],
        e004["sites"]["vq_quant"]["detail_mlp"]["r2_detail"],
        e004["sites"]["llm.0"]["detail_mlp"]["r2_detail"],
        e004["sites"]["llm.16"]["detail_mlp"]["r2_detail"],
        e007["detail_mlp"]["r2_detail"],
    ]
    janus_ridge = [
        janus_mlp["sites"]["vq.0"]["detail_ridge"]["r2_detail"],
        janus_mlp["sites"]["vq.2"]["detail_ridge"]["r2_detail"],
        janus_mlp["sites"]["llm.0"]["detail_ridge"]["r2_detail"],
        janus_mlp["sites"]["llm.8"]["detail_ridge"]["r2_detail"],
        janus_mlp["sites"]["llm.30"]["detail_ridge"]["r2_detail"],
    ]
    janus_mlp_v = [
        janus_mlp["sites"]["vq.0"]["detail_mlp"]["r2_detail"],
        janus_mlp["sites"]["vq.2"]["detail_mlp"]["r2_detail"],
        janus_mlp["sites"]["llm.0"]["detail_mlp"]["r2_detail"],
        janus_mlp["sites"]["llm.8"]["detail_mlp"]["r2_detail"],
        janus_mlp["sites"]["llm.30"]["detail_mlp"]["r2_detail"],
    ]

    ax.bar(x - 1.5 * w, cham_ridge, w, color="#f4a582", edgecolor="#b2182b", lw=0.7, label="Chameleon-7B Ridge")
    ax.bar(x - 0.5 * w, cham_mlp, w, color="#d62728", edgecolor="#7f0000", lw=0.7, label="Chameleon-7B 2048-MLP")
    ax.bar(x + 0.5 * w, janus_ridge, w, color="#9ecae1", edgecolor="#1f77b4", lw=0.7, label="Janus-Pro-7B VQ Ridge")
    ax.bar(x + 1.5 * w, janus_mlp_v, w, color="#1f77b4", edgecolor="#08306b", lw=0.7, label="Janus-Pro-7B VQ 2048-MLP")

    # Annotate key MLP bars
    for idx, (cm, jm) in enumerate(zip(cham_mlp, janus_mlp_v)):
        if idx in (2, 3, 4):
            ax.text(x[idx] - 0.5 * w, cm + 0.011, f"{cm:.2f}", ha="center", va="bottom", fontsize=7.0, color="#a51c1c", fontweight="bold")
            ax.text(x[idx] + 1.5 * w, jm + 0.011, f"{jm:.2f}", ha="center", va="bottom", fontsize=7.0, color="#08306b", fontweight="bold")

    ax.annotate(
        "Divergent late fate:\nJanus 98% retained\nChameleon -78% erased!",
        xy=(4 - 0.5 * w, cham_mlp[4] + 0.055),
        xytext=(2.30, 0.595),
        arrowprops=dict(arrowstyle="->", color="#a51c1c", lw=1.0),
        fontsize=7.6,
        color="#a51c1c",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff5f5", edgecolor="#e0b4b4"),
    )
    ax.set_title("B. Linear vs. 2048-GELU MLP Detail Control", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.0)
    ax.set_ylabel("Test R²_detail (within-cell pixels)")
    ax.set_ylim(0.0, 0.74)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.1, loc="upper left", frameon=True, framealpha=0.92)

    # ---- Panel C: Chameleon llm.32 Current-Patch (t) vs Next-Patch (t+1) Shift & Scanline Cliff ----
    ax = axes[2]
    cats = ["All\ntokens", "Interior /\nSame-row", "Right edge\n(col 31 wrap)"]
    xc = np.arange(len(cats))
    wc = 0.25

    t_ridge = [
        e007["detail_ridge"]["r2_detail"],
        e007["detail_ridge"]["spatial"]["interior"],
        e007["detail_ridge"]["spatial"]["right_edge"],
    ]
    t_mlp = [
        e007["detail_mlp"]["r2_detail"],
        e007["detail_mlp"]["spatial"]["interior"],
        e007["detail_mlp"]["spatial"]["right_edge"],
    ]
    tp1_ridge = [
        e007["next_patch_detail_ridge"]["r2_detail_all_t_plus_1"],
        e007["next_patch_detail_ridge"]["r2_detail_same_row_t_plus_1"],
        e007["next_patch_detail_ridge"]["r2_detail_right_edge_t_plus_1"],
    ]

    ax.bar(xc - wc, t_ridge, wc, color="#f4a582", edgecolor="#b2182b", lw=0.8, label="Current patch t (Ridge)")
    ax.bar(xc, t_mlp, wc, color="#d62728", edgecolor="#7f0000", lw=0.8, label="Current patch t (2048-MLP)")
    ax.bar(xc + wc, tp1_ridge, wc, color="#2ca02c", edgecolor="#005a32", lw=0.8, label="Next patch t+1 (Ridge)")
    ax.axhline(0.0, color="#444444", lw=0.9)

    for i in range(len(cats)):
        for dx, val, col in ((-wc, t_ridge[i], "#8c2d04"), (0.0, t_mlp[i], "#7f0000"), (wc, tp1_ridge[i], "#005a32")):
            va = "bottom" if val >= 0 else "top"
            off = 0.006 if val >= 0 else -0.006
            ax.text(xc[i] + dx, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=7.2, color=col, fontweight="bold")

    ax.annotate(
        "Scanline-wrap pivot:\nright_edge erases own patch t (-0.024)\n& predicts wrapped col 0 next row (+0.128)",
        xy=(2 + wc, tp1_ridge[2]),
        xytext=(0.55, 0.215),
        arrowprops=dict(arrowstyle="->", color="#005a32", lw=1.0),
        fontsize=7.5,
        color="#005a32",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0faf0", edgecolor="#a1d99b"),
    )
    ax.set_title("C. Chameleon llm.32: Patch t vs. Next Patch t+1", fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylabel("Test R²_detail at llm.32")
    ax.set_ylim(-0.085, 0.275)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.4, loc="lower left", frameon=True, framealpha=0.92)

    # Also note Janus attention share cleanly in suptitle
    j_attn_share = (
        (janus_mlp["sites"]["llm.8"]["detail_ridge"]["r2_detail"] - janus_vq["llm_self_only"]["llm.8"]["r2_detail"])
        / (janus_mlp["sites"]["llm.8"]["detail_ridge"]["r2_detail"] - janus_vq["llm_self_only"]["llm.0"]["r2_detail"])
        * 100.0
    )
    fig.suptitle(
        f"Track A: Independent Replication of Discrete-VQ Causal Contextualization on Chameleon-7B "
        f"(Attn Share 100.2%-103.2% vs. Janus-Pro {j_attn_share:.1f}%)",
        fontsize=11.4,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = FIGS / "track_a_chameleon_vq_decomp.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    plot_track_a()
