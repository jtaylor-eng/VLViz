"""Mechanistic decomposition & symmetric detail-MLP control figure for Janus-Pro-7B (e004/e005).
Reads committed JSON/CSV outputs from agg/ (split_seed=0, test split, patch=9).
Usage: ~/.venvs/nanogpt/bin/python plot_mechanistic.py [--out figures/e004_mechanistic_decomp.png]"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C_SIG = "#eb6834"
C_VQ = "#2a78d6"
C_DARK = "#1c4e8a"
C_GREEN = "#2b8a57"
C_GRAY = "#7a7974"


def load_v2_s0(model: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with open(HERE / "agg" / model / "v2_s0" / "metrics_agg.csv") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test" and r["readout"] == "dense":
                out.setdefault(r["site"], {})[r["metric"]] = float(r["value"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "figures" / "e004_mechanistic_decomp.png"))
    a = ap.parse_args()

    vq_s0 = load_v2_s0("janus_pro_7b_vq")
    vq_decomp = json.loads((HERE / "agg" / "janus_pro_7b_vq" / "v2_vq_decomp.json").read_text())
    vq_mlp = json.loads((HERE / "agg" / "janus_pro_7b_vq" / "v2_detail_mlp_check.json").read_text())["sites"]
    sig_mlp = json.loads((HERE / "agg" / "janus_pro_7b_siglip" / "v2_detail_mlp_check.json").read_text())["sites"]

    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), facecolor=BG, gridspec_kw={"width_ratios": [1.22, 1.0]})

    # --- Panel A: Mechanistic decomposition of VQ llm.0 -> llm.8 dense rebound ---
    ax1.set_facecolor(BG)
    labels_a = [
        "vq.2\n(8-d code)",
        "16,384-code\nlookup E[Y|c]",
        "llm.0\n(single code)",
        "llm.8\nself-only attn",
        "llm.8\ncausal ridge",
        "llm.8\ncausal MLP",
        "vq.decode\n(native VQ)",
    ]
    r2_mean_a = [
        vq_s0["vq.2"]["r2_mean"],
        vq_decomp["codebook_lookup"]["per_component_alpha"]["r2_mean"],
        vq_s0["llm.0"]["r2_mean"],
        vq_decomp["llm_self_only"]["llm.8"]["r2_mean"],
        vq_s0["llm.8"]["r2_mean"],
        np.nan,  # MLP ran on within-cell detail residual only
        vq_decomp["vq_decode"]["r2_mean"],
    ]
    r2_det_a = [
        vq_s0["vq.2"]["r2_detail"],
        vq_decomp["codebook_lookup"]["per_component_alpha"]["r2_detail"],
        vq_s0["llm.0"]["r2_detail"],
        vq_decomp["llm_self_only"]["llm.8"]["r2_detail"],
        vq_s0["llm.8"]["r2_detail"],
        vq_mlp["llm.8"]["detail_mlp"]["r2_detail"],
        vq_decomp["vq_decode"]["r2_detail"],
    ]

    x = np.arange(len(labels_a))
    w = 0.36
    for i in range(len(labels_a)):
        det_col = C_GREEN if i == 6 else (C_DARK if i == 5 else (C_GRAY if i in (1, 3) else C_VQ))
        mean_col = "#9ec3ea" if i not in (1, 3, 6) else ("#b8c2be" if i in (1, 3) else "#9ed2b4")
        if not np.isnan(r2_mean_a[i]):
            ax1.bar(x[i] - w / 2, r2_mean_a[i], width=w, color=mean_col, edgecolor=BG, lw=0.7,
                    label="cell-mean R2" if i == 0 else None)
            ax1.text(x[i] - w / 2, r2_mean_a[i] + 0.015, f"{r2_mean_a[i]:.2f}", ha="center", va="bottom",
                     fontsize=7.5, color=MUTED)
            det_x = x[i] + w / 2
        else:
            det_x = x[i]
        ax1.bar(det_x, r2_det_a[i], width=w, color=det_col, edgecolor=BG, lw=0.7,
                label="within-cell detail R2" if i == 0 else None)
        ax1.text(det_x, r2_det_a[i] + 0.015, f"{r2_det_a[i]:.3f}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold" if i in (3, 4, 5, 6) else "normal", color=INK)

    # Highlight causal attention jump & native ceiling
    ax1.axhline(vq_decomp["vq_decode"]["r2_detail"], color=C_GREEN, lw=1.1, ls="--", alpha=0.8)
    ax1.annotate(
        "+0.248 detail (98.9% of jump)\nfrom causal img-to-img attn",
        xy=(4 + w / 2, r2_det_a[4] + 0.07),
        xytext=(0.85, 0.74),
        fontsize=8.2,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef4fb", ec=C_VQ, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_VQ, lw=1.2, connectionstyle="arc3,rad=-0.16"),
    )
    ax1.annotate(
        "97.7% of native\nvq.decode ceiling",
        xy=(5, r2_det_a[5] + 0.06),
        xytext=(4.42, 0.87),
        fontsize=8.0,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#edf7f1", ec=C_GREEN, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=7.8)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("test-split R2 (patch=9)")
    ax1.set_title("A. Decomposing VQ's llm.0 -> llm.8 pixel rebound (seed 0)", loc="left", fontsize=10, color=INK, fontweight="bold")
    ax1.grid(axis="y", color=GRID, lw=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.3)

    # --- Panel B: Linear ridge vs 2048-unit GELU MLP detail R2 on both routes ---
    ax2.set_facecolor(BG)
    sites_b = [
        ("SigLIP\nvit.12", sig_mlp["vit.12"], C_SIG),
        ("SigLIP\nvit.24", sig_mlp["vit.24"], C_SIG),
        ("SigLIP\nllm.0", sig_mlp["llm.0"], C_SIG),
        ("SigLIP\nllm.8", sig_mlp["llm.8"], C_SIG),
        ("SigLIP\nllm.30", sig_mlp["llm.30"], C_SIG),
        ("VQ\nvq.0", vq_mlp["vq.0"], C_VQ),
        ("VQ\nvq.2", vq_mlp["vq.2"], C_VQ),
        ("VQ\nllm.0", vq_mlp["llm.0"], C_VQ),
        ("VQ\nllm.8", vq_mlp["llm.8"], C_VQ),
        ("VQ\nllm.30", vq_mlp["llm.30"], C_VQ),
    ]
    xb = np.arange(len(sites_b))
    xb = np.where(xb >= 5, xb + 0.45, xb)  # visual gap between SigLIP and VQ
    wb = 0.36
    for i, (lab, rec, col) in enumerate(sites_b):
        vr = rec["detail_ridge"]["r2_detail"]
        vm = rec["detail_mlp"]["r2_detail"]
        ax2.bar(xb[i] - wb / 2, vr, width=wb, color=col, alpha=0.45, edgecolor=col, lw=0.8,
                label="linear ridge" if i == 5 else None)
        ax2.bar(xb[i] + wb / 2, vm, width=wb, color=col, alpha=0.95, edgecolor=BG, lw=0.7,
                label="2048-GELU MLP" if i == 5 else None)
        hi = max(vr, vm)
        y_txt = hi + 0.015 if i not in (8, 9) else hi + 0.022
        ax2.text(xb[i] + wb / 2, y_txt, f"{vm:.2f}", ha="center", va="bottom", fontsize=7.3,
                 color=INK if hi > 0.05 else MUTED, fontweight="bold" if i in (0, 8, 9) else "normal")

    ax2.axvline(4.725, color=MUTED, lw=0.9, ls=(0, (2, 3)))
    ax2.axhline(vq_decomp["vq_decode"]["r2_detail"], color=C_GREEN, lw=1.0, ls="--", alpha=0.75)
    ax2.text(xb[0] - 0.35, vq_decomp["vq_decode"]["r2_detail"] + 0.012, "native vq.decode ceiling (0.499)",
             ha="left", va="bottom", fontsize=7.6, color=C_GREEN)

    ax2.annotate(
        "SigLIP erases detail\nvit.12 -> vit.24\n(even nonlinearly)",
        xy=(xb[2], 0.05),
        xytext=(xb[1] + 0.15, 0.36),
        fontsize=8.0,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#fdf1ec", ec=C_SIG, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_SIG, lw=1.1),
    )
    ax2.annotate(
        "llm.8 -> llm.30:\n98% MLP retention\n(nonlinear re-encoding)",
        xy=(xb[9] + wb / 2, 0.54),
        xytext=(xb[6] + 0.15, 0.595),
        fontsize=7.8,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef4fb", ec=C_VQ, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_VQ, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in sites_b], fontsize=7.4)
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel("within-cell detail R2 (patch=9)")
    ax2.set_title("B. Linear ridge vs 2048-GELU MLP detail control (seed 0)", loc="left", fontsize=10, color=INK, fontweight="bold")
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.3)

    fig.suptitle(
        "Janus-Pro-7B mechanistic controls: causal LLM self-attention acts as an implicit VQ decoder; SigLIP discards detail before the LLM",
        x=0.015,
        y=0.985,
        ha="left",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
