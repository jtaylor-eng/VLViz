"""Generate e005 executive 4-panel synthesis figure for continual-injection REPORT.md."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parents[2] / "runs"
OUT_PNG = ROOT / "figures" / "e005_summary_synthesis.png"

LLM_SITES = [
    "llm.0", "llm.1", "llm.2", "llm.3", "llm.4", "llm.5",
    "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36",
]


def load_v2(path: Path) -> dict[tuple[str, str, str], float]:
    agg: dict[tuple[str, str, str], float] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["split"] == "test" and r["token_idx"] == "-1":
                agg[(r["site"], r["readout"], r["metric"])] = float(r["value"])
    return agg


def load_resample(path: Path) -> dict[tuple[str, str, str, str, str], float]:
    agg: dict[tuple[str, str, str, str, str], float] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            agg[(r["condition"], r["site"], r["role"], r["readout"], r["metric"])] = float(r["value"])
    return agg


def main() -> None:
    base = load_v2(RUNS / "e002/metrics.csv")
    m_all = load_v2(RUNS / "e003/mean_ds_all/metrics.csv")
    z_all = load_v2(RUNS / "e003/zero_ds_all/metrics.csv")
    m0 = load_v2(RUNS / "e003/mean_ds0/metrics.csv")
    res = load_resample(RUNS / "e004/resample/metrics.csv")

    xs = np.arange(len(LLM_SITES))
    xlabels = [s.replace("llm.", "") for s in LLM_SITES]

    plt.rcParams.update({"font.size": 9.3})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=160)

    # Panel A: Dense step-up, causal ablation, and Axis 1 ceiling comparison
    ax = axes[0, 0]
    ax.axhspan(0.012, 0.043, color="#2ca02c", alpha=0.12, label="Axis 1 LLM ceiling (CLIP/SigLIP/DINO/LLaVA)")
    ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.06)
    ax.plot(xs, [base[(s, "dense", "r2_detail")] for s in LLM_SITES],
            color="#111111", lw=2.4, marker="o", ms=4.8, label="baseline (DeepStack on)")
    ax.plot(xs, [m0[(s, "dense", "r2_detail")] for s in LLM_SITES],
            color="#1f77b4", lw=2.0, marker="D", ms=4.3, label="mean_ds0 (ds.1+ds.2 on)")
    ax.plot(xs, [m_all[(s, "dense", "r2_detail")] for s in LLM_SITES],
            color="#d62728", lw=2.2, marker="s", ms=4.5, label="mean_ds_all (all 3 ablated)")
    ax.plot(xs, [z_all[(s, "dense", "r2_detail")] for s in LLM_SITES],
            color="#d62728", lw=1.5, ls="--", marker="^", ms=3.8, label="zero_ds_all (all 3 zeroed)")
    ax.annotate("ds.0 step-up: +0.167\n(0.044 → 0.211)", xy=(1, 0.2111), xytext=(3.6, 0.200),
                fontsize=8.2, color="#111111", arrowprops=dict(arrowstyle="->", color="#111111", lw=1.0))
    ax.annotate("ds.1 bounce (+0.047)", xy=(2, 0.0893), xytext=(4.8, 0.098),
                fontsize=8.0, color="#1f77b4", arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9))
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_xlabel("LLM layer index")
    ax.set_ylabel("Within-cell dense detail (r2_detail, test)")
    ax.set_ylim(-0.005, 0.240)
    ax.set_title("A. DeepStack breaks Axis 1's LLM dense-detail ceiling (llm.1–14)")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel B: Division of labor on the injected vectors themselves (ds.0, ds.1, ds.2 vs llm.0)
    ax = axes[0, 1]
    sites_b = ["ds.0\n(ViT 8)", "ds.1\n(ViT 16)", "ds.2\n(ViT 24)", "llm.0\n(ViT 27)"]
    site_keys = ["ds.0", "ds.1", "ds.2", "llm.0"]
    xb = np.arange(len(sites_b))
    w = 0.26
    r2d = [base[(k, "dense", "r2_detail")] for k in site_keys]
    f1 = [base[(k, "semantic", "macro_f1")] for k in site_keys]
    wm = [base[(k, "semantic", "within_acc")] - base[(k, "semantic", "within_major")] for k in site_keys]
    b1 = ax.bar(xb - w, r2d, width=w, color="#1f77b4", edgecolor="#222222", lw=0.8, label="Dense r2_detail")
    b2 = ax.bar(xb, f1, width=w, color="#ff7f0e", edgecolor="#222222", lw=0.8, label="Semantic macro_f1")
    b3 = ax.bar(xb + w, wm, width=w, color="#9467bd", edgecolor="#222222", lw=0.8, label="Local within_margin")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.axhline(0.5895, color="#ff7f0e", ls=":", lw=1.0, label="Mask oracle macro_f1 (0.590)")
    ax.set_xticks(xb)
    ax.set_xticklabels(sites_b, fontsize=8.8)
    ax.set_ylabel("Test readout score")
    ax.set_ylim(0, 0.78)
    ax.set_title("B. Division of labor across injected vectors & main stream")
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel C: Resample-patching dual dissociation & transient semantic flip + self-correction
    ax = axes[1, 0]
    ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.06)
    ax.plot(xs, [res[("patch_ds0", s, "donor", "dense", "corr_detail")] for s in LLM_SITES],
            color="#1f77b4", lw=2.2, marker="D", ms=4.5, label="patch_ds0: donor dense corr_detail")
    ax.plot(xs, [res[("patch_ds0", s, "conflict", "semantic", "p_choose_donor")] for s in LLM_SITES],
            color="#1f77b4", lw=1.9, ls="--", marker="D", ms=3.8, label="patch_ds0: semantic P(donor)")
    ax.plot(xs, [res[("patch_ds_all", s, "donor", "dense", "corr_detail")] for s in LLM_SITES],
            color="#d62728", lw=2.2, marker="s", ms=4.5, label="patch_ds_all: donor dense corr_detail")
    ax.plot(xs, [res[("patch_ds_all", s, "conflict", "semantic", "p_choose_donor")] for s in LLM_SITES],
            color="#d62728", lw=2.0, ls="--", marker="s", ms=4.0, label="patch_ds_all: semantic P(donor)")
    ax.axhline(0.50, color="#666666", lw=0.9, ls=":")
    ax.annotate("patch_ds0 @ llm.1:\ndense r=+0.435, sem P(donor)=0.146",
                xy=(1, 0.4345), xytext=(6.7, 0.44), fontsize=7.9, color="#1f77b4",
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9))
    ax.annotate("patch_ds_all @ llm.3:\nsem P(donor)=0.679 → 0.091 @ llm.36",
                xy=(3, 0.6794), xytext=(6.0, 0.65), fontsize=7.9, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_xlabel("LLM layer index")
    ax.set_ylabel("Donor routing (Pearson r or P(choose donor))")
    ax.set_ylim(0.0, 0.76)
    ax.set_title("C. Resample-patching: ds.0 dense hijack vs transient semantic flip")
    ax.legend(fontsize=7.6, loc="center right", bbox_to_anchor=(0.99, 0.36), frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel D: Dual-pathway redundancy (frozen vs retrained mean_ds_all) + host-locked logit lens
    ax = axes[1, 1]
    ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.06)
    ax.plot(xs, [base[(s, "semantic", "macro_f1")] for s in LLM_SITES],
            color="#111111", lw=2.2, marker="o", ms=4.5, label="baseline semantic F1")
    ax.plot(xs, [m_all[(s, "semantic", "macro_f1")] for s in LLM_SITES],
            color="#2ca02c", lw=2.1, marker="s", ms=4.5, label="mean_ds_all F1 (retrained probe)")
    ax.plot(xs, [res[("mean_ds_all", s, "host", "semantic", "macro_f1")] for s in LLM_SITES],
            color="#ff7f0e", lw=2.1, ls="--", marker="^", ms=4.5, label="mean_ds_all F1 (frozen baseline probe)")
    ax.plot(xs, [res[("patch_ds_all", s, "host", "lens_logit", "obj_hit")] for s in LLM_SITES],
            color="#9467bd", lw=2.0, marker="P", ms=4.5, label="patch_ds_all: host logit-lens obj_hit")
    ax.plot(xs, [res[("patch_ds_all", s, "donor", "lens_logit", "obj_hit")] for s in LLM_SITES],
            color="#9467bd", lw=1.6, ls=":", marker="P", ms=3.8, label="patch_ds_all: donor logit-lens obj_hit")
    ax.annotate("retrained recovers +0.203 F1\n(host semantics in parallel subspace)",
                xy=(3, 0.448), xytext=(4.4, 0.34), fontsize=7.9, color="#ff7f0e",
                arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=0.9))
    ax.annotate("llm.32 logit lens:\nhost 0.366 vs donor 0.031",
                xy=(11, 0.3665), xytext=(5.6, 0.14), fontsize=7.9, color="#9467bd",
                arrowprops=dict(arrowstyle="->", color="#9467bd", lw=0.9))
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_xlabel("LLM layer index")
    ax.set_ylabel("Macro-F1 / logit-lens obj_hit (test)")
    ax.set_ylim(-0.02, 0.74)
    ax.set_title("D. Parallel-subspace redundancy & host-locked verbalizability")
    ax.legend(fontsize=7.5, loc="lower left", frameon=True)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Continual Injection (Qwen3-VL-8B DeepStack): Complete Mechanistic Summary (COCO val2017, split_seed=0, 7.24 GPU-h)",
        fontsize=12.2, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG)
    plt.close(fig)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
