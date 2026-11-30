"""Plot e004 cross-image resample-patching and per-injection zero vs mean ablation figures."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parents[2] / "runs"
OUT_RESAMPLE = ROOT / "figures" / "e004_resample_patching.png"
OUT_ZVM = ROOT / "figures" / "e004_zero_vs_mean.png"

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


def plot_resample(res: dict) -> None:
    xs = np.arange(len(LLM_SITES))
    xlabels = [s.replace("llm.", "") for s in LLM_SITES]

    plt.rcParams.update({"font.size": 9.0})
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.0), dpi=160)

    # Panel A: Dense detail R^2 (host vs donor for patch_ds0 & patch_ds_all vs none)
    ax = axes[0, 0]
    ax.plot(xs, [res[("none", s, "host", "dense", "r2_detail")] for s in LLM_SITES],
            color="#111111", lw=2.2, marker="o", ms=4.2, label="none (host)")
    ax.plot(xs, [res[("patch_ds0", s, "donor", "dense", "r2_detail")] for s in LLM_SITES],
            color="#1f77b4", lw=2.1, marker="D", ms=4.2, label="patch_ds0 (donor)")
    ax.plot(xs, [res[("patch_ds0", s, "host", "dense", "r2_detail")] for s in LLM_SITES],
            color="#1f77b4", lw=1.6, ls="--", marker="D", ms=3.5, alpha=0.8, label="patch_ds0 (host)")
    ax.plot(xs, [res[("patch_ds_all", s, "donor", "dense", "r2_detail")] for s in LLM_SITES],
            color="#d62728", lw=2.1, marker="s", ms=4.2, label="patch_ds_all (donor)")
    ax.plot(xs, [res[("patch_ds_all", s, "host", "dense", "r2_detail")] for s in LLM_SITES],
            color="#d62728", lw=1.6, ls="--", marker="s", ms=3.5, alpha=0.8, label="patch_ds_all (host)")
    ax.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.06)
    ax.set_title("A. Dense detail R² (frozen probe: host vs donor)")
    ax.set_ylabel("r2_detail (test, 987 pairs)")
    ax.set_ylim(-0.24, 0.24)
    ax.legend(fontsize=7.5, loc="lower right", ncol=1, frameon=True)
    ax.annotate("llm.1: donor +0.188\nvs host -0.173", xy=(1, 0.1883), xytext=(4.8, 0.190),
                fontsize=7.6, color="#1f77b4", arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9))

    # Panel B: Dense detail projection slope (additive decomposition: host + donor = baseline)
    ax = axes[0, 1]
    for cond, label, color, mk in [
        ("patch_ds0", "patch_ds0", "#1f77b4", "D"),
        ("patch_ds1", "patch_ds1", "#2ca02c", "v"),
        ("patch_ds2", "patch_ds2", "#9467bd", "P"),
        ("patch_ds_all", "patch_ds_all", "#d62728", "s"),
    ]:
        ax.plot(xs, [res[(cond, s, "donor", "dense", "corr_detail")] for s in LLM_SITES],
                color=color, lw=2.0, marker=mk, ms=4.3, label=f"{label} (donor r)")
    ax.plot(xs, [res[("patch_ds_all", s, "host", "dense", "corr_detail")] for s in LLM_SITES],
            color="#d62728", lw=1.6, ls="--", marker="s", ms=3.5, alpha=0.8, label="patch_ds_all (host r)")
    ax.plot(xs, [res[("none", s, "host", "dense", "corr_detail")] for s in LLM_SITES],
            color="#111111", lw=2.0, ls=":", marker="o", ms=3.8, label="none (host r)")
    ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.06)
    ax.set_title("B. Dense detail Pearson r (per-injection routing)")
    ax.set_ylabel("corr_detail (test)")
    ax.set_ylim(-0.02, 0.50)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)

    # Panel C: Dense r2_mean crossover (donor wins llm.1-14, host recovers llm.18-36)
    ax = axes[0, 2]
    ax.plot(xs, [res[("none", s, "host", "dense", "r2_mean")] for s in LLM_SITES],
            color="#111111", lw=2.2, marker="o", ms=4.2, label="none (host)")
    ax.plot(xs, [res[("patch_ds0", s, "donor", "dense", "r2_mean")] for s in LLM_SITES],
            color="#1f77b4", lw=2.0, marker="D", ms=4.2, label="patch_ds0 (donor)")
    ax.plot(xs, [res[("patch_ds_all", s, "donor", "dense", "r2_mean")] for s in LLM_SITES],
            color="#d62728", lw=2.1, marker="s", ms=4.2, label="patch_ds_all (donor)")
    ax.plot(xs, [res[("patch_ds_all", s, "host", "dense", "r2_mean")] for s in LLM_SITES],
            color="#d62728", lw=1.7, ls="--", marker="s", ms=3.6, alpha=0.85, label="patch_ds_all (host)")
    ax.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.06)
    ax.set_title("C. Dense cell-mean R² (donor→host depth crossover)")
    ax.set_ylabel("r2_mean (test)")
    ax.set_ylim(-0.45, 0.75)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True)
    ax.annotate("host reclaims\nat llm.18–36", xy=(8, 0.170), xytext=(5.5, -0.35),
                fontsize=7.6, color="#d62728", arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))

    # Panel D: Semantic conflict p_choose_donor across all patching conditions
    ax = axes[1, 0]
    for cond, label, color, ls, mk in [
        ("none", "none (floor)", "#111111", ":", "o"),
        ("patch_ds0", "patch_ds0", "#1f77b4", "-", "D"),
        ("patch_ds1", "patch_ds1", "#2ca02c", "-.", "v"),
        ("patch_ds2", "patch_ds2", "#9467bd", "-", "P"),
        ("patch_ds_all", "patch_ds_all", "#d62728", "-", "s"),
    ]:
        ax.plot(xs, [res[(cond, s, "conflict", "semantic", "p_choose_donor")] for s in LLM_SITES],
                color=color, ls=ls, lw=2.0, marker=mk, ms=4.3, label=label)
    ax.axhline(0.5, color="#666666", lw=0.9, ls="--")
    ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.06)
    ax.set_title("D. Semantic conflict: P(choose donor over host)")
    ax.set_ylabel("p_choose_donor (forced choice)")
    ax.set_ylim(0.0, 0.75)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax.annotate("transient donor flip:\n0.679 at llm.3 → 0.091 at llm.36",
                xy=(3, 0.6794), xytext=(7.2, 0.42), fontsize=7.6, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))

    # Panel E: Semantic macro-F1 under frozen baseline probes (host vs donor + mean/zero ablation)
    ax = axes[1, 1]
    ax.plot(xs, [res[("none", s, "host", "semantic", "macro_f1")] for s in LLM_SITES],
            color="#111111", lw=2.2, marker="o", ms=4.2, label="none (host)")
    ax.plot(xs, [res[("patch_ds0", s, "host", "semantic", "macro_f1")] for s in LLM_SITES],
            color="#1f77b4", lw=1.8, marker="D", ms=4.0, label="patch_ds0 (host)")
    ax.plot(xs, [res[("patch_ds_all", s, "host", "semantic", "macro_f1")] for s in LLM_SITES],
            color="#d62728", lw=2.1, marker="s", ms=4.2, label="patch_ds_all (host)")
    ax.plot(xs, [res[("patch_ds_all", s, "donor", "semantic", "macro_f1")] for s in LLM_SITES],
            color="#d62728", lw=1.7, ls="--", marker="s", ms=3.5, alpha=0.85, label="patch_ds_all (donor)")
    ax.plot(xs, [res[("mean_ds_all", s, "host", "semantic", "macro_f1")] for s in LLM_SITES],
            color="#ff7f0e", lw=1.7, ls="-.", marker="^", ms=4.0, label="mean_ds_all (frozen)")
    ax.plot(xs, [res[("zero_ds_all", s, "host", "semantic", "macro_f1")] for s in LLM_SITES],
            color="#8c564b", lw=1.7, ls=":", marker="v", ms=4.0, label="zero_ds_all (frozen)")
    ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.06)
    ax.set_title("E. Frozen baseline semantic probe (macro-F1)")
    ax.set_ylabel("macro_f1 (frozen e002 probe)")
    ax.set_ylim(0.0, 0.74)
    ax.legend(fontsize=7.3, loc="lower right", frameon=True)
    ax.annotate("frozen zero > mean\n(0.649 vs 0.621)", xy=(12, 0.6493), xytext=(6.6, 0.42),
                fontsize=7.5, color="#8c564b", arrowprops=dict(arrowstyle="->", color="#8c564b", lw=0.9))

    # Panel F: Logit-lens verbalizability (host vs donor under patch_ds_all & ablations)
    ax = axes[1, 2]
    ax.plot(xs, [res[("none", s, "host", "lens_logit", "obj_hit")] for s in LLM_SITES],
            color="#111111", lw=2.2, marker="o", ms=4.2, label="none (host)")
    ax.plot(xs, [res[("patch_ds_all", s, "host", "lens_logit", "obj_hit")] for s in LLM_SITES],
            color="#d62728", lw=2.1, marker="s", ms=4.2, label="patch_ds_all (host)")
    ax.plot(xs, [res[("patch_ds_all", s, "donor", "lens_logit", "obj_hit")] for s in LLM_SITES],
            color="#d62728", lw=1.6, ls="--", marker="s", ms=3.5, alpha=0.85, label="patch_ds_all (donor)")
    ax.plot(xs, [res[("mean_ds_all", s, "host", "lens_logit", "obj_hit")] for s in LLM_SITES],
            color="#ff7f0e", lw=1.7, ls="-.", marker="^", ms=4.0, label="mean_ds_all (host)")
    ax.plot(xs, [res[("zero_ds_all", s, "host", "lens_logit", "obj_hit")] for s in LLM_SITES],
            color="#8c564b", lw=1.7, ls=":", marker="v", ms=4.0, label="zero_ds_all (host)")
    ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.06)
    ax.set_title("F. Logit-lens object hit (host vs donor)")
    ax.set_ylabel("lens_logit obj_hit (test)")
    ax.set_ylim(-0.01, 0.48)
    ax.legend(fontsize=7.5, loc="upper left", frameon=True)
    ax.annotate("llm.32: host 0.366\nvs donor 0.031", xy=(11, 0.3665), xytext=(5.4, 0.36),
                fontsize=7.6, color="#d62728", arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))

    for ax in axes.flat:
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=8.2)
        ax.set_xlabel("LLM layer index")
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Qwen3-VL-8B DeepStack Cross-Image Resample-Patching (e004, 987 exact-grid test pairs, frozen e002 probes)",
        fontsize=12.0, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    OUT_RESAMPLE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_RESAMPLE)
    plt.close(fig)
    print(f"wrote {OUT_RESAMPLE}")


def plot_zero_vs_mean() -> None:
    base = load_v2(RUNS / "e002/metrics.csv")
    pairs = [
        ("ds.0", load_v2(RUNS / "e003/mean_ds0/metrics.csv"), load_v2(RUNS / "e004/zero_ds0/metrics.csv"), "#1f77b4"),
        ("ds.1", load_v2(RUNS / "e003/mean_ds1/metrics.csv"), load_v2(RUNS / "e004/zero_ds1/metrics.csv"), "#2ca02c"),
        ("ds.2", load_v2(RUNS / "e003/mean_ds2/metrics.csv"), load_v2(RUNS / "e004/zero_ds2/metrics.csv"), "#9467bd"),
        ("all", load_v2(RUNS / "e003/mean_ds_all/metrics.csv"), load_v2(RUNS / "e003/zero_ds_all/metrics.csv"), "#d62728"),
    ]

    plt.rcParams.update({"font.size": 9.2})
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.3), dpi=160)
    labels = [p[0] for p in pairs]
    colors = [p[3] for p in pairs]
    x = np.arange(len(labels))

    # Panel A: Max |zero - mean| r2_detail on llm.1-9 (pure invariance check)
    ax = axes[0]
    vals = [
        max(abs(z[(s, "dense", "r2_detail")] - m[(s, "dense", "r2_detail")])
            for s in ["llm.1", "llm.2", "llm.3", "llm.4", "llm.5", "llm.9"])
        for _, m, z, _ in pairs
    ]
    bars = ax.bar(x, vals, color=colors, alpha=0.85, edgecolor="#222222", lw=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0002, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_ylim(0, 0.006)
    ax.axhline(0.005, color="#666666", ls="--", lw=0.8, label="0.005 threshold")
    ax.set_title("A. Max |zero - mean| r2_detail\n(llm.1–llm.9)")
    ax.set_ylabel("abs delta r2_detail")
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel B: llm.1 text_kl delta (zero - mean) vs baseline
    ax = axes[1]
    vals = [z[("llm.1", "lens_text", "kl")] - m[("llm.1", "lens_text", "kl")] for _, m, z, _ in pairs]
    bars = ax.bar(x, vals, color=colors, alpha=0.85, edgecolor="#222222", lw=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.06, f"{v:+.2f}", ha="center", va="top", fontsize=8.0)
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_ylim(-1.85, 0.20)
    ax.set_title("B. llm.1 text-lens KL shift\n(zero - mean, nats)")
    ax.set_ylabel("delta KL (nats)")

    # Panel C: llm.36 macro_f1 shift (zero - mean) — super-additivity!
    ax = axes[2]
    vals = [z[("llm.36", "semantic", "macro_f1")] - m[("llm.36", "semantic", "macro_f1")] for _, m, z, _ in pairs]
    bars = ax.bar(x, vals, color=colors, alpha=0.85, edgecolor="#222222", lw=0.8)
    for b, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.0008 if v >= 0 else -0.0008
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.4f}", ha="center", va=va, fontsize=8.0)
    sum_single = sum(vals[:3])
    ax.axhline(sum_single, color="#555555", ls="--", lw=1.0, label=f"sum(ds.0+1+2) = {sum_single:+.4f}")
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_ylim(-0.008, 0.034)
    ax.set_title("C. llm.36 macro-F1 shift\n(zero - mean; 4.3x super-additive)")
    ax.set_ylabel("delta macro_f1")
    ax.legend(fontsize=7.6, loc="upper left")

    # Panel D: llm.36 logit_obj_hit shift (zero - mean) — super-additivity!
    ax = axes[3]
    vals = [z[("llm.36", "lens_logit", "obj_hit")] - m[("llm.36", "lens_logit", "obj_hit")] for _, m, z, _ in pairs]
    bars = ax.bar(x, vals, color=colors, alpha=0.85, edgecolor="#222222", lw=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:+.4f}", ha="center", va="bottom", fontsize=8.0)
    sum_single = sum(vals[:3])
    ax.axhline(sum_single, color="#555555", ls="--", lw=1.0, label=f"sum(ds.0+1+2) = {sum_single:+.4f}")
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_ylim(-0.005, 0.098)
    ax.set_title("D. llm.36 logit-lens obj_hit shift\n(zero - mean; 1.8x super-additive)")
    ax.set_ylabel("delta obj_hit")
    ax.legend(fontsize=7.6, loc="upper left")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.0)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Constant DeepStack Bias Dissection: Zero vs Mean Ablation per Injection (e003+e004, split_seed=0; pairwise mean cosines +0.22 to +0.25)",
        fontsize=11.0, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    OUT_ZVM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_ZVM)
    plt.close(fig)
    print(f"wrote {OUT_ZVM}")


def main() -> None:
    res = load_resample(RUNS / "e004/resample/metrics.csv")
    plot_resample(res)
    plot_zero_vs_mean()


if __name__ == "__main__":
    main()
