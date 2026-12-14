"""Plot e002 baseline curves (dense, semantic, early-LLM zoom, lens) for Qwen3-VL-8B."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT.parents[2] / "runs" / "e002" / "metrics.csv"
MEANS_JSON = ROOT.parents[2] / "runs" / "e002" / "ds_means.json"
OUT_PNG = ROOT / "figures" / "e002_baseline_curves.png"


def load_test_agg(path: Path) -> dict[tuple[str, str, str], float]:
    agg: dict[tuple[str, str, str], float] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["split"] == "test" and r["token_idx"] == "-1":
                agg[(r["site"], r["readout"], r["metric"])] = float(r["value"])
    return agg


def main() -> None:
    agg = load_test_agg(CSV_PATH)
    means_meta = json.loads(MEANS_JSON.read_text()) if MEANS_JSON.exists() else {}

    vit_idx = [0, 7, 9, 14, 17, 20, 25, 27]
    vit_sites = [f"vit.{i}" for i in vit_idx]
    vit_x = [i / 27.0 for i in vit_idx]

    llm_idx = [0, 1, 2, 3, 4, 5, 9, 14, 18, 23, 27, 32, 36]
    llm_sites = [f"llm.{i}" for i in llm_idx]
    llm_off = 1.28
    llm_x = [llm_off + i / 36.0 for i in llm_idx]

    ds_sites = ["ds.0", "ds.1", "ds.2"]
    ds_x = [llm_off + (k + 0.5) / 36.0 for k in range(3)]

    def vals(sites, ro, m):
        return [agg[(s, ro, m)] for s in sites]

    def margins(sites):
        return [agg[(s, "semantic", "within_acc")] - agg[(s, "semantic", "within_major")] for s in sites]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    plt.rcParams.update({"font.size": 9.5})

    # Panel A: Dense reconstruction across ViT + LLM
    ax = axes[0, 0]
    ax.plot(vit_x, vals(vit_sites, "dense", "r2_detail"), "o-", color="#1f77b4", lw=2, label="r2_detail (ViT/LLM)")
    ax.plot(llm_x, vals(llm_sites, "dense", "r2_detail"), "o-", color="#1f77b4", lw=2)
    ax.plot(vit_x, vals(vit_sites, "dense", "r2_mean"), "s--", color="#ff7f0e", lw=1.6, alpha=0.85, label="r2_mean (ViT/LLM)")
    ax.plot(llm_x, vals(llm_sites, "dense", "r2_mean"), "s--", color="#ff7f0e", lw=1.6, alpha=0.85)
    ax.scatter(ds_x, vals(ds_sites, "dense", "r2_detail"), marker="*", s=130, color="#d62728", zorder=5, label="ds.0/1/2 r2_detail")
    ax.scatter(ds_x, vals(ds_sites, "dense", "r2_mean"), marker="^", s=70, color="#9467bd", zorder=5, label="ds.0/1/2 r2_mean")
    ax.axvline(1.14, color="gray", ls=":", lw=1.2)
    ax.axvspan(llm_off, llm_off + 3 / 36.0, color="#d62728", alpha=0.09, label="DeepStack window")
    for idx_v, tag in [(9, "v9->ds0"), (17, "v17->ds1"), (25, "v25->ds2")]:
        ax.axvline(idx_v / 27.0, color="#d62728", ls=":", lw=0.8, alpha=0.45)
    ax.annotate("ds.0 (0.309)", xy=(ds_x[0], agg[("ds.0", "dense", "r2_detail")]),
                xytext=(llm_off + 0.22, 0.34), fontsize=8.5, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))
    ax.annotate("llm.1 (0.211)", xy=(llm_x[1], agg[("llm.1", "dense", "r2_detail")]),
                xytext=(llm_off + 0.25, 0.22), fontsize=8.5, color="#1f77b4",
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9))
    ax.set_xticks([0, 0.5, 1.0, llm_off, llm_off + 0.5, llm_off + 1.0])
    ax.set_xticklabels(["ViT 0%", "ViT 50%", "ViT 100%", "LLM 0%", "LLM 50%", "LLM 100%"])
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Dense R² (test)")
    ax.set_title("A. Dense reconstruction: DeepStack injects r2_detail at llm.1")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)

    # Panel B: Semantic readouts across ViT + LLM
    ax = axes[0, 1]
    ax.plot(vit_x, vals(vit_sites, "semantic", "macro_f1"), "o-", color="#2ca02c", lw=2, label="macro_f1")
    ax.plot(llm_x, vals(llm_sites, "semantic", "macro_f1"), "o-", color="#2ca02c", lw=2)
    ax.scatter(ds_x, vals(ds_sites, "semantic", "macro_f1"), marker="*", s=130, color="#d62728", zorder=5, label="ds.0/1/2 macro_f1")
    ax.axhline(agg[("llm.0", "semantic", "oracle_macro_f1")], color="#2ca02c", ls=":", lw=1.1, alpha=0.7, label="cell-majority oracle F1 (0.589)")
    ax2 = ax.twinx()
    ax2.plot(vit_x, margins(vit_sites), "s--", color="#8c564b", lw=1.6, alpha=0.85, label="within_margin")
    ax2.plot(llm_x, margins(llm_sites), "s--", color="#8c564b", lw=1.6, alpha=0.85)
    ax2.scatter(ds_x, margins(ds_sites), marker="^", s=70, color="#e377c2", zorder=5, label="ds.0/1/2 within_margin")
    ax2.axhline(0.0, color="#8c564b", ls=":", lw=0.8, alpha=0.5)
    ax.axvline(1.14, color="gray", ls=":", lw=1.2)
    ax.axvspan(llm_off, llm_off + 3 / 36.0, color="#d62728", alpha=0.09)
    ax.set_xticks([0, 0.5, 1.0, llm_off, llm_off + 0.5, llm_off + 1.0])
    ax.set_xticklabels(["ViT 0%", "ViT 50%", "ViT 100%", "LLM 0%", "LLM 50%", "LLM 100%"])
    ax.set_ylim(0.0, 0.78)
    ax2.set_ylim(-0.20, 0.22)
    ax.set_ylabel("Semantic macro-F1 (test)", color="#2ca02c")
    ax2.set_ylabel("within_acc − within_major", color="#8c564b")
    ax.set_title("B. Semantic readouts: ds.0 is low-semantic; ds.2 peaks at 0.686 F1")
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="lower right", framealpha=0.9)

    # Panel C: Zoomed early-LLM trajectory resolving pre.k -> +ds.k -> llm.{k+1}
    ax = axes[1, 0]
    seq_sites = ["llm.0", "pre.0", "llm.1", "pre.1", "llm.2", "pre.2", "llm.3", "llm.4", "llm.5", "llm.9", "llm.14", "llm.18"]
    xs = np.arange(len(seq_sites))
    ax.plot(xs, vals(seq_sites, "dense", "r2_detail"), "o-", color="#1f77b4", lw=2.2, label="residual r2_detail")
    ax.plot(xs, vals(seq_sites, "dense", "r2_mean"), "s--", color="#ff7f0e", lw=1.6, alpha=0.85, label="residual r2_mean")
    # Overlay ds.0, ds.1, ds.2 at midpoints between pre.k and llm.{k+1}
    ds_mid_x = [1.5, 3.5, 5.5]
    ax.scatter(ds_mid_x, vals(ds_sites, "dense", "r2_detail"), marker="*", s=150, color="#d62728", zorder=6, label="injected ds.k r2_detail")
    for k, mx in enumerate(ds_mid_x):
        ax.axvspan(mx - 0.5, mx + 0.5, color="#d62728", alpha=0.07)
        ratio = means_meta.get("sites", {}).get(f"ds.{k}", {}).get("ds_to_pre_norm_ratio_mean")
        lbl = f"+ds.{k}" + (f"\n({ratio:.2f}×)" if ratio else "")
        ax.text(mx, 0.85, lbl, ha="center", va="top", fontsize=7.8, color="#a01010")
    ax2 = ax.twinx()
    ax2.plot(xs, margins(seq_sites), "d-", color="#2ca02c", lw=1.8, label="residual within_margin")
    ax2.scatter(ds_mid_x, margins(ds_sites), marker="^", s=70, color="#2ca02c", edgecolor="black", lw=0.6, zorder=6, label="ds.k within_margin")
    ax.set_xticks(xs)
    ax.set_xticklabels(seq_sites, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 0.90)
    ax2.set_ylim(0.0, 0.24)
    ax.set_ylabel("Dense R² (test)")
    ax2.set_ylabel("within_acc − within_major", color="#2ca02c")
    ax.set_title("C. Early-LLM step-by-step: +ds.0 drives the entire r2_detail step-up (+0.167)")
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right", framealpha=0.92)

    # Panel D: Logit lens & text-trained lens across LLM depth
    ax = axes[1, 1]
    ax.plot(llm_idx, vals(llm_sites, "lens_logit", "obj_hit"), "o-", color="#1f77b4", lw=2, label="lens_logit obj_hit")
    ax.plot(llm_idx, vals(llm_sites, "lens_text", "obj_hit"), "s-", color="#d62728", lw=2, label="lens_text obj_hit")
    ax.plot(llm_idx, vals(llm_sites, "lens_text", "obj_hit_ctrl"), "s:", color="#d62728", lw=1.2, alpha=0.6, label="lens_text obj_hit_ctrl")
    ax2 = ax.twinx()
    ax2.plot(llm_idx[:-1], vals(llm_sites[:-1], "lens_text", "kl"), "^--", color="#7f7f7f", lw=1.4, alpha=0.8, label="lens_text KL (to final)")
    ax.axvspan(0, 3, color="#d62728", alpha=0.09, label="DeepStack window")
    ax.set_xlabel("LLM layer index")
    ax.set_ylabel("Object top-5 hit rate (test)")
    ax2.set_ylabel("lens_text KL (nats)", color="#555555")
    ax.set_ylim(-0.02, 0.56)
    ax2.set_ylim(0, 16)
    ax.set_title("D. Verbalizability: logit lens flat at llm.0–3; text_kl spikes at llm.1")
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right", framealpha=0.9)

    fig.suptitle("Qwen3-VL-8B Baseline DeepStack Readouts (e002, COCO val2017 3k/1k/1k, split_seed=0)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
