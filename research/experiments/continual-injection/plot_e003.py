"""Plot e003 ablation curves across baseline, mean_ds_all, zero_ds_all, mean_ds0/1/2."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parents[2] / "runs"
OUT_PNG = ROOT / "figures" / "e003_ablation_curves.png"

CONDITIONS = [
    ("baseline", RUNS / "e002" / "metrics.csv", "baseline (e002)", "#111111", "-", "o", 2.3),
    ("mean_ds_all", RUNS / "e003" / "mean_ds_all" / "metrics.csv", "mean_ds_all", "#d62728", "-", "s", 2.1),
    ("zero_ds_all", RUNS / "e003" / "zero_ds_all" / "metrics.csv", "zero_ds_all", "#d62728", "--", "^", 1.7),
    ("mean_ds0", RUNS / "e003" / "mean_ds0" / "metrics.csv", "mean_ds0", "#1f77b4", "-", "D", 1.9),
    ("mean_ds1", RUNS / "e003" / "mean_ds1" / "metrics.csv", "mean_ds1", "#2ca02c", "-.", "v", 1.5),
    ("mean_ds2", RUNS / "e003" / "mean_ds2" / "metrics.csv", "mean_ds2", "#9467bd", ":", "P", 1.7),
]

LLM_SITES = [
    "llm.0", "llm.1", "llm.2", "llm.3", "llm.4", "llm.5",
    "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36",
]


def load_test_agg(path: Path) -> dict[tuple[str, str, str], float]:
    agg: dict[tuple[str, str, str], float] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["split"] == "test" and r["token_idx"] == "-1":
                agg[(r["site"], r["readout"], r["metric"])] = float(r["value"])
    return agg


def series(agg: dict, sites: list[str], readout: str, metric: str) -> list[float]:
    if metric == "within_margin":
        return [agg[(s, "semantic", "within_acc")] - agg[(s, "semantic", "within_major")] for s in sites]
    return [agg[(s, readout, metric)] for s in sites]


def main() -> None:
    loaded = {key: load_test_agg(path) for key, path, *_ in CONDITIONS}
    xs = np.arange(len(LLM_SITES))
    xlabels = [s.replace("llm.", "") for s in LLM_SITES]

    plt.rcParams.update({"font.size": 9.2})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=160)

    panels = [
        (axes[0, 0], "dense", "r2_detail", "A. Dense detail (r2_detail)", "r2_detail (test)", (-0.005, 0.235), LLM_SITES),
        (axes[0, 1], "dense", "r2_mean", "B. Dense cell mean (r2_mean)", "r2_mean (test)", (0.18, 0.72), LLM_SITES),
        (axes[0, 2], "semantic", "macro_f1", "C. Semantic macro-F1", "macro_f1 (test)", (0.565, 0.705), LLM_SITES),
        (axes[1, 0], "semantic", "within_margin", "D. Local semantic margin", "within_acc - within_major", (0.095, 0.170), LLM_SITES),
        (axes[1, 1], "lens_logit", "obj_hit", "E. Logit-lens object hit", "lens_logit obj_hit (test)", (-0.01, 0.48), LLM_SITES),
        (axes[1, 2], "lens_text", "kl", "F. Text-lens KL to final logits", "lens_text KL (nats)", (3.5, 14.5), LLM_SITES[:-1]),
    ]

    for ax, ro, met, title, ylabel, ylim, sites in panels:
        x = np.arange(len(sites))
        for key, _, label, color, ls, mk, lw in CONDITIONS:
            ax.plot(x, series(loaded[key], sites, ro, met), color=color, ls=ls, marker=mk, ms=4.5, lw=lw, label=label)
        ax.axvspan(0.5, 3.5, color="#d62728", alpha=0.07)
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("llm.", "") for s in sites], fontsize=8.3)
        ax.set_xlabel("LLM layer index")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)

    # Helpful annotations on key mechanistic findings
    axes[0, 0].annotate(
        "mean_ds0 bounces\nat llm.2 via ds.1 (+0.047)",
        xy=(2, loaded["mean_ds0"][("llm.2", "dense", "r2_detail")]),
        xytext=(6.6, 0.145),
        fontsize=7.8,
        color="#1f77b4",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9),
    )
    axes[0, 0].annotate(
        "mean/zero_ds_all\ncollapse to pre.0 (0.044)",
        xy=(1, loaded["mean_ds_all"][("llm.1", "dense", "r2_detail")]),
        xytext=(3.2, 0.012),
        fontsize=7.8,
        color="#d62728",
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
    )
    axes[0, 2].annotate(
        "ds.2 drives early\nF1 boost (-0.019)",
        xy=(5, loaded["mean_ds2"][("llm.5", "semantic", "macro_f1")]),
        xytext=(5.2, 0.615),
        fontsize=7.8,
        color="#9467bd",
        arrowprops=dict(arrowstyle="->", color="#9467bd", lw=0.9),
    )
    axes[0, 2].annotate(
        "zero_ds_all bias shift\n(+0.031 F1 at llm.36)",
        xy=(12, loaded["zero_ds_all"][("llm.36", "semantic", "macro_f1")]),
        xytext=(7.4, 0.690),
        fontsize=7.8,
        color="#d62728",
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
    )
    axes[1, 2].annotate(
        "mean_ds0: -0.60 nats\nzero_ds_all: -1.87 nats",
        xy=(1, loaded["zero_ds_all"][("llm.1", "lens_text", "kl")]),
        xytext=(3.2, 11.7),
        fontsize=7.8,
        color="#444444",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=6, fontsize=8.8, frameon=True)
    fig.suptitle(
        "Qwen3-VL-8B DeepStack Causal Ablation Sweep (e003, COCO val2017 3k/1k/1k, split_seed=0; shaded = DeepStack window)",
        fontsize=11.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
