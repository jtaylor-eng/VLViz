"""Paired depth curves for Janus-Pro-7B continuous SigLIP vs discrete VQ routes (v2 protocol, test split).
Handles 1 seed (line) or multiple seeds (mean +- 1 std band).
Usage: ~/.venvs/nanogpt/bin/python plot_curves.py [--out figures/e002_siglip_vs_vq.png]"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

ROUTES = [
    ("janus_pro_7b_siglip", "SigLIP (continuous understanding)", "#eb6834", "s"),
    ("janus_pro_7b_vq", "VQ (discrete generation-context)", "#2a78d6", "o"),
]

LLM_SITES = ["llm.0", "llm.4", "llm.8", "llm.11", "llm.15", "llm.19", "llm.23", "llm.26", "llm.30"]
ENC_X = {
    "janus_pro_7b_siglip": (["vit.0", "vit.6", "vit.12", "vit.18", "vit.24"], [0.0, 1.0, 2.0, 3.0, 4.0]),
    "janus_pro_7b_vq": (["vq.0", "vq.1", "vq.2", "vq.3"], [0.0, 1.33, 2.67, 4.0]),
}
LLM_X = [5.0 + i for i in range(len(LLM_SITES))]


def load_run(run_dir: Path) -> dict[str, dict[str, float]]:
    raw = {}
    with open(run_dir / "metrics_agg.csv") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                raw[(r["site"], r["readout"], r["metric"])] = float(r["value"])
    sites = json.loads((run_dir / "manifest.json").read_text())["sites"]
    out = {}
    for s in sites:
        w_acc = raw[(s, "semantic", "within_acc")]
        w_maj = raw[(s, "semantic", "within_major")]
        d = {
            "macro_f1": raw[(s, "semantic", "macro_f1")],
            "oracle_macro_f1": raw[(s, "semantic", "oracle_macro_f1")],
            "within_margin": w_acc - w_maj,
            "r2_mean": raw[(s, "dense", "r2_mean")],
            "r2_detail": raw[(s, "dense", "r2_detail")],
        }
        if (s, "lens_logit", "topk_hit") in raw:
            d["logit_top5"] = raw[(s, "lens_logit", "topk_hit")]
            d["text_top5"] = raw[(s, "lens_text", "topk_hit")]
            d["logit_ctrl"] = raw[(s, "lens_logit", "topk_hit_ctrl")]
            d["text_ctrl"] = raw[(s, "lens_text", "topk_hit_ctrl")]
        out[s] = d
    return out


def collect(agg_dir: Path, seeds: list[int] | None):
    data = {}
    found_seeds = set()
    for model, _, _, _ in ROUTES:
        mdir = agg_dir / model
        runs = sorted(p for p in mdir.glob("v2_s*") if (p / "metrics_agg.csv").exists())
        if seeds is not None:
            runs = [p for p in runs if int(p.name.removeprefix("v2_s")) in seeds]
        by_seed = {}
        for p in runs:
            s = int(p.name.removeprefix("v2_s"))
            by_seed[s] = load_run(p)
            found_seeds.add(s)
        data[model] = by_seed
    return data, sorted(found_seeds)


def agg_series(by_seed: dict[int, dict], sites: list[str], metric: str):
    seeds = sorted(by_seed)
    vals = np.array([[by_seed[s][site][metric] for site in sites] for s in seeds], dtype=float)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0, ddof=1) if len(seeds) > 1 else None
    return mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "figures" / "e002_siglip_vs_vq.png"))
    ap.add_argument("--seeds", help="comma-separated seeds to include (default: all available)")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    data, found = collect(HERE / "agg", seeds)

    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
    })
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6), facecolor=BG)
    axes = axes.ravel()

    panels = [
        ("semantic: macro-F1 (dashed = mask oracle)", "macro_f1", (0.0, 0.78), False),
        ("semantic: within-image acc minus majority oracle", "within_margin", (-0.22, 0.20), False),
        ("dense R2: cell-mean colour", "r2_mean", (0.0, 1.05), False),
        ("dense R2: within-cell detail", "r2_detail", (0.0, 1.05), False),
        ("logit lens top-5 hit", "logit_top5", (0.0, 0.20), True),
        ("text-trained lens top-5 hit", "text_top5", (0.0, 0.20), True),
    ]

    for ax, (title, metric, ylim, llm_only) in zip(axes, panels):
        ax.set_facecolor(BG)
        for model, label, colour, marker in ROUTES:
            by_seed = data[model]
            if llm_only:
                sites = LLM_SITES
                x = np.arange(len(LLM_SITES))
                mean, std = agg_series(by_seed, sites, metric)
                ax.plot(x, mean, color=colour, marker=marker, lw=2.2, ms=5.5, mec=BG, mew=0.8, label=label)
                if std is not None:
                    ax.fill_between(x, mean - std, mean + std, color=colour, alpha=0.2, lw=0)
            else:
                enc_sites, enc_x = ENC_X[model]
                sites = enc_sites + LLM_SITES
                x = np.array(enc_x + LLM_X)
                mean, std = agg_series(by_seed, sites, metric)
                # Plot encoder and LLM segments separately with a light bridge across projector
                n_enc = len(enc_sites)
                ax.plot(x[:n_enc], mean[:n_enc], color=colour, marker=marker, lw=2.2, ms=5.5, mec=BG, mew=0.8, label=label)
                ax.plot(x[n_enc - 1 : n_enc + 1], mean[n_enc - 1 : n_enc + 1], color=colour, lw=1.2, ls=":")
                ax.plot(x[n_enc:], mean[n_enc:], color=colour, marker=marker, lw=2.2, ms=5.5, mec=BG, mew=0.8)
                if std is not None:
                    ax.fill_between(x[:n_enc], mean[:n_enc] - std[:n_enc], mean[:n_enc] + std[:n_enc], color=colour, alpha=0.2, lw=0)
                    ax.fill_between(x[n_enc:], mean[n_enc:] - std[n_enc:], mean[n_enc:] + std[n_enc:], color=colour, alpha=0.2, lw=0)

        if metric == "macro_f1":
            oracle_mean, _ = agg_series(data["janus_pro_7b_siglip"], ["llm.0"], "oracle_macro_f1")
            ax.axhline(oracle_mean[0], color=MUTED, lw=1.1, ls="--", label=f"mask oracle ({oracle_mean[0]:.3f})")

        if llm_only:
            ax.set_xticks(range(len(LLM_SITES)))
            ax.set_xticklabels([s.replace("llm.", "L") for s in LLM_SITES], fontsize=8)
            ax.set_xlabel("shared DeepSeek-LLM-7B layer")
        else:
            ax.set_xticks([0, 2, 4] + LLM_X)
            ax.set_xticklabels(["enc\n0%", "enc\n50%", "enc\n100%"] + [s.replace("llm.", "L") for s in LLM_SITES], fontsize=7.5)
            ax.axvline(4.5, color=MUTED, lw=0.9, ls=(0, (2, 3)))
            ax.set_xlabel("route encoder (vit.0..24 / vq.0..3), then shared LLM layer")

        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    what = f"split seed {found[0]}" if len(found) == 1 else f"mean +- 1 std over split seeds {found}"
    fig.suptitle(
        f"Janus-Pro-7B continuous SigLIP vs discrete VQ ({what}, v2 protocol, test split)",
        x=0.015,
        y=0.985,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.948), ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
