"""e005 figure: MLP vs ridge within-cell detail, and lstsq vs L-BFGS logistic (vs the v1 probe),
per cached site, test split. Reads ./e005_summary.json (e005_tables.py).
Writes ./figures/e005_mlp_logistic.png. usage: ~/.venvs/nanogpt/bin/python e005_figure.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
S = json.loads((HERE / "e005_summary.json").read_text())
MODELS = [("prismatic_siglip_224px", "SigLIP 224"), ("prismatic_clip_224px", "CLIP 224"), ("prismatic_dinov2_224px", "DINOv2 224")]
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# colour follows the readout in every panel (v1 and lstsq as in the e004 figure)
V1 = ("v1 probe (SGD)", "#2a78d6", "o")
LSTSQ = ("lstsq (one pass)", "#eb6834", "s")
LOGIT = ("logistic (L-BFGS)", "#1baf7a", "D")
RIDGE = ("ridge", MUTED, "s")
MLP = ("MLP 2048", "#6250d6", "o")
sem = lambda kind, field: lambda r: r[f"semantic_{kind}"][field]  # noqa: E731
ROWS = [
    ("dense R2, within-cell detail", (-0.05, 0.6), [(RIDGE, lambda r: r["ridge"]["r2_detail"]), (MLP, lambda r: r["mlp"]["r2_detail"])]),
    ("macro-F1, box labels", (0.2, 0.78), [(V1, sem("box", "v1_f1")), (LSTSQ, sem("box", "lstsq_f1")), (LOGIT, sem("box", "logistic_f1"))]),
    ("macro-F1, mask labels", (0.2, 0.78), [(LSTSQ, sem("mask", "lstsq_f1")), (LOGIT, sem("mask", "logistic_f1"))]),
]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fig, axes = plt.subplots(3, 3, figsize=(12, 9), facecolor=BG, sharex="col")
for col, (key, name) in enumerate(MODELS):
    per = S[key]["sites"]
    sites = list(per)
    n_vit = sum(s.startswith("vit.") for s in sites)
    for row, (title, ylim, series) in enumerate(ROWS):
        ax = axes[row, col]
        ax.set_facecolor(BG)
        for (label, colour, marker), get in series:
            ax.plot(range(len(sites)), [get(per[s]) for s in sites], color=colour, marker=marker, lw=2, ms=6, mec=BG, mew=0.8, label=label)
        ax.axvline(n_vit - 0.5, color=MUTED, lw=0.8, ls=(0, (2, 3)))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_ylim(*ylim)
        ax.set_title(f"{name}: {title}", loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(range(len(sites)))
        ax.set_xticklabels(sites)
        y_text = ylim[1] - 0.07 * (ylim[1] - ylim[0]) if row == 0 else ylim[0] + 0.04 * (ylim[1] - ylim[0])
        ax.text(n_vit - 0.6, y_text, "encoder", ha="right", color=MUTED, fontsize=8)
        ax.text(n_vit - 0.4, y_text, "LLM", ha="left", color=MUTED, fontsize=8)
        if col == 0:
            ax.legend(loc="lower right" if row else "center right", frameon=False, fontsize=9)
fig.suptitle("readouts-v2 e005, test split, seed 0: an MLP reads more within-cell detail than ridge only at 50 % encoder depth (none at the LLM sites);\nlogistic regression recovers the v1 probe's macro-F1, lstsq stays 0.03 to 0.11 below it under mask labels", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "e005_mlp_logistic.png", dpi=150)
print("wrote", HERE / "figures" / "e005_mlp_logistic.png")
