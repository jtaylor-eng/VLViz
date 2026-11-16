"""e004 figure: closed-form lstsq probe vs the v1 logistic probe per site, box labels, test split.
Reads ./e004_summary.json (e004_tables.py). Writes ./figures/e004_lstsq_vs_v1.png.
usage: ~/.venvs/nanogpt/bin/python e004_figure.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
S = json.loads((HERE / "e004_summary.json").read_text())
MODELS = [("prismatic_clip_224px", "CLIP 224"), ("prismatic_dinov2_224px", "DINOv2 224")]
# colour follows the solver in every panel
SOLVERS = [("v1", "v1 logistic probe (SGD, 8 epochs, LR selected)", "#2a78d6", "o"), ("lstsq", "lstsq onto one-hot (one pass)", "#eb6834", "s")]
ROWS = [("macro-F1", "{}_f1", (0, 0.72)), ("within-image acc minus majority-label oracle", "{}_within_minus_major", (-0.27, 0.16))]
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), facecolor=BG, sharex=True)
for col, (key, name) in enumerate(MODELS):
    per = S[key]["sites"]
    sites = list(per)
    n_vit = sum(s.startswith("vit.") for s in sites)
    for row, (title, field, ylim) in enumerate(ROWS):
        ax = axes[row, col]
        ax.set_facecolor(BG)
        for solver, label, colour, marker in SOLVERS:
            ax.plot(range(len(sites)), [per[s][field.format(solver)] for s in sites], color=colour, marker=marker, lw=2, ms=6, mec=BG, mew=0.8, label=label)
        ax.axvline(n_vit - 0.5, color=MUTED, lw=0.8, ls=(0, (2, 3)))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_ylim(*ylim)
        ax.set_title(f"{name}: {title}", loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(range(len(sites)))
        ax.set_xticklabels(sites, rotation=45, ha="right")
        y_text = ylim[0] + 0.04 * (ylim[1] - ylim[0])
        ax.text(n_vit - 0.65, y_text, "encoder", ha="right", color=MUTED, fontsize=8)
        ax.text(n_vit - 0.35, y_text, "LLM", ha="left", color=MUTED, fontsize=8)
axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), frameon=False, fontsize=9)
fig.suptitle("readouts-v2 e004, box labels, test split, seed 0: lstsq is 0.05 to 0.11 macro-F1 below the v1 probe at 25 to 100 % encoder depth, within 0.035 at LLM sites", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.96))
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "e004_lstsq_vs_v1.png", dpi=150)
print("wrote", HERE / "figures" / "e004_lstsq_vs_v1.png")
