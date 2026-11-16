"""e007 figure: the v2 protocol per site, one line per model (test split). With one seed the
line is that seed; with several it is the mean over split seeds and the band is +- 1 std.
Reads ./e007_summary.json (e007_tables.py). Writes ./figures/e007_v2_protocol.png.
usage: ~/.venvs/nanogpt/bin/python e007_figure.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
S = json.loads((HERE / "e007_summary.json").read_text())["models"]
# fixed order: colour and marker follow the model (same as the e003 figure)
MODELS = [
    ("prismatic_clip_224px", "CLIP 224", "#2a78d6", "o"),
    ("prismatic_siglip_224px", "SigLIP 224", "#eb6834", "s"),
    ("prismatic_dinov2_224px", "DINOv2 224", "#1baf7a", "^"),
    ("prismatic_in1k_224px", "IN1k ViT 224", "#eda100", "D"),
    ("prismatic_one_stage", "CLIP 336 one-stage", "#e87ba4", "v"),
    ("prismatic_full_ft_one_stage", "CLIP 336 full-ft", "#008300", "P"),
    ("llava15_7b", "LLaVA-1.5", "#6250d6", "X"),
]
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# (title, metric in the summary, y range, LLM sites only)
PANELS = [
    ("within-image acc minus majority-label oracle (mask labels)", "within_minus_major", (-0.2, 0.2), False),
    ("dense R2, cell-mean colour", "r2_mean", (0, 1), False),
    ("dense R2, within-cell detail", "r2_detail", (0, 1), False),
    ("logit lens top-5 hit", "logit_top5", (0, 0.32), True),
    ("text-trained lens top-5 hit", "text_top5", (0, 0.32), True),
]
seeds = sorted({s for m in S.values() for s in m["seeds"]})

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fig, axes = plt.subplots(2, 3, figsize=(13.5, 7), facecolor=BG)
axes = axes.ravel()
for ax, (title, metric, ylim, llm_only) in zip(axes, PANELS):
    ax.set_facecolor(BG)
    for key, label, colour, marker in MODELS:
        if key not in S:
            continue
        sites = S[key]["llm_sites"] if llm_only else S[key]["sites"]
        per = S[key]["per_site"]
        mean = [per[s][metric + "_mean"] for s in sites]
        x = range(len(sites))
        ax.plot(x, mean, color=colour, marker=marker, lw=2, ms=5.5, mec=BG, mew=0.8, label=label)
        if per[sites[0]].get(metric + "_std") is not None:
            std = [per[s][metric + "_std"] for s in sites]
            ax.fill_between(x, [a - b for a, b in zip(mean, std)], [a + b for a, b in zip(mean, std)], color=colour, alpha=0.2, lw=0)
    n = 9 if llm_only else 14
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"L{4 * i}" for i in range(9)] if llm_only else ["0", "25", "50", "75", "100"] + [f"L{4 * i}" for i in range(9)], fontsize=8)
    ax.set_xlabel("LLM layer" if llm_only else "encoder depth (%), then LLM layer")
    if not llm_only:
        ax.axvline(4.5, color=MUTED, lw=0.8, ls=(0, (2, 3)))
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[5].axis("off")
handles, labels = axes[0].get_legend_handles_labels()
what = f"split seed {seeds[0]}" if len(seeds) == 1 else f"mean over split seeds {seeds}, band = 1 std"
axes[5].legend(handles, labels, loc="center left", frameon=False, fontsize=10, title=f"model (v2 protocol, test split, {what})", title_fontsize=9, alignment="left")
fig.suptitle("readouts-v2 e007, v2 protocol: identity beyond context +0.08 to +0.17 at LLM sites, R2 is cell-mean colour, object words peak at layers 24 to 28 under the logit lens", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(HERE / "figures" / "e007_v2_protocol.png", dpi=150)
print("wrote", HERE / "figures" / "e007_v2_protocol.png")
