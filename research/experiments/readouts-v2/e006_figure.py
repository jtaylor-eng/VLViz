"""e006 figure: top-5 hit at image positions per LLM layer under the v1 tuned lens, the logit
lens and the text-trained lens, one panel per model (test split, split seed 0, box labels).
Reads ./e006_summary.json (e006_tables.py). Writes ./figures/e006_text_lens.png.
usage: ~/.venvs/nanogpt/bin/python e006_figure.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
S = json.loads((HERE / "e006_summary.json").read_text())["models"]
MODELS = [("prismatic_clip_224px", "CLIP 224"), ("prismatic_siglip_224px", "SigLIP 224"), ("prismatic_dinov2_224px", "DINOv2 224"), ("prismatic_in1k_224px", "IN1k ViT 224"), ("prismatic_one_stage", "CLIP 336 one-stage"), ("prismatic_full_ft_one_stage", "CLIP 336 full-ft"), ("llava15_7b", "LLaVA-1.5")]
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# colour follows the lens in every panel
LENSES = [("lens", "tuned lens (v1, trained at image positions)", "#2a78d6", "o"), ("lens_logit", "logit lens", "#eb6834", "s"), ("lens_text", "text-trained lens", "#1baf7a", "D")]
LAYERS = list(range(0, 33, 4))

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), facecolor=BG, sharey=True)
axes = axes.ravel()
for ax, (key, name) in zip(axes, MODELS):
    ax.set_facecolor(BG)
    hit = S[key]["topk_hit"]
    for mode, label, colour, marker in LENSES:
        ax.plot(LAYERS, [hit[mode][f"llm.{i}"] for i in LAYERS], color=colour, marker=marker, lw=2, ms=5.5, mec=BG, mew=0.8, label=label)
    ax.set_title(name, loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, 0.3)
    ax.set_xticks(LAYERS)
    ax.set_xlabel("LLM layer")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("top-5 hit at image positions")
axes[4].set_ylabel("top-5 hit at image positions")
axes[7].axis("off")
handles, labels = axes[0].get_legend_handles_labels()
axes[7].legend(handles, labels, loc="center left", frameon=False, fontsize=10, title="lens (test split, seed 0)", title_fontsize=9, alignment="left")
fig.suptitle("readouts-v2 e006: the text-trained lens reads object words earlier than the logit lens (up to layer 16) and stays near the final layer's rate after it", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(HERE / "figures" / "e006_text_lens.png", dpi=150)
print("wrote", HERE / "figures" / "e006_text_lens.png")
