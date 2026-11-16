"""e003 figure: the v1 probes rescored on test, per LLM layer (every 4th), one line per model.
Reads ./e003_summary.json (e003_tables.py). Writes ./figures/e003_rescore.png.
usage: ~/.venvs/nanogpt/bin/python e003_figure.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
S = json.loads((HERE / "e003_summary.json").read_text())
# fixed order: colour and marker follow the model, not its rank
MODELS = [
    ("prismatic_clip_224px", "CLIP 224", "#2a78d6", "o"),
    ("prismatic_siglip_224px", "SigLIP 224", "#eb6834", "s"),
    ("prismatic_dinov2_224px", "DINOv2 224", "#1baf7a", "^"),
    ("prismatic_in1k_224px", "IN1k ViT 224", "#eda100", "D"),
    ("prismatic_one_stage", "CLIP 336 one-stage", "#e87ba4", "v"),
    ("prismatic_full_ft_one_stage", "CLIP 336 full-ft", "#008300", "P"),
    ("llava15_7b", "LLaVA-1.5 (base run)", "#6250d6", "X"),
]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PANELS = [
    ("within-image acc minus majority-label oracle", lambda g, s: g(s, "semantic", "within_acc") - g(s, "semantic", "within_major"), (-0.02, 0.16)),
    ("dense R2, cell-mean colour", lambda g, s: g(s, "dense", "r2_mean"), (0, 1)),
    ("dense R2, within-cell detail", lambda g, s: g(s, "dense", "r2_detail"), (0, 1)),
    ("tuned lens top-5 hit", lambda g, s: g(s, "lens", "topk_hit"), (0, 0.3)),
    ("logit lens top-5 hit", lambda g, s: g(s, "lens_logit", "topk_hit"), (0, 0.3)),
]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), facecolor="#fcfcfb")
axes = axes.ravel()
for ax, (title, f, ylim) in zip(axes, PANELS):
    ax.set_facecolor("#fcfcfb")
    for key, label, colour, marker in MODELS:
        if key not in S:
            continue
        T = {tuple(k.split("|")): v for k, v in S[key]["test"].items()}
        g = lambda s, r, m: T.get((s, r, m), float("nan"))  # noqa: E731
        layers = sorted({int(k[0].split(".")[1]) for k in T if k[0].startswith("llm.") and int(k[0].split(".")[1]) % 4 == 0})
        ax.plot(layers, [f(g, f"llm.{i}") for i in layers], color=colour, marker=marker, lw=2, ms=5.5, mec="#fcfcfb", mew=0.8, label=label)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(0, 33, 4))
    ax.set_xlabel("LLM layer")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[5].axis("off")
handles, labels = axes[0].get_legend_handles_labels()
axes[5].legend(handles, labels, loc="center left", frameon=False, fontsize=10, title="model (v1 probes, box labels, test split, seed 0)", title_fontsize=9, alignment="left")
fig.suptitle("readouts-v2 e003, v1 probes rescored on test: beyond-context identity 0.06 to 0.12 at layer 32, detail R2 below 0.09, logit lens peaks at layers 24 to 28", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.96))
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "e003_rescore.png", dpi=150)
print("wrote", HERE / "figures" / "e003_rescore.png")
