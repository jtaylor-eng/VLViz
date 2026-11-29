"""Figures from metrics.csv files. Model-agnostic: everything is a filter on the long table."""

import math
from collections import defaultdict
from pathlib import Path

from vlviz import results

# Categorical slots in fixed order (never cycled); ink and grid tokens for a light surface.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"

HEADLINE = [("semantic", "macro_f1", "Semantic: macro-F1"), ("dense", "r2", "Dense: R²"), ("lens", "topk_hit", "Verbalize: top-k hit")]


def _style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def depth_curves(csv_paths, out: str | Path, split: str = "test", view: str = "none", stages=None) -> None:
    """One panel per readout: headline metric vs normalized depth, one line per
    (model, condition, stage). More than 8 lines do not fit one palette: facet instead."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in results.read(*csv_paths) if r["split"] == split and r["view"] == view and r["token_idx"] == -1]
    rows = [r for r in rows if not stages or r["stage"] in stages]
    series = sorted({(r["model"], r["condition"], r["tag"], r["stage"]) for r in rows})
    if len(series) > len(SERIES):
        raise ValueError(f"{len(series)} series > {len(SERIES)} palette slots; plot fewer runs per figure")
    color = dict(zip(series, SERIES))

    has_v1_lens = any(r["readout"] == "lens" and r["metric"] == "topk_hit" for r in rows)
    is_v2 = not has_v1_lens and any(
        (r["readout"], r["metric"]) in {("dense", "r2_mean"), ("lens_logit", "topk_hit"), ("lens_text", "topk_hit"), ("semantic", "within_acc")}
        for r in rows
    )

    if is_v2:
        panels = [
            ("margin", "Semantic: within − major"),
            (("dense", "r2_mean"), "Dense: R² mean"),
            (("dense", "r2_detail"), "Dense: R² detail"),
            ("v2_lens", "Verbalize: logit (solid) / text (dash)"),
        ]
        fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 3.4), facecolor=SURFACE)
        for ax, (spec, title) in zip(axes, panels):
            _style(ax, title)
            ax.set_xlabel("normalized depth  ℓ / L", fontsize=8, color=MUTED)
            ax.set_xlim(-0.02, 1.02)
            for key in series:
                krows = [r for r in rows if (r["model"], r["condition"], r["tag"], r["stage"]) == key]
                label = " · ".join(filter(None, key))
                if spec == "margin":
                    wa = {r["depth_norm"]: r["value"] for r in krows if (r["readout"], r["metric"]) == ("semantic", "within_acc")}
                    wm = {r["depth_norm"]: r["value"] for r in krows if (r["readout"], r["metric"]) == ("semantic", "within_major")}
                    pts = sorted((d, wa[d] - wm[d]) for d in wa if d in wm)
                    if not pts:
                        pts = sorted((r["depth_norm"], r["value"]) for r in krows if (r["readout"], r["metric"]) == ("semantic", "macro_f1"))
                    if pts:
                        ax.plot(*zip(*pts), color=color[key], linewidth=2, marker="o", markersize=3, label=label)
                elif spec == "v2_lens":
                    pts_l = sorted((r["depth_norm"], r["value"]) for r in krows if (r["readout"], r["metric"]) == ("lens_logit", "topk_hit"))
                    pts_t = sorted((r["depth_norm"], r["value"]) for r in krows if (r["readout"], r["metric"]) == ("lens_text", "topk_hit"))
                    if pts_l:
                        ax.plot(*zip(*pts_l), color=color[key], linewidth=2, marker="o", markersize=3, label=label)
                    if pts_t:
                        ax.plot(*zip(*pts_t), color=color[key], linewidth=1.6, linestyle="--", marker="s", markersize=2.5, label=None if pts_l else label)
                else:
                    readout, metric = spec
                    pts = sorted((r["depth_norm"], r["value"]) for r in krows if (r["readout"], r["metric"]) == (readout, metric))
                    if pts:
                        ax.plot(*zip(*pts), color=color[key], linewidth=2, marker="o", markersize=3, label=label)
    else:
        fig, axes = plt.subplots(1, len(HEADLINE), figsize=(4.2 * len(HEADLINE), 3.4), facecolor=SURFACE)
        for ax, (readout, metric, title) in zip(axes, HEADLINE):
            _style(ax, title)
            ax.set_xlabel("normalized depth  ℓ / L", fontsize=8, color=MUTED)
            ax.set_xlim(-0.02, 1.02)
            for key in series:
                pts = sorted(
                    (r["depth_norm"], r["value"])
                    for r in rows
                    if (r["model"], r["condition"], r["tag"], r["stage"]) == key and r["readout"] == readout and r["metric"] == metric
                )
                if pts:
                    ax.plot(*zip(*pts), color=color[key], linewidth=2, marker="o", markersize=3, label=" · ".join(filter(None, key)))
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:  # e.g. only dense was run
        handles, labels = next((a.get_legend_handles_labels() for a in axes if a.lines), ([], []))
    if len(series) > 1 and handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(handles)), frameon=False, fontsize=8, labelcolor=INK)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    else:
        if series:
            fig.suptitle(" · ".join(filter(None, series[0])), x=0.01, ha="left", fontsize=9, color=MUTED)
        fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def nearest_sites(depth: dict[str, float], depths) -> list[str]:
    """For each requested normalized depth, the site of one stage closest to it."""
    return [min(depth, key=lambda s: abs(depth[s] - d)) for d in depths]


RED_GREEN = ["#b2182b", "#f6d55c", "#1a9850"]


def token_heatmaps(
    csv_paths, out: str | Path, readout: str, metric: str, depths=(0, 0.25, 0.5, 0.75, 1), view: str = "none",
    scale_stage: str | None = None,
) -> None:  # fmt: skip
    """Cross-model comparison of where in the image a readout works. One row per
    (model, condition, tag, stage), one column per normalized depth (the nearest site),
    each panel the per-token metric on the image grid. One shared red-to-green scale;
    scale_stage (e.g. "llm") takes its bounds from that stage's rows only, so other
    stages saturate instead of compressing it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cells = defaultdict(lambda: defaultdict(dict))  # row key -> site -> {token_idx: value}
    depth = defaultdict(dict)  # row key -> site -> depth_norm
    rows = results.read(*csv_paths)
    # Stages feeding the unembedding (lens rows) are the language model: draw them below the
    # encoder stages of the same run, whatever order the CSV lists them in.
    lens_stages = {(r["model"], r["condition"], r["tag"], r["stage"]) for r in rows if r["readout"].startswith("lens")}
    for r in rows:
        if (r["readout"], r["metric"], r["view"], r["split"]) == (readout, metric, view, "test") and r["token_idx"] >= 0:
            key = (r["model"], r["condition"], r["tag"], r["stage"])
            cells[key][r["site"]][r["token_idx"]] = r["value"]
            depth[key][r["site"]] = r["depth_norm"]
    if not cells:
        raise ValueError(f"no per-token rows for {readout}/{metric} view={view}")
    first = {k: i for i, k in enumerate(cells)}
    keys = sorted(cells, key=lambda k: (k[:3], k in lens_stages, first[k]))  # run, then encoder before LLM
    chosen = {k: nearest_sites(depth[k], depths) for k in keys}
    vals = [v for k in keys if scale_stage in (None, k[3]) for s in chosen[k] for v in cells[k][s].values()]
    if not vals:
        raise ValueError(f"no rows of stage {scale_stage!r} to take the color scale from")
    clipped = any(not min(vals) <= v <= max(vals) for k in keys for s in chosen[k] for v in cells[k][s].values())
    cmap = LinearSegmentedColormap.from_list("red_green", RED_GREEN)
    cmap.set_bad(SURFACE)

    fig, axes = plt.subplots(len(keys), len(depths), figsize=(2.0 * len(depths) + 1.6, 2.2 * len(keys) + 0.3), facecolor=SURFACE, squeeze=False)
    for row, k in zip(axes, keys):
        side = math.isqrt(max(max(d) for d in cells[k].values())) + 1
        for ax, d, site in zip(row, depths, chosen[k]):
            grid = [[cells[k][site].get(r * side + c, math.nan) for c in range(side)] for r in range(side)]
            im = ax.imshow(grid, cmap=cmap, vmin=min(vals), vmax=max(vals))
            ax.set_title(f"{d:.0%} depth · {site}", fontsize=8, color=INK)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        row[0].set_ylabel("\n".join(filter(None, k)), fontsize=8, color=INK)
    cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, extend="both" if clipped else "neither")
    cbar.set_label(f"{readout} {metric}" + (f"  (scale from {scale_stage} rows)" if scale_stage else ""), fontsize=8, color=MUTED)
    cbar.ax.tick_params(labelsize=7, colors=MUTED, length=0)
    cbar.outline.set_visible(False)
    fig.savefig(out, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
