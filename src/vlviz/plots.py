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


def depth_curves(csv_paths, out: str | Path, split: str = "test", view: str = "none") -> None:
    """One panel per readout: headline metric vs normalized depth, one line per
    (model, condition, stage). More than 8 lines do not fit one palette: facet instead."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in results.read(*csv_paths) if r["split"] == split and r["view"] == view and r["token_idx"] == -1]
    series = sorted({(r["model"], r["condition"], r["tag"], r["stage"]) for r in rows})
    if len(series) > len(SERIES):
        raise ValueError(f"{len(series)} series > {len(SERIES)} palette slots; plot fewer runs per figure")
    color = dict(zip(series, SERIES))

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


def token_heatmaps(
    csv_path, out: str | Path, readout: str, metric: str, grid: tuple[int, int] | None = None,
    sites: list[str] | None = None, view: str = "none",
) -> None:  # fmt: skip
    """Small multiples over sites: the per-token metric laid out on the token grid.
    grid=(h, w); inferred as square when omitted. One shared sequential scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    per_site = defaultdict(dict)
    for r in results.read(csv_path):
        if (r["readout"], r["metric"], r["view"], r["split"]) == (readout, metric, view, "test") and r["token_idx"] >= 0:
            per_site[r["site"]][r["token_idx"]] = r["value"]
    chosen = [s for s in (sites or per_site) if s in per_site]
    if not chosen:
        raise ValueError(f"no per-token rows for {readout}/{metric} view={view}")
    n = max(max(d) for d in per_site.values()) + 1
    side = math.isqrt(n - 1) + 1
    h, w = grid or (side, side)
    if h * w < n:
        raise ValueError(f"{n} tokens do not fit a {h}x{w} grid; pass grid=(h, w)")
    vals = [v for s in chosen for v in per_site[s].values()]
    cmap = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#5598e7", "#0d366b"])  # one hue, light -> dark
    cmap.set_bad(SURFACE)

    cols = min(6, len(chosen))
    nrows = math.ceil(len(chosen) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(2.0 * cols + 0.6, 2.2 * nrows), facecolor=SURFACE, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, site in zip(axes.flat, chosen):
        cells = [[per_site[site].get(r * w + c, math.nan) for c in range(w)] for r in range(h)]
        im = ax.imshow(cells, cmap=cmap, vmin=min(vals), vmax=max(vals))
        ax.set_title(site, fontsize=8, color=INK)
    cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cbar.set_label(f"{readout} {metric}", fontsize=8, color=MUTED)
    cbar.ax.tick_params(labelsize=7, colors=MUTED, length=0)
    cbar.outline.set_visible(False)
    fig.savefig(out, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
