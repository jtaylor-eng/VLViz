#!/usr/bin/env python3
"""Analyze flip/rotation-controlled raster-position gradients from VLViz metrics.csv."""

import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_metrics(csv_path: Path, grid: int = 24):
    agg = {}
    tok = collections.defaultdict(lambda: np.full(grid * grid, np.nan))
    sites_order = []
    stage_depth = {}
    model_name = None

    with open(csv_path) as f:
        for r in csv.DictReader(f):
            model_name = model_name or r["model"]
            s = r["site"]
            if s not in sites_order:
                sites_order.append(s)
                stage_depth[s] = (r["stage"], float(r["depth_norm"]))
            if r["split"] != "test":
                continue
            k = (r["view"], s, r["readout"], r["metric"])
            ti = int(r["token_idx"])
            v = float(r["value"])
            if ti == -1:
                agg[k] = v
            elif 0 <= ti < grid * grid:
                tok[k][ti] = v

    # Sort sites in stage order (vit/vision first, then llm) by depth_norm
    def sort_key(s):
        st, d = stage_depth[s]
        return (1 if st == "llm" else 0, st, d)

    sites_order.sort(key=sort_key)
    return model_name, sites_order, stage_depth, agg, tok


def compute_gradients(tok, sites_order, ro, met, grid: int = 24):
    rows = np.arange(grid * grid) // grid
    cols = np.arange(grid * grid) % grid
    top, bot = rows < grid // 2, rows >= grid // 2
    left, right = cols < grid // 2, cols >= grid // 2

    out = []
    for s in sites_order:
        a_n = tok.get(("none", s, ro, met))
        a_h = tok.get(("hflip", s, ro, met))
        a_r = tok.get(("rot180", s, ro, met))
        if a_n is None or np.all(np.isnan(a_n)):
            continue
        avg_nr = 0.5 * (a_n + a_r)
        avg_nh = 0.5 * (a_n + a_h)

        bt_n = float(np.nanmean(a_n[bot]) - np.nanmean(a_n[top]))
        bt_r = float(np.nanmean(a_r[bot]) - np.nanmean(a_r[top]))
        bt_nr = float(np.nanmean(avg_nr[bot]) - np.nanmean(avg_nr[top]))
        bt_h = float(np.nanmean(a_h[bot]) - np.nanmean(a_h[top]))

        rl_n = float(np.nanmean(a_n[right]) - np.nanmean(a_n[left]))
        rl_h = float(np.nanmean(a_h[right]) - np.nanmean(a_h[left]))
        rl_nh = float(np.nanmean(avg_nh[right]) - np.nanmean(avg_nh[left]))

        # Row means (0..grid-1) and OLS slope across full height (row 0 -> grid-1)
        row_n = np.array([np.nanmean(a_n[rows == r]) for r in range(grid)])
        row_r = np.array([np.nanmean(a_r[rows == r]) for r in range(grid)])
        row_nr = np.array([np.nanmean(avg_nr[rows == r]) for r in range(grid)])
        col_nh = np.array([np.nanmean(avg_nh[cols == c]) for c in range(grid)])

        x = np.arange(grid) / float(grid - 1)
        m = ~np.isnan(row_nr)
        slope_row, intercept_row = np.polyfit(x[m], row_nr[m], 1)
        # Pearson r with row index
        r_row = float(np.corrcoef(x[m], row_nr[m])[0, 1]) if m.sum() > 2 else float("nan")
        mc = ~np.isnan(col_nh)
        slope_col = float(np.polyfit(x[mc], col_nh[mc], 1)[0]) if mc.sum() > 2 else float("nan")

        # Linear token-index OLS slope (token 0 -> token grid*grid-1)
        t_idx = np.arange(grid * grid) / float(grid * grid - 1)
        mt = ~np.isnan(avg_nr)
        slope_tok = float(np.polyfit(t_idx[mt], avg_nr[mt], 1)[0])

        out.append({
            "site": s,
            "bt_none": bt_n,
            "bt_rot180": bt_r,
            "bt_avg_nr": bt_nr,
            "bt_hflip": bt_h,
            "rl_none": rl_n,
            "rl_hflip": rl_h,
            "rl_avg_nh": rl_nh,
            "slope_row": float(slope_row),
            "r_row": r_row,
            "slope_col": slope_col,
            "slope_tok": slope_tok,
            "row_none": row_n,
            "row_rot180": row_r,
            "row_avg_nr": row_nr,
            "col_avg_nh": col_nh,
            "map_none": a_n.reshape(grid, grid),
            "map_hflip": a_h.reshape(grid, grid),
            "map_rot180": a_r.reshape(grid, grid),
            "map_avg_nr": avg_nr.reshape(grid, grid),
            "map_avg_nh": avg_nh.reshape(grid, grid),
        })
    return out


def plot_single_model(model_name, sites_order, agg, tok, fig_dir: Path, prefix: str, grid: int = 24):
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Slope / Bottom-minus-Top across depth for all readouts
    readouts = [
        ("semantic", "acc", "Semantic acc"),
        ("dense", "r2", "Dense R^2"),
        ("lens_logit", "topk_hit", "Logit-lens top-5 hit"),
        ("lens_text", "topk_hit", "Text-lens top-5 hit"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    site_to_x = {s: i for i, s in enumerate(sites_order)}

    for ax, (ro, met, title) in zip(axes.flat, readouts):
        gs = compute_gradients(tok, sites_order, ro, met, grid)
        xs = [site_to_x[g["site"]] for g in gs]
        ax.axhline(0.0, color="black", lw=0.8, ls="--")
        ax.plot(xs, [g["bt_none"] for g in gs], "o--", alpha=0.55, label="none (B-T)")
        ax.plot(xs, [g["bt_rot180"] for g in gs], "s--", alpha=0.55, label="rot180 (B-T)")
        ax.plot(xs, [g["bt_avg_nr"] for g in gs], "o-", lw=2.2, color="C3", label="avg(none,rot180) B-T")
        ax.plot(xs, [g["rl_avg_nh"] for g in gs], "^-", lw=1.6, color="C2", label="avg(none,hflip) R-L")
        ax.set_title(title)
        ax.set_ylabel("Late - Early half")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="best")
        ax.set_xticks(range(len(sites_order)))
        ax.set_xticklabels(sites_order, rotation=45, ha="right", fontsize=8)

    fig.suptitle(f"{model_name}: Flip/Rotation-Controlled Raster Gradients Across Depth", fontsize=13)
    fig.tight_layout()
    p1 = fig_dir / f"{prefix}_gradients_depth.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. Row profiles + 2D heatmaps at key sites (last vision, llm.0, mid llm, late llm, final llm)
    sem_gs = {g["site"]: g for g in compute_gradients(tok, sites_order, "semantic", "acc", grid)}
    lens_gs = {g["site"]: g for g in compute_gradients(tok, sites_order, "lens_text", "topk_hit", grid)}
    non_llm = [s for s in sites_order if not s.startswith("llm.")]
    llm = [s for s in sites_order if s.startswith("llm.")]
    key_sites = []
    if non_llm:
        key_sites.append(non_llm[-1])
    if llm:
        for idx in [0, len(llm) // 2, (3 * len(llm)) // 4, len(llm) - 1]:
            if llm[idx] not in key_sites:
                key_sites.append(llm[idx])

    fig, axes = plt.subplots(len(key_sites), 4, figsize=(14, 3.0 * len(key_sites)))
    if len(key_sites) == 1:
        axes = axes[None, :]
    for row_i, s in enumerate(key_sites):
        g = sem_gs[s]
        vmin = np.nanpercentile(np.concatenate([g["map_none"].ravel(), g["map_rot180"].ravel()]), 2)
        vmax = np.nanpercentile(np.concatenate([g["map_none"].ravel(), g["map_rot180"].ravel()]), 98)
        for col_i, (m, ttl) in enumerate([
            (g["map_none"], f"{s} none"),
            (g["map_rot180"], f"{s} rot180"),
            (g["map_avg_nr"], f"{s} avg(none,rot180)\nB-T={g['bt_avg_nr']:+.3f}"),
        ]):
            im = axes[row_i, col_i].imshow(m, vmin=vmin, vmax=vmax, cmap="viridis", aspect="equal")
            axes[row_i, col_i].set_title(ttl, fontsize=9)
            axes[row_i, col_i].set_xticks([])
            axes[row_i, col_i].set_yticks([])
            fig.colorbar(im, ax=axes[row_i, col_i], fraction=0.046, pad=0.04)
        ax = axes[row_i, 3]
        r_idx = np.arange(grid)
        ax.plot(r_idx, g["row_none"], "--", alpha=0.6, label="none")
        ax.plot(r_idx, g["row_rot180"], "--", alpha=0.6, label="rot180")
        ax.plot(r_idx, g["row_avg_nr"], "-", lw=2.0, color="C3", label="avg(N,R)")
        ax.set_title(f"{s} row profile (slope={g['slope_row']:+.3f})", fontsize=9)
        ax.set_xlabel("Raster row (0=top, 23=bot)", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7)

    fig.suptitle(f"{model_name}: Semantic Accuracy 2D Spatial Maps & Row Profiles", fontsize=13)
    fig.tight_layout()
    p2 = fig_dir / f"{prefix}_semantic_heatmaps.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # 3. Text-lens and Logit-lens row profiles across LLM sites
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (ro, ttl) in zip(axes, [("lens_logit", "Logit-lens top-5 hit"), ("lens_text", "Text-lens top-5 hit")]):
        gs = compute_gradients(tok, sites_order, ro, "topk_hit", grid)
        for g in gs:
            ax.plot(np.arange(grid), g["row_avg_nr"], label=f"{g['site']} (B-T={g['bt_avg_nr']:+.3f})")
        ax.set_title(f"{model_name}: {ttl} avg(none, rot180) by row")
        ax.set_xlabel("Raster row (0=top, 23=bottom)")
        ax.set_ylabel("Top-5 hit rate")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p3 = fig_dir / f"{prefix}_lens_rows.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    return [p1, p2, p3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--fig-dir", type=Path, default=None)
    ap.add_argument("--prefix", type=str, default="model")
    ap.add_argument("--grid", type=int, default=24)
    args = ap.parse_args()

    model_name, sites_order, stage_depth, agg, tok = load_metrics(args.csv, args.grid)
    print(f"Model: {model_name} | Sites ({len(sites_order)}): {sites_order}")

    print("\n=== Test aggregate metrics ===")
    for ro, met in [
        ("semantic", "acc"), ("semantic", "macro_f1"), ("semantic", "oracle_macro_f1"),
        ("semantic", "within_acc"), ("semantic", "within_major"),
        ("dense", "r2"), ("dense", "r2_mean"), ("dense", "r2_detail"),
        ("lens_logit", "topk_hit"), ("lens_text", "topk_hit"), ("lens_text", "kl"),
    ]:
        rows_out = []
        for s in sites_order:
            vals = [agg.get((v, s, ro, met), float("nan")) for v in ("none", "hflip", "rot180")]
            if not all(np.isnan(vals)):
                rows_out.append((s, *vals))
        if not rows_out:
            continue
        print(f"\n{ro}.{met}:")
        print(f"  {'site':8s}  {'none':8s}  {'hflip':8s}  {'rot180':8s}")
        for s, v0, v1, v2 in rows_out:
            print(f"  {s:8s}  {v0:8.4f}  {v1:8.4f}  {v2:8.4f}")

    print("\n=== Raster position gradients (24x24 grid) ===")
    for ro, met in [
        ("semantic", "acc"), ("semantic", "ce"),
        ("dense", "r2"),
        ("lens_logit", "topk_hit"), ("lens_logit", "kl"),
        ("lens_text", "topk_hit"), ("lens_text", "kl"),
    ]:
        gs = compute_gradients(tok, sites_order, ro, met, args.grid)
        if not gs:
            continue
        print(f"\n--- {ro}.{met} ---")
        print(f"  {'site':7s} | {'none B-T':>8s} {'rot B-T':>8s} {'avgNR B-T':>9s} {'hfl B-T':>8s} | {'none R-L':>8s} {'hfl R-L':>8s} {'avgNH R-L':>9s} | {'slope_r':>8s} {'r_row':>6s}")
        for g in gs:
            print(
                f"  {g['site']:7s} | {g['bt_none']:+8.4f} {g['bt_rot180']:+8.4f} {g['bt_avg_nr']:+9.4f} {g['bt_hflip']:+8.4f} | "
                f"{g['rl_none']:+8.4f} {g['rl_hflip']:+8.4f} {g['rl_avg_nh']:+9.4f} | {g['slope_row']:+8.4f} {g['r_row']:+6.3f}"
            )

    if args.fig_dir:
        paths = plot_single_model(model_name, sites_order, agg, tok, args.fig_dir, args.prefix, args.grid)
        print("\nWrote figures:", [str(p) for p in paths])


if __name__ == "__main__":
    main()
