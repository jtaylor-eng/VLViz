#!/usr/bin/env python3
"""Generate final 3-model x 3-seed publication figures for sequence-mixing."""

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze import load_metrics, compute_gradients

REPO = ROOT.parents[2]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "chameleon": {
        "label": "Chameleon-7B (causal VQ, no ViT)",
        "short": "Chameleon-7B",
        "color": "#d62728",
        "marker": "o",
        "paths": [
            REPO / "runs/e005/chameleon_metrics.csv",
            REPO / "runs/e007/chameleon_s1/metrics.csv",
            REPO / "runs/e007/chameleon_s2/metrics.csv",
        ],
        "peak_site": "llm.8",
        "late_site": "llm.32",
    },
    "llava15": {
        "label": "LLaVA-1.5-7B (bidir ViT + causal LLM)",
        "short": "LLaVA-1.5-7B",
        "color": "#1f77b4",
        "marker": "s",
        "paths": [
            REPO / "runs/e001/metrics.csv",
            REPO / "runs/e006/llava15_s1/metrics.csv",
            REPO / "runs/e006/llava15_s2/metrics.csv",
        ],
        "peak_site": "llm.32",
        "late_site": "llm.32",
    },
    "neo2b": {
        "label": "NEO-2B (native bidirectional LLM)",
        "short": "NEO-2B",
        "color": "#2ca02c",
        "marker": "^",
        "paths": [
            REPO / "runs/e004/neo2b_metrics.csv",
            REPO / "runs/e006/neo2b_s1/metrics.csv",
            REPO / "runs/e006/neo2b_s2/metrics.csv",
        ],
        "peak_site": "llm.40",
        "late_site": "llm.40",
    },
}


def int_edg(tok, site, ro, met, grid=24, border=4):
    rows = np.arange(grid * grid) // grid
    cols = np.arange(grid * grid) % grid
    a_n = tok[("none", site, ro, met)]
    a_h = tok[("hflip", site, ro, met)]
    a_r = tok[("rot180", site, ro, met)]
    avg_nr = 0.5 * (a_n + a_r)
    avg_nh = 0.5 * (a_n + a_h)

    bt_int = float(np.nanmean(avg_nr[(rows >= grid // 2) & (rows < grid - border)]) -
                   np.nanmean(avg_nr[(rows >= border) & (rows < grid // 2)]))
    bt_edg = float(np.nanmean(avg_nr[rows >= grid - border]) -
                   np.nanmean(avg_nr[rows < border]))
    rl_int = float(np.nanmean(avg_nh[(cols >= grid // 2) & (cols < grid - border)]) -
                   np.nanmean(avg_nh[(cols >= border) & (cols < grid // 2)]))
    rl_edg = float(np.nanmean(avg_nh[cols >= grid - border]) -
                   np.nanmean(avg_nh[cols < border]))
    return bt_int, bt_edg, rl_int, rl_edg


def load_all():
    data = {}
    for key, cfg in MODELS.items():
        seeds = [load_metrics(p) for p in cfg["paths"]]
        _, sites, stage_depth, _, _ = seeds[0]
        llm_sites = [s for s in sites if s.startswith("llm.")]
        depths = np.array([stage_depth[s][1] * 100.0 for s in llm_sites])
        data[key] = {
            "seeds": seeds,
            "sites": sites,
            "llm_sites": llm_sites,
            "depths": depths,
            "stage_depth": stage_depth,
        }
    return data


def plot_fig1_gradients_vs_depth(data):
    """4-panel 3-model x 3-seed comparison across normalized LLM depth."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharex=True)

    # Panel A: Semantic acc avg(N,R) B-T (solid) and Delta(B-T) vs llm.0 (dashed for LLaVA)
    ax = axes[0, 0]
    ax.axhline(0.0, color="black", lw=0.9, ls=":")
    ax.axhspan(-0.015, 0.015, color="#e8f5e9", alpha=0.55, label="Bidirectional flat band (±0.015)")
    for key, cfg in MODELS.items():
        d = data[key]
        depths = d["depths"]
        vals, deltas = [], []
        for _, sites, _, _, tok in d["seeds"]:
            gs = {g["site"]: g for g in compute_gradients(tok, sites, "semantic", "acc")}
            v = np.array([gs[s]["bt_avg_nr"] for s in d["llm_sites"]])
            vals.append(v)
            deltas.append(v - gs["llm.0"]["bt_avg_nr"])
        vals = np.array(vals)
        deltas = np.array(deltas)
        mu, sd = vals.mean(axis=0), vals.std(axis=0, ddof=1)
        ax.plot(depths, mu, f"-{cfg['marker']}", color=cfg["color"], lw=2.2, ms=5.5, label=cfg["label"])
        ax.fill_between(depths, mu - sd, mu + sd, color=cfg["color"], alpha=0.16)
        if key == "llava15":
            dmu, dsd = deltas.mean(axis=0), deltas.std(axis=0, ddof=1)
            ax.plot(depths, dmu, "--s", color=cfg["color"], lw=1.5, ms=4, alpha=0.8,
                    label="LLaVA-1.5 Δ(B-T) vs llm.0")
            ax.fill_between(depths, dmu - dsd, dmu + dsd, color=cfg["color"], alpha=0.08)
    ax.set_title("(A) Semantic Accuracy Vertical Gradient: avg(none, rot180) B − T", fontsize=11, fontweight="bold")
    ax.set_ylabel("Bottom half − Top half accuracy")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel B: Semantic acc avg(N,H) R-L decomposed into interior (solid) vs edge (dashed)
    ax = axes[0, 1]
    ax.axhline(0.0, color="black", lw=0.9, ls=":")
    for key, cfg in MODELS.items():
        d = data[key]
        depths = d["depths"]
        ints, edgs = [], []
        for _, sites, _, _, tok in d["seeds"]:
            ie = [int_edg(tok, s, "semantic", "acc") for s in d["llm_sites"]]
            ints.append([x[2] for x in ie])
            edgs.append([x[3] for x in ie])
        ints, edgs = np.array(ints), np.array(edgs)
        im, isd = ints.mean(axis=0), ints.std(axis=0, ddof=1)
        em, esd = edgs.mean(axis=0), edgs.std(axis=0, ddof=1)
        ax.plot(depths, im, f"-{cfg['marker']}", color=cfg["color"], lw=2.0, ms=5,
                label=f"{cfg['short']} interior (cols 4..19)")
        ax.fill_between(depths, im - isd, im + isd, color=cfg["color"], alpha=0.14)
        ax.plot(depths, em, "--", color=cfg["color"], lw=1.6, alpha=0.85,
                label=f"{cfg['short']} edge (cols 0..3 / 20..23)")
        ax.fill_between(depths, em - esd, em + esd, color=cfg["color"], alpha=0.07)
    ax.set_title("(B) Horizontal Control avg(none, hflip) R − L: Interior vs Edge", fontsize=11, fontweight="bold")
    ax.set_ylabel("Right half − Left half accuracy")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left", ncol=1)

    # Panel C: Dense R^2 avg(N,R) B-T
    ax = axes[1, 0]
    ax.axhline(0.0, color="black", lw=0.9, ls=":")
    for key, cfg in MODELS.items():
        d = data[key]
        depths = d["depths"]
        vals = []
        for _, sites, _, _, tok in d["seeds"]:
            gs = {g["site"]: g for g in compute_gradients(tok, sites, "dense", "r2")}
            vals.append([gs[s]["bt_avg_nr"] for s in d["llm_sites"]])
        vals = np.array(vals)
        mu, sd = vals.mean(axis=0), vals.std(axis=0, ddof=1)
        ax.plot(depths, mu, f"-{cfg['marker']}", color=cfg["color"], lw=2.2, ms=5.5, label=cfg["short"])
        ax.fill_between(depths, mu - sd, mu + sd, color=cfg["color"], alpha=0.16)
    ax.set_title("(C) Dense Pixel Reconstruction R²: avg(none, rot180) B − T", fontsize=11, fontweight="bold")
    ax.set_xlabel("Normalized LLM depth (%)")
    ax.set_ylabel("Bottom half − Top half R²")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel D: Text-lens (solid) and Logit-lens (dashed) top-5 hit avg(N,R) B-T
    ax = axes[1, 1]
    ax.axhline(0.0, color="black", lw=0.9, ls=":")
    for key, cfg in MODELS.items():
        d = data[key]
        depths = d["depths"]
        lt_vals, ll_vals = [], []
        for _, sites, _, _, tok in d["seeds"]:
            gt = {g["site"]: g for g in compute_gradients(tok, sites, "lens_text", "topk_hit")}
            gl = {g["site"]: g for g in compute_gradients(tok, sites, "lens_logit", "topk_hit")}
            lt_vals.append([gt[s]["bt_avg_nr"] for s in d["llm_sites"]])
            ll_vals.append([gl[s]["bt_avg_nr"] for s in d["llm_sites"]])
        lt_vals, ll_vals = np.array(lt_vals), np.array(ll_vals)
        tm, tsd = lt_vals.mean(axis=0), lt_vals.std(axis=0, ddof=1)
        lm, lsd = ll_vals.mean(axis=0), ll_vals.std(axis=0, ddof=1)
        ax.plot(depths, tm, f"-{cfg['marker']}", color=cfg["color"], lw=2.1, ms=5,
                label=f"{cfg['short']} text lens")
        ax.fill_between(depths, tm - tsd, tm + tsd, color=cfg["color"], alpha=0.15)
        if key != "chameleon":
            ax.plot(depths, lm, "--", color=cfg["color"], lw=1.5, alpha=0.8,
                    label=f"{cfg['short']} logit lens")
    ax.set_title("(D) Verbalizability (Top-5 Hit): avg(none, rot180) B − T", fontsize=11, fontweight="bold")
    ax.set_xlabel("Normalized LLM depth (%)")
    ax.set_ylabel("Bottom half − Top half top-5 hit")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.suptitle("Sequence Mixing (3-Seed Mean ± SD, COCO val2017): Causal vs Bidirectional Image Attention",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "final_3model_gradients_vs_depth.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("Wrote", out)


def plot_fig2_heatmaps_and_rows(data):
    """3-row x 4-col spatial heatmaps and row profiles (3-seed mean) at each model's peak semantic layer."""
    fig, axes = plt.subplots(3, 4, figsize=(15.0, 10.5))
    rng = np.random.default_rng(0)

    for row_i, key in enumerate(["chameleon", "llava15", "neo2b"]):
        cfg = MODELS[key]
        d = data[key]
        site = cfg["peak_site"]

        maps_n = np.array([tok[("none", site, "semantic", "acc")].reshape(24, 24) for _, _, _, _, tok in d["seeds"]])
        maps_r = np.array([tok[("rot180", site, "semantic", "acc")].reshape(24, 24) for _, _, _, _, tok in d["seeds"]])
        maps_nr = 0.5 * (maps_n + maps_r)
        maps_nr0 = np.array([0.5 * (tok[("none", "llm.0", "semantic", "acc")] + tok[("rot180", "llm.0", "semantic", "acc")]).reshape(24, 24)
                             for _, _, _, _, tok in d["seeds"]])

        mn = np.nanmean(maps_n, axis=0)
        mr = np.nanmean(maps_r, axis=0)
        mnr = np.nanmean(maps_nr, axis=0)
        mnr0 = np.nanmean(maps_nr0, axis=0)

        # Paired 288-cell mirror bootstrap CI
        pair_diffs = np.array([mnr[23 - r, 23 - c] - mnr[r, c] for r in range(12) for c in range(24)])
        pair_diffs0 = np.array([mnr0[23 - r, 23 - c] - mnr0[r, c] for r in range(12) for c in range(24)])
        valid = ~np.isnan(pair_diffs) & ~np.isnan(pair_diffs0)
        pd = pair_diffs[valid]
        dp = (pair_diffs - pair_diffs0)[valid]
        idx = rng.integers(0, len(pd), size=(5000, len(pd)))
        ci_lo, ci_hi = np.percentile(pd[idx].mean(axis=1), [2.5, 97.5])
        bt_mean = float(pd.mean())
        dbt_mean = float(dp.mean())

        vmin = np.nanpercentile(np.concatenate([mn.ravel(), mr.ravel()]), 2)
        vmax = np.nanpercentile(np.concatenate([mn.ravel(), mr.ravel()]), 98)

        titles = [
            f"{cfg['short']} {site}\nview = none",
            f"{cfg['short']} {site}\nview = rot180",
            f"{cfg['short']} {site}: avg(none, rot180)\nB−T = {bt_mean:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}] (Δ={dbt_mean:+.3f})",
        ]
        for col_i, (m, ttl) in enumerate(zip([mn, mr, mnr], titles)):
            im = axes[row_i, col_i].imshow(m, vmin=vmin, vmax=vmax, cmap="viridis", aspect="equal")
            axes[row_i, col_i].set_title(ttl, fontsize=9.2, fontweight="bold" if col_i == 2 else "normal")
            axes[row_i, col_i].set_xticks([])
            axes[row_i, col_i].set_yticks([])
            fig.colorbar(im, ax=axes[row_i, col_i], fraction=0.046, pad=0.04)

        # Col 3: row profile across 0..23 with 3-seed ±SD band and llm.0 baseline
        ax = axes[row_i, 3]
        r_idx = np.arange(24)
        rn_seeds = np.nanmean(maps_n, axis=2)
        rr_seeds = np.nanmean(maps_r, axis=2)
        rnr_seeds = np.nanmean(maps_nr, axis=2)
        rnr0_seeds = np.nanmean(maps_nr0, axis=2)

        ax.plot(r_idx, rnr0_seeds.mean(axis=0), ":", color="gray", lw=1.6, label="llm.0 avg(N,R)")
        ax.plot(r_idx, rn_seeds.mean(axis=0), "--", color="#1f77b4", alpha=0.65, lw=1.3, label="none")
        ax.plot(r_idx, rr_seeds.mean(axis=0), "--", color="#ff7f0e", alpha=0.65, lw=1.3, label="rot180")
        mu_r = rnr_seeds.mean(axis=0)
        sd_r = rnr_seeds.std(axis=0, ddof=1)
        ax.plot(r_idx, mu_r, "-", color=cfg["color"], lw=2.3, label="avg(N,R) ± SD")
        ax.fill_between(r_idx, mu_r - sd_r, mu_r + sd_r, color=cfg["color"], alpha=0.18)
        slope = np.polyfit(r_idx / 23.0, mu_r, 1)[0]
        r_val = np.corrcoef(r_idx, mu_r)[0, 1]
        ax.set_title(f"Row profile (slope={slope:+.3f}, r={r_val:+.2f})", fontsize=9.2)
        ax.set_xlabel("Raster row (0 = top, 23 = bottom)", fontsize=8.5)
        ax.set_ylabel("Semantic acc", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.3, loc="best")

    fig.suptitle("2D Flip/Rotation-Controlled Semantic Maps & Raster Row Profiles (3-Seed Mean, 24×24 Grid)",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "final_3model_heatmaps_and_rows.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("Wrote", out)


def plot_fig3_mechanistic_signatures(data):
    """3-panel mechanistic discoveries: scanline-wrap cliff, Chameleon depth arc, 3-seed paired summary."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Chameleon llm.32 dense.r2 column profile across 3 seeds
    ax = axes[0]
    cham = data["chameleon"]
    cols = np.arange(24)
    col_profs = []
    for si, (_, sites, _, _, tok) in enumerate(cham["seeds"]):
        g = {x["site"]: x for x in compute_gradients(tok, sites, "dense", "r2")}["llm.32"]
        col_profs.append(g["col_avg_nh"])
        ax.plot(cols, g["col_avg_nh"], "-o", ms=3.5, lw=1.4, alpha=0.7, label=f"seed {si}")
    col_profs = np.array(col_profs)
    ax.plot(cols, col_profs.mean(axis=0), "-k", lw=2.3, label="3-seed mean")
    ax.axvline(20, color="#d62728", ls="--", lw=1.1, alpha=0.75)
    ax.axvline(23, color="#d62728", ls="--", lw=1.1, alpha=0.75)
    ax.annotate("col 20 (4:3 crop\nVQ col 31 wrap)", xy=(20, 0.555), xytext=(11.5, 0.48),
                arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8, color="#b71c1c")
    ax.annotate("col 23 (1:1/portrait\nVQ col 31 wrap)", xy=(23, 0.365), xytext=(12.0, 0.36),
                arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8, color="#b71c1c")
    ax.set_title("(A) Chameleon llm.32 Scanline-Wrap Cliff", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("Horizontal bin column (0 = left, 23 = right)")
    ax.set_ylabel("Dense R² avg(none, hflip)")
    ax.set_ylim(0.30, 0.78)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # Panel B: Chameleon early semantic + transient text-lens peak vs sustained dense R²
    ax = axes[1]
    depths = cham["depths"]
    f1_s, r2_s, lt_s = [], [], []
    for _, sites, _, agg, _ in cham["seeds"]:
        f1_s.append([agg[("none", s, "semantic", "macro_f1")] for s in cham["llm_sites"]])
        r2_s.append([agg[("none", s, "dense", "r2")] for s in cham["llm_sites"]])
        lt_s.append([agg[("none", s, "lens_text", "topk_hit")] for s in cham["llm_sites"]])
    f1_s, r2_s, lt_s = np.array(f1_s), np.array(r2_s), np.array(lt_s)
    ax.plot(depths, f1_s.mean(axis=0), "-o", color="#d62728", lw=2.2, label="Semantic macro-F1 (left)")
    ax.fill_between(depths, f1_s.mean(0) - f1_s.std(0, ddof=1), f1_s.mean(0) + f1_s.std(0, ddof=1), color="#d62728", alpha=0.15)
    ax.plot(depths, r2_s.mean(axis=0), "-s", color="#1f77b4", lw=2.2, label="Dense R² (left)")
    ax.fill_between(depths, r2_s.mean(0) - r2_s.std(0, ddof=1), r2_s.mean(0) + r2_s.std(0, ddof=1), color="#1f77b4", alpha=0.15)
    ax.set_xlabel("Chameleon-7B LLM depth (%)")
    ax.set_ylabel("Semantic macro-F1 / Dense R²")
    ax.set_ylim(0.0, 0.95)
    ax.grid(True, alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(depths, lt_s.mean(axis=0) * 100.0, "--^", color="#9467bd", lw=2.0, label="Text-lens top-5 hit % (right)")
    ax2.set_ylabel("Text-lens top-5 hit (%)", color="#9467bd")
    ax2.tick_params(axis="y", labelcolor="#9467bd")
    ax2.set_ylim(0.0, 5.0)
    ax.set_title("(B) Chameleon Depth Arc: Semantic vs VQ Pivot", fontsize=10.8, fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.8, loc="center right", bbox_to_anchor=(0.99, 0.54))

    # Panel C: Paired 3-seed summary bar chart across architectures
    ax = axes[2]
    ax.axhline(0.0, color="black", lw=0.9, ls=":")
    categories = ["Peak Δ(B−T)\nSemantic", "50%-Depth\nΔ(B−T) Sem", "50%-Depth\nDense B−T", "Late Text-Lens\nB−T"]
    x = np.arange(len(categories))
    width = 0.25

    for mi, key in enumerate(["chameleon", "llava15", "neo2b"]):
        cfg = MODELS[key]
        d = data[key]
        peak_s = cfg["peak_site"]
        mid_s = {"chameleon": "llm.16", "llava15": "llm.16", "neo2b": "llm.20"}[key]
        lens_s = {"chameleon": "llm.8", "llava15": "llm.24", "neo2b": "llm.35"}[key]

        per_cat = [[], [], [], []]
        for _, sites, _, _, tok in d["seeds"]:
            gs = {g["site"]: g for g in compute_gradients(tok, sites, "semantic", "acc")}
            gd = {g["site"]: g for g in compute_gradients(tok, sites, "dense", "r2")}
            gt = {g["site"]: g for g in compute_gradients(tok, sites, "lens_text", "topk_hit")}
            per_cat[0].append(gs[peak_s]["bt_avg_nr"] - gs["llm.0"]["bt_avg_nr"])
            per_cat[1].append(gs[mid_s]["bt_avg_nr"] - gs["llm.0"]["bt_avg_nr"])
            per_cat[2].append(gd[mid_s]["bt_avg_nr"])
            per_cat[3].append(gt[lens_s]["bt_avg_nr"])

        means = [np.mean(c) for c in per_cat]
        sds = [np.std(c, ddof=1) for c in per_cat]
        offset = (mi - 1) * width
        ax.bar(x + offset, means, width, yerr=sds, capsize=3, color=cfg["color"], alpha=0.82, label=cfg["short"])
        for ci, cvals in enumerate(per_cat):
            ax.scatter(np.full(len(cvals), x[ci] + offset), cvals, color="black", s=14, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.3)
    ax.set_ylabel("Bottom − Top gradient (3 seeds)")
    ax.set_title("(C) 3-Seed Cross-Architecture Summary", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.suptitle("Mechanistic Signatures Across Architectures (3 COCO val2017 Splits)",
                 fontsize=13.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "final_mechanistic_signatures.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("Wrote", out)


def main():
    data = load_all()
    plot_fig1_gradients_vs_depth(data)
    plot_fig2_heatmaps_and_rows(data)
    plot_fig3_mechanistic_signatures(data)


if __name__ == "__main__":
    main()
