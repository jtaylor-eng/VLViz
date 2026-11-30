"""Generate e003_summary.json and e004 final figures for the output-objective direction.

Inputs (fetched from ascend /fs/scratch/PAS2836/jacktaylor/vlviz_runs into --data-dir):
  - qwen3vl_8b/baseline/oo_v2_s{0,1,2}/{metrics.csv,manifest.json}
  - hidream_o1_8b/baseline/oo_v2_s{0,1,2}/{metrics.csv,manifest.json}
  - hidream_o1_8b/baseline/qwenlens_oo_v2_s0/{metrics.csv,manifest.json}
  - hidream_o1_8b_qwen_unembed/baseline/qwenlens_oo_v2_s0/{metrics.csv,manifest.json}
  - {qwen3vl_8b,hidream_o1_8b}/baseline/oo_v2_s0/{logit_diag.json,recon/recon_{10977,248314}.png}

Outputs (under research/experiments/output-objective/):
  - e003_summary.json
  - figures/e004_v2_curves_3seed.png
  - figures/e004_paired_deltas_and_diag.png
  - figures/e004_recon_comparison.png
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SITES = [
    "vit.0", "vit.7", "vit.14", "vit.20", "vit.27",
    "llm.0", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36",
]
VIT_SITES = [s for s in SITES if s.startswith("vit.")]
LLM_SITES = [s for s in SITES if s.startswith("llm.")]
LLM_DEPTH = [int(s.split(".")[1]) / 36.0 * 100.0 for s in LLM_SITES]
X_ALL = np.arange(len(SITES))

C_QWEN = "#1f5aa6"
C_HD = "#c94a1f"
C_HD_QUN = "#2d8a56"
C_HD_QNAT = "#8b5cf6"
C_GRAY = "#555555"


def load_agg(csv_path: Path, split: str = "test") -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r["split"] == split and int(r["token_idx"]) == -1:
                out[(r["site"], r["readout"], r["metric"])] = float(r["value"])
    return out


def msd(vals: list[float]) -> tuple[float, float]:
    return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)


def build_summary(data_dir: Path) -> dict:
    q = [load_agg(data_dir / f"qwen3vl_8b/baseline/oo_v2_s{i}/metrics.csv") for i in range(3)]
    h = [load_agg(data_dir / f"hidream_o1_8b/baseline/oo_v2_s{i}/metrics.csv") for i in range(3)]
    qnat = load_agg(data_dir / "hidream_o1_8b/baseline/qwenlens_oo_v2_s0/metrics.csv")
    qqun = load_agg(data_dir / "hidream_o1_8b_qwen_unembed/baseline/qwenlens_oo_v2_s0/metrics.csv")
    diag_q = json.loads((data_dir / "qwen3vl_8b/baseline/oo_v2_s0/logit_diag.json").read_text())
    diag_h = json.loads((data_dir / "hidream_o1_8b/baseline/oo_v2_s0/logit_diag.json").read_text())

    def pack(vals: list[float]) -> dict:
        m, s = msd(vals)
        return {"mean": round(m, 6), "std": round(s, 6), "seeds": [round(v, 6) for v in vals]}

    per_site: dict[str, dict] = {}
    for s in SITES:
        entry: dict = {}
        for metric in ("r2", "r2_mean", "r2_detail"):
            qv = [d[(s, "dense", metric)] for d in q]
            hv = [d[(s, "dense", metric)] for d in h]
            entry[f"qwen_{metric}"] = pack(qv)
            entry[f"hd_{metric}"] = pack(hv)
            entry[f"delta_{metric}"] = pack([a - b for a, b in zip(hv, qv)])
        for metric in ("macro_f1", "oracle_macro_f1", "within_acc", "within_major"):
            qv = [d[(s, "semantic", metric)] for d in q]
            hv = [d[(s, "semantic", metric)] for d in h]
            entry[f"qwen_{metric}"] = pack(qv)
            entry[f"hd_{metric}"] = pack(hv)
            if metric in ("macro_f1", "within_acc"):
                entry[f"delta_{metric}"] = pack([a - b for a, b in zip(hv, qv)])
        qm = [d[(s, "semantic", "within_acc")] - d[(s, "semantic", "within_major")] for d in q]
        hm = [d[(s, "semantic", "within_acc")] - d[(s, "semantic", "within_major")] for d in h]
        entry["qwen_margin"] = pack(qm)
        entry["hd_margin"] = pack(hm)
        entry["delta_margin"] = pack([a - b for a, b in zip(hm, qm)])
        if s in LLM_SITES:
            for ro, tag in (("lens_logit", "logit"), ("lens_text", "text")):
                for mname in ("topk_hit", "obj_hit", "topk_hit_ctrl", "kl"):
                    qv = [d[(s, ro, mname)] for d in q]
                    hv = [d[(s, ro, mname)] for d in h]
                    entry[f"qwen_{tag}_{mname}"] = pack(qv)
                    entry[f"hd_{tag}_{mname}"] = pack(hv)
            entry["cross_lens_s0"] = {
                "qwen_logit": round(q[0][(s, "lens_logit", "topk_hit")], 6),
                "qwen_text": round(q[0][(s, "lens_text", "topk_hit")], 6),
                "qwen_text_obj": round(q[0][(s, "lens_text", "obj_hit")], 6),
                "hd_logit": round(h[0][(s, "lens_logit", "topk_hit")], 6),
                "hd_text": round(h[0][(s, "lens_text", "topk_hit")], 6),
                "hd_text_obj": round(h[0][(s, "lens_text", "obj_hit")], 6),
                "hd_qwenlens_nat_logit": round(qnat[(s, "lens_logit", "topk_hit")], 6),
                "hd_qwenlens_nat_text": round(qnat[(s, "lens_text", "topk_hit")], 6),
                "hd_qwenlens_nat_obj": round(qnat[(s, "lens_text", "obj_hit")], 6),
                "hd_qwenlens_nat_kl": round(qnat[(s, "lens_text", "kl")], 6),
                "hd_qwenlens_qun_logit": round(qqun[(s, "lens_logit", "topk_hit")], 6),
                "hd_qwenlens_qun_text": round(qqun[(s, "lens_text", "topk_hit")], 6),
                "hd_qwenlens_qun_obj": round(qqun[(s, "lens_text", "obj_hit")], 6),
                "hd_qwenlens_qun_ctrl": round(qqun[(s, "lens_text", "topk_hit_ctrl")], 6),
                "hd_qwenlens_qun_kl": round(qqun[(s, "lens_text", "kl")], 6),
            }
        per_site[s] = entry

    llm_50_100 = ["llm.18", "llm.23", "llm.27", "llm.32", "llm.36"]
    llm_50_89 = ["llm.18", "llm.23", "llm.27", "llm.32"]
    agg = {}
    for gname, grp in (("llm_50_100", llm_50_100), ("llm_50_89", llm_50_89)):
        qv = [statistics.mean(d[(s, "dense", "r2_mean")] for s in grp) for d in q]
        hv = [statistics.mean(d[(s, "dense", "r2_mean")] for s in grp) for d in h]
        agg[gname] = {
            "qwen_r2_mean": pack(qv),
            "hd_r2_mean": pack(hv),
            "delta_r2_mean": pack([a - b for a, b in zip(hv, qv)]),
        }
    for name, src, ro in (
        ("qwen_logit_peak", q, "lens_logit"),
        ("hd_logit_peak", h, "lens_logit"),
        ("qwen_text_peak", q, "lens_text"),
        ("hd_text_peak", h, "lens_text"),
    ):
        agg[name] = pack([max(d[(s, ro, "topk_hit")] for s in LLM_SITES) for d in src])

    return {
        "sites": SITES,
        "aggregates": agg,
        "per_site": per_site,
        "logit_diag": {"qwen3vl_8b": diag_q, "hidream_o1_8b": diag_h},
    }


def plot_v2_curves_3seed(summary: dict, out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    ps = summary["per_site"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)

    def series(key: str, sites: list[str] = SITES):
        m = np.array([ps[s][key]["mean"] for s in sites])
        sd = np.array([ps[s][key]["std"] for s in sites])
        return m, sd

    # Panel 1: Dense r2_mean and r2_detail
    ax = axes[0]
    for key, color, ls, lw, lbl in (
        ("qwen_r2_mean", C_QWEN, "-", 2.1, "Qwen3-VL  $R^2_{\\mathrm{mean}}$"),
        ("hd_r2_mean", C_HD, "-", 2.1, "HiDream-O1 $R^2_{\\mathrm{mean}}$"),
        ("qwen_r2_detail", C_QWEN, "--", 1.5, "Qwen3-VL  $R^2_{\\mathrm{detail}}$"),
        ("hd_r2_detail", C_HD, "--", 1.5, "HiDream-O1 $R^2_{\\mathrm{detail}}$"),
    ):
        m, sd = series(key)
        ax.plot(X_ALL, m, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.5, label=lbl)
        ax.fill_between(X_ALL, m - sd, m + sd, color=color, alpha=0.14)
    ax.axvline(4.5, color="#888888", linestyle=":", linewidth=1.1)
    ax.text(3.15, 0.98, "ViT (frozen:\n0.0 diff)", ha="center", va="top", fontsize=8, color="#555555")
    ax.annotate("llm.32\n+0.041", xy=(12, ps["llm.32"]["hd_r2_mean"]["mean"]),
                xytext=(10.2, 0.44), fontsize=8, color=C_HD, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_HD, lw=1.0))
    ax.annotate("llm.36\n-0.057", xy=(13, ps["llm.36"]["hd_r2_mean"]["mean"]),
                xytext=(10.9, 0.08), fontsize=8, color=C_HD,
                arrowprops=dict(arrowstyle="->", color=C_HD, lw=1.0))
    ax.set_title("A. Dense Reconstruction ($R^2$, 3-seed mean ± std)")
    ax.set_ylabel("Test $R^2$")
    ax.set_xticks(X_ALL)
    ax.set_xticklabels(SITES, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel 2: Semantic macro_f1 and local margin
    ax = axes[1]
    for key, color, ls, lw, lbl in (
        ("qwen_macro_f1", C_QWEN, "-", 2.1, "Qwen3-VL  macro-F1"),
        ("hd_macro_f1", C_HD, "-", 2.1, "HiDream-O1 macro-F1"),
        ("qwen_margin", C_QWEN, "--", 1.7, "Qwen3-VL  local margin"),
        ("hd_margin", C_HD, "--", 1.7, "HiDream-O1 local margin"),
    ):
        m, sd = series(key)
        ax.plot(X_ALL, m, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.5, label=lbl)
        ax.fill_between(X_ALL, m - sd, m + sd, color=color, alpha=0.14)
    orc_m, _ = series("qwen_oracle_macro_f1")
    ax.plot(X_ALL, orc_m, color=C_GRAY, linestyle=":", linewidth=1.3, label="Majority oracle F1")
    ax.axhline(0.0, color="#aaaaaa", linewidth=0.8)
    ax.axvline(4.5, color="#888888", linestyle=":", linewidth=1.1)
    ax.annotate("llm.36 collapse\nΔF1=-0.263\nΔmargin=-0.080", xy=(13, ps["llm.36"]["hd_macro_f1"]["mean"]),
                xytext=(8.6, 0.24), fontsize=7.8, color=C_HD,
                arrowprops=dict(arrowstyle="->", color=C_HD, lw=1.0))
    ax.set_title("B. Semantic Probe (macro-F1 & Local Margin)")
    ax.set_ylabel("Test score (margin = within_acc − within_major)")
    ax.set_xticks(X_ALL)
    ax.set_xticklabels(SITES, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(-0.22, 0.80)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="center", bbox_to_anchor=(0.42, 0.44), frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel 3: Verbalizability (LLM sites only + cross-lens controls)
    ax = axes[2]
    xl = np.arange(len(LLM_SITES))
    for key, color, ls, lw, mk, lbl in (
        ("qwen_text_topk_hit", C_QWEN, "-", 2.1, "o", "Qwen3-VL  text lens (3-seed)"),
        ("qwen_logit_topk_hit", C_QWEN, "--", 1.5, "s", "Qwen3-VL  logit lens (3-seed)"),
        ("hd_text_topk_hit", C_HD, "-", 2.1, "o", "HiDream-O1 own text lens (3-seed)"),
        ("hd_logit_topk_hit", C_HD, "--", 1.5, "s", "HiDream-O1 own logit lens (3-seed)"),
    ):
        m, sd = series(key, LLM_SITES)
        ax.plot(xl, m, color=color, linestyle=ls, linewidth=lw, marker=mk, markersize=3.8, label=lbl)
        ax.fill_between(xl, m - sd, m + sd, color=color, alpha=0.14)

    qun_txt = [ps[s]["cross_lens_s0"]["hd_qwenlens_qun_text"] for s in LLM_SITES]
    qun_log = [ps[s]["cross_lens_s0"]["hd_qwenlens_qun_logit"] for s in LLM_SITES]
    qnat_txt = [ps[s]["cross_lens_s0"]["hd_qwenlens_nat_text"] for s in LLM_SITES]
    ax.plot(xl, qun_txt, color=C_HD_QUN, linestyle="-", linewidth=1.9, marker="^", markersize=4.8,
            label="HiDream + Qwen lens + Qwen unembed (s0)")
    ax.plot(xl, qun_log, color=C_HD_QUN, linestyle=":", linewidth=1.4, marker="^", markersize=3.5,
            label="HiDream + Qwen unembed logit (s0)")
    ax.plot(xl, qnat_txt, color=C_HD_QNAT, linestyle="-.", linewidth=1.4, marker="d", markersize=3.5,
            label="HiDream + Qwen lens + native unembed (s0)")

    ax.annotate("Same llm.0\nanchor (0.045)", xy=(0, 0.0451), xytext=(0.05, 0.123),
                fontsize=7.6, color=C_HD_QUN,
                arrowprops=dict(arrowstyle="->", color=C_HD_QUN, lw=0.9))
    ax.annotate("Late collapse\n(llm.32: 0.0029)", xy=(7, 0.0029), xytext=(5.4, 0.064),
                fontsize=7.6, color=C_HD_QUN,
                arrowprops=dict(arrowstyle="->", color=C_HD_QUN, lw=0.9))

    ax.set_title("C. Verbalizability & Cross-Lens Control (LLM)")
    ax.set_ylabel("Top-5 object class hit")
    ax.set_xticks(xl)
    ax.set_xticklabels(LLM_SITES, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylim(-0.004, 0.146)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0)

    fig.suptitle("Output-Objective (VLViz v2, 3 split seeds): Qwen3-VL-8B-Instruct vs HiDream-O1-Image-8B",
                 fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_paired_deltas_and_diag(summary: dict, out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    ps = summary["per_site"]
    dq = summary["logit_diag"]["qwen3vl_8b"]
    dh = summary["logit_diag"]["hidream_o1_8b"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=180)
    xl = np.arange(len(LLM_SITES))

    # Left: Paired per-seed deltas (HiDream - Qwen) across LLM depth
    ax = axes[0]
    ax.axvspan(0.7, 4.3, color="#f2c6b4", alpha=0.22, label="Early DeepStack suppression")
    ax.axvspan(5.7, 7.3, color="#b8dfc8", alpha=0.28, label="Late coarse crossover (llm.27–32)")
    ax.axvspan(7.65, 8.35, color="#e6b0aa", alpha=0.35, label="Final <|boi_token|> collapse (llm.36)")
    ax.axhline(0.0, color="#333333", linewidth=1.0)

    for key, color, ls, mk, lbl in (
        ("delta_r2_mean", C_HD, "-", "o", "Δ $R^2_{\\mathrm{mean}}$"),
        ("delta_r2_detail", "#d97706", "--", "s", "Δ $R^2_{\\mathrm{detail}}$"),
        ("delta_margin", C_QWEN, "-", "^", "Δ local margin"),
        ("delta_macro_f1", C_HD_QUN, "-.", "D", "Δ macro-F1"),
    ):
        m = np.array([ps[s][key]["mean"] for s in LLM_SITES])
        sd = np.array([ps[s][key]["std"] for s in LLM_SITES])
        ax.errorbar(xl, m, yerr=sd, color=color, linestyle=ls, marker=mk, markersize=4.5,
                    linewidth=1.9, capsize=2.8, label=lbl)

    ax.set_title("A. Paired Δ (HiDream − Qwen3-VL) Across LLM Depth (3 seeds)")
    ax.set_ylabel("Paired difference (HiDream − Qwen3-VL)")
    ax.set_xticks(xl)
    ax.set_xticklabels(LLM_SITES, rotation=35, ha="right")
    ax.set_ylim(-0.29, 0.085)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2, fontsize=7.6)

    # Right: Residual L2 norm (log scale) + <|boi_token|> collapse annotation
    ax = axes[1]
    diag_sites = ["llm.0", "llm.5", "llm.18", "llm.27", "llm.32", "llm.36"]
    xd = np.arange(len(diag_sites))
    q_img = [dq["image"]["h_l2_norm"][s] for s in diag_sites]
    h_img = [dh["image"]["h_l2_norm"][s] for s in diag_sites]
    q_txt = [dq["text"]["h_l2_norm"][s] for s in diag_sites]
    h_txt = [dh["text"]["h_l2_norm"][s] for s in diag_sites]

    ax.plot(xd, h_img, color=C_HD, linestyle="-", marker="o", linewidth=2.2, label="HiDream image tokens ||h||₂")
    ax.plot(xd, h_txt, color=C_HD, linestyle="--", marker="s", linewidth=1.6, label="HiDream text tokens ||h||₂")
    ax.plot(xd, q_img, color=C_QWEN, linestyle="-", marker="o", linewidth=2.2, label="Qwen3-VL image tokens ||h||₂")
    ax.plot(xd, q_txt, color=C_QWEN, linestyle="--", marker="s", linewidth=1.6, label="Qwen3-VL text tokens ||h||₂")
    ax.set_yscale("log")
    ax.set_xticks(xd)
    ax.set_xticklabels(diag_sites)
    ax.set_ylabel("Mean residual L2 norm ||h||₂ (log scale)")
    ax.set_title("B. Residual Norm Explosion & <|boi_token|> Attractor (s0)")
    ax.set_ylim(1.0, 9e4)
    ax.grid(axis="y", alpha=0.25, which="both")

    # Annotate <|boi_token|> collapse on image tokens
    ax.annotate(
        "HiDream image llm.36:\n||h||₂ = 19,722 (10.8× jump)\n99.6% <|boi_token|> (p=0.994)\nH = 0.019 nats",
        xy=(5, h_img[-1]), xytext=(2.4, 1.4e4),
        fontsize=8.0, color=C_HD, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff5f2", ec=C_HD, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_HD, lw=1.2),
    )
    ax.annotate(
        "HiDream llm.32:\n39.2% <|boi_token|>\nH = 11.28 nats",
        xy=(4, h_img[-2]), xytext=(2.4, 2400),
        fontsize=7.8, color="#8a2e10",
        arrowprops=dict(arrowstyle="->", color="#8a2e10", lw=1.0),
    )
    ax.annotate(
        "Text NLL: Qwen 4.35 vs HD 11.32\nText H(final): 2.98 vs 11.34 nats\nText logit_std: 2.71 vs 0.29",
        xy=(0.48, 0.05), xycoords="axes fraction",
        fontsize=7.9, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#bbbbbb", alpha=0.95),
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.suptitle("Mechanistic Decomposition: Two-Regime Dense Shift & Final-Layer <|boi_token|> Attractor",
                 fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_recon_comparison(data_dir: Path, out_path: Path) -> None:
    """Compose a clean side-by-side LLM reconstruction strip for COCO 10977 and 248314."""
    q_10977 = Image.open(data_dir / "qwen3vl_8b/baseline/oo_v2_s0/recon/recon_10977.png")
    h_10977 = Image.open(data_dir / "hidream_o1_8b/baseline/oo_v2_s0/recon/recon_10977.png")
    q_248314 = Image.open(data_dir / "qwen3vl_8b/baseline/oo_v2_s0/recon/recon_248314.png")
    h_248314 = Image.open(data_dir / "hidream_o1_8b/baseline/oo_v2_s0/recon/recon_248314.png")

    # Crop the LLM row (bottom half, y=405..800, x=28..2016) from each 2016x800 image
    crop_box = (28, 405, 2016, 800)
    rows = [
        ("COCO 10977 — Qwen3-VL-8B (LLM)", q_10977.crop(crop_box)),
        ("COCO 10977 — HiDream-O1-Image (LLM)", h_10977.crop(crop_box)),
        ("COCO 248314 — Qwen3-VL-8B (LLM)", q_248314.crop(crop_box)),
        ("COCO 248314 — HiDream-O1-Image (LLM)", h_248314.crop(crop_box)),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(13.5, 11.4), dpi=160)
    for ax, (title, im) in zip(axes, rows):
        ax.imshow(np.asarray(im))
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold",
                     color=C_QWEN if "Qwen" in title else C_HD, pad=3)
        ax.axis("off")

    fig.suptitle(
        "Ridge Reconstruction Across LLM Depth (vlviz recon, split_seed=0; ViT rows are bit-for-bit identical)",
        fontsize=11.5, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975], h_pad=0.6)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    args = ap.parse_args()

    summary = build_summary(args.data_dir)
    summary_path = args.out_dir / "e003_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {summary_path}")

    fig_dir = args.out_dir / "figures"
    plot_v2_curves_3seed(summary, fig_dir / "e004_v2_curves_3seed.png")
    print(f"wrote {fig_dir / 'e004_v2_curves_3seed.png'}")
    plot_paired_deltas_and_diag(summary, fig_dir / "e004_paired_deltas_and_diag.png")
    print(f"wrote {fig_dir / 'e004_paired_deltas_and_diag.png'}")
    plot_recon_comparison(args.data_dir, fig_dir / "e004_recon_comparison.png")
    print(f"wrote {fig_dir / 'e004_recon_comparison.png'}")


if __name__ == "__main__":
    main()
