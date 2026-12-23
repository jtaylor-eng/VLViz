#!/usr/bin/env python3
"""Generate Track B1 (Qwen3-VL-2B replication) and Track B2 (2B + 8B recovery dissection) figures."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> dict[tuple[str, str, str, str, str], float]:
    by: dict[tuple[str, str, str, str, str], float] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            by[(r["condition"], r["site"], r["role"], r["readout"], r["metric"])] = float(r["value"])
    return by


def site_depth(site: str, max_layer: int) -> float:
    return int(site.split(".")[1]) / max_layer


def plot_b1_2b_replication() -> None:
    by = load_csv(DATA / "e005_qwen3_2b_full/interventions/metrics.csv")
    llm_sites = ["llm.0", "llm.1", "llm.2", "llm.3", "llm.4", "llm.7", "llm.11", "llm.14", "llm.18", "llm.21", "llm.25", "llm.28"]
    xs = [int(s.split(".")[1]) for s in llm_sites]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
    plt.rcParams.update({"font.size": 9.5})

    # Panel A: p_choose_donor across depth
    ax = axes[0]
    curves = [
        ("patch_ds_all", "patch_ds_all (ds.0+1+2)", "#d62728", "-", "o", 2.3),
        ("patch_ds2", "patch_ds2 (layer 3)", "#ff7f0e", "-", "s", 1.8),
        ("patch_ds1", "patch_ds1 (layer 2)", "#2ca02c", "-", "^", 1.8),
        ("patch_ds0", "patch_ds0 (layer 1)", "#1f77b4", "-", "D", 1.8),
        ("mean_ds_all", "mean_ds_all", "#9467bd", "--", None, 1.5),
        ("none", "none (baseline)", "#444444", ":", None, 1.5),
    ]
    for cond, label, color, ls, mk, lw in curves:
        ys = [by[(cond, s, "conflict", "semantic", "p_choose_donor")] for s in llm_sites]
        ax.plot(xs, ys, label=label, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw)
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvspan(1, 3, color="#ffe8cc", alpha=0.35, label="DeepStack injection (1..3)")
    ax.set_title("A. Semantic Donor Preference (Qwen3-VL-2B)", fontweight="bold")
    ax.set_xlabel("LLM layer")
    ax.set_ylabel("P(choose donor | conflict)")
    ax.set_ylim(-0.02, 0.82)
    ax.set_xlim(-0.5, 28.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.9)
    ax.annotate("llm.3: 0.709", xy=(3, 0.7092), xytext=(6.5, 0.74),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0), fontsize=8.2, color="#d62728", fontweight="bold")
    ax.annotate("llm.28: 0.069", xy=(28, 0.0691), xytext=(19.2, 0.30),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0), fontsize=8.2, color="#d62728", fontweight="bold")

    # Panel B: Dual dissociation at llm.1 (dense detail vs semantic) + patch_ds_all dense
    ax = axes[1]
    ds_sites = ["llm.0", "llm.1", "llm.2", "llm.3", "llm.4", "llm.7", "llm.11", "llm.14", "llm.21", "llm.28"]
    dxs = [int(s.split(".")[1]) for s in ds_sites]
    ax.plot(dxs, [by[("none", s, "host", "dense", "r2_detail")] for s in ds_sites],
            color="#444444", ls=":", lw=1.6, label="none (host)")
    ax.plot(dxs, [by[("patch_ds0", s, "donor", "dense", "r2_detail")] for s in ds_sites],
            color="#1f77b4", ls="-", marker="D", ms=4.5, lw=2.0, label="patch_ds0 (donor)")
    ax.plot(dxs, [by[("patch_ds0", s, "host", "dense", "r2_detail")] for s in ds_sites],
            color="#1f77b4", ls="--", marker="D", ms=3.5, lw=1.5, alpha=0.8, label="patch_ds0 (host)")
    ax.plot(dxs, [by[("patch_ds_all", s, "donor", "dense", "r2_detail")] for s in ds_sites],
            color="#d62728", ls="-", marker="o", ms=4.5, lw=2.0, label="patch_ds_all (donor)")
    ax.plot(dxs, [by[("patch_ds_all", s, "host", "dense", "r2_detail")] for s in ds_sites],
            color="#d62728", ls="--", marker="o", ms=3.5, lw=1.5, alpha=0.8, label="patch_ds_all (host)")
    ax.axhline(0.0, color="#666666", lw=0.9)
    ax.set_title("B. Dense Pixel Detail Dual Dissociation (2B)", fontweight="bold")
    ax.set_xlabel("LLM layer")
    ax.set_ylabel("Dense R²_detail (frozen baseline ridge)")
    ax.set_ylim(-0.24, 0.25)
    ax.set_xlim(-0.5, 28.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, framealpha=0.9)
    ax.annotate("patch_ds0 llm.1:\nD=+0.161, H=-0.152\n(sem pD=0.078!)", xy=(1, 0.1612), xytext=(6.0, 0.165),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0), fontsize=7.8, color="#1f77b4", fontweight="bold")

    # Panel C: Verbalizability (llm.25 logit & text lens) host vs donor
    ax = axes[2]
    bar_conds = ["none", "patch_ds0", "patch_ds2", "patch_ds_all", "mean_ds_all", "patch_llm0_only", "mean_llm0"]
    bar_labels = ["none", "ds0", "ds2", "ds_all", "mean_ds", "llm0_only", "mean_llm0"]
    x = np.arange(len(bar_conds))
    w = 0.36
    h_logit = [by[(c, "llm.25", "host", "lens_logit", "obj_hit")] for c in bar_conds]
    d_logit = [by[(c, "llm.25", "donor", "lens_logit", "obj_hit")] for c in bar_conds]
    ax.bar(x - w / 2, h_logit, w, color="#1f77b4", label="Host obj_hit (logit lens)")
    ax.bar(x + w / 2, d_logit, w, color="#d62728", label="Donor obj_hit (logit lens)")
    for i, (hv, dv) in enumerate(zip(h_logit, d_logit)):
        if hv > 0.1:
            ax.text(i - w / 2, hv + 0.012, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.2, color="#1f77b4")
        if dv > 0.1:
            ax.text(i + w / 2, dv + 0.012, f"{dv:.2f}", ha="center", va="bottom", fontsize=7.2, color="#d62728")
    ax.set_title("C. Late Verbalizability at llm.25 (2B)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, rotation=22, ha="right", fontsize=8.3)
    ax.set_ylabel("Top-5 object hit rate")
    ax.set_ylim(0.0, 0.68)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    fig.suptitle("Track B1: Independent Replication of DeepStack Dual Dissociation & Recovery on Qwen3-VL-2B (987 COCO pairs)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGS / "track_b1_qwen3_2b_replication.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_b2_dissection() -> None:
    specs = [
        (
            "Qwen3-VL-2B (28 layers)",
            28,
            DATA / "e005_qwen3_2b_full/interventions/metrics.csv",
            DATA / "e005_qwen3_2b_full/retrained_host_donor.json",
            ["llm.0", "llm.1", "llm.2", "llm.3", "llm.4", "llm.7", "llm.11", "llm.14", "llm.18", "llm.21", "llm.25", "llm.28"],
            ["llm.1", "llm.2", "llm.3", "llm.4", "llm.7", "llm.14", "llm.28"],
        ),
        (
            "Qwen3-VL-8B (36 layers)",
            36,
            DATA / "e006_qwen3_8b_b2/interventions/metrics.csv",
            DATA / "e006_qwen3_8b_b2/retrained_host_donor.json",
            ["llm.0", "llm.1", "llm.2", "llm.3", "llm.4", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36"],
            ["llm.1", "llm.2", "llm.3", "llm.5", "llm.9", "llm.18", "llm.36"],
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6), dpi=180)
    plt.rcParams.update({"font.size": 9.3})

    for row_idx, (title, max_l, csv_path, ret_path, llm_sites, ret_sites) in enumerate(specs):
        by = load_csv(csv_path)
        ret = json.loads(ret_path.read_text())["sites"]
        xs = [int(s.split(".")[1]) for s in llm_sites]
        rxs = [int(s.split(".")[1]) for s in ret_sites]

        # Col 0: Test 1 — Retrained Host vs Donor F1 + frozen baseline + subspace cosine
        ax = axes[row_idx, 0]
        ret_h = [ret[s]["retrained_host"]["test_on_host"]["macro_f1"] for s in ret_sites]
        ret_d = [ret[s]["retrained_donor"]["test_on_donor"]["macro_f1"] for s in ret_sites]
        frz_h = [ret[s]["frozen_baseline_on_patch_ds_all"]["frozen_on_host"]["macro_f1"] for s in ret_sites]
        frz_d = [ret[s]["frozen_baseline_on_patch_ds_all"]["frozen_on_donor"]["macro_f1"] for s in ret_sites]
        cos_hd = ret["llm.3"]["weight_geometry"]["host_vs_donor"]["mean_class_cos"]
        cos_hb = ret["llm.3"]["weight_geometry"]["host_vs_base"]["mean_class_cos"]
        cos_db = ret["llm.3"]["weight_geometry"]["donor_vs_base"]["mean_class_cos"]

        ax.plot(rxs, ret_h, color="#1f77b4", ls="-", marker="o", lw=2.3, ms=5.5, label="Retrained Host probe (F1)")
        ax.plot(rxs, ret_d, color="#d62728", ls="-", marker="s", lw=2.3, ms=5.5, label="Retrained Donor probe (F1)")
        ax.plot(rxs, frz_h, color="#1f77b4", ls="--", marker="o", lw=1.4, ms=4, alpha=0.65, label="Frozen baseline -> Host")
        ax.plot(rxs, frz_d, color="#d62728", ls="--", marker="s", lw=1.4, ms=4, alpha=0.65, label="Frozen baseline -> Donor")
        ax.set_title(f"{title} — Test 1: Subspace Survival", fontweight="bold")
        ax.set_xlabel("LLM layer")
        ax.set_ylabel("Test Semantic Macro-F1 (patch_ds_all)")
        ax.set_ylim(0.0, 0.78)
        ax.set_xlim(0, max_l + 1)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.6, loc="lower left", frameon=True, framealpha=0.92)
        ax.text(
            0.98, 0.56,
            f"At llm.3:\nretH={ret_h[2]:.3f}, retD={ret_d[2]:.3f}\ncos(H,D)={cos_hd:+.3f}\ncos(H,B)={cos_hb:+.3f}\ncos(D,B)={cos_db:+.3f}",
            transform=ax.transAxes, ha="right", va="center", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#cccccc"),
        )

        # Col 1: Test 2 — Reverse patching mirror symmetry & mean_llm0
        ax = axes[row_idx, 1]
        ax.plot(xs, [by[("patch_ds_all", s, "conflict", "semantic", "p_choose_donor")] for s in llm_sites],
                color="#d62728", ls="-", marker="o", lw=2.2, ms=4.5, label="patch_ds_all (donor ds.0..2)")
        ax.plot(xs, [by[("patch_llm0_only", s, "conflict", "semantic", "p_choose_donor")] for s in llm_sites],
                color="#1f77b4", ls="-", marker="s", lw=2.2, ms=4.5, label="patch_llm0_only (donor llm.0)")
        ax.plot(xs, [by[("mean_llm0", s, "host", "semantic", "macro_f1")] for s in llm_sites],
                color="#9467bd", ls="-.", marker="^", lw=1.9, ms=4.5, label="mean_llm0 (Host F1, keep ds.0..2)")
        ax.plot(xs, [by[("none", s, "conflict", "semantic", "p_choose_donor")] for s in llm_sites],
                color="#444444", ls=":", lw=1.5, label="none (p_choose_donor)")
        ax.axhline(0.5, color="#888888", ls="--", lw=0.9, alpha=0.7)
        ax.set_title(f"{title} — Test 2: Reverse Patching", fontweight="bold")
        ax.set_xlabel("LLM layer")
        ax.set_ylabel("P(choose donor) / Host Macro-F1")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(-0.5, max_l + 0.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="center right", frameon=True, framealpha=0.92)
        end_site = f"llm.{max_l}"
        p_rev_3 = by[("patch_llm0_only", "llm.3", "conflict", "semantic", "p_choose_donor")]
        p_rev_end = by[("patch_llm0_only", end_site, "conflict", "semantic", "p_choose_donor")]
        m_end = by[("mean_llm0", end_site, "host", "semantic", "macro_f1")]
        ax.text(
            0.03, 0.96,
            f"patch_llm0_only:\nllm.3={p_rev_3:.3f} -> {end_site}={p_rev_end:.3f}\nmean_llm0 {end_site} F1={m_end:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#cccccc"),
        )

        # Col 2: Test 3 — Post-injection self-only attention
        ax = axes[row_idx, 2]
        p_ds = [by[("patch_ds_all", s, "conflict", "semantic", "p_choose_donor")] for s in llm_sites]
        p_ds_s3 = [by[("patch_ds_all_self_after_3", s, "conflict", "semantic", "p_choose_donor")] for s in llm_sites]
        p_none = [by[("none", s, "conflict", "semantic", "p_choose_donor")] for s in llm_sites]
        p_none_s3 = [by[("none_self_after_3", s, "conflict", "semantic", "p_choose_donor")] for s in llm_sites]

        ax.plot(xs, p_ds, color="#d62728", ls="-", marker="o", lw=2.2, ms=4.5, label="patch_ds_all (full causal)")
        ax.plot(xs, p_ds_s3, color="#ff7f0e", ls="-", marker="D", lw=2.2, ms=4.5, label="patch_ds_all + self_after_3")
        ax.plot(xs, p_none, color="#444444", ls=":", lw=1.6, label="none (full causal)")
        ax.plot(xs, p_none_s3, color="#2ca02c", ls="--", marker="^", lw=1.7, ms=4.0, label="none + self_after_3")
        ax.axvline(3, color="#666666", ls="--", lw=1.0, alpha=0.8)
        ax.axvspan(3, max_l, color="#e8f4f8", alpha=0.35)
        ax.axhline(0.5, color="#888888", ls="--", lw=0.9, alpha=0.7)

        raw_rec = (p_ds_s3[3] - p_ds_s3[-1]) / (p_ds[3] - p_ds[-1])
        adj_rec = 1.0 - (p_ds_s3[-1] - p_none_s3[-1]) / (p_ds_s3[3] - p_none_s3[3])
        d_f1_s3 = by[("patch_ds_all_self_after_3", end_site, "donor", "semantic", "macro_f1")]
        d_f1_full = by[("patch_ds_all", end_site, "donor", "semantic", "macro_f1")]

        ax.set_title(f"{title} — Test 3: No Image Attn > llm.3", fontweight="bold")
        ax.set_xlabel("LLM layer")
        ax.set_ylabel("P(choose donor | conflict)")
        ax.set_ylim(-0.02, 0.80)
        ax.set_xlim(-0.5, max_l + 0.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right", frameon=True, framealpha=0.92)
        ax.text(
            0.97, 0.50,
            f"Raw recovery: {raw_rec*100:.1f}%\nAdj. vs none_s3: {adj_rec*100:.1f}%\nDonor F1@{end_site}:\nfull={d_f1_full:.3f}, s3={d_f1_s3:.3f}",
            transform=ax.transAxes, ha="right", va="center", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#cccccc"),
        )

    fig.suptitle("Track B2: Causal Dissection of DeepStack Recovery on Qwen3-VL-2B & 8B (987 COCO pairs)",
                 fontsize=12.0, fontweight="bold", y=1.005)
    fig.tight_layout()
    out = FIGS / "track_b2_recovery_dissection.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    plot_b1_2b_replication()
    plot_b2_dissection()
