"""Generate e003 publication-quality figures for compression-canonicalization.

Outputs:
  - figures/e003_activation_geometry.png
  - figures/e003_probe_transfer_and_task_subspaces.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "e002_canonicalize_audit.json"
FIG_DIR = HERE / "figures"

SITES = ["llm.0", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36"]
LAYERS = [0, 5, 9, 14, 18, 23, 27, 32, 36]


def _setup_style() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.28,
        "grid.linestyle": "-",
        "lines.linewidth": 2.0,
        "lines.markersize": 5.2,
    })


def plot_activation_geometry(d: dict) -> Path:
    ag_ln = d["activation_geometry"]["ln"]
    ag_raw = d["activation_geometry"]["raw"]
    null_ln = d["shuffled_null"]["ln"]
    jk_ln = d["geometry_jackknife_95ci"]["ln"]
    tg = d["token_geometry"]

    x = np.arange(len(SITES))
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6), dpi=180)
    fig.suptitle(
        "InternVL3.5-8B-Flash (e002): Activation-Space Subspace Canonicalization Across LLM Depth (N=1,000 COCO val2017)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Top-64 Principal-Angle Spectra (LN space)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    spec_sites = [
        ("llm.0", "#d62728", "-"),
        ("llm.5", "#ff7f0e", "-"),
        ("llm.9", "#bcbd22", "-"),
        ("llm.14", "#2ca02c", "-"),
        ("llm.27", "#1f77b4", "-"),
        ("llm.36", "#9467bd", "--"),
    ]
    ranks = np.arange(1, 65)
    for s, col, ls in spec_sites:
        pa = ag_ln[s]["principal_angles"]["k64"]
        sv = np.array(pa["cos_theta"])
        ax.plot(
            ranks,
            sv,
            color=col,
            ls=ls,
            lw=2.0,
            label=f"{s} (G64={pa['grassmann_overlap']:.3f}, med={pa['median_cos']:.3f})",
        )
    ax.set_title("A. Top-64 Principal-Angle Cosine Spectra (LN Space)")
    ax.set_xlabel("Principal angle index i (1 = closest, 64 = farthest)")
    ax.set_ylabel(r"$\cos \theta_i$ between top-64 PCA subspaces")
    ax.set_xlim(1, 64)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(True)
    ax.legend(loc="lower left", framealpha=0.93, fontsize=7.6)
    ax.text(
        0.03,
        0.48,
        "Median angle narrows:\n49.5° (llm.0) → 13.4° (llm.27)",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.94),
    )

    # ------------------------------------------------------------------
    # Panel B: Coordinate / Subspace Alignment vs Depth (LN space)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    g16 = np.array([ag_ln[s]["principal_angles"]["k16"]["grassmann_overlap"] for s in SITES])
    g64 = np.array([ag_ln[s]["principal_angles"]["k64"]["grassmann_overlap"] for s in SITES])
    g64_lo = np.array([jk_ln[s]["grassmann_k64"]["lo95"] for s in SITES])
    g64_hi = np.array([jk_ln[s]["grassmann_k64"]["hi95"] for s in SITES])
    g256 = np.array([ag_ln[s]["principal_angles"]["k256"]["grassmann_overlap"] for s in SITES])
    mcos = np.array([ag_ln[s]["mean_cos"] for s in SITES])
    cos_ln = np.array([tg[s]["cos_ln"] for s in SITES])

    ax.plot(x, g256, color="#17becf", marker="D", lw=1.9, label="Grassmann G256 (0.376 → 0.893)")
    ax.plot(x, g64, color="#1f77b4", marker="o", lw=2.3, label="Grassmann G64 (0.374 → 0.869, 95% CI)")
    ax.fill_between(x, g64_lo, g64_hi, color="#1f77b4", alpha=0.18)
    ax.plot(x, g16, color="#2ca02c", marker="^", lw=1.8, label="Grassmann G16 (0.268 → 0.818)")
    ax.plot(x, mcos, color="#d62728", marker="s", ls="--", lw=1.9, label="Mean-vector cos (0.369 → 0.994)")
    ax.plot(x, cos_ln, color="#7f7f7f", marker="v", ls=":", lw=1.8, label="Token act cos_ln (0.415 → 0.805)")

    ax.set_title("B. Basis-Dependent Subspace Alignment Across Depth (LN)")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES)
    ax.set_ylabel("Overlap / Cosine similarity")
    ax.set_ylim(0.18, 1.05)
    ax.grid(True)
    ax.legend(loc="lower right", framealpha=0.93, fontsize=7.5)
    ax.annotate(
        "Peak G64 = 0.869\n(+0.495 vs llm.0)",
        xy=(6, g64[6]),
        xytext=(3.2, 0.93),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0),
    )

    # ------------------------------------------------------------------
    # Panel C: Basis-Invariant Similarity (CCA / PWCCA / CKA / wCKA) + Null
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cca64 = np.array([ag_ln[s]["reg_cca"]["lam_0.01"]["cca_top64"] for s in SITES])
    cca64_null = np.array([null_ln[s]["cca_top64_lam1e-2"] for s in SITES])
    pw256 = np.array([ag_ln[s]["svcca_pwcca"]["svcca_256"]["pwcca_sym"] for s in SITES])
    cka = np.array([ag_ln[s]["cka_linear"] for s in SITES])
    cka_null = np.array([null_ln[s]["cka_linear"] for s in SITES])
    cca_all = np.array([ag_ln[s]["reg_cca"]["lam_0.01"]["cca_all"] for s in SITES])
    wcka = np.array([ag_ln[s]["reg_cca"]["lam_0.01"]["whitened_cka"] for s in SITES])
    wcka_null = np.array([null_ln[s]["whitened_cka_lam1e-2"] for s in SITES])

    ax.plot(x, cca64, color="#1f77b4", marker="o", lw=2.1, label="Reg-CCA top-64 (λ=1e-2): 0.933 → 0.946 → 0.854")
    ax.plot(x, cca64_null, color="#1f77b4", ls=":", lw=1.2, alpha=0.65, label="Shuffled-image null (CCA64 / CKA / wCKA)")
    ax.plot(x, cka, color="#d62728", marker="s", lw=2.0, label="Linear CKA (LN): 0.709 → 0.772 → 0.423")
    ax.plot(x, cka_null, color="#d62728", ls=":", lw=1.2, alpha=0.65)
    ax.plot(x, pw256, color="#9467bd", marker="^", lw=2.0, label="PWCCA (k=256): 0.617 → 0.700 → 0.562")
    ax.plot(x, cca_all, color="#2ca02c", marker="D", lw=2.0, label="Reg-CCA all-4096: 0.197 → 0.422 (2.14×)")
    ax.plot(x, wcka, color="#ff7f0e", marker="v", lw=2.0, label="Whitened CKA (λ=1e-2): 0.148 → 0.284 (1.91×)")
    ax.plot(x, wcka_null, color="#ff7f0e", ls=":", lw=1.2, alpha=0.65)

    ax.axhline(0.0, color="#aaaaaa", lw=0.7, ls="-")
    ax.axvline(3, color="#555555", ls="--", lw=1.0, alpha=0.55)
    ax.text(3.12, 0.81, "Peak paired\nconvergence\n(llm.14)", fontsize=7.6, color="#333333")
    ax.set_title("C. Basis-Invariant Similarity vs. Shuffled Null (LN Space)")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES)
    ax.set_ylabel("Similarity (1 = identical)")
    ax.set_ylim(-0.24, 1.04)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True)
    ax.legend(loc="lower center", ncol=2, framealpha=0.95, fontsize=6.9, bbox_to_anchor=(0.5, 0.01))

    # ------------------------------------------------------------------
    # Panel D: Massive-Activation Diagnostic (Raw vs LN CKA & Top-1 Var)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.spines["right"].set_visible(True)
    cka_raw = np.array([ag_raw[s]["cka_linear"] for s in SITES])
    g64_raw = np.array([ag_raw[s]["principal_angles"]["k64"]["grassmann_overlap"] for s in SITES])
    top1_raw = np.array([ag_raw[s]["top1_var_frac_y"] for s in SITES])
    top1_ln = np.array([ag_ln[s]["top1_var_frac_y"] for s in SITES])

    l1 = ax.plot(x, cka, color="#d62728", marker="s", lw=2.1, label="Linear CKA — LN space")
    l2 = ax.plot(x, cka_raw, color="#d62728", marker="o", ls="--", lw=2.0, label="Linear CKA — RAW residual (collapses to 0.0014)")
    l3 = ax.plot(x, g64_raw, color="#1f77b4", marker="^", ls="-.", lw=1.8, label="Grassmann G64 — RAW residual (0.351 → 0.871)")
    ax.axhline(0.0, color="#aaaaaa", lw=0.7, ls="-")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES)
    ax.set_ylabel("CKA / Grassmannian overlap")
    ax.set_ylim(-0.30, 1.05)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l4 = ax2.plot(x, top1_raw, color="#7f7f7f", marker="D", ls=":", lw=2.0, label="Top-1 PC var frac — RAW (0.981 at llm.18)")
    l5 = ax2.plot(x, top1_ln, color="#2ca02c", marker="v", ls=":", lw=1.7, label="Top-1 PC var frac — LN (0.06–0.11)")
    ax2.set_ylabel("Top-1 PC variance fraction (f64)", color="#555555")
    ax2.tick_params(axis="y", labelcolor="#555555")
    ax2.set_ylim(-0.30, 1.05)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(lines, [l.get_label() for l in lines], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01), framealpha=0.95, fontsize=6.7)
    ax.set_title("D. Massive-Activation Confound in Raw Space (llm.18–32)")
    ax.annotate(
        "Qwen3 outlier sink:\nmax|h|≈14,344\neff_rank=1.2 (raw)",
        xy=(4, cka_raw[4]),
        xytext=(5.15, 0.22),
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out = FIG_DIR / "e003_activation_geometry.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_transfer_and_task(d: dict) -> Path:
    pt = d["probe_transfer"]
    ts = d["task_subspace_alignment"]
    x = np.arange(len(SITES))

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6), dpi=180)
    fig.suptitle(
        "InternVL3.5-8B-Flash (e002): Cross-Branch Probe Transfer Decomposition & Task-Variable Subspace Canonicalization",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )

    def _pt_ci(metric_key: str, mode: str):
        m = np.array([pt[s]["bootstrap_95ci"][metric_key][mode]["mean"] for s in SITES])
        lo = np.array([pt[s]["bootstrap_95ci"][metric_key][mode]["lo95"] for s in SITES])
        hi = np.array([pt[s]["bootstrap_95ci"][metric_key][mode]["hi95"] for s in SITES])
        return m, lo, hi

    # ------------------------------------------------------------------
    # Panel A: Semantic Transfer (W_256 -> f64, acc)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    s_nat, s_nat_lo, s_nat_hi = _pt_ci("sem_acc", "native_f64")
    s_raw, s_raw_lo, s_raw_hi = _pt_ci("sem_acc", "raw")
    s_cn, s_cn_lo, s_cn_hi = _pt_ci("sem_acc", "center_iso_raw256")
    s_pr, s_pr_lo, s_pr_hi = _pt_ci("sem_acc", "procrustes_orth_raw256")
    s_aff, s_aff_lo, s_aff_hi = _pt_ci("sem_acc", "affine_ridge")

    ax.plot(x, s_nat, color="#111111", ls="--", marker="o", lw=2.2, label="Native W_64(f64) ceiling")
    ax.fill_between(x, s_nat_lo, s_nat_hi, color="#111111", alpha=0.08)
    ax.plot(x, s_aff, color="#2ca02c", marker="D", lw=2.0, label="OOF Ridge-Affine (llm.0: 0.647, 87.3% rec)")
    ax.fill_between(x, s_aff_lo, s_aff_hi, color="#2ca02c", alpha=0.13)
    ax.plot(x, s_pr, color="#1f77b4", marker="^", lw=2.1, label="OOF Orth. Procrustes (llm.0: 0.544, 65.1% rec)")
    ax.fill_between(x, s_pr_lo, s_pr_hi, color="#1f77b4", alpha=0.14)
    ax.plot(x, s_cn, color="#ff7f0e", marker="s", lw=2.0, label="OOF Center + L2-norm (llm.0: 0.244, −0.461 gap)")
    ax.fill_between(x, s_cn_lo, s_cn_hi, color="#ff7f0e", alpha=0.14)
    ax.plot(x, s_raw, color="#d62728", marker="v", ls=":", lw=1.9, label="Raw zero-shot W_256(f64) (llm.0: 0.114)")
    ax.fill_between(x, s_raw_lo, s_raw_hi, color="#d62728", alpha=0.12)

    ax.set_title("A. Semantic Probe Transfer W_256 → f64 (LN Space, 95% CI)")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES)
    ax.set_ylabel("Mask-token semantic accuracy")
    ax.set_ylim(0.06, 0.86)
    ax.grid(True)
    ax.legend(loc="lower right", framealpha=0.94, fontsize=7.4)

    # ------------------------------------------------------------------
    # Panel B: Dense Transfer (W_256 -> f64, r2_mean)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    d_nat = np.array([pt[s]["dense"]["native_f64"]["r2_mean"] for s in SITES])
    d_raw = np.array([pt[s]["dense"]["raw"]["r2_mean"] for s in SITES])
    d_cn = np.array([pt[s]["dense"]["center_iso_raw256"]["r2_mean"] for s in SITES])
    d_pr = np.array([pt[s]["dense"]["procrustes_orth_pool"]["r2_mean"] for s in SITES])
    d_aff = np.array([pt[s]["dense"]["affine_ridge"]["r2_mean"] for s in SITES])

    ax.axhline(0.0, color="#555555", ls=":", lw=1.0)
    ax.plot(x, d_nat, color="#111111", ls="--", marker="o", lw=2.2, label="Native W_64(f64) ceiling")
    ax.plot(x, d_aff, color="#2ca02c", marker="D", lw=2.1, label="OOF Ridge-Affine (llm.0: +0.442, 93.7% native)")
    # Plot Procrustes from llm.5 onward (llm.0 is -1.706, off-scale)
    ax.plot(x[1:], d_pr[1:], color="#1f77b4", marker="^", lw=2.0, label="OOF Orth. Procrustes (llm.5+; raw outlier dip llm.18–32)")
    # Plot center+L2 from llm.9 onward (llm.0=-223.4, llm.5=-1.25)
    ax.plot(x[2:], d_cn[2:], color="#ff7f0e", marker="s", lw=2.0, label="OOF Center + L2-norm (llm.9+)")
    # Plot raw from llm.14 onward (llm.0=-2403.7, llm.5=-13.28, llm.9=-1.87)
    ax.plot(x[3:], d_raw[3:], color="#d62728", marker="v", ls=":", lw=1.9, label="Raw zero-shot W_256(f64) (llm.14+)")

    ax.set_title("B. Dense RGB Transfer W_256 → f64 (r2_mean, Raw Space)")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES)
    ax.set_ylabel("Dense cell-mean R² (r2_mean)")
    ax.set_ylim(-0.42, 0.56)
    ax.set_yticks([-0.2, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.grid(True)
    ax.legend(loc="lower left", framealpha=0.95, fontsize=6.8, bbox_to_anchor=(0.005, 0.01))
    ax.text(
        0.99,
        0.02,
        "Off-scale early r2_mean:\n"
        "llm.0: raw −2403.7 | center+L2 −223.4\n"
        "       diag −167.4 | orth Proc −1.71 | affine +0.442\n"
        "llm.5: raw −13.28  | center+L2 −1.25  | Proc +0.297",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel C: llm.0 Disentanglement Bar Chart (Offset/Scale vs Rotation vs Shear)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    p0_s = pt["llm.0"]["semantic"]
    p0_d = pt["llm.0"]["dense"]
    cats = ["Raw\nzero-shot", "Center +\nL2-norm", "Center +\ndiag std", "Orth.\nProcrustes", "Ridge-\nAffine", "Native\nW_64"]
    keys = ["raw", "center_iso_raw256", "center_diag_raw256", "procrustes_orth_raw256", "affine_ridge", "native_f64"]

    sem_vals = [p0_s[k]["acc"] for k in keys]
    # Use LN OOF activation R^2 for alignment modes (clamp raw -0.62 to show negative cleanly; native is N/A)
    act_vals = [
        p0_s["raw"]["act_oof_r2"],
        p0_s["center_iso_pool256"]["act_oof_r2"],
        p0_s["center_diag_raw256"]["act_oof_r2"],
        p0_s["procrustes_orth_pool"]["act_oof_r2"],
        p0_s["affine_ridge"]["act_oof_r2"],
        np.nan,
    ]
    # Dense R^2_mean (only affine and native are positive; annotate negative values cleanly)
    bx = np.arange(len(cats))
    w = 0.36
    bars1 = ax.bar(bx - w / 2, sem_vals, width=w, color="#1f77b4", alpha=0.90, label="Semantic transfer acc (LN)")
    act_plot = [v if np.isfinite(v) else 0.0 for v in act_vals]
    bars2 = ax.bar(bx[:-1] + w / 2, act_plot[:-1], width=w, color="#2ca02c", alpha=0.85, label="OOF Activation R² (LN, f64 → pool256)")
    ax.axhline(0.0, color="#333333", lw=0.9)

    for rect, val in zip(bars1, sem_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1f77b4")
    for rect, val in zip(bars2, act_plot[:-1]):
        va = "bottom" if val >= 0 else "top"
        dy = 0.02 if val >= 0 else -0.025
        ax.text(rect.get_x() + rect.get_width() / 2, val + dy, f"{val:+.2f}", ha="center", va=va, fontsize=7.3, fontweight="bold", color="#2ca02c")

    # Add dense r2_mean text strip along top
    dense_strs = ["−2404", "−223", "−167", "−1.71", "+0.442", "+0.472"]
    ax.text(0.01, 0.975, "Dense RGB r2_mean:", transform=ax.transAxes, ha="left", va="top", fontsize=7.2, fontweight="bold", color="#333333")
    for i, ds in enumerate(dense_strs):
        col = "#2ca02c" if ds.startswith("+") else "#d62728"
        ax.text(i, 0.855, f"{ds}", ha="center", va="center", fontsize=7.1, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.17", fc="#f8f8f8", ec=col, lw=0.8, alpha=0.92))

    ax.set_title("C. llm.0 Decomposition: Scale/Offset vs. Rotation vs. Affine Shear")
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Accuracy / OOF Activation R²")
    ax.set_ylim(-0.75, 1.00)
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", framealpha=0.94, fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel D: Task-Variable Subspace Alignment (RGB-3, Sem-80, Dense-32)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.spines["right"].set_visible(True)

    wg_rgb = np.array([ts[s]["dense_rgb_3"]["weight_grassmann"] for s in SITES])
    wg_sem = np.array([ts[s]["semantic_80"]["weight_grassmann"] for s in SITES])
    cca_rgb = np.array([ts[s]["dense_rgb_3"]["branch_cca_mean"] for s in SITES])
    cca_sem = np.array([ts[s]["semantic_80"]["branch_cca_mean"] for s in SITES])
    gain_sem = np.array([ts[s]["semantic_80"]["bootstrap_95ci"]["union_procrustes_gain_r2"]["mean"] for s in SITES])
    gain_d32 = np.array([ts[s]["dense_top32"]["bootstrap_95ci"]["union_procrustes_gain_r2"]["mean"] for s in SITES])

    l1 = ax.plot(x, cca_rgb, color="#d62728", marker="o", ls="--", lw=1.9, label="RGB-3 branch CCA (0.819 → 0.878)")
    l2 = ax.plot(x, wg_rgb, color="#d62728", marker="s", lw=2.2, label="RGB-3 weight Grassmann (0.0007 → 0.807)")
    l3 = ax.plot(x, cca_sem, color="#1f77b4", marker="^", ls="--", lw=1.9, label="Sem-80 branch CCA (0.529 → 0.631)")
    l4 = ax.plot(x, wg_sem, color="#1f77b4", marker="D", lw=2.2, label="Sem-80 weight Grassmann (0.039 → 0.495)")
    ax.set_xticks(x)
    ax.set_xticklabels(SITES)
    ax.set_ylabel("Subspace Grassmannian / Branch CCA")
    ax.set_ylim(-0.04, 1.02)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l5 = ax2.plot(x, gain_d32, color="#ff7f0e", marker="v", ls=":", lw=2.0, label="Dense-32 union rot. gap ΔR² (0.650 → 0.009)")
    l6 = ax2.plot(x, gain_sem, color="#9467bd", marker="P", ls=":", lw=2.0, label="Sem-80 union rot. gap ΔR² (0.270 → 0.013)")
    ax2.set_ylabel("Union-subspace rotational gap (ΔR²_proc)", color="#6a3d9a")
    ax2.tick_params(axis="y", labelcolor="#6a3d9a")
    ax2.set_ylim(-0.03, 0.74)

    lines = l1 + l2 + l3 + l4 + l5 + l6
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", bbox_to_anchor=(0.99, 0.11), framealpha=0.95, fontsize=6.9, ncol=1)
    ax.set_title("D. Task Subspaces: High Latent CCA, Orthogonal → Canonical Basis")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out = FIG_DIR / "e003_probe_transfer_and_task_subspaces.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    d = json.loads(DATA_PATH.read_text())
    p1 = plot_activation_geometry(d)
    p2 = plot_transfer_and_task(d)
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
