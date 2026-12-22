"""e002: Full 1,000-image activation-space canonicalization audit for InternVL3.5-8B-Flash.

Measures rigorously in activation space (both raw residual space and per-token LayerNorm space)
whether Qwen3-8B's LLM layers geometrically canonicalize the 256-token (mlp1, 2x2-pooled) and
distilled 64-token (mlp2) projector branches across all 9 LLM preset sites
(llm.0, 5, 9, 14, 18, 23, 27, 32, 36) on COCO val2017 test (1,000 images, split_seed=0):

  1. Principal angles (cos theta_1..k) and Grassmannian overlap (1/k sum cos^2 theta_i)
     between top-k PCA subspaces (k in {16, 64, 256}) of pooled force_256 vs force_64.
  2. Linear CKA, regularized whitened CKA, regularized CCA (lambda in {1e-3, 1e-2, 1e-1}),
     SVCCA (99% variance + fixed k in {64, 256}), PWCCA (Morcos et al. 2018), plus a
     circularly-shifted shuffled-image null baseline preserving exact marginals.
  3. 2-fold image-disjoint out-of-fold cross-branch probe transfer (saved Ascend e003 W_256
     applied to force_64): raw vs mean-centered + isotropic L2-normalized vs per-channel
     std-normalized vs orthogonal Procrustes (R in O(4096)) vs optimal-scale Procrustes vs
     ridge-regularized affine alignment, alongside native W_64(f64), W_256(f256), and
     W_256(pool256) controls, with exact 1,000-resample paired image-cluster bootstrap 95% CIs.
  4. Task-variable alignment restricted to semantic (80-class), dense cell-mean RGB (3-dim),
     and dense top-32 pixel subspaces: branch-specific CCA & CKA, shared union-subspace
     unaligned vs out-of-fold Procrustes residuals, predicted output correlations, and exact
     1,000-resample image-cluster bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import resource
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vlviz.adapter import Encoded, Stage
from vlviz.core import geometry
from vlviz.core.semantic import confusion, load_semantic, macro_f1
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture

LLM_SITES = ["llm.0", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36"]
PCA_KS = (16, 64, 256)
CCA_LAMBDAS = (1e-3, 1e-2, 1e-1)
PRIMARY_LAMBDA = 1e-2


def load_adapter_factory(spec: str):
    path_s, fn_name = spec.split(":", 1)
    path = Path(path_s).resolve()
    mod_spec = importlib.util.spec_from_file_location("vlviz_adapter_mod", path)
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["vlviz_adapter_mod"] = mod
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn_name)


def _ln(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return F.layer_norm(xf, (xf.shape[-1],))


# ---------------------------------------------------------------------------
# Exact covariance & activation-space geometry engine (float64)
# ---------------------------------------------------------------------------


def compute_moments_chunked(
    x_cpu_or_gpu: torch.Tensor,
    y_cpu_or_gpu: torch.Tensor,
    dev: torch.device,
    use_ln: bool = False,
    mask: torch.Tensor | None = None,
    chunk: int = 16384,
    y_shift: int = 0,
) -> dict[str, torch.Tensor | int]:
    """Compute exact float64 first and second moments (N, sum_x, sum_y, xtx, yty, xty)."""
    n_total = x_cpu_or_gpu.shape[0]
    d = x_cpu_or_gpu.shape[1]
    sum_x = torch.zeros(d, dtype=torch.float64, device=dev)
    sum_y = torch.zeros(d, dtype=torch.float64, device=dev)
    xtx = torch.zeros(d, d, dtype=torch.float64, device=dev)
    yty = torch.zeros(d, d, dtype=torch.float64, device=dev)
    xty = torch.zeros(d, d, dtype=torch.float64, device=dev)
    n = 0

    idx_all = torch.nonzero(mask, as_tuple=False).squeeze(-1) if mask is not None else None
    total_iter = len(idx_all) if idx_all is not None else n_total

    for start in range(0, total_iter, chunk):
        end = min(start + chunk, total_iter)
        if idx_all is not None:
            idx_x = idx_all[start:end].to(x_cpu_or_gpu.device)
            xb = x_cpu_or_gpu[idx_x].to(dev, non_blocking=True)
            idx_y = idx_all[start:end].to(y_cpu_or_gpu.device)
            if y_shift != 0:
                yb = y_cpu_or_gpu[(idx_y + y_shift) % n_total].to(dev, non_blocking=True)
            else:
                yb = y_cpu_or_gpu[idx_y].to(dev, non_blocking=True)
        else:
            xb = x_cpu_or_gpu[start:end].to(dev, non_blocking=True)
            if y_shift != 0:
                idx_y = (torch.arange(start, end, device=y_cpu_or_gpu.device) + y_shift) % n_total
                yb = y_cpu_or_gpu[idx_y].to(dev, non_blocking=True)
            else:
                yb = y_cpu_or_gpu[start:end].to(dev, non_blocking=True)

        if use_ln:
            xb = _ln(xb).double()
            yb = _ln(yb).double()
        else:
            xb = xb.double()
            yb = yb.double()

        sum_x += xb.sum(0)
        sum_y += yb.sum(0)
        xtx += xb.T @ xb
        yty += yb.T @ yb
        xty += xb.T @ yb
        n += xb.shape[0]

    return {"n": int(n), "sum_x": sum_x, "sum_y": sum_y, "xtx": xtx, "yty": yty, "xty": xty}


def moments_to_covs(m: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = float(m["n"])
    mu_x = m["sum_x"] / n
    mu_y = m["sum_y"] / n
    s_xx = m["xtx"] / n - torch.outer(mu_x, mu_x)
    s_yy = m["yty"] / n - torch.outer(mu_y, mu_y)
    s_xy = m["xty"] / n - torch.outer(mu_x, mu_y)
    s_xx = 0.5 * (s_xx + s_xx.T)
    s_yy = 0.5 * (s_yy + s_yy.T)
    return mu_x, mu_y, s_xx, s_yy, s_xy


def _eigh_desc(sym_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    vals, vecs = torch.linalg.eigh(sym_mat)
    vals = vals.flip(0).clamp(min=0.0)
    vecs = vecs.flip(1)
    return vals, vecs


def _svcca_pwcca_from_eigs(
    u_x: torch.Tensor,
    lam_x: torch.Tensor,
    u_y: torch.Tensor,
    lam_y: torch.Tensor,
    s_xy: torch.Tensor,
    diag_xx: torch.Tensor,
    diag_yy: torch.Tensor,
    kx: int,
    ky: int,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Exact SVCCA and Morcos et al. (2018) PWCCA from eigendecompositions."""
    d = u_x.shape[0]
    kx = max(1, min(int(kx), d))
    ky = max(1, min(int(ky), d))
    ux_k = u_x[:, :kx]
    uy_k = u_y[:, :ky]
    lx_k = lam_x[:kx]
    ly_k = lam_y[:ky]

    mean_vx = float(lam_x.mean().clamp(min=1e-12))
    mean_vy = float(lam_y.mean().clamp(min=1e-12))
    inv_sx = (lx_k + eps * mean_vx).rsqrt()
    inv_sy = (ly_k + eps * mean_vy).rsqrt()

    c_xy = ux_k.T @ s_xy @ uy_k
    m_mat = (c_xy * inv_sx[:, None]) * inv_sy[None, :]
    p_u, r, q_vh = torch.linalg.svd(m_mat, full_matrices=False)
    r = r.clamp(0.0, 1.0)
    q_v = q_vh.T

    # PWCCA weights on X side: canonical variate z_i = X_c a_i where a_i = ux_k diag(inv_sx) p_u[:, i]
    # Cov(X_c, z_i) = S_xx a_i = ux_k diag(lx_k * inv_sx) p_u[:, i]
    cov_xz = ux_k @ ((lx_k * inv_sx)[:, None] * p_u)  # [d, m]
    var_zx = ((lx_k * lx_k * (inv_sx * inv_sx))[:, None] * (p_u * p_u)).sum(0).clamp(min=1e-12)
    denom_x = diag_xx.clamp(min=1e-12).sqrt()[:, None] * var_zx.sqrt()[None, :]
    w_x = (cov_xz.abs() / denom_x).sum(0)
    w_x = w_x / w_x.sum().clamp(min=1e-12)

    cov_yz = uy_k @ ((ly_k * inv_sy)[:, None] * q_v)  # [d, m]
    var_zy = ((ly_k * ly_k * (inv_sy * inv_sy))[:, None] * (q_v * q_v)).sum(0).clamp(min=1e-12)
    denom_y = diag_yy.clamp(min=1e-12).sqrt()[:, None] * var_zy.sqrt()[None, :]
    w_y = (cov_yz.abs() / denom_y).sum(0)
    w_y = w_y / w_y.sum().clamp(min=1e-12)

    pw_x = float((w_x * r).sum())
    pw_y = float((w_y * r).sum())
    return {
        "kx": int(kx),
        "ky": int(ky),
        "svcca_mean": float(r.mean()),
        "svcca_median": float(r.median()),
        "svcca_r2": float((r * r).mean()),
        "pwcca_x": pw_x,
        "pwcca_y": pw_y,
        "pwcca_sym": 0.5 * (pw_x + pw_y),
    }


def analyze_full_geometry(
    mu_x: torch.Tensor,
    mu_y: torch.Tensor,
    s_xx: torch.Tensor,
    s_yy: torch.Tensor,
    s_xy: torch.Tensor,
    pca_ks: tuple[int, ...] = PCA_KS,
    cca_lambdas: tuple[float, ...] = CCA_LAMBDAS,
    include_spectra: bool = True,
) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact full-d activation geometry from float64 covariances.

    Returns (metrics_dict, lam_x, u_x, lam_y, u_y).
    """
    d = s_xx.shape[0]
    lam_x, u_x = _eigh_desc(s_xx)
    lam_y, u_y = _eigh_desc(s_yy)

    tr_x = float(lam_x.sum().clamp(min=1e-12))
    tr_y = float(lam_y.sum().clamp(min=1e-12))
    px = (lam_x / tr_x).clamp(min=1e-18)
    py = (lam_y / tr_y).clamp(min=1e-18)
    eff_rank_x = float(math.exp(-float((px * px.log()).sum())))
    eff_rank_y = float(math.exp(-float((py * py.log()).sum())))

    cum_x = torch.cumsum(lam_x, 0) / tr_x
    cum_y = torch.cumsum(lam_y, 0) / tr_y
    k99_x_true = int((cum_x < 0.99).sum().item()) + 1
    k99_y_true = int((cum_y < 0.99).sum().item()) + 1

    # Linear CKA
    frob_xx = float(torch.linalg.norm(lam_x))  # == ||S_xx||_F
    frob_yy = float(torch.linalg.norm(lam_y))
    frob_xy_sq = float((s_xy * s_xy).sum())
    cka_linear = frob_xy_sq / max(frob_xx * frob_yy, 1e-18)

    # Principal angles & Grassmannian overlap
    principal: dict[str, dict] = {}
    for k in pca_ks:
        ke = min(k, d)
        m_k = u_x[:, :ke].T @ u_y[:, :ke]
        sv = torch.linalg.svdvals(m_k).clamp(0.0, 1.0)
        entry = {
            "k": int(ke),
            "grassmann_overlap": float((sv * sv).mean()),
            "mean_cos": float(sv.mean()),
            "median_cos": float(sv.median()),
            "max_cos": float(sv[0]),
            "min_cos": float(sv[-1]),
            "var_exp_x": float(cum_x[ke - 1]),
            "var_exp_y": float(cum_y[ke - 1]),
        }
        if include_spectra:
            entry["cos_theta"] = [round(float(v), 6) for v in sv.cpu().tolist()]
        principal[f"k{k}"] = entry

    # Pre-rotate S_xy into eigenbases once: C_full = U_x^T S_xy U_y
    c_full = u_x.T @ s_xy @ u_y
    mean_vx = tr_x / d
    mean_vy = tr_y / d

    # Regularized CCA & regularized whitened CKA
    reg_cca: dict[str, dict] = {}
    for lam in cca_lambdas:
        inv_sx = (lam_x + lam * mean_vx).rsqrt()
        inv_sy = (lam_y + lam * mean_vy).rsqrt()
        m_reg = (c_full * inv_sx[:, None]) * inv_sy[None, :]
        r = torch.linalg.svdvals(m_reg).clamp(0.0, 1.0)
        wx = lam_x / (lam_x + lam * mean_vx)
        wy = lam_y / (lam_y + lam * mean_vy)
        wcka = float((r * r).sum()) / max(float(torch.linalg.norm(wx) * torch.linalg.norm(wy)), 1e-18)
        k16, k64, k256 = min(16, d), min(64, d), min(256, d)
        entry = {
            "lambda": lam,
            "cca_top16": float(r[:k16].mean()),
            "cca_top64": float(r[:k64].mean()),
            "cca_top256": float(r[:k256].mean()),
            "cca_all": float(r.mean()),
            "cca_r2": float((r * r).mean()),
            "whitened_cka": wcka,
        }
        if include_spectra and abs(lam - PRIMARY_LAMBDA) < 1e-12:
            entry["top256_r"] = [round(float(v), 6) for v in r[:k256].cpu().tolist()]
        reg_cca[f"lam_{lam:g}"] = entry

    # SVCCA & PWCCA
    diag_xx = s_xx.diagonal()
    diag_yy = s_yy.diagonal()
    k99_cap = min(512, d)
    svcca = {
        "svcca_99": {
            "k99_x_true": k99_x_true,
            "k99_y_true": k99_y_true,
            **_svcca_pwcca_from_eigs(
                u_x, lam_x, u_y, lam_y, s_xy, diag_xx, diag_yy, min(k99_x_true, k99_cap), min(k99_y_true, k99_cap)
            ),
        },
        "svcca_64": _svcca_pwcca_from_eigs(u_x, lam_x, u_y, lam_y, s_xy, diag_xx, diag_yy, min(64, d), min(64, d)),
        "svcca_256": _svcca_pwcca_from_eigs(u_x, lam_x, u_y, lam_y, s_xy, diag_xx, diag_yy, min(256, d), min(256, d)),
    }

    mean_norm_x = float(mu_x.norm())
    mean_norm_y = float(mu_y.norm())
    mean_cos = (
        float((mu_x * mu_y).sum() / (mean_norm_x * mean_norm_y))
        if (mean_norm_x > 1e-12 and mean_norm_y > 1e-12)
        else float("nan")
    )

    out = {
        "d": int(d),
        "rms_centered_x": math.sqrt(tr_x),
        "rms_centered_y": math.sqrt(tr_y),
        "centered_norm_ratio": math.sqrt(tr_y / tr_x),
        "mean_norm_x": mean_norm_x,
        "mean_norm_y": mean_norm_y,
        "mean_diff_norm": float((mu_y - mu_x).norm()),
        "mean_cos": mean_cos,
        "eff_rank_x": eff_rank_x,
        "eff_rank_y": eff_rank_y,
        "top1_var_frac_x": float(cum_x[0]),
        "top1_var_frac_y": float(cum_y[0]),
        "k99_x": k99_x_true,
        "k99_y": k99_y_true,
        "cka_linear": cka_linear,
        "principal_angles": principal,
        "reg_cca": reg_cca,
        "svcca_pwcca": svcca,
    }
    return out, lam_x, u_x, lam_y, u_y


def analyze_shuffled_null(
    lam_x: torch.Tensor,
    u_x: torch.Tensor,
    lam_y: torch.Tensor,
    u_y: torch.Tensor,
    s_xy_null: torch.Tensor,
) -> dict[str, float]:
    """Compute exact shuffled-image null floor for CKA, whitened CKA, Ridge-CCA, and SVCCA."""
    d = len(lam_x)
    tr_x = float(lam_x.sum().clamp(min=1e-12))
    tr_y = float(lam_y.sum().clamp(min=1e-12))
    frob_xx = float(torch.linalg.norm(lam_x))
    frob_yy = float(torch.linalg.norm(lam_y))
    cka_lin = float((s_xy_null * s_xy_null).sum()) / max(frob_xx * frob_yy, 1e-18)

    c_full = u_x.T @ s_xy_null @ u_y
    mean_vx = tr_x / d
    mean_vy = tr_y / d
    inv_sx = (lam_x + PRIMARY_LAMBDA * mean_vx).rsqrt()
    inv_sy = (lam_y + PRIMARY_LAMBDA * mean_vy).rsqrt()
    r = torch.linalg.svdvals((c_full * inv_sx[:, None]) * inv_sy[None, :]).clamp(0.0, 1.0)
    wx = lam_x / (lam_x + PRIMARY_LAMBDA * mean_vx)
    wy = lam_y / (lam_y + PRIMARY_LAMBDA * mean_vy)
    wcka = float((r * r).sum()) / max(float(torch.linalg.norm(wx) * torch.linalg.norm(wy)), 1e-18)

    k64, k256 = min(64, d), min(256, d)
    inv_sx64 = (lam_x[:k64] + 1e-6 * mean_vx).rsqrt()
    inv_sy64 = (lam_y[:k64] + 1e-6 * mean_vy).rsqrt()
    r_sv64 = torch.linalg.svdvals((c_full[:k64, :k64] * inv_sx64[:, None]) * inv_sy64[None, :]).clamp(0.0, 1.0)

    inv_sx256 = (lam_x[:k256] + 1e-6 * mean_vx).rsqrt()
    inv_sy256 = (lam_y[:k256] + 1e-6 * mean_vy).rsqrt()
    r_sv256 = torch.linalg.svdvals((c_full[:k256, :k256] * inv_sx256[:, None]) * inv_sy256[None, :]).clamp(0.0, 1.0)

    return {
        "cka_linear": cka_lin,
        "whitened_cka_lam1e-2": wcka,
        "cca_top64_lam1e-2": float(r[:k64].mean()),
        "cca_all_lam1e-2": float(r.mean()),
        "svcca_64": float(r_sv64.mean()),
        "svcca_256": float(r_sv256.mean()),
    }


def compute_geometry_jackknife_ci(
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    img_ids: torch.Tensor,
    n_images: int,
    full_m: dict,
    dev: torch.device,
    use_ln: bool,
    n_blocks: int = 20,
) -> dict[str, dict[str, float]]:
    """Exact full-d B-block leave-one-block-out image-cluster jackknife SE & 95% CIs."""
    b_eff = min(n_blocks, n_images)
    if b_eff < 3:
        return {}
    block_of_tok = img_ids % b_eff

    # Student-t 97.5% critical value for df = b_eff - 1 (exact table for 20, normal approx fallback)
    t_crit = 2.093024 if b_eff == 20 else 1.96 + 2.4 / max(b_eff - 1, 1)

    keys = [
        "cka_linear",
        "grassmann_k16",
        "grassmann_k64",
        "grassmann_k256",
        "cca_top64_lam1e-2",
        "cca_all_lam1e-2",
        "whitened_cka_lam1e-2",
        "svcca_64",
        "svcca_256",
        "pwcca_256",
    ]
    vals_b: dict[str, list[float]] = {k: [] for k in keys}
    d = x_all.shape[1]

    for b in range(b_eff):
        mb = compute_moments_chunked(x_all, y_all, dev, use_ln=use_ln, mask=(block_of_tok == b))
        n_loo = float(full_m["n"] - mb["n"])
        if n_loo <= 0:
            continue
        mu_x = (full_m["sum_x"] - mb["sum_x"]) / n_loo
        mu_y = (full_m["sum_y"] - mb["sum_y"]) / n_loo
        s_xx = (full_m["xtx"] - mb["xtx"]) / n_loo - torch.outer(mu_x, mu_x)
        s_yy = (full_m["yty"] - mb["yty"]) / n_loo - torch.outer(mu_y, mu_y)
        s_xy = (full_m["xty"] - mb["xty"]) / n_loo - torch.outer(mu_x, mu_y)
        # Cast to float32 for fast GPU eigh/SVD across 20 replicates (accurate to ~1e-6)
        s_xx32 = (0.5 * (s_xx + s_xx.T)).float()
        s_yy32 = (0.5 * (s_yy + s_yy.T)).float()
        s_xy32 = s_xy.float()

        lx, ux = _eigh_desc(s_xx32)
        ly, uy = _eigh_desc(s_yy32)
        tr_x = float(lx.sum().clamp(min=1e-12))
        tr_y = float(ly.sum().clamp(min=1e-12))

        vals_b["cka_linear"].append(
            float((s_xy32 * s_xy32).sum()) / max(float(torch.linalg.norm(lx) * torch.linalg.norm(ly)), 1e-18)
        )
        for k in PCA_KS:
            ke = min(k, d)
            sv = torch.linalg.svdvals(ux[:, :ke].T @ uy[:, :ke]).clamp(0.0, 1.0)
            vals_b[f"grassmann_k{k}"].append(float((sv * sv).mean()))

        c_full = ux.T @ s_xy32 @ uy
        mvx, mvy = tr_x / d, tr_y / d
        inv_sx = (lx + PRIMARY_LAMBDA * mvx).rsqrt()
        inv_sy = (ly + PRIMARY_LAMBDA * mvy).rsqrt()
        r = torch.linalg.svdvals((c_full * inv_sx[:, None]) * inv_sy[None, :]).clamp(0.0, 1.0)
        wx = lx / (lx + PRIMARY_LAMBDA * mvx)
        wy = ly / (ly + PRIMARY_LAMBDA * mvy)
        vals_b["cca_top64_lam1e-2"].append(float(r[: min(64, d)].mean()))
        vals_b["cca_all_lam1e-2"].append(float(r.mean()))
        vals_b["whitened_cka_lam1e-2"].append(
            float((r * r).sum()) / max(float(torch.linalg.norm(wx) * torch.linalg.norm(wy)), 1e-18)
        )

        sv64 = _svcca_pwcca_from_eigs(ux, lx, uy, ly, s_xy32, s_xx32.diagonal(), s_yy32.diagonal(), min(64, d), min(64, d))
        sv256 = _svcca_pwcca_from_eigs(ux, lx, uy, ly, s_xy32, s_xx32.diagonal(), s_yy32.diagonal(), min(256, d), min(256, d))
        vals_b["svcca_64"].append(sv64["svcca_mean"])
        vals_b["svcca_256"].append(sv256["svcca_mean"])
        vals_b["pwcca_256"].append(sv256["pwcca_sym"])

    out: dict[str, dict[str, float]] = {}
    for k, arr_list in vals_b.items():
        arr = np.asarray(arr_list, dtype=np.float64)
        m_val = float(arr.mean())
        b_n = len(arr)
        se = float(math.sqrt(((b_n - 1) / b_n) * float(((arr - m_val) ** 2).sum())))
        out[k] = {
            "jack_mean": m_val,
            "se": se,
            "lo95": m_val - t_crit * se,
            "hi95": m_val + t_crit * se,
            "n_blocks": int(b_n),
        }
    return out


# ---------------------------------------------------------------------------
# Out-of-fold 2-fold probe transfer & alignment evaluation
# ---------------------------------------------------------------------------


def _fit_alignment_ops(
    fit_m: dict,
    raw256_fold_stats: dict,
    lam_affine: float = 1e-2,
) -> dict[str, torch.Tensor | float]:
    """Fit mean/scale, diagonal z-score, orthogonal Procrustes, and ridge-affine maps on one fold."""
    mu_pool, mu_64, s_xx, s_yy, s_xy = moments_to_covs(fit_m)
    d = len(mu_pool)

    std_pool = float(s_xx.diagonal().sum().clamp(min=1e-12).sqrt())
    std_64 = float(s_yy.diagonal().sum().clamp(min=1e-12).sqrt())
    ch_std_pool = s_xx.diagonal().clamp(min=1e-12).sqrt()
    ch_std_64 = s_yy.diagonal().clamp(min=1e-12).sqrt()

    n_raw = float(raw256_fold_stats["n"])
    mu_raw256 = raw256_fold_stats["sum"] / n_raw
    var_raw256 = (raw256_fold_stats["sq"] / n_raw - mu_raw256 * mu_raw256).clamp(min=1e-12)
    std_raw256 = float(var_raw256.sum().sqrt())
    ch_std_raw256 = var_raw256.sqrt()

    # Orthogonal Procrustes: minimize ||(Y - mu_64) R - (X - mu_pool)||_F^2 -> R = U V^T from SVD(S_yx)
    s_yx = s_xy.T  # [d, d] = (1/N) Y_c^T X_c
    u_p, sv_p, vh_p = torch.linalg.svd(s_yx, full_matrices=False)
    r_orth = u_p @ vh_p
    orth_err = float((r_orth.T @ r_orth - torch.eye(d, dtype=torch.float64, device=r_orth.device)).abs().max())
    assert orth_err < 1e-8, f"Procrustes orthogonality error too large: {orth_err}"

    tr_yy = float(s_yy.diagonal().sum().clamp(min=1e-12))
    s_opt = float(sv_p.sum() / tr_yy)

    # Ridge-regularized affine map A = (S_yy + lam * mean_var_y * I)^{-1} S_yx
    mean_vy = tr_yy / d
    reg_mat = s_yy + torch.eye(d, dtype=torch.float64, device=s_yy.device) * (lam_affine * mean_vy)
    a_aff = torch.linalg.solve(reg_mat, s_yx)

    return {
        "mu_pool": mu_pool.float(),
        "mu_64": mu_64.float(),
        "mu_raw256": mu_raw256.float(),
        "std_pool": std_pool,
        "std_64": std_64,
        "std_raw256": std_raw256,
        "ch_std_pool": ch_std_pool.float(),
        "ch_std_64": ch_std_64.float(),
        "ch_std_raw256": ch_std_raw256.float(),
        "r_orth": r_orth.float(),
        "s_opt": s_opt,
        "a_aff": a_aff.float(),
        "orth_err": orth_err,
    }


def _apply_alignment(y: torch.Tensor, ops: dict, mode: str) -> torch.Tensor:
    if mode == "raw":
        return y
    yc = y - ops["mu_64"]
    if mode == "center_iso_raw256":
        return ops["mu_raw256"] + (ops["std_raw256"] / ops["std_64"]) * yc
    if mode == "center_iso_pool256":
        return ops["mu_pool"] + (ops["std_pool"] / ops["std_64"]) * yc
    if mode == "center_diag_raw256":
        scale = ops["ch_std_raw256"] / ops["ch_std_64"].clamp(min=1e-6)
        return ops["mu_raw256"] + yc * scale
    if mode == "procrustes_orth_pool":
        return ops["mu_pool"] + (ops["std_pool"] / ops["std_64"]) * (yc @ ops["r_orth"])
    if mode == "procrustes_orth_raw256":
        return ops["mu_raw256"] + (ops["std_raw256"] / ops["std_64"]) * (yc @ ops["r_orth"])
    if mode == "procrustes_opt":
        return ops["mu_pool"] + ops["s_opt"] * (yc @ ops["r_orth"])
    if mode == "affine_ridge":
        return ops["mu_pool"] + yc @ ops["a_aff"]
    raise ValueError(f"unknown alignment mode: {mode}")


ALIGN_MODES = (
    "raw",
    "center_iso_raw256",
    "center_iso_pool256",
    "center_diag_raw256",
    "procrustes_orth_pool",
    "procrustes_orth_raw256",
    "procrustes_opt",
    "affine_ridge",
)


def _new_dense_pimg(n_images: int) -> dict[str, np.ndarray]:
    return {
        "d_n": np.zeros(n_images, dtype=np.float64),
        "d_sum_rgb": np.zeros((n_images, 3), dtype=np.float64),
        "d_sq_rgb": np.zeros(n_images, dtype=np.float64),
        "d_sse_rgb": np.zeros(n_images, dtype=np.float64),
    }


def _new_sem_pimg(n_images: int) -> dict[str, np.ndarray]:
    return {
        "s_corr": np.zeros(n_images, dtype=np.float64),
        "s_n": np.zeros(n_images, dtype=np.float64),
        "w_corr": np.zeros(n_images, dtype=np.float64),
        "w_maj": np.zeros(n_images, dtype=np.float64),
        "w_n": np.zeros(n_images, dtype=np.float64),
    }


def _eval_dense_batch_modes(
    x_raw: torch.Tensor,
    y_raw: torch.Tensor,
    ops_by_fold: dict[int, dict],
    w_256: torch.Tensor,
    w_64: torch.Tensor,
    pix_all: torch.Tensor,
    valid_all: torch.Tensor,
    img_offsets: list[int],
    pp: int,
    dev: torch.device,
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]]]:
    """Evaluate all dense probe transfer modes + activation OOF R^2 across all images."""
    n_images = len(img_offsets) - 1
    pix_dim = 3 * pp
    modes_all = ("native_f64", "control_pool256") + ALIGN_MODES

    accs = {
        m: {
            "d_n": 0,
            "d_sum": torch.zeros(pix_dim, dtype=torch.float64, device=dev),
            "d_sq": 0.0,
            "d_sq_mean": 0.0,
            "d_sse": 0.0,
            "d_sse_mean": 0.0,
            "act_sse": 0.0,
            "act_sst": 0.0,
        }
        for m in modes_all
    }
    pimg = {m: _new_dense_pimg(n_images) for m in modes_all}

    # Global mean of X_raw for OOF activation R^2 denominator
    x_mean_global = torch.zeros(x_raw.shape[1], dtype=torch.float64, device=dev)
    for start in range(0, len(x_raw), 16384):
        x_mean_global += x_raw[start : start + 16384].to(dev).double().sum(0)
    x_mean_global = (x_mean_global / len(x_raw)).float()

    # Batch images (groups of 32 images ~ 8.6k tokens) for fast GPU matmuls + exact per-image tracking
    batch_imgs = 32
    for i0 in range(0, n_images, batch_imgs):
        i1 = min(i0 + batch_imgs, n_images)
        s0, s1 = img_offsets[i0], img_offsets[i1]
        xb = x_raw[s0:s1].to(dev).float()
        yb = y_raw[s0:s1].to(dev).float()
        pb = pix_all[s0:s1].to(dev).float()
        vb = valid_all[s0:s1].to(dev)
        # Per-token fold index inside this batch
        fold_b = torch.empty(s1 - s0, dtype=torch.long, device=dev)
        for ii in range(i0, i1):
            fold_b[img_offsets[ii] - s0 : img_offsets[ii + 1] - s0] = ii % 2
        m_f0 = fold_b == 0
        m_f1 = ~m_f0

        x_sst_b = float(((xb - x_mean_global).double() ** 2).sum())

        for mode in modes_all:
            if mode == "native_f64":
                hb = yb
                w_use = w_64
            elif mode == "control_pool256":
                hb = xb
                w_use = w_256
            else:
                hb = torch.empty_like(yb)
                if m_f0.any():
                    hb[m_f0] = _apply_alignment(yb[m_f0], ops_by_fold[0], mode)
                if m_f1.any():
                    hb[m_f1] = _apply_alignment(yb[m_f1], ops_by_fold[1], mode)
                w_use = w_256
                accs[mode]["act_sse"] += float(((hb - xb).double() ** 2).sum())
                accs[mode]["act_sst"] += x_sst_b

            # Predict dense pixels
            pred = hb @ w_use[:-1] + w_use[-1]
            err = pred - pb

            if vb.any():
                pv = pb[vb].double()
                ev = err[vb].double()
                nv = len(pv)
                cell_p = pv.view(nv, 3, pp).mean(-1)
                cell_e = ev.view(nv, 3, pp).mean(-1)
                a = accs[mode]
                a["d_n"] += nv
                a["d_sum"] += pv.sum(0)
                a["d_sq"] += float((pv * pv).sum())
                a["d_sq_mean"] += pp * float((cell_p * cell_p).sum())
                a["d_sse"] += float((ev * ev).sum())
                a["d_sse_mean"] += pp * float((cell_e * cell_e).sum())

            # Per-image RGB cell-mean sufficient stats
            cell_p_all = pb.double().view(s1 - s0, 3, pp).mean(-1)
            cell_e_all = err.double().view(s1 - s0, 3, pp).mean(-1)
            for ii in range(i0, i1):
                lo, hi = img_offsets[ii] - s0, img_offsets[ii + 1] - s0
                v_i = vb[lo:hi]
                if v_i.any():
                    cp = cell_p_all[lo:hi][v_i]
                    ce = cell_e_all[lo:hi][v_i]
                    pi = pimg[mode]
                    pi["d_n"][ii] = len(cp)
                    pi["d_sum_rgb"][ii] = cp.sum(0).cpu().numpy()
                    pi["d_sq_rgb"][ii] = float((cp * cp).sum())
                    pi["d_sse_rgb"][ii] = float((ce * ce).sum())

    metrics: dict[str, dict] = {}
    for m, a in accs.items():
        if a["d_n"] == 0:
            metrics[m] = {}
            continue
        sst = a["d_sq"] - float((a["d_sum"] ** 2).sum()) / a["d_n"]
        sst_mean = a["d_sq_mean"] - pp * float((a["d_sum"].view(3, pp).mean(1) ** 2).sum()) / a["d_n"]
        r2 = 1.0 - a["d_sse"] / sst if sst > 0 else float("nan")
        r2_mean = 1.0 - a["d_sse_mean"] / sst_mean if sst_mean > 0 else float("nan")
        r2_detail = (
            1.0 - (a["d_sse"] - a["d_sse_mean"]) / (sst - sst_mean)
            if (sst - sst_mean) > 1e-9 * sst
            else float("nan")
        )
        entry = {
            "n": int(a["d_n"]),
            "r2": r2,
            "r2_mean": r2_mean,
            "r2_detail": r2_detail,
            "var_mean_frac": sst_mean / sst if sst > 0 else float("nan"),
        }
        if a["act_sst"] > 0:
            entry["act_oof_r2"] = 1.0 - a["act_sse"] / a["act_sst"]
            entry["act_oof_rel_l2"] = math.sqrt(a["act_sse"] / a["act_sst"])
        metrics[m] = entry
    return metrics, pimg


def _eval_sem_batch_modes(
    x_raw: torch.Tensor,
    y_raw: torch.Tensor,
    ops_ln_by_fold: dict[int, dict],
    ops_raw_by_fold: dict[int, dict],
    w_sem_256: torch.Tensor,
    w_sem_64: torch.Tensor,
    labels_all: torch.Tensor,
    img_offsets: list[int],
    n_classes: int,
    dev: torch.device,
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]]]:
    """Evaluate semantic transfer in LN space (plus raw-aligned -> LN controls) out-of-fold."""
    n_images = len(img_offsets) - 1
    extra_raw_modes = ("raw_to_ln_center_iso", "raw_to_ln_procrustes_orth")
    modes_all = ("native_f64", "control_pool256") + ALIGN_MODES + extra_raw_modes

    accs = {
        m: {
            "s_n": 0,
            "s_corr": 0.0,
            "s_ce": 0.0,
            "s_conf": torch.zeros(n_classes, n_classes, dtype=torch.long, device=dev),
            "w_n": 0,
            "w_corr": 0.0,
            "w_maj": 0.0,
            "act_sse": 0.0,
            "act_sst": 0.0,
        }
        for m in modes_all
    }
    pimg = {m: _new_sem_pimg(n_images) for m in modes_all}

    x_ln_mean = torch.zeros(x_raw.shape[1], dtype=torch.float64, device=dev)
    for start in range(0, len(x_raw), 16384):
        x_ln_mean += _ln(x_raw[start : start + 16384].to(dev)).double().sum(0)
    x_ln_mean = (x_ln_mean / len(x_raw)).float()

    batch_imgs = 32
    for i0 in range(0, n_images, batch_imgs):
        i1 = min(i0 + batch_imgs, n_images)
        s0, s1 = img_offsets[i0], img_offsets[i1]
        xb_raw = x_raw[s0:s1].to(dev).float()
        yb_raw = y_raw[s0:s1].to(dev).float()
        xb_ln = _ln(xb_raw)
        yb_ln = _ln(yb_raw)
        lbl_b = labels_all[s0:s1].to(dev).long()
        m_lbl_b = lbl_b >= 0

        fold_b = torch.empty(s1 - s0, dtype=torch.long, device=dev)
        for ii in range(i0, i1):
            fold_b[img_offsets[ii] - s0 : img_offsets[ii + 1] - s0] = ii % 2
        m_f0 = fold_b == 0
        m_f1 = ~m_f0
        x_sst_b = float(((xb_ln - x_ln_mean).double() ** 2).sum())

        for mode in modes_all:
            if mode == "native_f64":
                hb_ln = yb_ln
                w_use = w_sem_64
            elif mode == "control_pool256":
                hb_ln = xb_ln
                w_use = w_sem_256
            elif mode in extra_raw_modes:
                base_m = "center_iso_raw256" if mode == "raw_to_ln_center_iso" else "procrustes_orth_pool"
                hb_r = torch.empty_like(yb_raw)
                if m_f0.any():
                    hb_r[m_f0] = _apply_alignment(yb_raw[m_f0], ops_raw_by_fold[0], base_m)
                if m_f1.any():
                    hb_r[m_f1] = _apply_alignment(yb_raw[m_f1], ops_raw_by_fold[1], base_m)
                hb_ln = _ln(hb_r)
                w_use = w_sem_256
            else:
                hb_ln = torch.empty_like(yb_ln)
                if m_f0.any():
                    hb_ln[m_f0] = _apply_alignment(yb_ln[m_f0], ops_ln_by_fold[0], mode)
                if m_f1.any():
                    hb_ln[m_f1] = _apply_alignment(yb_ln[m_f1], ops_ln_by_fold[1], mode)
                w_use = w_sem_256
                accs[mode]["act_sse"] += float(((hb_ln - xb_ln).double() ** 2).sum())
                accs[mode]["act_sst"] += x_sst_b

            if not m_lbl_b.any():
                continue
            logits_m = hb_ln[m_lbl_b] @ w_use[:-1] + w_use[-1]
            y_m = lbl_b[m_lbl_b]
            pred_m = logits_m.argmax(-1)
            ce_m = F.cross_entropy(logits_m, y_m, reduction="none")

            a = accs[mode]
            a["s_n"] += len(y_m)
            a["s_corr"] += float((pred_m == y_m).sum())
            a["s_ce"] += float(ce_m.sum())
            a["s_conf"] += confusion(pred_m, y_m, n_classes)

            # Full-batch buffers for per-image stats
            logits_all = torch.zeros(s1 - s0, n_classes, dtype=torch.float32, device=dev)
            logits_all[m_lbl_b] = logits_m
            pred_all = torch.full((s1 - s0,), -1, dtype=torch.long, device=dev)
            pred_all[m_lbl_b] = pred_m

            pi = pimg[mode]
            for ii in range(i0, i1):
                lo, hi = img_offsets[ii] - s0, img_offsets[ii + 1] - s0
                lm = m_lbl_b[lo:hi]
                if not lm.any():
                    continue
                yi = lbl_b[lo:hi][lm]
                pr = pred_all[lo:hi][lm]
                lg = logits_all[lo:hi][lm]
                c_i = float((pr == yi).sum())
                pi["s_corr"][ii] = c_i
                pi["s_n"][ii] = len(yi)
                present, counts = torch.unique(yi, return_counts=True)
                if len(present) >= 2:
                    major = present[counts.argmax()]
                    within = present[lg[:, present].argmax(-1)]
                    wc_i = float((within == yi).sum())
                    wm_i = float((yi == major).sum())
                    a["w_n"] += len(yi)
                    a["w_corr"] += wc_i
                    a["w_maj"] += wm_i
                    pi["w_corr"][ii] = wc_i
                    pi["w_maj"][ii] = wm_i
                    pi["w_n"][ii] = len(yi)

    metrics: dict[str, dict] = {}
    for m, a in accs.items():
        if a["s_n"] == 0:
            metrics[m] = {}
            continue
        wa = a["w_corr"] / a["w_n"] if a["w_n"] > 0 else float("nan")
        wm = a["w_maj"] / a["w_n"] if a["w_n"] > 0 else float("nan")
        entry = {
            "n": int(a["s_n"]),
            "acc": a["s_corr"] / a["s_n"],
            "ce": a["s_ce"] / a["s_n"],
            "macro_f1": macro_f1(a["s_conf"]),
            "within_acc": wa,
            "within_major": wm,
            "within_margin": wa - wm if a["w_n"] > 0 else float("nan"),
        }
        if a["act_sst"] > 0:
            entry["act_oof_r2"] = 1.0 - a["act_sse"] / a["act_sst"]
            entry["act_oof_rel_l2"] = math.sqrt(a["act_sse"] / a["act_sst"])
        metrics[m] = entry
    return metrics, pimg


def _ci_summary(arr: np.ndarray) -> dict[str, float]:
    v = arr[np.isfinite(arr)]
    if len(v) == 0:
        return {"mean": float("nan"), "lo95": float("nan"), "hi95": float("nan")}
    return {
        "mean": float(np.mean(v)),
        "lo95": float(np.percentile(v, 2.5)),
        "hi95": float(np.percentile(v, 97.5)),
    }


def bootstrap_transfer(
    dense_pimg: dict[str, dict[str, np.ndarray]],
    sem_pimg: dict[str, dict[str, np.ndarray]],
    n_images: int,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict:
    """Exact paired 1,000-resample image-cluster bootstrap CIs for transfer gaps & Procrustes recovery."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_images, size=(n_boot, n_images))

    def r2m_b(d: dict[str, np.ndarray]) -> np.ndarray:
        nb = d["d_n"][idx].sum(axis=1)
        sb = d["d_sum_rgb"][idx].sum(axis=1)
        sqb = d["d_sq_rgb"][idx].sum(axis=1)
        sseb = d["d_sse_rgb"][idx].sum(axis=1)
        sstb = sqb - (sb * sb).sum(axis=1) / np.maximum(nb, 1.0)
        return np.where(sstb > 0, 1.0 - sseb / np.maximum(sstb, 1e-12), np.nan)

    def acc_b(d: dict[str, np.ndarray]) -> np.ndarray:
        cb = d["s_corr"][idx].sum(axis=1)
        nb = d["s_n"][idx].sum(axis=1)
        return np.where(nb > 0, cb / np.maximum(nb, 1.0), np.nan)

    def mrg_b(d: dict[str, np.ndarray]) -> np.ndarray:
        diff = (d["w_corr"] - d["w_maj"])[idx].sum(axis=1)
        nb = d["w_n"][idx].sum(axis=1)
        return np.where(nb > 0, diff / np.maximum(nb, 1.0), np.nan)

    r2_nat = r2m_b(dense_pimg["native_f64"])
    acc_nat = acc_b(sem_pimg["native_f64"])
    mrg_nat = mrg_b(sem_pimg["native_f64"])

    r2_curves = {m: r2m_b(dense_pimg[m]) for m in dense_pimg}
    acc_curves = {m: acc_b(sem_pimg[m]) for m in sem_pimg}
    mrg_curves = {m: mrg_b(sem_pimg[m]) for m in sem_pimg}

    out = {"dense_r2_mean": {}, "sem_acc": {}, "sem_within_margin": {}, "recovery": {}}
    for m in dense_pimg:
        out["dense_r2_mean"][m] = _ci_summary(r2_curves[m])
        if m != "native_f64":
            out["dense_r2_mean"][f"{m}_minus_native_f64"] = _ci_summary(r2_curves[m] - r2_nat)
    for m in sem_pimg:
        out["sem_acc"][m] = _ci_summary(acc_curves[m])
        out["sem_within_margin"][m] = _ci_summary(mrg_curves[m])
        if m != "native_f64":
            out["sem_acc"][f"{m}_minus_native_f64"] = _ci_summary(acc_curves[m] - acc_nat)
            out["sem_within_margin"][f"{m}_minus_native_f64"] = _ci_summary(mrg_curves[m] - mrg_nat)

    # Recovery fraction relative to centered+isotropic baseline: (aligned - cn) / (native_f64 - cn)
    def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        out_r = np.full_like(num, np.nan, dtype=np.float64)
        m = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-4)
        np.divide(num, den, out=out_r, where=m)
        return out_r

    for cn_mode in ("center_iso_raw256", "center_iso_pool256"):
        for align_mode in ("procrustes_orth_pool", "procrustes_orth_raw256", "procrustes_opt", "affine_ridge"):
            rec_d = _safe_ratio(r2_curves[align_mode] - r2_curves[cn_mode], r2_nat - r2_curves[cn_mode])
            out["recovery"][f"dense__{align_mode}__over__{cn_mode}"] = _ci_summary(rec_d)

            rec_s = _safe_ratio(acc_curves[align_mode] - acc_curves[cn_mode], acc_nat - acc_curves[cn_mode])
            out["recovery"][f"sem__{align_mode}__over__{cn_mode}"] = _ci_summary(rec_s)
    return out


# ---------------------------------------------------------------------------
# Task-variable subspace alignment (Goal #4) + exact 1,000-image bootstrap
# ---------------------------------------------------------------------------


def _orthonormal_basis(w: torch.Tensor, max_k: int | None = None, tol: float = 1e-6) -> torch.Tensor:
    """Return orthonormal column basis of w ([d, m]) via SVD."""
    u, s, _ = torch.linalg.svd(w.double(), full_matrices=False)
    if len(s) == 0 or float(s[0]) <= 0.0:
        return u[:, :1]
    keep = int((s > tol * s[0]).sum().item())
    if max_k is not None:
        keep = min(keep, max_k)
    return u[:, : max(1, keep)]


def analyze_task_subspace(
    x_raw: torch.Tensor,
    y_raw: torch.Tensor,
    w_x: torch.Tensor,
    w_y: torch.Tensor,
    img_offsets: list[int],
    dev: torch.device,
    use_ln: bool,
    max_k: int | None = None,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict:
    """Task-subspace CCA, CKA, OOF Procrustes residuals (branch & union), predicted corr, and 1k bootstrap CIs."""
    n_images = len(img_offsets) - 1
    q_x = _orthonormal_basis(w_x, max_k=max_k)  # [d, rx]
    q_y = _orthonormal_basis(w_y, max_k=max_k)  # [d, ry]
    rx, ry = q_x.shape[1], q_y.shape[1]
    q_u = _orthonormal_basis(torch.cat([q_x, q_y], dim=1), max_k=rx + ry)  # [d, ru]
    ru = q_u.shape[1]

    # Weight subspace Grassmannian overlap
    sv_w = torch.linalg.svdvals(q_x.T @ q_y).clamp(0.0, 1.0)
    weight_grassmann = float((sv_w * sv_w).mean())

    qx32 = q_x.float()
    qy32 = q_y.float()
    qu32 = q_u.float()
    wx32 = w_x.float()
    wy32 = w_y.float()

    # Project all tokens onto the low-dim task bases (tiny: [N, <=160] fits easily on GPU!)
    n_tot = len(x_raw)
    ux = torch.empty(n_tot, rx, dtype=torch.float32, device=dev)
    uy = torch.empty(n_tot, ry, dtype=torch.float32, device=dev)
    vx = torch.empty(n_tot, ru, dtype=torch.float32, device=dev)
    vy = torch.empty(n_tot, ru, dtype=torch.float32, device=dev)
    # Predicted outputs (without bias; Pearson correlation is shift-invariant)
    m_out = w_x.shape[1]
    pred_x_sum = torch.zeros(m_out, dtype=torch.float64, device=dev)
    pred_y_sum = torch.zeros(m_out, dtype=torch.float64, device=dev)
    pred_x_sq = torch.zeros(m_out, dtype=torch.float64, device=dev)
    pred_y_sq = torch.zeros(m_out, dtype=torch.float64, device=dev)
    pred_xy = torch.zeros(m_out, dtype=torch.float64, device=dev)
    pred_cos_sum = 0.0

    for start in range(0, n_tot, 16384):
        end = min(start + 16384, n_tot)
        xb = x_raw[start:end].to(dev)
        yb = y_raw[start:end].to(dev)
        xb = _ln(xb) if use_ln else xb.float()
        yb = _ln(yb) if use_ln else yb.float()
        ux[start:end] = xb @ qx32
        uy[start:end] = yb @ qy32
        vx[start:end] = xb @ qu32
        vy[start:end] = yb @ qu32
        px = (xb @ wx32).double()
        py = (yb @ wy32).double()
        pred_x_sum += px.sum(0)
        pred_y_sum += py.sum(0)
        pred_x_sq += (px * px).sum(0)
        pred_y_sq += (py * py).sum(0)
        pred_xy += (px * py).sum(0)
        pred_cos_sum += float(F.cosine_similarity(px.float(), py.float(), dim=-1).sum())

    # Predicted output Pearson r (per output dim, then averaged)
    px_var = (pred_x_sq / n_tot - (pred_x_sum / n_tot) ** 2).clamp(min=1e-18)
    py_var = (pred_y_sq / n_tot - (pred_y_sum / n_tot) ** 2).clamp(min=1e-18)
    pxy_cov = pred_xy / n_tot - (pred_x_sum / n_tot) * (pred_y_sum / n_tot)
    pred_pearson = float((pxy_cov / (px_var.sqrt() * py_var.sqrt())).mean())
    pred_tok_cos = pred_cos_sum / n_tot

    # Center branch-specific and union projections
    ux_c = ux - ux.mean(0, keepdim=True)
    uy_c = uy - uy.mean(0, keepdim=True)
    vx_c = vx - vx.mean(0, keepdim=True)
    vy_c = vy - vy.mean(0, keepdim=True)

    # Full-sample branch-specific CCA & Linear CKA
    def _cca_cka_small(a_c: torch.Tensor, b_c: torch.Tensor, eps: float = 1e-4) -> tuple[float, float, float, float]:
        n_loc = float(len(a_c))
        sxx = (a_c.double().T @ a_c.double()) / n_loc
        syy = (b_c.double().T @ b_c.double()) / n_loc
        sxy = (a_c.double().T @ b_c.double()) / n_loc
        sxx = 0.5 * (sxx + sxx.T)
        syy = 0.5 * (syy + syy.T)
        lx, px_e = _eigh_desc(sxx)
        ly, py_e = _eigh_desc(syy)
        mvx = float(lx.mean().clamp(min=1e-12))
        mvy = float(ly.mean().clamp(min=1e-12))
        m_mat = ((px_e.T @ sxy @ py_e) * (lx + eps * mvx).rsqrt()[:, None]) * (ly + eps * mvy).rsqrt()[None, :]
        r = torch.linalg.svdvals(m_mat).clamp(0.0, 1.0)
        cka = float((sxy * sxy).sum()) / max(float(torch.linalg.norm(lx) * torch.linalg.norm(ly)), 1e-18)
        return float(r.mean()), float(r.median()), float((r * r).mean()), cka

    br_cca_mean, br_cca_med, br_cca_r2, br_cka = _cca_cka_small(ux_c, uy_c)

    # Out-of-fold 2-fold Procrustes residuals in BOTH branch-specific (if rx == ry) and shared union space
    fold_tok = torch.empty(n_tot, dtype=torch.long, device=dev)
    for ii in range(n_images):
        fold_tok[img_offsets[ii] : img_offsets[ii + 1]] = ii % 2

    def _oof_procrustes_residuals(a_raw: torch.Tensor, b_raw: torch.Tensor) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        """Compute OOF unaligned (iso-scaled), Procrustes (iso-scaled), and Procrustes (opt-scale) per-image errors."""
        unaligned_sse_i = np.zeros(n_images, dtype=np.float64)
        proc_iso_sse_i = np.zeros(n_images, dtype=np.float64)
        proc_opt_sse_i = np.zeros(n_images, dtype=np.float64)
        sst_i = np.zeros(n_images, dtype=np.float64)
        cos_unaligned_sum = 0.0
        cos_proc_sum = 0.0

        a_hat_un = torch.empty_like(a_raw)
        a_hat_iso = torch.empty_like(a_raw)
        a_hat_opt = torch.empty_like(a_raw)

        for tf in (0, 1):
            m_fit = fold_tok != tf
            m_ev = fold_tok == tf
            af = a_raw[m_fit].double()
            bf = b_raw[m_fit].double()
            mu_a = af.mean(0, keepdim=True)
            mu_b = bf.mean(0, keepdim=True)
            afc = af - mu_a
            bfc = bf - mu_b
            sa = float((afc * afc).sum().clamp(min=1e-12).sqrt())
            sb = float((bfc * bfc).sum().clamp(min=1e-12).sqrt())
            u_p, sv_p, vh_p = torch.linalg.svd(bfc.T @ afc, full_matrices=False)
            r_mat = (u_p @ vh_p).float()
            s_opt = float(sv_p.sum() / (bfc * bfc).sum().clamp(min=1e-12))

            bc_ev = b_raw[m_ev] - mu_b.float()
            scale_iso = sa / sb
            a_hat_un[m_ev] = mu_a.float() + scale_iso * bc_ev
            rot = bc_ev @ r_mat
            a_hat_iso[m_ev] = mu_a.float() + scale_iso * rot
            a_hat_opt[m_ev] = mu_a.float() + s_opt * rot

        mu_a_all = a_raw.mean(0, keepdim=True)
        ac_all = a_raw - mu_a_all
        cos_unaligned_sum = float(F.cosine_similarity(ac_all, a_hat_un - mu_a_all, dim=-1).sum())
        cos_proc_sum = float(F.cosine_similarity(ac_all, a_hat_iso - mu_a_all, dim=-1).sum())

        for ii in range(n_images):
            lo, hi = img_offsets[ii], img_offsets[ii + 1]
            ai = a_raw[lo:hi].double()
            sst_i[ii] = float(((ai - mu_a_all.double()) ** 2).sum())
            unaligned_sse_i[ii] = float(((a_hat_un[lo:hi].double() - ai) ** 2).sum())
            proc_iso_sse_i[ii] = float(((a_hat_iso[lo:hi].double() - ai) ** 2).sum())
            proc_opt_sse_i[ii] = float(((a_hat_opt[lo:hi].double() - ai) ** 2).sum())

        sst_tot = float(sst_i.sum())
        res = {
            "unaligned_rel_l2": math.sqrt(float(unaligned_sse_i.sum()) / max(sst_tot, 1e-12)),
            "unaligned_r2": 1.0 - float(unaligned_sse_i.sum()) / max(sst_tot, 1e-12),
            "procrustes_iso_rel_l2": math.sqrt(float(proc_iso_sse_i.sum()) / max(sst_tot, 1e-12)),
            "procrustes_iso_r2": 1.0 - float(proc_iso_sse_i.sum()) / max(sst_tot, 1e-12),
            "procrustes_opt_rel_l2": math.sqrt(float(proc_opt_sse_i.sum()) / max(sst_tot, 1e-12)),
            "procrustes_opt_r2": 1.0 - float(proc_opt_sse_i.sum()) / max(sst_tot, 1e-12),
            "cos_unaligned": cos_unaligned_sum / n_tot,
            "cos_procrustes": cos_proc_sum / n_tot,
        }
        return res, sst_i, unaligned_sse_i, proc_iso_sse_i

    union_proc, sst_u, sse_un_u, sse_pr_u = _oof_procrustes_residuals(vx, vy)
    branch_proc = None
    if rx == ry:
        branch_proc, _, _, _ = _oof_procrustes_residuals(ux, uy)

    # Exact 1,000-resample image-cluster bootstrap for task-subspace CCA, CKA, and OOF union Procrustes R^2
    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, n_images, size=(n_boot, n_images))

    # Bootstrap OOF union Procrustes R^2 and unaligned R^2 (instantaneous)
    sst_b = sst_u[idx_b].sum(axis=1)
    un_r2_b = 1.0 - sse_un_u[idx_b].sum(axis=1) / np.maximum(sst_b, 1e-12)
    pr_r2_b = 1.0 - sse_pr_u[idx_b].sum(axis=1) / np.maximum(sst_b, 1e-12)

    # Per-image sufficient stats for branch-specific CCA & CKA bootstrap on GPU (batched!)
    n_i = torch.empty(n_images, dtype=torch.float32, device=dev)
    sx_i = torch.empty(n_images, rx, dtype=torch.float32, device=dev)
    sy_i = torch.empty(n_images, ry, dtype=torch.float32, device=dev)
    sxx_i = torch.empty(n_images, rx, rx, dtype=torch.float32, device=dev)
    syy_i = torch.empty(n_images, ry, ry, dtype=torch.float32, device=dev)
    sxy_i = torch.empty(n_images, rx, ry, dtype=torch.float32, device=dev)
    for ii in range(n_images):
        lo, hi = img_offsets[ii], img_offsets[ii + 1]
        a = ux[lo:hi]
        b = uy[lo:hi]
        n_i[ii] = hi - lo
        sx_i[ii] = a.sum(0)
        sy_i[ii] = b.sum(0)
        sxx_i[ii] = a.T @ a
        syy_i[ii] = b.T @ b
        sxy_i[ii] = a.T @ b

    # Compute exact multinomial image weights [n_boot, n_images] and evaluate in GPU batches
    w_mat = np.zeros((n_boot, n_images), dtype=np.float32)
    for bi in range(n_boot):
        w_mat[bi] = np.bincount(idx_b[bi], minlength=n_images)
    w_t = torch.from_numpy(w_mat).to(dev)

    cca_boot = np.empty(n_boot, dtype=np.float64)
    cka_boot = np.empty(n_boot, dtype=np.float64)
    b_chunk = 100
    for b0 in range(0, n_boot, b_chunk):
        b1 = min(b0 + b_chunk, n_boot)
        wb = w_t[b0:b1]  # [B, n_images]
        nb = (wb @ n_i).clamp(min=1.0)  # [B]
        mux = (wb @ sx_i) / nb[:, None]
        muy = (wb @ sy_i) / nb[:, None]
        cxx = torch.einsum("bi,ijk->bjk", wb, sxx_i) / nb[:, None, None] - torch.einsum("bj,bk->bjk", mux, mux)
        cyy = torch.einsum("bi,ijk->bjk", wb, syy_i) / nb[:, None, None] - torch.einsum("bj,bk->bjk", muy, muy)
        cxy = torch.einsum("bi,ijk->bjk", wb, sxy_i) / nb[:, None, None] - torch.einsum("bj,bk->bjk", mux, muy)
        cxx = 0.5 * (cxx + cxx.transpose(-1, -2))
        cyy = 0.5 * (cyy + cyy.transpose(-1, -2))

        lx_b, px_b = torch.linalg.eigh(cxx)
        ly_b, py_b = torch.linalg.eigh(cyy)
        lx_b = lx_b.clamp(min=0.0)
        ly_b = ly_b.clamp(min=0.0)
        mvx_b = lx_b.mean(-1, keepdim=True).clamp(min=1e-12)
        mvy_b = ly_b.mean(-1, keepdim=True).clamp(min=1e-12)
        m_b = torch.einsum("bji,bjk,bkl->bil", px_b, cxy, py_b)
        m_b = m_b * (lx_b + 1e-4 * mvx_b).rsqrt()[:, :, None] * (ly_b + 1e-4 * mvy_b).rsqrt()[:, None, :]
        r_b = torch.linalg.svdvals(m_b).clamp(0.0, 1.0)
        cca_boot[b0:b1] = r_b.mean(-1).cpu().numpy()

        frob_xy_sq = (cxy * cxy).sum(dim=(-1, -2))
        frob_xx = torch.linalg.norm(lx_b, dim=-1)
        frob_yy = torch.linalg.norm(ly_b, dim=-1)
        cka_boot[b0:b1] = (frob_xy_sq / (frob_xx * frob_yy).clamp(min=1e-18)).cpu().numpy()

    return {
        "rx": int(rx),
        "ry": int(ry),
        "r_union": int(ru),
        "weight_grassmann": weight_grassmann,
        "branch_cca_mean": br_cca_mean,
        "branch_cca_median": br_cca_med,
        "branch_cca_r2": br_cca_r2,
        "branch_cka_linear": br_cka,
        "pred_pearson_mean": pred_pearson,
        "pred_token_cos": pred_tok_cos,
        "union_oof_procrustes": union_proc,
        "branch_oof_procrustes": branch_proc,
        "bootstrap_95ci": {
            "branch_cca_mean": _ci_summary(cca_boot),
            "branch_cka_linear": _ci_summary(cka_boot),
            "union_unaligned_r2": _ci_summary(un_r2_b),
            "union_procrustes_iso_r2": _ci_summary(pr_r2_b),
            "union_procrustes_gain_r2": _ci_summary(pr_r2_b - un_r2_b),
        },
    }


# ---------------------------------------------------------------------------
# Mock adapter for fast pre-submit wrapper smoke test
# ---------------------------------------------------------------------------


class _MockAdapter:
    """Deterministic CPU mock adapter: llm.0 is rotated+4x-scaled; deeper layers canonicalize."""

    def __init__(self, d: int = 128, dtype: str = "float16"):
        self.name = "mock_internvl"
        self.device = torch.device("cpu")
        self.dtype = getattr(torch, dtype)
        self.d = d
        self._mode = "force_256"
        self.sites = [f"vit.{i}" for i in range(25)] + [f"llm.{i}" for i in range(37)]
        self.lens_sites = [f"llm.{i}" for i in range(37)]
        self.model = torch.nn.Module()
        self.llm_layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(36)])
        self.conditions = {m: (lambda m=m: self._use_mode(m)) for m in ("force_256", "force_64")}
        g = torch.Generator().manual_seed(12345)
        q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        self._rot = q
        self._offset = torch.randn(d, generator=g) * 2.0

    @contextmanager
    def _use_mode(self, mode: str):
        prev = self._mode
        self._mode = mode
        try:
            yield
        finally:
            self._mode = prev

    def encode(self, img) -> Encoded:
        w, h = img.size
        regions = [(0.0, 0.0, 0.5, 1.0), (0.5, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0)]
        is_64 = self._mode == "force_64"
        g = 8 if is_64 else 16
        boxes = torch.cat([geometry.grid_boxes(g, g, r) for r in regions], dim=0)
        pos = torch.arange(len(boxes), dtype=torch.long)
        return Encoded(
            {"img_key": w * 10000 + h, "compress_flags": [is_64] * len(regions)},
            {"llm": Stage(pos, boxes)},
        )

    def forward(self, enc: Encoded) -> None:
        img_key = enc.inputs["img_key"]
        flags = enc.inputs["compress_flags"]
        chunks_base = []
        chunks_rot = []
        for ti, is_64 in enumerate(flags):
            gen = torch.Generator().manual_seed((img_key * 17 + ti * 5) % (2**31 - 1))
            base = torch.randn(64, self.d, generator=gen)
            if is_64:
                tok_base = base + 0.25 * torch.randn(64, self.d, generator=gen)
                tok_rot = (tok_base @ self._rot) * 4.0 + self._offset
                chunks_base.append(tok_base)
                chunks_rot.append(tok_rot)
            else:
                tok = base.view(8, 1, 8, 1, self.d).expand(8, 2, 8, 2, self.d).reshape(256, self.d)
                chunks_base.append(tok)
                chunks_rot.append(tok)
        x_base = torch.cat(chunks_base, dim=0).unsqueeze(0)
        x_rot = torch.cat(chunks_rot, dim=0).unsqueeze(0)
        for li, layer in enumerate(self.llm_layers):
            alpha = li / 35.0
            x_cur = ((1.0 - alpha) * x_rot + alpha * x_base).to(self.dtype)
            _ = layer(x_cur)

    def tap(self, site: str):
        _, i = site.split(".")
        return (self.llm_layers[0], "in") if i == "0" else (self.llm_layers[int(i) - 1], "out")


def _make_mock_probes(d: int, pix_dim: int, n_classes: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "semantic": {s: {"W": torch.randn(d + 1, n_classes, generator=g) * 0.1} for s in LLM_SITES},
        "ridge": {s: torch.randn(d + 1, pix_dim, generator=g) * 0.05 for s in LLM_SITES},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--ref-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--patch", type=int, default=14)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sites", default=",".join(LLM_SITES))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-jack-blocks", type=int, default=20)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    sites = [s.strip() for s in args.sites.split(",") if s.strip()]
    t_start = time.time()

    data = Coco("test", args.split_seed, args.data_root, args.limit, masks=True)
    n_images = len(data)
    n_classes = len(data.names)
    pp = args.patch * args.patch
    pix_dim = 3 * pp

    t_load0 = time.time()
    if args.mock:
        adapter = _MockAdapter(d=128, dtype=args.dtype)
    else:
        make_fn = load_adapter_factory(args.adapter)
        adapter = make_fn(mode="force_256", dtype=args.dtype)
    load_s = time.time() - t_load0

    dev = adapter.device
    adapter.model.requires_grad_(False)
    taps = {s: adapter.tap(s) for s in sites}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    enc0 = adapter.encode(data[0].image)
    with torch.no_grad(), capture(taps) as acts0:
        adapter.forward(enc0)
    dims = {s: acts0[s].shape[-1] for s in sites}
    d_model = dims[sites[0]]
    print(f"[init] loaded in {load_s:.1f}s  device={dev}  dtype={args.dtype}  n_images={n_images}  d={d_model}", flush=True)

    # Load saved Ascend e003 probes onto CPU (moved per-site to GPU during Pass 2; also used on GPU in Pass 1 for native_f256)
    sem_w: dict[str, dict[str, torch.Tensor]] = {"force_256": {}, "force_64": {}}
    ridge_w: dict[str, dict[str, torch.Tensor]] = {"force_256": {}, "force_64": {}}
    for idx_c, (cond_name, tag) in enumerate([("force_256", "v2_f256_s0"), ("force_64", "v2_f64_s0")]):
        if args.mock:
            state = _make_mock_probes(d_model, pix_dim, n_classes, 100 + idx_c)
        else:
            assert args.runs_root is not None, "--runs-root required when not --mock"
            p_path = args.runs_root / cond_name / tag / "probes.pt"
            assert p_path.is_file(), f"missing probes.pt: {p_path}"
            state = torch.load(p_path, map_location="cpu", weights_only=False)
        for s in sites:
            sem_w[cond_name][s] = state["semantic"][s]["W"].float()
            ridge_w[cond_name][s] = state["ridge"][s].float()
    print("[init] loaded force_256 and force_64 probes.pt cleanly", flush=True)

    # Keep force_256 probe weights on GPU during Pass 1 to compute native W_256(f256) exact baseline
    sem_w256_dev = {s: sem_w["force_256"][s].to(dev) for s in sites}
    ridge_w256_dev = {s: ridge_w["force_256"][s].to(dev) for s in sites}

    # Pass 1 accumulators:
    # - Paired activations stored as per-image fp16 CPU tensors (popped per site in Pass 2)
    pool256_chunks: dict[str, list[torch.Tensor]] = {s: [] for s in sites}
    f64_chunks: dict[str, list[torch.Tensor]] = {s: [] for s in sites}
    pix_chunks: list[torch.Tensor] = []
    valid_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    img_offsets = [0]

    # Exact per-fold raw force_256 statistics (both raw space & LN space) for matching W_256's training distribution
    raw256_stats = {
        space: {
            s: {
                f: {
                    "n": 0,
                    "sum": torch.zeros(d_model, dtype=torch.float64, device=dev),
                    "sq": torch.zeros(d_model, dtype=torch.float64, device=dev),
                }
                for f in (0, 1)
            }
            for s in sites
        }
        for space in ("raw", "ln")
    }

    # Exact native W_256(f256) baseline accumulators
    nat256_dense = {
        s: {
            "d_n": 0,
            "d_sum": torch.zeros(pix_dim, dtype=torch.float64, device=dev),
            "d_sq": 0.0,
            "d_sq_mean": 0.0,
            "d_sse": 0.0,
            "d_sse_mean": 0.0,
        }
        for s in sites
    }
    nat256_sem = {
        s: {
            "s_n": 0,
            "s_corr": 0.0,
            "s_conf": torch.zeros(n_classes, n_classes, dtype=torch.long, device=dev),
            "w_n": 0,
            "w_corr": 0.0,
            "w_maj": 0.0,
        }
        for s in sites
    }

    # Basic per-token activation geometry & fp16 numerics
    numerics = {
        c: {s: {"nan": 0, "inf": 0, "max_abs": 0.0, "n_elem": 0} for s in sites}
        for c in ("force_256", "force_64")
    }
    tok_geom = {
        s: {
            "n": 0,
            "cos_raw_sum": 0.0,
            "cos_ln_sum": 0.0,
            "rel_l2_raw_sum": 0.0,
            "rel_l2_ln_sum": 0.0,
            "norm_a_sum": 0.0,
            "norm_b_sum": 0.0,
            "norm_ratio_sum": 0.0,
        }
        for s in sites
    }

    t_pass1_0 = time.time()
    n_tiles_total = 0

    with torch.no_grad():
        for i in range(n_images):
            sample = data[i]
            fold_i = i % 2
            crowd = None if sample.crowd is None else sample.crowd.to(dev)
            masks_dev = sample.masks.to(dev)
            classes_dev = sample.classes.to(dev)
            target_img = canonical(sample.image, args.res).to(dev)

            cached_h: dict[str, dict[str, torch.Tensor]] = {}
            n_tiles = None

            for cond_name in ("force_256", "force_64"):
                ctx = adapter.conditions.get(cond_name, nullcontext)
                with ctx():
                    enc = adapter.encode(sample.image)
                    with capture(taps) as acts:
                        adapter.forward(enc)
                st_llm = enc.stages["llm"]
                pos = st_llm.pos.to(dev)
                cells = st_llm.boxes.to(dev).float()
                c_flags = enc.inputs["compress_flags"]
                if n_tiles is None:
                    n_tiles = len(c_flags)
                    n_tiles_total += n_tiles
                else:
                    assert len(c_flags) == n_tiles

                labels, _ = geometry.mask_labels(cells, masks_dev, classes_dev, None, crowd)
                pix, valid = geometry.pixel_targets(target_img, cells, args.patch)

                if cond_name == "force_64":
                    pix_chunks.append(pix.half().cpu())
                    valid_chunks.append(valid.cpu())
                    label_chunks.append(labels.to(torch.int16).cpu())
                    img_offsets.append(img_offsets[-1] + len(pos))

                cached_h[cond_name] = {}
                for s in sites:
                    h = acts[s].flatten(0, -2)[pos]
                    st = numerics[cond_name][s]
                    st["nan"] += int(torch.isnan(h).sum().item())
                    st["inf"] += int(torch.isinf(h).sum().item())
                    st["n_elem"] += int(h.numel())
                    fin = torch.isfinite(h)
                    if fin.any():
                        st["max_abs"] = max(st["max_abs"], float(h[fin].abs().max().item()))
                    cached_h[cond_name][s] = h

                    if cond_name == "force_256":
                        # Accumulate exact raw force_256 per-fold mean & variance (raw + LN)
                        hd = h.double()
                        rs_r = raw256_stats["raw"][s][fold_i]
                        rs_r["n"] += len(hd)
                        rs_r["sum"] += hd.sum(0)
                        rs_r["sq"] += (hd * hd).sum(0)

                        hln = _ln(h).double()
                        rs_l = raw256_stats["ln"][s][fold_i]
                        rs_l["n"] += len(hln)
                        rs_l["sum"] += hln.sum(0)
                        rs_l["sq"] += (hln * hln).sum(0)

                        # Native W_256(f256) exact baseline
                        if valid.any():
                            hv = h[valid].float()
                            pred = hv @ ridge_w256_dev[s][:-1] + ridge_w256_dev[s][-1]
                            pv = pix[valid].double()
                            ev = (pred - pix[valid]).double()
                            nv = len(pv)
                            cp = pv.view(nv, 3, pp).mean(-1)
                            ce = ev.view(nv, 3, pp).mean(-1)
                            nd = nat256_dense[s]
                            nd["d_n"] += nv
                            nd["d_sum"] += pv.sum(0)
                            nd["d_sq"] += float((pv * pv).sum())
                            nd["d_sq_mean"] += pp * float((cp * cp).sum())
                            nd["d_sse"] += float((ev * ev).sum())
                            nd["d_sse_mean"] += pp * float((ce * ce).sum())

                        m_lbl = labels >= 0
                        if m_lbl.any():
                            lg = _ln(h[m_lbl]) @ sem_w256_dev[s][:-1] + sem_w256_dev[s][-1]
                            y = labels[m_lbl]
                            pr = lg.argmax(-1)
                            ns = nat256_sem[s]
                            ns["s_n"] += len(y)
                            ns["s_corr"] += float((pr == y).sum())
                            ns["s_conf"] += confusion(pr, y, n_classes)
                            present, counts = torch.unique(y, return_counts=True)
                            if len(present) >= 2:
                                major = present[counts.argmax()]
                                within = present[lg[:, present].argmax(-1)]
                                ns["w_n"] += len(y)
                                ns["w_corr"] += float((within == y).sum())
                                ns["w_maj"] += float((y == major).sum())

            # Store paired 2x2-pooled force_256 and force_64 in CPU fp16 + accumulate per-token stats
            for s in sites:
                h256 = cached_h["force_256"][s]
                h64 = cached_h["force_64"][s]
                h256_pool = h256.view(n_tiles, 8, 2, 8, 2, d_model).float().mean(dim=(2, 4)).reshape(n_tiles * 64, d_model)
                h64_flat = h64.reshape(n_tiles * 64, d_model)

                pool256_chunks[s].append(h256_pool.half().cpu())
                f64_chunks[s].append(h64_flat.half().cpu())

                af = h256_pool
                bf = h64_flat.float()
                na = af.norm(dim=-1)
                nb = bf.norm(dim=-1)
                aln = _ln(af)
                bln = _ln(bf)
                tg = tok_geom[s]
                tg["n"] += len(af)
                tg["cos_raw_sum"] += float(F.cosine_similarity(af, bf, dim=-1).sum())
                tg["cos_ln_sum"] += float(F.cosine_similarity(aln, bln, dim=-1).sum())
                tg["rel_l2_raw_sum"] += float(((bf - af).norm(dim=-1) / na.clamp(min=1e-12)).sum())
                tg["rel_l2_ln_sum"] += float(((bln - aln).norm(dim=-1) / aln.norm(dim=-1).clamp(min=1e-12)).sum())
                tg["norm_a_sum"] += float(na.sum())
                tg["norm_b_sum"] += float(nb.sum())
                tg["norm_ratio_sum"] += float((nb / na.clamp(min=1e-12)).sum())

            if (i + 1) % 50 == 0 or (i + 1) == n_images:
                dt = time.time() - t_pass1_0
                rate = (i + 1) / dt
                eta = (n_images - (i + 1)) / rate / 60.0
                print(f"[pass1] {i + 1}/{n_images}  {rate:.2f} img/s  elapsed={dt/60:.1f}m  eta={eta:.1f}m", flush=True)

    pass1_s = time.time() - t_pass1_0
    total_nan = sum(numerics[c][s]["nan"] for c in numerics for s in sites)
    total_inf = sum(numerics[c][s]["inf"] for c in numerics for s in sites)
    print(f"[pass1] done in {pass1_s/60:.2f}m  n_tok={img_offsets[-1]}  nan={total_nan}  inf={total_inf}", flush=True)
    if total_nan > 0 or total_inf > 0:
        print(f"ERROR: NaN={total_nan}, Inf={total_inf} detected in fp16 forward pass!", file=sys.stderr, flush=True)
        sys.exit(2)

    # Free model from GPU so all 32 GB VRAM is available for exact float64 site-by-site analysis!
    del adapter, taps, sem_w256_dev, ridge_w256_dev, acts0, enc0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pix_all = torch.cat(pix_chunks, dim=0)
    valid_all = torch.cat(valid_chunks, dim=0)
    labels_all = torch.cat(label_chunks, dim=0)
    del pix_chunks, valid_chunks, label_chunks
    gc.collect()

    n_tok = img_offsets[-1]
    img_ids = torch.empty(n_tok, dtype=torch.long)
    for ii in range(n_images):
        img_ids[img_offsets[ii] : img_offsets[ii + 1]] = ii
    fold0_mask = (img_ids % 2) == 0
    fold1_mask = ~fold0_mask

    # Finalize native W_256(f256) and per-token geometry
    native_f256_out: dict[str, dict] = {}
    tok_geom_out: dict[str, dict] = {}
    for s in sites:
        nd = nat256_dense[s]
        sst = nd["d_sq"] - float((nd["d_sum"] ** 2).sum()) / max(nd["d_n"], 1)
        sst_m = nd["d_sq_mean"] - pp * float((nd["d_sum"].view(3, pp).mean(1) ** 2).sum()) / max(nd["d_n"], 1)
        ns = nat256_sem[s]
        wa = ns["w_corr"] / ns["w_n"] if ns["w_n"] > 0 else float("nan")
        wm = ns["w_maj"] / ns["w_n"] if ns["w_n"] > 0 else float("nan")
        native_f256_out[s] = {
            "dense": {
                "n": int(nd["d_n"]),
                "r2": 1.0 - nd["d_sse"] / sst if sst > 0 else float("nan"),
                "r2_mean": 1.0 - nd["d_sse_mean"] / sst_m if sst_m > 0 else float("nan"),
                "r2_detail": 1.0 - (nd["d_sse"] - nd["d_sse_mean"]) / (sst - sst_m) if (sst - sst_m) > 1e-9 * sst else float("nan"),
            },
            "semantic": {
                "n": int(ns["s_n"]),
                "acc": ns["s_corr"] / max(ns["s_n"], 1),
                "macro_f1": macro_f1(ns["s_conf"]),
                "within_margin": wa - wm if ns["w_n"] > 0 else float("nan"),
            },
        }
        tg = tok_geom[s]
        nt = max(tg["n"], 1)
        tok_geom_out[s] = {
            "n": int(tg["n"]),
            "cos_raw": tg["cos_raw_sum"] / nt,
            "cos_ln": tg["cos_ln_sum"] / nt,
            "rel_l2_raw": tg["rel_l2_raw_sum"] / nt,
            "rel_l2_ln": tg["rel_l2_ln_sum"] / nt,
            "norm_a_mean": tg["norm_a_sum"] / nt,
            "norm_b_mean": tg["norm_b_sum"] / nt,
            "norm_ratio_mean": tg["norm_ratio_sum"] / nt,
        }

    # -----------------------------------------------------------------------
    # Pass 2: Site-by-site exact GPU geometry, 2-fold OOF transfer, task alignment
    # -----------------------------------------------------------------------
    t_pass2_0 = time.time()
    geometry_out = {"raw": {}, "ln": {}}
    null_out = {"raw": {}, "ln": {}}
    jackknife_out = {"raw": {}, "ln": {}}
    transfer_out: dict[str, dict] = {}
    task_out: dict[str, dict] = {}

    y_shift = max(1, n_tok // 2)

    with torch.no_grad():
        for s in sites:
            ts0 = time.time()
            x_raw = torch.cat(pool256_chunks.pop(s), dim=0)
            y_raw = torch.cat(f64_chunks.pop(s), dim=0)
            # Move site activations to GPU if CUDA available (4.4 GB total out of 32 GB VRAM)
            x_dev = x_raw.to(dev)
            y_dev = y_raw.to(dev)
            del x_raw, y_raw
            gc.collect()

            ops_by_space: dict[str, dict[int, dict]] = {}

            for space, use_ln in (("raw", False), ("ln", True)):
                # Per-fold exact float64 moments (sum = exact full-1000-image moments!)
                m_f0 = compute_moments_chunked(x_dev, y_dev, dev, use_ln=use_ln, mask=fold0_mask)
                m_f1 = compute_moments_chunked(x_dev, y_dev, dev, use_ln=use_ln, mask=fold1_mask)
                m_full = {
                    "n": m_f0["n"] + m_f1["n"],
                    "sum_x": m_f0["sum_x"] + m_f1["sum_x"],
                    "sum_y": m_f0["sum_y"] + m_f1["sum_y"],
                    "xtx": m_f0["xtx"] + m_f1["xtx"],
                    "yty": m_f0["yty"] + m_f1["yty"],
                    "xty": m_f0["xty"] + m_f1["xty"],
                }
                mu_x, mu_y, s_xx, s_yy, s_xy = moments_to_covs(m_full)
                g_res, lam_x, u_x, lam_y, u_y = analyze_full_geometry(mu_x, mu_y, s_xx, s_yy, s_xy)
                geometry_out[space][s] = g_res

                # Shuffled-image null baseline (exact same marginals)
                m_null = compute_moments_chunked(x_dev, y_dev, dev, use_ln=use_ln, y_shift=y_shift)
                _, _, _, _, s_xy_null = moments_to_covs(m_null)
                null_out[space][s] = analyze_shuffled_null(lam_x, u_x, lam_y, u_y, s_xy_null)
                del m_null, s_xy_null, lam_x, u_x, lam_y, u_y

                # Exact full-4096 B-block image-cluster jackknife SE & 95% CIs
                jackknife_out[space][s] = compute_geometry_jackknife_ci(
                    x_dev, y_dev, img_ids, n_images, m_full, dev, use_ln=use_ln, n_blocks=args.n_jack_blocks
                )

                # Fit disjoint out-of-fold alignment operators: test_fold=0 uses fit_fold=1, test_fold=1 uses fit_fold=0
                ops_by_space[space] = {
                    0: _fit_alignment_ops(m_f1, raw256_stats[space][s][1]),
                    1: _fit_alignment_ops(m_f0, raw256_stats[space][s][0]),
                }
                del m_f0, m_f1, m_full, mu_x, mu_y, s_xx, s_yy, s_xy

            # 2-fold out-of-fold probe transfer (dense & semantic) + 1,000-resample image-cluster bootstrap
            w_d256 = ridge_w["force_256"][s].to(dev)
            w_d64 = ridge_w["force_64"][s].to(dev)
            w_s256 = sem_w["force_256"][s].to(dev)
            w_s64 = sem_w["force_64"][s].to(dev)

            dense_res, dense_pimg = _eval_dense_batch_modes(
                x_dev, y_dev, ops_by_space["raw"], w_d256, w_d64, pix_all, valid_all, img_offsets, pp, dev
            )
            sem_res, sem_pimg = _eval_sem_batch_modes(
                x_dev,
                y_dev,
                ops_by_space["ln"],
                ops_by_space["raw"],
                w_s256,
                w_s64,
                labels_all,
                img_offsets,
                n_classes,
                dev,
            )
            boot_tr = bootstrap_transfer(dense_pimg, sem_pimg, n_images, n_boot=args.n_boot, seed=2026)

            transfer_out[s] = {
                "native_f256": native_f256_out[s],
                "dense": dense_res,
                "semantic": sem_res,
                "bootstrap_95ci": boot_tr,
                "procrustes_orth_err": {
                    "raw_f0": ops_by_space["raw"][0]["orth_err"],
                    "raw_f1": ops_by_space["raw"][1]["orth_err"],
                    "ln_f0": ops_by_space["ln"][0]["orth_err"],
                    "ln_f1": ops_by_space["ln"][1]["orth_err"],
                },
            }

            # Task-variable subspace alignment (Goal #4): semantic (80-class), dense RGB (3-dim), dense top-32
            w_rgb_256 = w_d256[:-1].view(d_model, 3, pp).mean(-1)
            w_rgb_64 = w_d64[:-1].view(d_model, 3, pp).mean(-1)
            task_out[s] = {
                "semantic_80": analyze_task_subspace(
                    x_dev, y_dev, w_s256[:-1], w_s64[:-1], img_offsets, dev, use_ln=True, max_k=n_classes, n_boot=args.n_boot
                ),
                "dense_rgb_3": analyze_task_subspace(
                    x_dev, y_dev, w_rgb_256, w_rgb_64, img_offsets, dev, use_ln=False, max_k=3, n_boot=args.n_boot
                ),
                "dense_top32": analyze_task_subspace(
                    x_dev, y_dev, w_d256[:-1], w_d64[:-1], img_offsets, dev, use_ln=False, max_k=32, n_boot=args.n_boot
                ),
            }

            dt_s = time.time() - ts0
            g_ln = geometry_out["ln"][s]
            g_rw = geometry_out["raw"][s]
            print(
                f"[site {s:6s}] {dt_s:5.1f}s | "
                f"LN: G64={g_ln['principal_angles']['k64']['grassmann_overlap']:.4f} "
                f"CKA={g_ln['cka_linear']:.4f} wCKA={g_ln['reg_cca']['lam_0.01']['whitened_cka']:.4f} "
                f"CCA64={g_ln['reg_cca']['lam_0.01']['cca_top64']:.4f} PW256={g_ln['svcca_pwcca']['svcca_256']['pwcca_sym']:.4f} | "
                f"RAW: G64={g_rw['principal_angles']['k64']['grassmann_overlap']:.4f} "
                f"wCKA={g_rw['reg_cca']['lam_0.01']['whitened_cka']:.4f} | "
                f"r2m(nat/cn/proc)={dense_res['native_f64']['r2_mean']:.3f}/"
                f"{dense_res['center_iso_raw256']['r2_mean']:.3f}/"
                f"{dense_res['procrustes_orth_pool']['r2_mean']:.3f} | "
                f"acc(nat/cn/proc)={sem_res['native_f64']['acc']:.3f}/"
                f"{sem_res['center_iso_raw256']['acc']:.3f}/"
                f"{sem_res['procrustes_orth_pool']['acc']:.3f}",
                flush=True,
            )
            del x_dev, y_dev, ops_by_space, w_d256, w_d64, w_s256, w_s64
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    pass2_s = time.time() - t_pass2_0

    # Ascend bf16 1k parity check
    parity_out: dict = {}
    if args.ref_json is not None and args.ref_json.is_file():
        ref = json.loads(args.ref_json.read_text())
        ref_ag = ref.get("activation_geometry", {}).get("pool256_vs_f64_all", {})
        ref_f64 = ref.get("metrics", {}).get("force_64__by__force_64", {}).get("all", {})
        for s in sites:
            if s in ref_ag:
                p_entry = {
                    "cos_ln_got": tok_geom_out[s]["cos_ln"],
                    "cos_ln_ref": ref_ag[s]["cos_ln"],
                    "cos_ln_diff": tok_geom_out[s]["cos_ln"] - ref_ag[s]["cos_ln"],
                    "norm_ratio_got": tok_geom_out[s]["norm_ratio_mean"],
                    "norm_ratio_ref": ref_ag[s]["norm_ratio_mean"],
                    "norm_ratio_rel_err": abs(tok_geom_out[s]["norm_ratio_mean"] - ref_ag[s]["norm_ratio_mean"])
                    / ref_ag[s]["norm_ratio_mean"],
                }
                if s in ref_f64:
                    p_entry["f64_r2_mean_diff"] = transfer_out[s]["dense"]["native_f64"]["r2_mean"] - ref_f64[s]["dense"]["r2_mean"]
                    p_entry["f64_sem_acc_diff"] = transfer_out[s]["semantic"]["native_f64"]["acc"] - ref_f64[s]["semantic"]["acc"]
                parity_out[s] = p_entry

    peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    peak_res_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
    peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    out_obj = {
        "meta": {
            "dtype": args.dtype,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "split_seed": args.split_seed,
            "patch": args.patch,
            "n_images": n_images,
            "n_tiles_total": n_tiles_total,
            "n_paired_tokens": n_tok,
            "d_model": d_model,
            "sites": sites,
            "n_boot": args.n_boot,
            "n_jack_blocks": args.n_jack_blocks,
            "mock": args.mock,
            "load_s": load_s,
            "pass1_s": pass1_s,
            "pass2_s": pass2_s,
            "walltime_s": time.time() - t_start,
            "pass1_img_per_s": n_images / max(pass1_s, 1e-6),
            "peak_gpu_alloc_gb": peak_alloc_gb,
            "peak_gpu_reserved_gb": peak_res_gb,
            "peak_rss_gb": peak_rss_gb,
            "total_nan": total_nan,
            "total_inf": total_inf,
        },
        "numerics": numerics,
        "token_geometry": tok_geom_out,
        "parity_vs_ascend_bf16_1k": parity_out,
        "activation_geometry": geometry_out,
        "shuffled_null": null_out,
        "geometry_jackknife_95ci": jackknife_out,
        "probe_transfer": transfer_out,
        "task_subspace_alignment": task_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(
        f"\n=== DONE === walltime={out_obj['meta']['walltime_s']/60:.2f}m  "
        f"(pass1={pass1_s/60:.2f}m, pass2={pass2_s/60:.2f}m)  "
        f"peak_gpu_alloc={peak_alloc_gb:.2f}GB  peak_rss={peak_rss_gb:.2f}GB  "
        f"wrote {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
