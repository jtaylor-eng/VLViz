"""e006: Cross-branch probe transfer, pure cross-tile context spillover, and mlp1/mlp2
subspace & activation-space alignment across LLM depth (eval-only from saved e003 probes.pt).

Disentangles the two mechanisms behind e004's llm.0 -> llm.14 router-vs-force gap on
InternVL3.5-8B-Flash (COCO val2017 test split, split_seed=0, 1,000 images, 4,211 tiles):
  1. Weight-space probe geometry: Frobenius cosine, per-class/cell-mean cosine, and top-k
     singular subspace overlap between saved W_256, W_64, and W_router probes across llm.0..llm.36.
  2. Cross-branch zero-shot probe transfer: W_256 evaluated on force_64 activations and W_64
     evaluated on force_256 activations across llm.0..llm.36 (dense + semantic).
  3. Exact decomposition into Probe Subspace Mismatch vs Pure Cross-Tile Attention Spillover:
       - On kept tiles (crop_r256, thumb_r256): W_256(router) - W_256(force_256) [probe fixed]
         and W_rtr(router) - W_rtr(force_256) [probe fixed], vs W_rtr(force_256) - W_256(force_256).
       - On compressed tiles (crop_r64): W_64(router) - W_64(force_64) [probe fixed]
         and W_rtr(router) - W_rtr(force_64) [probe fixed], vs W_rtr(force_64) - W_64(force_64).
     At llm.0 (pre-layer-0), pure context spillover MUST be identically 0.000000.
  4. Direct activation-space geometry across llm.0..llm.36:
       - Spatial 2x2-pooled force_256 vs force_64 per-token cosine, relative L2, norm ratio
         (in both raw residual space and LayerNorm space, stratified by crop_r64/crop_r256/thumb).
       - Exact router vs force_256 (kept tiles) and router vs force_64 (compressed tiles)
         activation cosine, relative L2, and max abs diff (verifying 0.0 bit-identity at llm.0).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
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
COND_SPEC = {
    "force_256": ("force_256", "v2_f256_s0"),
    "force_64": ("force_64", "v2_f64_s0"),
    "router": ("router", "v2_router_s0"),
}

# (act_cond, probe_cond) -> list of strata to accumulate
EVAL_SPECS: dict[tuple[str, str], tuple[str, ...]] = {
    ("force_256", "force_256"): ("all", "crop_all", "crop_r64", "crop_r256", "thumb_r256"),
    ("force_64", "force_64"): ("all", "crop_all", "crop_r64", "crop_r256", "thumb_r256"),
    ("router", "router"): ("all", "crop_all", "crop_r64", "crop_r256", "thumb_r256"),
    ("force_64", "force_256"): ("all", "crop_all", "crop_r64", "crop_r256"),
    ("force_256", "force_64"): ("all", "crop_all", "crop_r64", "crop_r256"),
    ("router", "force_256"): ("crop_r256", "thumb_r256"),
    ("router", "force_64"): ("crop_r64",),
    ("force_256", "router"): ("crop_r256", "thumb_r256"),
    ("force_64", "router"): ("crop_r64",),
}

# Per-image bootstrap tracking for key paired comparisons
BOOT_SPECS: dict[tuple[str, str], tuple[str, ...]] = {
    ("force_256", "force_256"): ("all", "crop_r256", "thumb_r256"),
    ("force_64", "force_64"): ("all", "crop_r64"),
    ("router", "router"): ("crop_r256", "thumb_r256", "crop_r64"),
    ("force_64", "force_256"): ("all",),
    ("force_256", "force_64"): ("all",),
    ("router", "force_256"): ("crop_r256", "thumb_r256"),
    ("router", "force_64"): ("crop_r64",),
    ("force_256", "router"): ("crop_r256", "thumb_r256"),
    ("force_64", "router"): ("crop_r64",),
}


def load_adapter_factory(spec: str):
    path_s, fn_name = spec.split(":", 1)
    path = Path(path_s).resolve()
    mod_spec = importlib.util.spec_from_file_location("vlviz_adapter_mod", path)
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["vlviz_adapter_mod"] = mod
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn_name)


def _frob_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm())
    nb = float(b.norm())
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float((a * b).sum() / (na * nb))


def _subspace_overlap(a: torch.Tensor, b: torch.Tensor, k: int) -> float:
    """Mean cos^2 of principal angles between top-k left singular subspaces of a, b ([d, m])."""
    k_eff = min(k, a.shape[0], a.shape[1], b.shape[1])
    if k_eff == 0 or float(a.norm()) == 0.0 or float(b.norm()) == 0.0:
        return float("nan")
    ua, _, _ = torch.linalg.svd(a.double(), full_matrices=False)
    ub, _, _ = torch.linalg.svd(b.double(), full_matrices=False)
    m = ua[:, :k_eff].T @ ub[:, :k_eff]
    return float((m**2).sum() / k_eff)


def compute_weight_geometry(sem_probes: dict, ridge_probes: dict, patch: int) -> dict:
    """Compare saved probe weight matrices across (f256, f64, router) at every LLM site."""
    pairs = [("force_256", "force_64"), ("force_256", "router"), ("force_64", "router")]
    pp = patch * patch
    out: dict = {}
    for s in LLM_SITES:
        out[s] = {}
        for a, b in pairs:
            key = f"{a}_vs_{b}"
            # Semantic weights: [d, C] (drop bias row)
            wa_s = sem_probes[a].W[s][:-1].float().cpu()
            wb_s = sem_probes[b].W[s][:-1].float().cpu()
            col_na = wa_s.norm(dim=0)
            col_nb = wb_s.norm(dim=0)
            valid_c = (col_na > 0) & (col_nb > 0)
            mean_cls_cos = (
                float(((wa_s[:, valid_c] * wb_s[:, valid_c]).sum(dim=0) / (col_na[valid_c] * col_nb[valid_c])).mean())
                if valid_c.any()
                else float("nan")
            )
            # Dense weights: [d, 3*pp] (drop bias row)
            wa_d = ridge_probes[a][s][:-1].float().cpu()
            wb_d = ridge_probes[b][s][:-1].float().cpu()
            wa_m = wa_d.view(wa_d.shape[0], 3, pp).mean(-1)  # [d, 3]
            wb_m = wb_d.view(wb_d.shape[0], 3, pp).mean(-1)  # [d, 3]
            out[s][key] = {
                "sem_frob_cos": _frob_cos(wa_s, wb_s),
                "sem_mean_class_cos": mean_cls_cos,
                "sem_subspace_overlap_32": _subspace_overlap(wa_s, wb_s, 32),
                "dense_frob_cos": _frob_cos(wa_d, wb_d),
                "dense_cell_mean_cos": _frob_cos(wa_m, wb_m),
                "dense_cell_mean_overlap_3": _subspace_overlap(wa_m, wb_m, 3),
                "dense_subspace_overlap_32": _subspace_overlap(wa_d, wb_d, 32),
            }
    return out


def new_acc(n_classes: int, pix_dim: int, dev: torch.device) -> dict:
    return {
        "d_n": 0,
        "d_sum": torch.zeros(pix_dim, dtype=torch.float64, device=dev),
        "d_sq": 0.0,
        "d_sq_mean": 0.0,
        "d_sse": 0.0,
        "d_sse_mean": 0.0,
        "s_n": 0,
        "s_correct": 0.0,
        "s_ce": 0.0,
        "s_conf": torch.zeros(n_classes, n_classes, dtype=torch.long, device=dev),
        "s_within_n": 0,
        "s_within_correct": 0.0,
        "s_within_major": 0.0,
        "t_within_n": 0,
        "t_within_correct": 0.0,
        "t_within_major": 0.0,
    }


def finalize_acc(acc: dict) -> dict:
    out: dict = {}
    if acc["d_n"] > 0:
        pp = acc["d_sum"].numel() // 3
        sst = acc["d_sq"] - float((acc["d_sum"] ** 2).sum()) / acc["d_n"]
        sst_mean = acc["d_sq_mean"] - pp * float((acc["d_sum"].view(3, pp).mean(1) ** 2).sum()) / acc["d_n"]
        r2 = 1.0 - acc["d_sse"] / sst if sst > 0 else float("nan")
        vmf = sst_mean / sst if sst > 0 else float("nan")
        r2_mean = 1.0 - acc["d_sse_mean"] / sst_mean if sst_mean > 0 else float("nan")
        r2_detail = (
            1.0 - (acc["d_sse"] - acc["d_sse_mean"]) / (sst - sst_mean)
            if (sst - sst_mean) > 1e-9 * sst
            else float("nan")
        )
        out["dense"] = {
            "n": int(acc["d_n"]),
            "r2": r2,
            "r2_mean": r2_mean,
            "r2_detail": r2_detail,
            "var_mean_frac": vmf,
            "norm_r2": r2 / vmf if vmf > 0 else float("nan"),
        }
    if acc["s_n"] > 0:
        wa = acc["s_within_correct"] / acc["s_within_n"] if acc["s_within_n"] > 0 else float("nan")
        wm = acc["s_within_major"] / acc["s_within_n"] if acc["s_within_n"] > 0 else float("nan")
        twa = acc["t_within_correct"] / acc["t_within_n"] if acc["t_within_n"] > 0 else float("nan")
        twm = acc["t_within_major"] / acc["t_within_n"] if acc["t_within_n"] > 0 else float("nan")
        out["semantic"] = {
            "n": int(acc["s_n"]),
            "acc": acc["s_correct"] / acc["s_n"],
            "ce": acc["s_ce"] / acc["s_n"],
            "macro_f1": macro_f1(acc["s_conf"]),
            "within_acc": wa,
            "within_major": wm,
            "within_margin": wa - wm if acc["s_within_n"] > 0 else float("nan"),
            "tile_within_margin": twa - twm if acc["t_within_n"] > 0 else float("nan"),
        }
    return out


def new_pimg(n_images: int) -> dict:
    return {
        "d_n": np.zeros(n_images, dtype=np.float64),
        "d_sum_rgb": np.zeros((n_images, 3), dtype=np.float64),
        "d_sq_rgb": np.zeros(n_images, dtype=np.float64),
        "d_sse_rgb": np.zeros(n_images, dtype=np.float64),
        "s_corr": np.zeros(n_images, dtype=np.float64),
        "s_n": np.zeros(n_images, dtype=np.float64),
        "w_corr": np.zeros(n_images, dtype=np.float64),
        "w_maj": np.zeros(n_images, dtype=np.float64),
        "w_n": np.zeros(n_images, dtype=np.float64),
        "tw_corr": np.zeros(n_images, dtype=np.float64),
        "tw_maj": np.zeros(n_images, dtype=np.float64),
        "tw_n": np.zeros(n_images, dtype=np.float64),
    }


def new_act_geom() -> dict:
    return {
        "n": 0,
        "cos_raw_sum": 0.0,
        "cos_ln_sum": 0.0,
        "rel_l2_raw_sum": 0.0,
        "rel_l2_ln_sum": 0.0,
        "norm_a_sum": 0.0,
        "norm_b_sum": 0.0,
        "norm_ratio_sum": 0.0,
        "max_abs_diff": 0.0,
    }


def update_act_geom(acc: dict, a: torch.Tensor, b: torch.Tensor) -> None:
    """Compare matched activation tensors a, b of shape [N, d]."""
    if len(a) == 0:
        return
    af = a.float()
    bf = b.float()
    na = af.norm(dim=-1)
    nb = bf.norm(dim=-1)
    diff = (bf - af).norm(dim=-1)
    cos_raw = F.cosine_similarity(af, bf, dim=-1)

    aln = F.layer_norm(af, (af.shape[-1],))
    bln = F.layer_norm(bf, (bf.shape[-1],))
    cos_ln = F.cosine_similarity(aln, bln, dim=-1)
    diff_ln = (bln - aln).norm(dim=-1) / aln.norm(dim=-1).clamp(min=1e-12)

    acc["n"] += len(af)
    acc["cos_raw_sum"] += float(cos_raw.sum())
    acc["cos_ln_sum"] += float(cos_ln.sum())
    acc["rel_l2_raw_sum"] += float((diff / na.clamp(min=1e-12)).sum())
    acc["rel_l2_ln_sum"] += float(diff_ln.sum())
    acc["norm_a_sum"] += float(na.sum())
    acc["norm_b_sum"] += float(nb.sum())
    acc["norm_ratio_sum"] += float((nb / na.clamp(min=1e-12)).sum())
    acc["max_abs_diff"] = max(acc["max_abs_diff"], float((bf - af).abs().max()))


def finalize_act_geom(acc: dict) -> dict:
    n = acc["n"]
    if n == 0:
        return {"n": 0}
    return {
        "n": int(n),
        "cos_raw": acc["cos_raw_sum"] / n,
        "cos_ln": acc["cos_ln_sum"] / n,
        "rel_l2_raw": acc["rel_l2_raw_sum"] / n,
        "rel_l2_ln": acc["rel_l2_ln_sum"] / n,
        "norm_a_mean": acc["norm_a_sum"] / n,
        "norm_b_mean": acc["norm_b_sum"] / n,
        "norm_ratio_mean": acc["norm_ratio_sum"] / n,
        "max_abs_diff": acc["max_abs_diff"],
    }


def bootstrap_comparisons(pimg: dict, n_images: int, n_boot: int = 2000, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_images, size=(n_boot, n_images))

    def r2m_b(d: dict) -> np.ndarray:
        n_b = d["d_n"][idx].sum(axis=1)
        s_b = d["d_sum_rgb"][idx].sum(axis=1)
        sq_b = d["d_sq_rgb"][idx].sum(axis=1)
        sse_b = d["d_sse_rgb"][idx].sum(axis=1)
        sst_b = sq_b - (s_b**2).sum(axis=1) / np.maximum(n_b, 1.0)
        return np.where(sst_b > 0, 1.0 - sse_b / np.maximum(sst_b, 1e-12), np.nan)

    def ratio_b(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        nb = num[idx].sum(axis=1)
        db = den[idx].sum(axis=1)
        return np.where(db > 0, nb / np.maximum(db, 1e-12), np.nan)

    def metric_b(key: tuple[str, str], st: str, s: str, mname: str) -> np.ndarray:
        d = pimg[key][st][s]
        if mname == "r2_mean":
            return r2m_b(d)
        if mname == "sem_acc":
            return ratio_b(d["s_corr"], d["s_n"])
        if mname == "sem_within_margin":
            return ratio_b(d["w_corr"] - d["w_maj"], d["w_n"])
        if mname == "sem_tile_margin":
            return ratio_b(d["tw_corr"] - d["tw_maj"], d["tw_n"])
        raise ValueError(mname)

    def ci(arr: np.ndarray) -> dict:
        v = arr[~np.isnan(arr)]
        if len(v) == 0:
            return {"mean": float("nan"), "lo95": float("nan"), "hi95": float("nan"), "p_le_0": float("nan"), "p_ge_0": float("nan")}
        return {
            "mean": float(np.mean(v)),
            "lo95": float(np.percentile(v, 2.5)),
            "hi95": float(np.percentile(v, 97.5)),
            "p_le_0": float(np.mean(v <= 0.0)),
            "p_ge_0": float(np.mean(v >= 0.0)),
        }

    # Named paired contrasts: (lhs_key, rhs_key, stratum)
    contrasts = {
        # Cross-branch transfer gaps on all tokens
        "transfer_w256_on_f64_minus_w64_on_f64": (("force_64", "force_256"), ("force_64", "force_64"), "all"),
        "transfer_w64_on_f256_minus_w256_on_f256": (("force_256", "force_64"), ("force_256", "force_256"), "all"),
        # Exact decomposition on crop_r256 (kept crop tiles):
        #   total = W_rtr(rtr) - W_256(f256)
        #   pure_ctx_fixed_w256 = W_256(rtr) - W_256(f256)
        #   pure_ctx_fixed_wrtr = W_rtr(rtr) - W_rtr(f256)
        #   probe_mismatch_on_f256 = W_rtr(f256) - W_256(f256)
        "crop_r256_total_rtr_minus_f256": (("router", "router"), ("force_256", "force_256"), "crop_r256"),
        "crop_r256_pure_ctx_w256": (("router", "force_256"), ("force_256", "force_256"), "crop_r256"),
        "crop_r256_pure_ctx_wrtr": (("router", "router"), ("force_256", "router"), "crop_r256"),
        "crop_r256_probe_mismatch_on_f256": (("force_256", "router"), ("force_256", "force_256"), "crop_r256"),
        # Same on thumb_r256 (kept thumbnails)
        "thumb_r256_total_rtr_minus_f256": (("router", "router"), ("force_256", "force_256"), "thumb_r256"),
        "thumb_r256_pure_ctx_w256": (("router", "force_256"), ("force_256", "force_256"), "thumb_r256"),
        "thumb_r256_probe_mismatch_on_f256": (("force_256", "router"), ("force_256", "force_256"), "thumb_r256"),
        # Exact decomposition on crop_r64 (compressed crop tiles):
        "crop_r64_total_rtr_minus_f64": (("router", "router"), ("force_64", "force_64"), "crop_r64"),
        "crop_r64_pure_ctx_w64": (("router", "force_64"), ("force_64", "force_64"), "crop_r64"),
        "crop_r64_pure_ctx_wrtr": (("router", "router"), ("force_64", "router"), "crop_r64"),
        "crop_r64_probe_mismatch_on_f64": (("force_64", "router"), ("force_64", "force_64"), "crop_r64"),
    }

    out: dict = {}
    for s in LLM_SITES:
        out[s] = {}
        for mname in ("r2_mean", "sem_acc", "sem_within_margin", "sem_tile_margin"):
            out[s][mname] = {}
            for cname, (lhs, rhs, st) in contrasts.items():
                out[s][mname][cname] = ci(metric_b(lhs, st, s, mname) - metric_b(rhs, st, s, mname))
    return out


class _MockAdapter:
    """Deterministic CPU mock adapter verifying exact llm.0 bit-identity and deeper context drift."""

    def __init__(self, router_flags_by_idx: list[list[bool]], d: int = 32):
        self.name = "mock_internvl"
        self.device = torch.device("cpu")
        self.d = d
        self._mode = "force_256"
        self._router_flags = router_flags_by_idx
        self._rtr_call = 0
        self.sites = [f"vit.{i}" for i in range(25)] + [f"llm.{i}" for i in range(37)]
        self.lens_sites = [f"llm.{i}" for i in range(37)]
        self.model = torch.nn.Module()
        self.llm_layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(36)])
        self.conditions = {m: (lambda m=m: self._use_mode(m)) for m in ("force_256", "force_64", "router")}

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
        from e003_baselines import dynamic_regions

        regions, _ = dynamic_regions(w, h)
        if self._mode == "force_256":
            flags = [False] * len(regions)
        elif self._mode == "force_64":
            flags = [True] * len(regions)
        else:
            flags = list(self._router_flags[self._rtr_call % len(self._router_flags)])
            self._rtr_call += 1
        boxes = torch.cat([geometry.grid_boxes(8 if f else 16, 8 if f else 16, r) for r, f in zip(regions, flags)], 0)
        pos = torch.arange(len(boxes), dtype=torch.long)
        return Encoded({"img_key": w * 10000 + h, "compress_flags": flags}, {"llm": Stage(pos, boxes)})

    def forward(self, enc: Encoded) -> None:
        # Build per-tile embeddings strictly from (img_key, tile_idx, is_64) so llm.0 is bit-identical
        # between router and force_256/force_64 on matching tiles, then mix across tokens in layers.
        img_key = enc.inputs["img_key"]
        flags = enc.inputs["compress_flags"]
        chunks = []
        for ti, is_64 in enumerate(flags):
            n_tok = 64 if is_64 else 256
            g = torch.Generator().manual_seed((img_key * 31 + ti * 7 + (1 if is_64 else 0)) % (2**31 - 1))
            chunks.append(torch.randn(n_tok, self.d, generator=g))
        x = torch.cat(chunks, dim=0).unsqueeze(0)
        for li, layer in enumerate(self.llm_layers):
            x = layer(x)
            # Small global-mean residual simulates cross-tile attention in layers 0..35
            if li > 0:
                x = x + 0.01 * x.mean(dim=1, keepdim=True)

    def tap(self, site: str):
        _, i = site.split(".")
        return (self.llm_layers[0], "in") if i == "0" else (self.llm_layers[int(i) - 1], "out")


def _make_mock_probes(d: int, pix_dim: int, n_classes: int, seed_off: int) -> dict:
    g = torch.Generator().manual_seed(100 + seed_off)
    return {
        "semantic": {s: {"W": torch.randn(d + 1, n_classes, generator=g) * 0.1} for s in LLM_SITES},
        "ridge": {s: torch.randn(d + 1, pix_dim, generator=g) * 0.05 for s in LLM_SITES},
    }


def _eval_one_probe_set(
    h: torch.Tensor,
    sem_probe,
    ridge_w: torch.Tensor,
    valid: torch.Tensor,
    pix: torch.Tensor,
    labels: torch.Tensor,
    m_lbl: torch.Tensor,
    tile_ids: torch.Tensor,
    stratum_masks: dict[str, torch.Tensor],
    strata_want: tuple[str, ...],
    accs_pair: dict,
    pimg_pair: dict | None,
    site: str,
    img_idx: int,
    n_classes: int,
    pp: int,
    dev: torch.device,
) -> None:
    err_all = None
    if valid.any():
        xh = torch.cat([h[valid].float(), h.new_ones(int(valid.sum()), 1, dtype=torch.float32)], 1)
        err_all = torch.zeros_like(pix)
        err_all[valid] = xh @ ridge_w - pix[valid]

    logits_all = None
    pred_all = None
    ce_all = None
    if m_lbl.any():
        logits_m = sem_probe.logits(site, h[m_lbl])
        logits_all = torch.zeros(len(h), n_classes, dtype=torch.float32, device=dev)
        logits_all[m_lbl] = logits_m
        pred_all = torch.full((len(h),), -1, dtype=torch.long, device=dev)
        pred_all[m_lbl] = logits_m.argmax(-1)
        ce_all = torch.zeros(len(h), dtype=torch.float32, device=dev)
        ce_all[m_lbl] = F.cross_entropy(logits_m, labels[m_lbl], reduction="none")

    for st_name in strata_want:
        smask = stratum_masks[st_name]
        if not smask.any():
            continue
        acc = accs_pair[st_name][site]
        pi = pimg_pair[st_name][site] if (pimg_pair is not None and st_name in pimg_pair) else None

        vm = smask & valid
        if vm.any():
            pv = pix[vm].double()
            ev = err_all[vm].double()
            nv = len(pv)
            cell_p = pv.view(nv, 3, -1).mean(-1)
            cell_e = ev.view(nv, 3, -1).mean(-1)
            acc["d_n"] += nv
            acc["d_sum"] += pv.sum(0)
            acc["d_sq"] += float((pv**2).sum())
            acc["d_sq_mean"] += pp * float((cell_p**2).sum())
            acc["d_sse"] += float((ev**2).sum())
            acc["d_sse_mean"] += pp * float((cell_e**2).sum())
            if pi is not None:
                pi["d_n"][img_idx] = nv
                pi["d_sum_rgb"][img_idx] = cell_p.sum(0).cpu().numpy()
                pi["d_sq_rgb"][img_idx] = float((cell_p**2).sum())
                pi["d_sse_rgb"][img_idx] = float((cell_e**2).sum())

        lm = smask & m_lbl
        if lm.any():
            y = labels[lm]
            p = pred_all[lm]
            lg = logits_all[lm]
            corr = float((p == y).sum())
            acc["s_n"] += len(y)
            acc["s_correct"] += corr
            acc["s_ce"] += float(ce_all[lm].sum())
            acc["s_conf"] += confusion(p, y, n_classes)

            present, n_tok = torch.unique(y, return_counts=True)
            major = present[n_tok.argmax()]
            if len(present) >= 2:
                within = present[lg[:, present].argmax(-1)]
                wc_i = float((within == y).sum())
                wm_i = float((y == major).sum())
                acc["s_within_n"] += len(y)
                acc["s_within_correct"] += wc_i
                acc["s_within_major"] += wm_i
                if pi is not None:
                    pi["w_corr"][img_idx] = wc_i
                    pi["w_maj"][img_idx] = wm_i
                    pi["w_n"][img_idx] = len(y)
            if pi is not None:
                pi["s_corr"][img_idx] = corr
                pi["s_n"][img_idx] = len(y)

            t_here = torch.unique(tile_ids[lm])
            for ti_val in t_here.tolist():
                tlm = lm & (tile_ids == ti_val)
                yt = labels[tlm]
                pt_pres, pt_cnt = torch.unique(yt, return_counts=True)
                if len(pt_pres) >= 2:
                    tmaj = pt_pres[pt_cnt.argmax()]
                    twithin = pt_pres[logits_all[tlm][:, pt_pres].argmax(-1)]
                    twc = float((twithin == yt).sum())
                    twm = float((yt == tmaj).sum())
                    acc["t_within_n"] += len(yt)
                    acc["t_within_correct"] += twc
                    acc["t_within_major"] += twm
                    if pi is not None:
                        pi["tw_corr"][img_idx] += twc
                        pi["tw_maj"][img_idx] += twm
                        pi["tw_n"][img_idx] += len(yt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--route-log", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--patch", type=int, default=14)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify-csv-dir", type=Path, default=None)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    data = Coco("test", args.split_seed, args.data_root, args.limit, masks=True)
    n_images = len(data)
    n_classes = len(data.names)
    pp = args.patch * args.patch
    pix_dim = 3 * pp

    all_lines = [json.loads(line) for line in args.route_log.read_text().splitlines() if line.strip()]
    test_full_len = 1000
    assert len(all_lines) >= test_full_len, f"route_log too short: {len(all_lines)}"
    test_recs = all_lines[-test_full_len:][:n_images]
    for i in range(n_images):
        assert list(data[i].image.size) == test_recs[i]["size"], f"size mismatch at test[{i}]"

    if args.mock:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        adapter = _MockAdapter([r["compress_flags"] for r in test_recs])
    else:
        make_fn = load_adapter_factory(args.adapter)
        adapter = make_fn(mode="force_256")
    dev = adapter.device
    adapter.model.requires_grad_(False)
    taps = {s: adapter.tap(s) for s in LLM_SITES}

    enc0 = adapter.encode(data[0].image)
    with torch.no_grad(), capture(taps) as acts0:
        adapter.forward(enc0)
    dims = {s: acts0[s].shape[-1] for s in LLM_SITES}

    # Load all 3 probe sets onto GPU simultaneously (~300 MB total).
    sem_probes: dict = {}
    ridge_probes: dict = {}
    for idx_c, (cond_name, (cond_dir, tag)) in enumerate(COND_SPEC.items()):
        if args.mock:
            state = _make_mock_probes(dims["llm.36"], pix_dim, n_classes, idx_c)
        else:
            p_path = args.runs_root / cond_dir / tag / "probes.pt"
            assert p_path.is_file(), f"missing probes.pt: {p_path}"
            state = torch.load(p_path, map_location=dev, weights_only=False)
        sem_probes[cond_name] = load_semantic({s: state["semantic"][s] for s in LLM_SITES}, dims, n_classes, dev)
        ridge_probes[cond_name] = {s: state["ridge"][s].to(dev).float() for s in LLM_SITES}

    print("[weight_geometry] computing probe weight alignment...", flush=True)
    weight_geom = compute_weight_geometry(sem_probes, ridge_probes, args.patch)

    # Accumulators
    accs = {
        pair: {st: {s: new_acc(n_classes, pix_dim, dev) for s in LLM_SITES} for st in strata}
        for pair, strata in EVAL_SPECS.items()
    }
    pimg = {
        pair: {st: {s: new_pimg(n_images) for s in LLM_SITES} for st in strata}
        for pair, strata in BOOT_SPECS.items()
    }
    act_geom = {
        comp: {s: new_act_geom() for s in LLM_SITES}
        for comp in (
            "pool256_vs_f64_all",
            "pool256_vs_f64_crop_r64",
            "pool256_vs_f64_crop_r256",
            "pool256_vs_f64_thumb",
            "f256_vs_rtr_crop_r256",
            "f256_vs_rtr_thumb_r256",
            "f64_vs_rtr_crop_r64",
        )
    }

    cond_probe_targets: dict[str, list[str]] = {"force_256": [], "force_64": [], "router": []}
    for act_c, prb_c in EVAL_SPECS:
        cond_probe_targets[act_c].append(prb_c)

    t_loop = time.time()
    with torch.no_grad():
        for i in range(n_images):
            sample = data[i]
            rec = test_recs[i]
            r_flags = rec["compress_flags"]
            n_tiles = rec["n_tiles"]
            crowd = None if sample.crowd is None else sample.crowd.to(dev)
            masks_dev = sample.masks.to(dev)
            classes_dev = sample.classes.to(dev)
            target_img = canonical(sample.image, args.res).to(dev)
            is_thumb_tile = torch.tensor([ti == n_tiles - 1 for ti in range(n_tiles)], device=dev, dtype=torch.bool)
            is_r64_tile = torch.tensor(r_flags, device=dev, dtype=torch.bool)

            # Capture activations for all 3 conditions on this image so we can compare activation spaces directly.
            cached_h: dict[str, dict[str, torch.Tensor]] = {}
            cached_cflags: dict[str, list[bool]] = {}

            for cond_name in ("force_256", "force_64", "router"):
                ctx = adapter.conditions.get(cond_name, nullcontext)
                with ctx():
                    enc = adapter.encode(sample.image)
                    with capture(taps) as acts:
                        adapter.forward(enc)
                st_llm = enc.stages["llm"]
                pos = st_llm.pos.to(dev)
                cells = st_llm.boxes.to(dev).float()
                c_flags = enc.inputs["compress_flags"]
                assert len(c_flags) == n_tiles
                if cond_name == "router" and not args.mock:
                    assert c_flags == r_flags, f"router flags drifted at test[{i}]"

                tok_per_tile = [64 if f else 256 for f in c_flags]
                assert sum(tok_per_tile) == len(pos)
                tile_ids = torch.repeat_interleave(
                    torch.arange(n_tiles, device=dev, dtype=torch.long),
                    torch.tensor(tok_per_tile, device=dev, dtype=torch.long),
                )
                tok_thumb = is_thumb_tile[tile_ids]
                tok_r64 = is_r64_tile[tile_ids]
                stratum_masks = {
                    "all": torch.ones(len(pos), dtype=torch.bool, device=dev),
                    "crop_all": ~tok_thumb,
                    "crop_r64": (~tok_thumb) & tok_r64,
                    "crop_r256": (~tok_thumb) & (~tok_r64),
                    "thumb_r256": tok_thumb & (~tok_r64),
                }

                labels, _ = geometry.mask_labels(cells, masks_dev, classes_dev, None, crowd)
                m_lbl = labels >= 0
                pix, valid = geometry.pixel_targets(target_img, cells, args.patch)

                cached_h[cond_name] = {}
                cached_cflags[cond_name] = c_flags

                for s in LLM_SITES:
                    h = acts[s].flatten(0, -2)[pos]
                    cached_h[cond_name][s] = h
                    for prb_c in cond_probe_targets[cond_name]:
                        pair = (cond_name, prb_c)
                        _eval_one_probe_set(
                            h=h,
                            sem_probe=sem_probes[prb_c],
                            ridge_w=ridge_probes[prb_c][s],
                            valid=valid,
                            pix=pix,
                            labels=labels,
                            m_lbl=m_lbl,
                            tile_ids=tile_ids,
                            stratum_masks=stratum_masks,
                            strata_want=EVAL_SPECS[pair],
                            accs_pair=accs[pair],
                            pimg_pair=pimg.get(pair),
                            site=s,
                            img_idx=i,
                            n_classes=n_classes,
                            pp=pp,
                            dev=dev,
                        )

            # Direct activation-space comparison across tiles for this image
            rtr_flags = cached_cflags["router"]
            for s in LLM_SITES:
                h256 = cached_h["force_256"][s]
                h64 = cached_h["force_64"][s]
                hrtr = cached_h["router"][s]
                d = h256.shape[-1]

                # 2x2 spatial mean pool of force_256 -> [n_tiles * 64, d] matching force_64's [n_tiles * 64, d]
                h256_pool = h256.view(n_tiles, 8, 2, 8, 2, d).float().mean(dim=(2, 4)).reshape(n_tiles, 64, d)
                h64_tiles = h64.view(n_tiles, 64, d)

                update_act_geom(act_geom["pool256_vs_f64_all"][s], h256_pool.reshape(-1, d), h64_tiles.reshape(-1, d))

                rtr_off = 0
                for ti in range(n_tiles):
                    is_thumb = ti == n_tiles - 1
                    is_r64 = r_flags[ti]
                    # pool256 vs f64 by stratum
                    if is_thumb:
                        update_act_geom(act_geom["pool256_vs_f64_thumb"][s], h256_pool[ti], h64_tiles[ti])
                    elif is_r64:
                        update_act_geom(act_geom["pool256_vs_f64_crop_r64"][s], h256_pool[ti], h64_tiles[ti])
                    else:
                        update_act_geom(act_geom["pool256_vs_f64_crop_r256"][s], h256_pool[ti], h64_tiles[ti])

                    # router vs matched force_* tile (only when router flag matches)
                    n_tok_r = 64 if rtr_flags[ti] else 256
                    hr_t = hrtr[rtr_off : rtr_off + n_tok_r]
                    rtr_off += n_tok_r
                    if rtr_flags[ti] == is_r64:
                        if not is_r64:
                            hf_t = h256[ti * 256 : (ti + 1) * 256]
                            ck = "f256_vs_rtr_thumb_r256" if is_thumb else "f256_vs_rtr_crop_r256"
                            update_act_geom(act_geom[ck][s], hf_t, hr_t)
                        elif not is_thumb:
                            hf_t = h64[ti * 64 : (ti + 1) * 64]
                            update_act_geom(act_geom["f64_vs_rtr_crop_r64"][s], hf_t, hr_t)

            if (i + 1) % 100 == 0 or (i + 1) == n_images:
                dt = time.time() - t_loop
                rate = (i + 1) / dt
                eta = (n_images - (i + 1)) / rate / 60.0
                print(f"[eval] {i + 1}/{n_images}  {rate:.2f} img/s  eta {eta:.1f} min", flush=True)

    # Finalize metrics
    metrics_out: dict = {}
    for (act_c, prb_c), strata in EVAL_SPECS.items():
        k = f"{act_c}__by__{prb_c}"
        metrics_out[k] = {st: {s: finalize_acc(accs[(act_c, prb_c)][st][s]) for s in LLM_SITES} for st in strata}

    act_geom_out = {comp: {s: finalize_act_geom(act_geom[comp][s]) for s in LLM_SITES} for comp in act_geom}
    boot_out = bootstrap_comparisons(pimg, n_images, n_boot=2000, seed=2026)

    # Verify llm.0 exact zero context drift & exact parity vs e003 metrics.csv
    llm0_sanity = {
        "f256_vs_rtr_crop_r256_max_abs_diff": act_geom_out["f256_vs_rtr_crop_r256"]["llm.0"].get("max_abs_diff", float("nan")),
        "f256_vs_rtr_thumb_r256_max_abs_diff": act_geom_out["f256_vs_rtr_thumb_r256"]["llm.0"].get("max_abs_diff", float("nan")),
        "f64_vs_rtr_crop_r64_max_abs_diff": act_geom_out["f64_vs_rtr_crop_r64"]["llm.0"].get("max_abs_diff", float("nan")),
        "crop_r256_pure_ctx_w256_r2m_llm0": (
            metrics_out["router__by__force_256"]["crop_r256"]["llm.0"]["dense"]["r2_mean"]
            - metrics_out["force_256__by__force_256"]["crop_r256"]["llm.0"]["dense"]["r2_mean"]
        ),
        "crop_r64_pure_ctx_w64_r2m_llm0": (
            metrics_out["router__by__force_64"]["crop_r64"]["llm.0"]["dense"]["r2_mean"]
            - metrics_out["force_64__by__force_64"]["crop_r64"]["llm.0"]["dense"]["r2_mean"]
        ),
    }
    print(f"[sanity llm.0] {json.dumps(llm0_sanity)}", flush=True)

    parity: dict = {}
    if args.verify_csv_dir is not None and not args.mock and n_images == 1000:
        for cond_name, (cond_dir, tag) in COND_SPEC.items():
            csv_p = args.verify_csv_dir / cond_dir / tag / "metrics.csv"
            if not csv_p.is_file():
                continue
            ref = {}
            with csv_p.open() as f:
                for row in csv.DictReader(f):
                    if row["split"] == "test" and row["view"] == "none" and row["token_idx"] == "-1":
                        ref[(row["site"], row["readout"], row["metric"])] = float(row["value"])
            max_err = 0.0
            worst = ""
            res_all = metrics_out[f"{cond_name}__by__{cond_name}"]["all"]
            for s in LLM_SITES:
                for rd, mk, rk in [
                    ("dense", "r2", "r2"),
                    ("dense", "r2_mean", "r2_mean"),
                    ("dense", "r2_detail", "r2_detail"),
                    ("semantic", "acc", "acc"),
                    ("semantic", "macro_f1", "macro_f1"),
                    ("semantic", "within_acc", "within_acc"),
                ]:
                    v_ref = ref.get((s, rd, rk))
                    if v_ref is not None:
                        v_got = res_all[s][rd][mk]
                        err = abs(v_got - v_ref)
                        if err > max_err:
                            max_err = err
                            worst = f"{s}:{rd}:{mk} got={v_got:.6f} ref={v_ref:.6f}"
            parity[cond_name] = {"max_abs_err": max_err, "worst": worst}
            print(f"[parity {cond_name}] max_abs_err={max_err:.2e} ({worst})", flush=True)

    peak_gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    out_obj = {
        "meta": {
            "split_seed": args.split_seed,
            "patch": args.patch,
            "res": args.res,
            "n_images": n_images,
            "mock": args.mock,
            "walltime_s": time.time() - t_all,
            "peak_gpu_gb": peak_gpu_gb,
        },
        "llm0_sanity": llm0_sanity,
        "parity": parity,
        "weight_geometry": weight_geom,
        "activation_geometry": act_geom_out,
        "metrics": metrics_out,
        "bootstrap": boot_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"wrote {args.out} in {time.time() - t_all:.1f} s  peak_gpu_gb={peak_gpu_gb:.2f}", flush=True)


if __name__ == "__main__":
    main()
