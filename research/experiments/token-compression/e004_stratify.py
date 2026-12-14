"""e004: eval-only per-tile router stratification from saved e003 probes.pt.

Partitions the 1,000 COCO val2017 test images (split_seed=0, 4,211 tiles) by the Visual
Resolution Router's logged per-tile decisions (route_log.jsonl) into disjoint tile strata:
  - crop_r64   (2,140 crop tiles compressed to 64 by router)
  - crop_r256  (1,071 crop tiles kept at 256 by router)
  - thumb_r256 (  965 thumbnails kept at 256 by router)
  - thumb_r64  (   35 thumbnails compressed to 64 by router)
plus rollups: all, crop_all, thumb_all.

Evaluates all 3 conditions (force_256, force_64, router) on the 9 LLM sites using each
condition's own saved e003 probes.pt and the shared v2_lens text lens. Computes:
  1. Exact VLViz v2 dense, semantic, and logit/text-lens metrics per (condition, stratum, site)
  2. Tile-level within-tile semantic margin (eliminating cross-tile class interaction)
  3. Object-area stratified semantic accuracy + per-class F1 at llm.0 / llm.14 / llm.36
  4. Image-cluster bootstrap 95% CIs (2,000 resamples over images) for paired
     (force_64 - force_256) drops on crop_r64 vs crop_r256 and cross-tile context effects
     (router - force_256 on crop_r256; router - force_64 on crop_r64).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vlviz.adapter import Encoded, Stage
from vlviz.core import geometry, tuned_lens
from vlviz.core.semantic import confusion, key as site_key, load_semantic, macro_f1
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture

LLM_SITES = ["llm.0", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36"]
FINAL_SITE = "llm.36"
STRATA = ["all", "crop_all", "crop_r64", "crop_r256", "thumb_all", "thumb_r256", "thumb_r64"]
AREA_SITES = {"llm.0", "llm.14", "llm.36"}
AREA_BINS = ("small", "medium", "large")  # <2%, 2-10%, >=10% of image pixels
COND_SPEC = {
    "force_256": ("force_256", "v2_f256_s0"),
    "force_64": ("force_64", "v2_f64_s0"),
    "router": ("router", "v2_router_s0"),
}


def load_adapter_factory(spec: str):
    path_s, fn_name = spec.split(":", 1)
    path = Path(path_s).resolve()
    mod_spec = importlib.util.spec_from_file_location("vlviz_adapter_mod", path)
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["vlviz_adapter_mod"] = mod
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn_name)


def new_stratum_acc(n_classes: int, pix_dim: int, dev: torch.device) -> dict:
    return {
        # dense
        "d_n": 0,
        "d_sum": torch.zeros(pix_dim, dtype=torch.float64, device=dev),
        "d_sq": 0.0,
        "d_sq_mean": 0.0,
        "d_sse": 0.0,
        "d_sse_mean": 0.0,
        # semantic
        "s_n": 0,
        "s_correct": 0.0,
        "s_ce": 0.0,
        "s_conf": torch.zeros(n_classes, n_classes, dtype=torch.long, device=dev),
        "s_oconf": torch.zeros(n_classes, n_classes, dtype=torch.long, device=dev),
        "s_within_n": 0,
        "s_within_correct": 0.0,
        "s_within_major": 0.0,
        "s_within_chance": 0.0,
        # tile-level within-tile semantic
        "t_within_n": 0,
        "t_within_correct": 0.0,
        "t_within_major": 0.0,
        "t_within_chance": 0.0,
        # lenses
        "lens": {
            ln: {
                "kl_sum": 0.0,
                "kl_n": 0,
                "hit_sum": 0.0,
                "ctrl_sum": 0.0,
                "v_n": 0,
                "cls_hit": torch.zeros(n_classes, dtype=torch.float64, device=dev),
                "cls_cnt": torch.zeros(n_classes, dtype=torch.float64, device=dev),
            }
            for ln in ("lens_logit", "lens_text")
        },
    }


def finalize_stratum(acc: dict) -> dict:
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
            "mse": acc["d_sse"] / (acc["d_n"] * acc["d_sum"].numel()),
            "r2": float(r2),
            "r2_mean": float(r2_mean),
            "r2_detail": float(r2_detail),
            "var_mean_frac": float(vmf),
            "norm_r2": float(r2 / vmf) if vmf > 0 else float("nan"),
        }
    if acc["s_n"] > 0:
        wa = acc["s_within_correct"] / acc["s_within_n"] if acc["s_within_n"] else float("nan")
        wm = acc["s_within_major"] / acc["s_within_n"] if acc["s_within_n"] else float("nan")
        wc = acc["s_within_chance"] / acc["s_within_n"] if acc["s_within_n"] else float("nan")
        twa = acc["t_within_correct"] / acc["t_within_n"] if acc["t_within_n"] else float("nan")
        twm = acc["t_within_major"] / acc["t_within_n"] if acc["t_within_n"] else float("nan")
        out["semantic"] = {
            "n": int(acc["s_n"]),
            "acc": float(acc["s_correct"] / acc["s_n"]),
            "ce": float(acc["s_ce"] / acc["s_n"]),
            "macro_f1": float(macro_f1(acc["s_conf"])),
            "oracle_macro_f1": float(macro_f1(acc["s_oconf"])),
            "within_n": int(acc["s_within_n"]),
            "within_acc": float(wa),
            "within_major": float(wm),
            "within_chance": float(wc),
            "within_margin": float(wa - wm) if acc["s_within_n"] else float("nan"),
            "tile_within_n": int(acc["t_within_n"]),
            "tile_within_acc": float(twa),
            "tile_within_major": float(twm),
            "tile_within_margin": float(twa - twm) if acc["t_within_n"] else float("nan"),
        }
    for ln, la in acc["lens"].items():
        if la["kl_n"] > 0:
            present = la["cls_cnt"] > 0
            mac = float((la["cls_hit"][present] / la["cls_cnt"][present]).mean()) if present.any() else float("nan")
            out[ln] = {
                "n_tok": int(la["kl_n"]),
                "n_verbal": int(la["v_n"]),
                "kl": float(la["kl_sum"] / la["kl_n"]),
                "topk_hit": float(la["hit_sum"] / la["v_n"]) if la["v_n"] else float("nan"),
                "topk_hit_ctrl": float(la["ctrl_sum"] / la["v_n"]) if la["v_n"] else float("nan"),
                "topk_hit_macro": mac,
            }
    return out


def per_class_f1_dict(conf: torch.Tensor, names: list[str]) -> dict[str, dict]:
    conf = conf.cpu().double()
    tp = conf.diag()
    sup = conf.sum(1)
    pred = conf.sum(0)
    f1 = 2 * tp / (sup + pred).clamp(min=1)
    out = {}
    for c, name in enumerate(names):
        if sup[c] > 0:
            out[name] = {"f1": float(f1[c]), "support": int(sup[c]), "tp": int(tp[c])}
    return out


def bootstrap_paired(per_img: dict, n_images: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Image-cluster bootstrap (resampling whole test images) for stratified compression deltas."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_images, size=(n_boot, n_images))

    def ratio_boot(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        n_b = num[idx].sum(axis=1)
        d_b = den[idx].sum(axis=1)
        return np.where(d_b > 0, n_b / np.maximum(d_b, 1e-12), np.nan)

    def r2m_boot(d: dict) -> np.ndarray:
        # Approximate per-image r2_mean via exact pooled RGB mean sums across resampled images:
        # d stores per-image: n, sum_rgb [N, 3], sq_rgb [N], sse_rgb [N] (all in per-cell-mean units, scaled by pp).
        n_b = d["n"][idx].sum(axis=1)
        s_b = d["sum_rgb"][idx].sum(axis=1)  # [B, 3]
        sq_b = d["sq_rgb"][idx].sum(axis=1)
        sse_b = d["sse_rgb"][idx].sum(axis=1)
        sst_b = sq_b - (s_b**2).sum(axis=1) / np.maximum(n_b, 1)
        return np.where(sst_b > 0, 1.0 - sse_b / np.maximum(sst_b, 1e-12), np.nan)

    def ci_summary(arr: np.ndarray) -> dict:
        v = arr[~np.isnan(arr)]
        if len(v) == 0:
            return {"mean": float("nan"), "lo95": float("nan"), "hi95": float("nan"), "p_le_0": float("nan")}
        return {
            "mean": float(np.mean(v)),
            "lo95": float(np.percentile(v, 2.5)),
            "hi95": float(np.percentile(v, 97.5)),
            "p_le_0": float(np.mean(v <= 0.0)),
            "p_ge_0": float(np.mean(v >= 0.0)),
        }

    out = {}
    for s in LLM_SITES:
        res_s = {}
        # 1. Dense r2_mean drop: (f64 - f256) on crop_r64 vs crop_r256, and difference (r64_drop - r256_drop)
        # Positive (delta_r64 - delta_r256) means crop_r64 loses LESS than crop_r256!
        r2m = {
            (c, st): r2m_boot(per_img[c][st][s]["dense"])
            for c in ("force_256", "force_64", "router")
            for st in ("crop_r64", "crop_r256")
        }
        d_r64 = r2m[("force_64", "crop_r64")] - r2m[("force_256", "crop_r64")]
        d_r256 = r2m[("force_64", "crop_r256")] - r2m[("force_256", "crop_r256")]
        res_s["dense_r2_mean"] = {
            "f64_minus_f256_on_crop_r64": ci_summary(d_r64),
            "f64_minus_f256_on_crop_r256": ci_summary(d_r256),
            "advantage_r64_over_r256": ci_summary(d_r64 - d_r256),
            "ctx_rtr_minus_f256_on_crop_r256": ci_summary(r2m[("router", "crop_r256")] - r2m[("force_256", "crop_r256")]),
            "ctx_rtr_minus_f64_on_crop_r64": ci_summary(r2m[("router", "crop_r64")] - r2m[("force_64", "crop_r64")]),
        }

        # 2. Semantic within-image margin & acc
        for metric_name, num_k, den_k, sub_k in [
            ("sem_within_margin", "w_corr", "w_n", "w_maj"),
            ("sem_tile_margin", "tw_corr", "tw_n", "tw_maj"),
            ("sem_acc", "s_corr", "s_n", None),
            ("lens_text_top5", "t_hit", "v_n", None),
            ("lens_logit_top5", "l_hit", "v_n", None),
        ]:
            vals = {}
            for c in ("force_256", "force_64", "router"):
                for st in ("crop_r64", "crop_r256"):
                    d = per_img[c][st][s]
                    if sub_k is not None:
                        vals[(c, st)] = ratio_boot(d[num_k] - d[sub_k], d[den_k])
                    else:
                        vals[(c, st)] = ratio_boot(d[num_k], d[den_k])
            dr64 = vals[("force_64", "crop_r64")] - vals[("force_256", "crop_r64")]
            dr256 = vals[("force_64", "crop_r256")] - vals[("force_256", "crop_r256")]
            res_s[metric_name] = {
                "f64_minus_f256_on_crop_r64": ci_summary(dr64),
                "f64_minus_f256_on_crop_r256": ci_summary(dr256),
                "advantage_r64_over_r256": ci_summary(dr64 - dr256),
                "ctx_rtr_minus_f256_on_crop_r256": ci_summary(vals[("router", "crop_r256")] - vals[("force_256", "crop_r256")]),
                "ctx_rtr_minus_f64_on_crop_r64": ci_summary(vals[("router", "crop_r64")] - vals[("force_64", "crop_r64")]),
            }
        out[s] = res_s
    return out


class _MockAdapter:
    """Tiny deterministic CPU mock adapter for pre-submit smoke verification without 8B weights."""

    def __init__(self, d: int = 32, vocab_size: int = 256):
        self.name = "mock_internvl"
        self.device = torch.device("cpu")
        self.d = d
        self.vocab_size = vocab_size
        self._mode = "force_256"
        self.sites = [f"vit.{i}" for i in range(25)] + [f"llm.{i}" for i in range(37)]
        self.lens_sites = [f"llm.{i}" for i in range(37)]
        self.model = torch.nn.Module()
        self.llm_layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(36)])
        self.head = torch.nn.Linear(d, vocab_size)
        self.conditions = {m: (lambda m=m: self._use_mode(m)) for m in ("force_256", "force_64", "router")}

    def _use_mode(self, mode: str):
        from contextlib import contextmanager

        @contextmanager
        def cm():
            prev = self._mode
            self._mode = mode
            try:
                yield
            finally:
                self._mode = prev

        return cm()

    def encode(self, img) -> Encoded:
        w, h = img.size
        from e003_baselines import dynamic_regions

        regions, _ = dynamic_regions(w, h)
        if self._mode == "force_256":
            flags = [False] * len(regions)
        elif self._mode == "force_64":
            flags = [True] * len(regions)
        else:
            flags = [i % 2 == 0 for i in range(len(regions))]
        boxes = torch.cat([geometry.grid_boxes(8 if f else 16, 8 if f else 16, r) for r, f in zip(regions, flags)], 0)
        pos = torch.arange(len(boxes), dtype=torch.long)
        return Encoded({"n": len(boxes), "compress_flags": flags}, {"llm": Stage(pos, boxes)})

    def forward(self, enc: Encoded) -> None:
        g = torch.Generator().manual_seed(enc.inputs["n"] + (1 if self._mode == "force_64" else 0))
        x = torch.randn(1, enc.inputs["n"], self.d, generator=g)
        for layer in self.llm_layers:
            x = layer(x)

    def tap(self, site: str):
        _, i = site.split(".")
        return (self.llm_layers[0], "in") if i == "0" else (self.llm_layers[int(i) - 1], "out")

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(h.float())

    def vocab(self) -> list[str]:
        base = [" person", " dog", " cat", " car", " chair", " table", " bottle", " cup"]
        return base + [f" tok{i}" for i in range(self.vocab_size - len(base))]


def _make_mock_probes(d: int, pix_dim: int, n_classes: int) -> dict:
    return {
        "semantic": {s: {"W": torch.zeros(d + 1, n_classes)} for s in LLM_SITES},
        "ridge": {s: torch.zeros(d + 1, pix_dim) for s in LLM_SITES},
        "lens_text": tuned_lens.TunedLens({s: d for s in LLM_SITES if s != FINAL_SITE}).state_dict(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--route-log", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--patch", type=int, default=14)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--grid", type=int, default=24)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify-csv-dir", type=Path, default=None)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    data = Coco("test", args.split_seed, args.data_root, args.limit, masks=True)
    n_images = len(data)
    n_classes = len(data.names)

    # Load test-split router decisions from route_log.jsonl (last 1000 lines = test split of seed 0).
    all_lines = [json.loads(line) for line in args.route_log.read_text().splitlines() if line.strip()]
    test_full_len = 1000
    assert len(all_lines) >= test_full_len, f"route_log too short: {len(all_lines)}"
    test_recs = all_lines[-test_full_len:][:n_images]
    for i in range(n_images):
        assert list(data[i].image.size) == test_recs[i]["size"], f"size mismatch at test[{i}]"

    if args.mock:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        adapter = _MockAdapter()
    else:
        make_fn = load_adapter_factory(args.adapter)
        adapter = make_fn(mode="force_256")
    dev = adapter.device
    adapter.model.requires_grad_(False)
    taps = {s: adapter.tap(s) for s in LLM_SITES}

    # Peek once to get dims & vocab masks
    enc0 = adapter.encode(data[0].image)
    with torch.no_grad(), capture(taps) as acts0:
        adapter.forward(enc0)
    dims = {s: acts0[s].shape[-1] for s in LLM_SITES}
    pix_dim = 3 * args.patch * args.patch
    h0 = acts0[FINAL_SITE].flatten(0, -2)[enc0.stages["llm"].pos.to(dev)]
    vocab_size = adapter.unembed(h0[:1]).shape[-1]
    name_mask, syn_mask = tuned_lens.class_vocab_masks(adapter.vocab(), data.names, data.synonyms, vocab_size, dev)
    verbal = (name_mask | syn_mask).any(1)
    verbal_ids = verbal.nonzero().squeeze(1)
    verbal_rank = torch.cumsum(verbal, 0) - 1

    lens_dims = {s: dims[s] for s in LLM_SITES if s != FINAL_SITE}
    logit_lens = tuned_lens.TunedLens({}).to(dev)

    results_by_cond: dict = {}
    per_img_stats: dict = {}
    area_stats: dict = {}
    per_class_llm14: dict = {}

    for cond_name, (cond_dir, tag) in COND_SPEC.items():
        t0 = time.time()
        if args.mock:
            state = _make_mock_probes(dims[FINAL_SITE], pix_dim, n_classes)
        else:
            p_path = args.runs_root / cond_dir / tag / "probes.pt"
            assert p_path.is_file(), f"missing probes.pt: {p_path}"
            state = torch.load(p_path, map_location=dev, weights_only=False)

        sem = load_semantic({s: state["semantic"][s] for s in LLM_SITES}, dims, n_classes, dev)
        ridge_w = {s: state["ridge"][s].to(dev).float() for s in LLM_SITES}
        text_lens = tuned_lens.TunedLens(lens_dims).to(dev)
        want = {site_key(s) for s in lens_dims}
        text_lens.load_state_dict({k: v for k, v in state["lens_text"].items() if k.split(".")[1] in want})
        lenses = {"lens_logit": logit_lens, "lens_text": text_lens}

        accs = {st: {s: new_stratum_acc(n_classes, pix_dim, dev) for s in LLM_SITES} for st in STRATA}
        area_acc = {
            st: {s: {b: {"corr": 0.0, "n": 0} for b in AREA_BINS} for s in AREA_SITES}
            for st in ("all", "crop_r64", "crop_r256")
        }
        pimg = {
            st: {
                s: {
                    "dense": {
                        "n": np.zeros(n_images, dtype=np.float64),
                        "sum_rgb": np.zeros((n_images, 3), dtype=np.float64),
                        "sq_rgb": np.zeros(n_images, dtype=np.float64),
                        "sse_rgb": np.zeros(n_images, dtype=np.float64),
                    },
                    "s_corr": np.zeros(n_images, dtype=np.float64),
                    "s_n": np.zeros(n_images, dtype=np.float64),
                    "w_corr": np.zeros(n_images, dtype=np.float64),
                    "w_maj": np.zeros(n_images, dtype=np.float64),
                    "w_n": np.zeros(n_images, dtype=np.float64),
                    "tw_corr": np.zeros(n_images, dtype=np.float64),
                    "tw_maj": np.zeros(n_images, dtype=np.float64),
                    "tw_n": np.zeros(n_images, dtype=np.float64),
                    "t_hit": np.zeros(n_images, dtype=np.float64),
                    "l_hit": np.zeros(n_images, dtype=np.float64),
                    "v_n": np.zeros(n_images, dtype=np.float64),
                }
                for s in LLM_SITES
            }
            for st in ("crop_r64", "crop_r256")
        }

        ctx = adapter.conditions.get(cond_name, nullcontext)
        with ctx(), torch.no_grad():
            for i in range(n_images):
                sample = data[i]
                rec = test_recs[i]
                enc = adapter.encode(sample.image)
                with capture(taps) as acts:
                    adapter.forward(enc)

                st_llm = enc.stages["llm"]
                pos = st_llm.pos.to(dev)
                cells = st_llm.boxes.to(dev).float()
                bins = geometry.grid_bins(cells, args.grid)
                on_img = bins != args.grid**2

                # Exact router flags for this image's tiles (independent of current condition!).
                r_flags = rec["compress_flags"]
                c_flags = enc.inputs["compress_flags"]
                n_tiles = rec["n_tiles"]
                assert len(c_flags) == n_tiles, f"tile count mismatch at {i}: {len(c_flags)} vs {n_tiles}"
                if cond_name == "router" and not args.mock:
                    assert c_flags == r_flags, f"router flags drifted at test[{i}]"

                # Build per-token tile_idx and boolean masks for every stratum.
                tok_per_tile = [64 if f else 256 for f in c_flags]
                assert sum(tok_per_tile) == len(pos)
                tile_ids = torch.repeat_interleave(
                    torch.arange(n_tiles, device=dev, dtype=torch.long),
                    torch.tensor(tok_per_tile, device=dev, dtype=torch.long),
                )
                is_thumb_tile = torch.tensor([ti == n_tiles - 1 for ti in range(n_tiles)], device=dev, dtype=torch.bool)
                is_r64_tile = torch.tensor(r_flags, device=dev, dtype=torch.bool)
                tok_thumb = is_thumb_tile[tile_ids]
                tok_r64 = is_r64_tile[tile_ids]

                stratum_masks = {
                    "all": torch.ones(len(pos), dtype=torch.bool, device=dev),
                    "crop_all": ~tok_thumb,
                    "crop_r64": (~tok_thumb) & tok_r64,
                    "crop_r256": (~tok_thumb) & (~tok_r64),
                    "thumb_all": tok_thumb,
                    "thumb_r256": tok_thumb & (~tok_r64),
                    "thumb_r64": tok_thumb & tok_r64,
                }

                # Labels, instance areas, and pixel targets.
                crowd = None if sample.crowd is None else sample.crowd.to(dev)
                masks_dev = sample.masks.to(dev)
                classes_dev = sample.classes.to(dev)
                labels, inst = geometry.mask_labels(cells, masks_dev, classes_dev, None, crowd)
                # Instance area fraction for object-size stratification
                inst_area = masks_dev.float().mean(dim=(1, 2)) if len(masks_dev) else torch.empty(0, device=dev)
                tok_area = torch.where(inst >= 0, inst_area[inst.clamp(min=0)], torch.full_like(labels, -1.0, dtype=torch.float32)) if len(inst_area) else torch.full_like(labels, -1.0, dtype=torch.float32)

                target_img = canonical(sample.image, args.res).to(dev)
                pix, valid = geometry.pixel_targets(target_img, cells, args.patch)

                # Lens target logp at final layer
                h_final = acts[FINAL_SITE].flatten(0, -2)[pos]
                target_logp = F.log_softmax(adapter.unembed(h_final).float(), -1)

                # Control class offset (exact VLViz formula)
                off = 1 + (sample.image_id * 2654435761 + 0) % (len(verbal_ids) - 1)
                pp = args.patch * args.patch

                for s in LLM_SITES:
                    h = acts[s].flatten(0, -2)[pos]
                    # 1) Dense predictions for all valid tokens once
                    err_all = None
                    if valid.any():
                        xh = torch.cat([h[valid].float(), h.new_ones(int(valid.sum()), 1, dtype=torch.float32)], 1)
                        err_all = torch.zeros_like(pix)
                        err_all[valid] = xh @ ridge_w[s] - pix[valid]

                    # 2) Semantic logits for all labelled tokens once
                    m_lbl = labels >= 0
                    logits_all = None
                    pred_all = None
                    ce_all = None
                    if m_lbl.any():
                        logits_m = sem.logits(s, h[m_lbl])
                        logits_all = torch.zeros(len(pos), n_classes, dtype=torch.float32, device=dev)
                        logits_all[m_lbl] = logits_m
                        pred_all = torch.full((len(pos),), -1, dtype=torch.long, device=dev)
                        pred_all[m_lbl] = logits_m.argmax(-1)
                        ce_all = torch.zeros(len(pos), dtype=torch.float32, device=dev)
                        ce_all[m_lbl] = F.cross_entropy(logits_m, labels[m_lbl], reduction="none")

                    # 3) Lenses for all tokens once (effective_mask computed over full image on_img, matching VLViz!)
                    lens_data = {}
                    mv_all = m_lbl & verbal[labels.clamp(min=0)]
                    yc_all = verbal_ids[(verbal_rank[labels.clamp(min=0)] + off) % len(verbal_ids)]
                    for lname, lmod in lenses.items():
                        logp = lmod.logp(s, h, adapter.unembed)
                        kl_tok = tuned_lens.kl_per_token(logp, target_logp)
                        top = logp.topk(args.topk, -1).indices
                        eff = tuned_lens.effective_mask(top[on_img] if on_img.any() else top, name_mask, syn_mask)
                        hit_all = torch.zeros(len(pos), dtype=torch.float64, device=dev)
                        ctrl_all = torch.zeros(len(pos), dtype=torch.float64, device=dev)
                        if mv_all.any():
                            yv = labels[mv_all]
                            yc = yc_all[mv_all]
                            hit_all[mv_all] = eff[yv[:, None], top[mv_all]].any(-1).double()
                            ctrl_all[mv_all] = eff[yc[:, None], top[mv_all]].any(-1).double()
                        lens_data[lname] = (kl_tok, hit_all, ctrl_all)

                    # Now slice into each stratum
                    for st_name, smask in stratum_masks.items():
                        if not smask.any():
                            continue
                        acc = accs[st_name][s]

                        # Dense update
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
                            if st_name in pimg:
                                pd = pimg[st_name][s]["dense"]
                                pd["n"][i] = nv
                                pd["sum_rgb"][i] = cell_p.sum(0).cpu().numpy()
                                pd["sq_rgb"][i] = float((cell_p**2).sum())
                                pd["sse_rgb"][i] = float((cell_e**2).sum())

                        # Semantic update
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
                            acc["s_oconf"] += confusion(major.expand_as(y), y, n_classes)
                            if len(present) >= 2:
                                within = present[lg[:, present].argmax(-1)]
                                wc_i = float((within == y).sum())
                                wm_i = float((y == major).sum())
                                acc["s_within_n"] += len(y)
                                acc["s_within_correct"] += wc_i
                                acc["s_within_major"] += wm_i
                                acc["s_within_chance"] += len(y) / len(present)
                                if st_name in pimg:
                                    pimg[st_name][s]["w_corr"][i] = wc_i
                                    pimg[st_name][s]["w_maj"][i] = wm_i
                                    pimg[st_name][s]["w_n"][i] = len(y)
                            if st_name in pimg:
                                pimg[st_name][s]["s_corr"][i] = corr
                                pimg[st_name][s]["s_n"][i] = len(y)

                            # Tile-level within-tile semantic margin (strictly inside each tile)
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
                                    acc["t_within_chance"] += len(yt) / len(pt_pres)
                                    if st_name in pimg:
                                        pimg[st_name][s]["tw_corr"][i] += twc
                                        pimg[st_name][s]["tw_maj"][i] += twm
                                        pimg[st_name][s]["tw_n"][i] += len(yt)

                            # Object-area stratification
                            if s in AREA_SITES and st_name in area_acc:
                                ar = tok_area[lm]
                                ok = (p == y)
                                for bname, bmask in (
                                    ("small", (ar >= 0) & (ar < 0.02)),
                                    ("medium", (ar >= 0.02) & (ar < 0.10)),
                                    ("large", ar >= 0.10),
                                ):
                                    if bmask.any():
                                        area_acc[st_name][s][bname]["corr"] += float(ok[bmask].sum())
                                        area_acc[st_name][s][bname]["n"] += int(bmask.sum())

                        # Lens updates
                        om = smask & on_img
                        vm_l = smask & mv_all
                        for lname, (kl_tok, hit_all, ctrl_all) in lens_data.items():
                            la = acc["lens"][lname]
                            if om.any():
                                la["kl_sum"] += float(kl_tok[om].sum())
                                la["kl_n"] += int(om.sum())
                            if vm_l.any():
                                hs = float(hit_all[vm_l].sum())
                                cs = float(ctrl_all[vm_l].sum())
                                vn = int(vm_l.sum())
                                la["hit_sum"] += hs
                                la["ctrl_sum"] += cs
                                la["v_n"] += vn
                                yv = labels[vm_l]
                                la["cls_hit"].index_add_(0, yv, hit_all[vm_l])
                                la["cls_cnt"] += torch.bincount(yv, minlength=n_classes).double()
                                if st_name in pimg:
                                    if lname == "lens_text":
                                        pimg[st_name][s]["t_hit"][i] = hs
                                        pimg[st_name][s]["v_n"][i] = vn
                                    else:
                                        pimg[st_name][s]["l_hit"][i] = hs

                if (i + 1) % 200 == 0 or i + 1 == n_images:
                    rate = (i + 1) / (time.time() - t0)
                    print(f"[{cond_name}] {i + 1}/{n_images}  {rate:.2f} img/s  eta {(n_images - i - 1) / rate / 60:.1f} min", flush=True)

        results_by_cond[cond_name] = {
            st: {s: finalize_stratum(accs[st][s]) for s in LLM_SITES}
            for st in STRATA
        }
        per_img_stats[cond_name] = pimg
        area_stats[cond_name] = {
            st: {
                s: {
                    b: {"n": int(v["n"]), "acc": float(v["corr"] / v["n"]) if v["n"] else float("nan")}
                    for b, v in bs.items()
                }
                for s, bs in ss.items()
            }
            for st, ss in area_acc.items()
        }
        per_class_llm14[cond_name] = per_class_f1_dict(accs["all"]["llm.14"]["s_conf"], data.names)
        print(f"== {cond_name} done in {time.time() - t0:.1f} s", flush=True)

    # Parity check against e003 metrics.csv if provided
    parity = {}
    if args.verify_csv_dir is not None and not args.mock:
        for cond_name, (cond_dir, tag) in COND_SPEC.items():
            csv_p = args.verify_csv_dir / cond_dir / tag / "metrics.csv"
            if not csv_p.is_file():
                continue
            ref = {}
            with csv_p.open() as f:
                for r in csv.DictReader(f):
                    if r["split"] == "test" and r["token_idx"] == "-1":
                        ref[(r["site"], r["readout"], r["metric"])] = float(r["value"])
            max_err = 0.0
            for s in LLM_SITES:
                a = results_by_cond[cond_name]["all"][s]
                checks = [
                    (a["dense"]["r2_mean"], ref[(s, "dense", "r2_mean")]),
                    (a["dense"]["r2_detail"], ref[(s, "dense", "r2_detail")]),
                    (a["semantic"]["macro_f1"], ref[(s, "semantic", "macro_f1")]),
                    (a["semantic"]["within_acc"], ref[(s, "semantic", "within_acc")]),
                    (a["lens_text"]["topk_hit"], ref[(s, "lens_text", "topk_hit")]),
                    (a["lens_logit"]["topk_hit"], ref[(s, "lens_logit", "topk_hit")]),
                ]
                for got, want in checks:
                    max_err = max(max_err, abs(got - want))
            parity[cond_name] = max_err
            print(f"[parity] {cond_name} max abs diff vs e003 metrics.csv = {max_err:.6f}", flush=True)
            assert max_err < 2e-3, f"parity check failed for {cond_name}: max_err={max_err}"

    boot = bootstrap_paired(per_img_stats, n_images, n_boot=2000, seed=0)

    payload = {
        "meta": {
            "n_images": n_images,
            "split_seed": args.split_seed,
            "patch": args.patch,
            "sites": LLM_SITES,
            "strata": STRATA,
            "mock": args.mock,
            "walltime_s": round(time.time() - t_all, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
            "parity_max_err": parity,
        },
        "metrics": results_by_cond,
        "bootstrap": boot,
        "area_stratified": area_stats,
        "per_class_llm14": per_class_llm14,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.out} in {payload['meta']['walltime_s']} s (peak_gpu_gb={payload['meta']['peak_gpu_gb']})", flush=True)


if __name__ == "__main__":
    main()
