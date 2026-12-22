"""e001: Pitzer V100-32GB fp16 parity smoke & throughput probe for InternVL3.5-8B-Flash.

Runs a 50-image forward pass on COCO val2017 test (split_seed=0) under force_256 and force_64
in float16, verifying:
  1. Zero NaN / Inf across all 9 LLM preset sites (and specifically llm.0, 5, 14, 36), plus
     per-site max |h| to detect fp16 dynamic-range pressure (max finite fp16 = 65504).
  2. Numerical parity of 2x2-pooled force_256 vs force_64 activation geometry (cos_raw, cos_ln,
     rel_l2_raw, rel_l2_ln, norm_a_mean, norm_b_mean, norm_ratio_mean) against the Ascend bf16
     1k-image reference in research/experiments/token-compression/e006_subspace.json.
  3. Compatibility of saved Ascend e003 probes.pt (force_256, force_64) on Pitzer's PyTorch
     env + fp16 activations (dense r2_mean and semantic acc on native & W_256->f64 transfer).
  4. Measured throughput (cold model load s, forward img/s, total walltime), peak GPU VRAM,
     and peak host RSS to size e002 (1,000 images across all 9 LLM sites).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from vlviz.adapter import Encoded, Stage
from vlviz.core import geometry
from vlviz.core.semantic import load_semantic
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture

LLM_SITES = ["llm.0", "llm.5", "llm.9", "llm.14", "llm.18", "llm.23", "llm.27", "llm.32", "llm.36"]
KEY_SITES = ["llm.0", "llm.5", "llm.14", "llm.36"]


def load_adapter_factory(spec: str):
    path_s, fn_name = spec.split(":", 1)
    path = Path(path_s).resolve()
    mod_spec = importlib.util.spec_from_file_location("vlviz_adapter_mod", path)
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["vlviz_adapter_mod"] = mod
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn_name)


def _new_act_acc() -> dict:
    return {
        "n": 0,
        "cos_raw_sum": 0.0,
        "cos_ln_sum": 0.0,
        "rel_l2_raw_sum": 0.0,
        "rel_l2_ln_sum": 0.0,
        "norm_a_sum": 0.0,
        "norm_b_sum": 0.0,
        "norm_ratio_sum": 0.0,
    }


def _update_act_acc(acc: dict, a: torch.Tensor, b: torch.Tensor) -> None:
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


def _finalize_act_acc(acc: dict) -> dict:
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
    }


def _new_probe_acc(pix_dim: int, dev: torch.device) -> dict:
    return {
        "d_n": 0,
        "d_sum": torch.zeros(pix_dim, dtype=torch.float64, device=dev),
        "d_sq_mean": 0.0,
        "d_sse_mean": 0.0,
        "s_n": 0,
        "s_correct": 0.0,
    }


def _update_probe_acc(
    acc: dict,
    h: torch.Tensor,
    sem_probe,
    ridge_w: torch.Tensor,
    valid: torch.Tensor,
    pix: torch.Tensor,
    labels: torch.Tensor,
    site: str,
    pp: int,
) -> None:
    if valid.any():
        xh = torch.cat([h[valid].float(), h.new_ones(int(valid.sum()), 1, dtype=torch.float32)], 1)
        err = (xh @ ridge_w - pix[valid]).double()
        pv = pix[valid].double()
        nv = len(pv)
        cell_p = pv.view(nv, 3, -1).mean(-1)
        cell_e = err.view(nv, 3, -1).mean(-1)
        acc["d_n"] += nv
        acc["d_sum"] += pv.sum(0)
        acc["d_sq_mean"] += pp * float((cell_p**2).sum())
        acc["d_sse_mean"] += pp * float((cell_e**2).sum())

    m = labels >= 0
    if m.any():
        pred = sem_probe.logits(site, h[m]).argmax(-1)
        acc["s_n"] += int(m.sum())
        acc["s_correct"] += float((pred == labels[m]).sum())


def _finalize_probe_acc(acc: dict, pp: int) -> dict:
    out: dict = {}
    if acc["d_n"] > 0:
        sst_mean = acc["d_sq_mean"] - pp * float((acc["d_sum"].view(3, pp).mean(1) ** 2).sum()) / acc["d_n"]
        out["d_n"] = int(acc["d_n"])
        out["r2_mean"] = 1.0 - acc["d_sse_mean"] / sst_mean if sst_mean > 0 else float("nan")
    if acc["s_n"] > 0:
        out["s_n"] = int(acc["s_n"])
        out["sem_acc"] = acc["s_correct"] / acc["s_n"]
    return out


class _MockAdapter:
    """Deterministic CPU/fp16 mock adapter for pre-submit wrapper smoke tests."""

    def __init__(self, d: int = 64, dtype: str = "float16"):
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
        chunks = []
        for ti, is_64 in enumerate(flags):
            n_tok = 64 if is_64 else 256
            gen = torch.Generator().manual_seed((img_key * 17 + ti * 5) % (2**31 - 1))
            base = torch.randn(64, self.d, generator=gen)
            if is_64:
                tok = (base * 4.0 + 0.5 * torch.randn(64, self.d, generator=gen)).to(self.dtype)
            else:
                tok = base.repeat_interleave(4, dim=0).to(self.dtype)
            chunks.append(tok)
        x = torch.cat(chunks, dim=0).unsqueeze(0)
        for layer in self.llm_layers:
            x = layer(x)

    def tap(self, site: str):
        _, i = site.split(".")
        return (self.llm_layers[0], "in") if i == "0" else (self.llm_layers[int(i) - 1], "out")


def _make_mock_probes(d: int, pix_dim: int, n_classes: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "semantic": {s: {"W": torch.randn(d + 1, n_classes, generator=g) * 0.1} for s in LLM_SITES},
        "ridge": {s: torch.randn(d + 1, pix_dim, generator=g) * 0.05 for s in LLM_SITES},
    }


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
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--sites", default=",".join(LLM_SITES))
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
        adapter = _MockAdapter(dtype=args.dtype)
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
    print(f"[init] loaded in {load_s:.1f}s  device={dev}  dtype={args.dtype}  n_images={n_images}  d={dims[sites[0]]}", flush=True)

    # Optionally load saved e003 Ascend probes to verify cross-version torch load & fp16 inference parity.
    sem_probes: dict = {}
    ridge_probes: dict = {}
    check_probes = args.mock or (args.runs_root is not None)
    if check_probes:
        for idx_c, (cond_name, tag) in enumerate([("force_256", "v2_f256_s0"), ("force_64", "v2_f64_s0")]):
            if args.mock:
                state = _make_mock_probes(dims[sites[0]], pix_dim, n_classes, 100 + idx_c)
            else:
                p_path = args.runs_root / cond_name / tag / "probes.pt"
                assert p_path.is_file(), f"missing probes.pt: {p_path}"
                state = torch.load(p_path, map_location=dev, weights_only=False)
            sem_probes[cond_name] = load_semantic({s: state["semantic"][s] for s in sites}, dims, n_classes, dev)
            ridge_probes[cond_name] = {s: state["ridge"][s].to(dev).float() for s in sites}
        print("[init] loaded force_256 and force_64 probes.pt cleanly", flush=True)

    # Accumulators
    numerics = {
        cond: {s: {"nan": 0, "inf": 0, "max_abs": 0.0, "n_elem": 0} for s in sites}
        for cond in ("force_256", "force_64")
    }
    act_accs = {s: _new_act_acc() for s in sites}
    probe_pairs = [("force_256", "force_256"), ("force_64", "force_64"), ("force_64", "force_256")]
    probe_accs = {pair: {s: _new_probe_acc(pix_dim, dev) for s in sites} for pair in probe_pairs}

    t_fwd_total = 0.0
    t_loop0 = time.time()
    n_tiles_total = 0

    with torch.no_grad():
        for i in range(n_images):
            sample = data[i]
            crowd = None if sample.crowd is None else sample.crowd.to(dev)
            masks_dev = sample.masks.to(dev)
            classes_dev = sample.classes.to(dev)
            target_img = canonical(sample.image, args.res).to(dev)

            cached_h: dict[str, dict[str, torch.Tensor]] = {}
            n_tiles = None

            for cond_name in ("force_256", "force_64"):
                ctx = adapter.conditions.get(cond_name, nullcontext)
                t0 = time.time()
                with ctx():
                    enc = adapter.encode(sample.image)
                    with capture(taps) as acts:
                        adapter.forward(enc)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_fwd_total += time.time() - t0

                st_llm = enc.stages["llm"]
                pos = st_llm.pos.to(dev)
                cells = st_llm.boxes.to(dev).float()
                c_flags = enc.inputs["compress_flags"]
                if n_tiles is None:
                    n_tiles = len(c_flags)
                    n_tiles_total += n_tiles
                else:
                    assert len(c_flags) == n_tiles

                if check_probes:
                    labels, _ = geometry.mask_labels(cells, masks_dev, classes_dev, None, crowd)
                    pix, valid = geometry.pixel_targets(target_img, cells, args.patch)

                cached_h[cond_name] = {}
                for s in sites:
                    h = acts[s].flatten(0, -2)[pos]
                    # Check NaN/Inf and max abs directly in native dtype before upcasting
                    st = numerics[cond_name][s]
                    st["nan"] += int(torch.isnan(h).sum().item())
                    st["inf"] += int(torch.isinf(h).sum().item())
                    st["n_elem"] += int(h.numel())
                    finite_mask = torch.isfinite(h)
                    if finite_mask.any():
                        st["max_abs"] = max(st["max_abs"], float(h[finite_mask].abs().max().item()))
                    cached_h[cond_name][s] = h

                    if check_probes:
                        for ac, pc in probe_pairs:
                            if ac == cond_name:
                                _update_probe_acc(
                                    probe_accs[(ac, pc)][s],
                                    h,
                                    sem_probes[pc],
                                    ridge_probes[pc][s],
                                    valid,
                                    pix,
                                    labels,
                                    s,
                                    pp,
                                )

            # 2x2 spatial mean pool of force_256 vs force_64
            for s in sites:
                h256 = cached_h["force_256"][s]
                h64 = cached_h["force_64"][s]
                d = h256.shape[-1]
                h256_pool = h256.view(n_tiles, 8, 2, 8, 2, d).float().mean(dim=(2, 4)).reshape(n_tiles * 64, d)
                _update_act_acc(act_accs[s], h256_pool, h64.reshape(n_tiles * 64, d))

            if (i + 1) % 10 == 0 or (i + 1) == n_images:
                dt = time.time() - t_loop0
                print(f"[smoke] {i + 1}/{n_images}  loop={dt:.1f}s ({(i + 1) / dt:.2f} img/s)  fwd_only={(i + 1) / max(t_fwd_total, 1e-6):.2f} img/s", flush=True)

    loop_s = time.time() - t_loop0
    act_geom = {s: _finalize_act_acc(act_accs[s]) for s in sites}
    probe_out = (
        {f"{ac}__by__{pc}": {s: _finalize_probe_acc(probe_accs[(ac, pc)][s], pp) for s in sites} for ac, pc in probe_pairs}
        if check_probes
        else {}
    )

    # Parity vs Ascend bf16 e006_subspace.json reference
    parity: dict = {}
    if args.ref_json is not None and args.ref_json.is_file():
        ref_data = json.loads(args.ref_json.read_text())
        ref_ag = ref_data.get("activation_geometry", {}).get("pool256_vs_f64_all", {})
        for s in sites:
            if s in ref_ag:
                got = act_geom[s]
                ref = ref_ag[s]
                parity[s] = {
                    "cos_ln_got": got["cos_ln"],
                    "cos_ln_ref_1k": ref["cos_ln"],
                    "cos_ln_diff": got["cos_ln"] - ref["cos_ln"],
                    "cos_raw_got": got["cos_raw"],
                    "cos_raw_ref_1k": ref["cos_raw"],
                    "norm_ratio_got": got["norm_ratio_mean"],
                    "norm_ratio_ref_1k": ref["norm_ratio_mean"],
                    "norm_ratio_rel_err": abs(got["norm_ratio_mean"] - ref["norm_ratio_mean"]) / ref["norm_ratio_mean"],
                    "norm_a_got": got["norm_a_mean"],
                    "norm_a_ref_1k": ref["norm_a_mean"],
                    "norm_b_got": got["norm_b_mean"],
                    "norm_b_ref_1k": ref["norm_b_mean"],
                }

    total_nan = sum(numerics[c][s]["nan"] for c in numerics for s in sites)
    total_inf = sum(numerics[c][s]["inf"] for c in numerics for s in sites)
    peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    peak_res_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
    peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KB -> GB on Linux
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
            "sites": sites,
            "mock": args.mock,
            "load_s": load_s,
            "fwd_s": t_fwd_total,
            "loop_s": loop_s,
            "walltime_s": time.time() - t_start,
            "fwd_img_per_s": n_images / max(t_fwd_total, 1e-6),
            "loop_img_per_s": n_images / max(loop_s, 1e-6),
            "peak_gpu_alloc_gb": peak_alloc_gb,
            "peak_gpu_reserved_gb": peak_res_gb,
            "peak_rss_gb": peak_rss_gb,
            "total_nan": total_nan,
            "total_inf": total_inf,
        },
        "numerics": numerics,
        "activation_geometry": act_geom,
        "parity_vs_ascend_bf16_1k": parity,
        "probes_50img": probe_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n")

    print("\n=== SUMMARY ===", flush=True)
    print(
        f"gpu={gpu_name}  torch={torch.__version__}  dtype={args.dtype}  "
        f"nan={total_nan}  inf={total_inf}  "
        f"fwd_img_s={out_obj['meta']['fwd_img_per_s']:.3f}  loop_img_s={out_obj['meta']['loop_img_per_s']:.3f}  "
        f"peak_alloc={peak_alloc_gb:.2f}GB  peak_res={peak_res_gb:.2f}GB  peak_rss={peak_rss_gb:.2f}GB",
        flush=True,
    )
    for s in sites:
        ag = act_geom[s]
        p = parity.get(s, {})
        na256 = numerics["force_256"][s]
        na64 = numerics["force_64"][s]
        mark = "*" if s in KEY_SITES else " "
        print(
            f"{mark} {s:6s}  cos_ln={ag['cos_ln']:.4f} (ref={p.get('cos_ln_ref_1k', float('nan')):.4f}, d={p.get('cos_ln_diff', float('nan')):+.4f})  "
            f"ratio={ag['norm_ratio_mean']:.3f} (ref={p.get('norm_ratio_ref_1k', float('nan')):.3f}, rel={p.get('norm_ratio_rel_err', float('nan')):.3%})  "
            f"max|h|={max(na256['max_abs'], na64['max_abs']):.1f}  nan={na256['nan']+na64['nan']} inf={na256['inf']+na64['inf']}",
            flush=True,
        )
    if check_probes:
        print("\n=== PROBE CHECK (50 imgs) ===", flush=True)
        for s in KEY_SITES:
            if s in sites:
                p256 = probe_out["force_256__by__force_256"][s]
                p64 = probe_out["force_64__by__force_64"][s]
                ptr = probe_out["force_64__by__force_256"][s]
                print(
                    f"  {s:6s}  f256(W256) r2m={p256.get('r2_mean', float('nan')):.4f} acc={p256.get('sem_acc', float('nan')):.4f} | "
                    f"f64(W64) r2m={p64.get('r2_mean', float('nan')):.4f} acc={p64.get('sem_acc', float('nan')):.4f} | "
                    f"f64(W256) r2m={ptr.get('r2_mean', float('nan')):.2f} acc={ptr.get('sem_acc', float('nan')):.4f}",
                    flush=True,
                )

    print(f"wrote {args.out}", flush=True)
    if total_nan > 0 or total_inf > 0:
        print(f"ERROR: detected NaN={total_nan}, Inf={total_inf} in fp16 activations!", file=sys.stderr, flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
