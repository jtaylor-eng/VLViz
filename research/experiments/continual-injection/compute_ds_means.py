"""Compute train-split DeepStack per-injection mean vectors (`ds.0..ds.{K-1}`) for mean-ablation.

Writes:
  <out>/ds_means.pt   dict {"ds.0": float32[d], ...} loadable with torch.load(..., weights_only=True)
  <out>/ds_means.json summary statistics (norms, std, ds-vs-pre norm ratio and cosine, provenance)
"""

import argparse
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from vlviz.data.coco import Coco
from vlviz.hooks import capture


def _load_factory(spec: str):
    path, _, name = spec.partition(":")
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, name or "make")


def _git_sha(repo_hint: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_hint, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


def _forward_visual_only(adapter, enc):
    """Run only the vision tower + DeepStack mergers when available, avoiding 36-layer LLM cost."""
    inner = getattr(adapter.model, "model", None)
    if (
        inner is not None
        and hasattr(inner, "get_image_features")
        and "pixel_values" in enc.inputs
        and "image_grid_thw" in enc.inputs
    ):
        inner.get_image_features(
            pixel_values=enc.inputs["pixel_values"],
            image_grid_thw=enc.inputs["image_grid_thw"],
        )
        return True
    if hasattr(adapter, "visual") and "pixel_values" in enc.inputs and "image_grid_thw" in enc.inputs:
        pv = enc.inputs["pixel_values"].to(dtype=adapter.visual.dtype)
        adapter.visual(pv, grid_thw=enc.inputs["image_grid_thw"])
        return True
    adapter.forward(enc)
    return False


@torch.no_grad()
def compute_ds_means(
    adapter,
    out_dir: str | Path,
    split_seed: int = 0,
    limit: int | None = None,
    data_root: str | None = None,
    norm_samples: int = 100,
    dataset=None,
) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    adapter.model.requires_grad_(False)

    ds_sites = [s for s in adapter.sites if s.startswith("ds.")]
    if not ds_sites:
        raise ValueError(f"{adapter.name} has no ds.* sites")
    pre_sites = [f"pre.{i}" for i in range(len(ds_sites)) if f"pre.{i}" in adapter.sites]
    post_sites = [f"llm.{i + 1}" for i in range(len(ds_sites)) if f"llm.{i + 1}" in adapter.sites]

    ds_taps = {s: adapter.tap(s) for s in ds_sites}
    full_taps = {s: adapter.tap(s) for s in (*ds_sites, *pre_sites, *post_sites)}

    data = dataset if dataset is not None else Coco("train", split_seed, data_root, limit, masks=False)
    n_images = len(data)
    if n_images == 0:
        raise ValueError("train dataset is empty")

    dev = adapter.device
    sums: dict[str, torch.Tensor] = {}
    sq_sums: dict[str, torch.Tensor] = {}
    norm_sums: dict[str, float] = {s: 0.0 for s in ds_sites}
    n_tokens: dict[str, int] = {s: 0 for s in ds_sites}

    pair_stats: dict[str, dict[str, float]] = {
        s: {"n": 0, "ds_norm": 0.0, "pre_norm": 0.0, "post_norm": 0.0, "ratio_sum": 0.0, "cos_sum": 0.0}
        for s in ds_sites
    }
    visual_vs_forward_diff: float | None = None
    used_visual_only = False

    for i in range(n_images):
        enc = adapter.encode(data[i].image)
        ds_pos = enc.stages["ds"].pos.to(dev)
        need_full = i < norm_samples and len(pre_sites) == len(ds_sites)

        if i == 0:
            with capture(full_taps) as full_acts:
                adapter.forward(enc)
            with capture(ds_taps) as vis_acts:
                used_visual_only = _forward_visual_only(adapter, enc)
            max_diff = 0.0
            for s in ds_sites:
                a = full_acts[s].flatten(0, -2)[ds_pos].float()
                b = vis_acts[s].flatten(0, -2)[ds_pos].float()
                max_diff = max(max_diff, float((a - b).abs().max()))
            visual_vs_forward_diff = max_diff
            if max_diff > 1e-4:
                raise RuntimeError(f"visual-only vs full forward mismatch on image 0: max_diff={max_diff}")
            acts = full_acts
        elif need_full:
            with capture(full_taps) as acts:
                adapter.forward(enc)
        else:
            with capture(ds_taps) as acts:
                _forward_visual_only(adapter, enc)

        for k, s in enumerate(ds_sites):
            h = acts[s].flatten(0, -2)[ds_pos].to(torch.float64)
            if s not in sums:
                d = h.shape[-1]
                sums[s] = torch.zeros(d, dtype=torch.float64, device=dev)
                sq_sums[s] = torch.zeros(d, dtype=torch.float64, device=dev)
            sums[s] += h.sum(0)
            sq_sums[s] += (h * h).sum(0)
            norm_sums[s] += float(h.norm(dim=-1).sum())
            n_tokens[s] += int(h.shape[0])

            if need_full:
                pre_pos = enc.stages["pre"].pos.to(dev)
                h_ds = acts[s].flatten(0, -2)[ds_pos].float()
                h_pre = acts[f"pre.{k}"].flatten(0, -2)[pre_pos].float()
                h_post = acts[f"llm.{k + 1}"].flatten(0, -2)[enc.stages["llm"].pos.to(dev)].float()
                dn = h_ds.norm(dim=-1)
                pn = h_pre.norm(dim=-1)
                ps = pair_stats[s]
                ps["n"] += int(h_ds.shape[0])
                ps["ds_norm"] += float(dn.sum())
                ps["pre_norm"] += float(pn.sum())
                ps["post_norm"] += float(h_post.norm(dim=-1).sum())
                ps["ratio_sum"] += float((dn / pn.clamp(min=1e-8)).sum())
                ps["cos_sum"] += float(F.cosine_similarity(h_ds, h_pre, dim=-1).sum())

        if (i + 1) % 250 == 0 or i + 1 == n_images:
            rate = (i + 1) / max(time.time() - t0, 1e-6)
            print(f"[ds_means] {i + 1}/{n_images}  {rate:.2f} img/s", flush=True)

    means = {}
    site_stats = {}
    for s in ds_sites:
        n = n_tokens[s]
        mu = sums[s] / n
        var = (sq_sums[s] / n - mu * mu).clamp(min=0.0)
        means[s] = mu.float().cpu()
        st = {
            "n_tokens": n,
            "dim": int(mu.numel()),
            "mean_l2_norm": round(float(mu.norm()), 4),
            "token_l2_norm_mean": round(norm_sums[s] / n, 4),
            "token_std_rms": round(float(var.mean().sqrt()), 4),
        }
        ps = pair_stats[s]
        if ps["n"] > 0:
            st["pre_sample_tokens"] = int(ps["n"])
            st["pre_l2_norm_mean"] = round(ps["pre_norm"] / ps["n"], 4)
            st["post_l2_norm_mean"] = round(ps["post_norm"] / ps["n"], 4)
            st["ds_to_pre_norm_ratio_mean"] = round(ps["ratio_sum"] / ps["n"], 4)
            st["cos_ds_pre_mean"] = round(ps["cos_sum"] / ps["n"], 4)
        site_stats[s] = st

    pt_path = out / "ds_means.pt"
    torch.save(means, pt_path)
    meta = {
        "model": adapter.name,
        "git_sha": _git_sha(Path(__file__).parent),
        "split": "train",
        "split_seed": split_seed,
        "limit": limit,
        "n_images": n_images,
        "norm_samples": min(norm_samples, n_images),
        "used_visual_only": used_visual_only,
        "visual_vs_forward_max_abs_diff": visual_vs_forward_diff,
        "sites": site_stats,
        "walltime_s": round(time.time() - t0, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
    }
    json_path = out / "ds_means.json"
    json_path.write_text(json.dumps(meta, indent=2))
    print(f"wrote {pt_path} and {json_path} in {meta['walltime_s']} s", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute train-split DeepStack injection means")
    ap.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    ap.add_argument("--arg", action="append", default=[], metavar="K=V")
    ap.add_argument("--out", required=True, help="output directory for ds_means.pt and ds_means.json")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--norm-samples", type=int, default=100)
    a = ap.parse_args()
    adapter = _load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg))
    compute_ds_means(adapter, a.out, a.split_seed, a.limit, a.data_root, a.norm_samples)


if __name__ == "__main__":
    main()
