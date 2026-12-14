#!/usr/bin/env python3
"""Extract interactive Image Token & Dense Reconstruction Microscope assets for one VLViz model.

For a curated gallery of images (both held-out COCO val2017 test images with GT masks and
external classic CV images), runs ONE forward pass per image capturing all sites in
manifest["sites"] (both encoder stages like vit/vq and all 9 LLM sites) and writes:
  1. Per-site 224x224 WebP dense ridge reconstructions:
       <out_dir>/recon/<model_id>/<img_key>/<site>.webp
  2. One compact gzip-compressed JSON bundle per (model_id, img_key):
       <out_dir>/bundles/<model_id>/<img_key>.json.gz
     containing:
       - exact per-stage token cell boxes [N, 4] (stored once per stage)
       - ground-truth COCO mask labels [N] (-1 if unlabelled / external)
       - per-site dense metrics (r2, r2_mean, r2_detail) + recon webp relative path
       - per-site semantic probe: p_true [N] + top-5 (class_id, prob_milli) per token
       - per-LLM-site logit lens & text lens: p_true [N] + top-5 (local_vocab_id, prob_milli)
       - local deduplicated vocab string table (keeps files ~60-130 KB gzipped)
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from PIL import Image

from vlviz.adapter import stage_of
from vlviz.core import geometry, tuned_lens
from vlviz.core.dense import Ridge
from vlviz.core.semantic import key as site_key
from vlviz.core.semantic import load_semantic
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture


def _load_factory(spec: str):
    path_str, fn_name = spec.rsplit(":", 1)
    p = Path(path_str).resolve()
    mod_name = f"_vlviz_adapter_{abs(hash(str(p)))}"
    sp = importlib.util.spec_from_file_location(mod_name, p)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[mod_name] = mod
    sp.loader.exec_module(mod)
    return getattr(mod, fn_name)


def _parse_arg(val: str):
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.lower() == "none":
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _quant_p(val: float) -> int:
    if val != val:  # NaN
        return -1
    return max(0, min(1000, int(round(val * 1000.0))))


def _dense_image_metrics(pred: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor) -> dict[str, float]:
    """Per-image R2, R2_mean, and R2_detail against the image's own valid cells."""
    if not valid.any():
        return {"r2": 0.0, "r2_mean": 0.0, "r2_detail": 0.0}
    p = truth[valid].double()
    e = (pred[valid] - truth[valid]).double()
    n, d_pix = p.shape
    pp = d_pix // 3
    mu = p.mean(0, keepdim=True)
    sst = float(((p - mu) ** 2).sum().item())
    sse = float((e ** 2).sum().item())

    p_cell = p.view(n, 3, pp).mean(-1)
    e_cell = e.view(n, 3, pp).mean(-1)
    mu_cell = p_cell.mean(0, keepdim=True)
    sst_m = pp * float(((p_cell - mu_cell) ** 2).sum().item())
    sse_m = pp * float((e_cell ** 2).sum().item())
    sst_d = sst - sst_m
    sse_d = sse - sse_m

    r2 = 0.0 if sst <= 1e-12 else 1.0 - sse / sst
    r2_m = 0.0 if sst_m <= 1e-12 else 1.0 - sse_m / sst_m
    r2_d = 0.0 if sst_d <= 1e-9 * max(sst, 1e-12) else 1.0 - sse_d / sst_d
    return {"r2": round(r2, 4), "r2_mean": round(r2_m, 4), "r2_detail": round(r2_d, 4)}


def _save_tensor_webp(tensor_chw: torch.Tensor, path: Path, quality: int = 84) -> None:
    arr = (tensor_chw.clamp(0.0, 1.0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="WEBP", quality=quality, method=4)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract interactive tokenmap + recon data for microscope site.")
    ap.add_argument("--model-id", required=True, help="Atlas model ID (e.g. llava15_7b)")
    ap.add_argument("--adapter", required=True, help="path/to/adapter.py:make")
    ap.add_argument("--arg", action="append", default=[], metavar="K=V")
    ap.add_argument("--run", required=True, type=Path, help="Existing v2 run directory with probes.pt & manifest.json")
    ap.add_argument("--gallery", required=True, type=Path, help="gallery.json listing images to extract")
    ap.add_argument("--out-dir", required=True, type=Path, help="Root output directory for bundles/ and recon/")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    manifest = json.loads((args.run / "manifest.json").read_text())
    cfg = manifest["config"]
    condition = cfg.get("condition", "baseline")
    split_seed = int(cfg.get("split_seed", 0))
    res = int(cfg.get("res", 224))
    patches = manifest.get("patch", {})
    sites = list(manifest["sites"])

    gallery = json.loads(args.gallery.read_text())

    kwargs = {}
    for kv in args.arg:
        k, v = kv.split("=", 1)
        kwargs[k] = _parse_arg(v)

    adapter = _load_factory(args.adapter)(**kwargs)
    dev = adapter.device
    adapter.model.requires_grad_(False)

    # Order sites by stage order in adapter.sites
    stage_order = list(dict.fromkeys(stage_of(s) for s in adapter.sites if s in sites))
    sites_by_stage = {st: [s for s in adapter.sites if stage_of(s) == st and s in sites] for st in stage_order}
    depth_map = {}
    for st in stage_order:
        peers = [s for s in adapter.sites if stage_of(s) == st]
        for s in sites_by_stage[st]:
            depth_map[s] = round(peers.index(s) / max(len(peers) - 1, 1), 6)

    taps = {s: adapter.tap(s) for st in stage_order for s in sites_by_stage[st]}
    ds = Coco("test", split_seed, args.data_root, masks=True)
    names = list(ds.names)
    n_classes = len(names)
    coco_idx_by_id = {img_id: i for i, img_id in enumerate(ds.ids)}

    # Load probes.pt
    state = torch.load(args.run / "probes.pt", map_location=dev, weights_only=False)
    dims = manifest["site_dims"]
    sem = load_semantic(state["semantic"], dims, n_classes, dev) if state.get("semantic") else None
    ridge_W = {s: state["ridge"][s].to(dev).float() for s in sites if s in state.get("ridge", {})}

    lens_sites = [s for s in adapter.lens_sites if s in sites]
    final_site = adapter.lens_sites[-1] if lens_sites else None
    lenses = {}
    if lens_sites:
        lenses["logit"] = tuned_lens.TunedLens({}).to(dev)
        lens_dims = {s: dims[s] for s in lens_sites if s != final_site}
        if state.get("lens_text") is not None:
            want = {site_key(s) for s in lens_dims}
            filtered = {k: v for k, v in state["lens_text"].items() if k.split(".")[1] in want}
            have = {k.split(".")[1] for k in filtered}
            lt = tuned_lens.TunedLens({s: d for s, d in lens_dims.items() if site_key(s) in have}, cfg.get("lens_rank")).to(dev)
            lt.load_state_dict(filtered)
            lenses["text"] = lt

    vocab = adapter.vocab()

    with adapter.conditions.get(condition, nullcontext)():
        # Peek vocab size once
        sample0 = ds[0]
        enc0 = adapter.encode(sample0.image)
        with torch.no_grad(), capture({final_site: taps[final_site]}) as a0:
            adapter.forward(enc0)
        h0 = a0[final_site].flatten(0, -2)[enc0.stages[stage_of(final_site)].pos[:1].to(dev)]
        vocab_size = adapter.unembed(h0).shape[-1]
        name_mask, syn_mask = tuned_lens.class_vocab_masks(vocab, names, ds.synonyms, vocab_size, dev)
        verbal_cls = (name_mask | syn_mask).any(1)

        with torch.no_grad():
            for item in gallery["images"]:
                img_key = item["id"]
                if item["source"] == "coco_test":
                    coco_id = int(item["coco_id"])
                    sample = ds[coco_idx_by_id[coco_id]]
                    pil_img = sample.image.convert("RGB")
                    has_gt = True
                else:
                    ext_path = Path(args.gallery.parent) / item["file"]
                    pil_img = Image.open(ext_path).convert("RGB")
                    sample = None
                    has_gt = False

                w_img, h_img = pil_img.size
                target_canon = canonical(pil_img, res).to(dev)
                enc = adapter.encode(pil_img)

                with capture(taps) as acts:
                    adapter.forward(enc)

                # Local deduplicated vocab table for this (model, image) bundle
                local_vocab: list[str] = []
                local_vocab_idx: dict[int, int] = {}

                def intern_tok(vid: int) -> int:
                    if vid not in local_vocab_idx:
                        local_vocab_idx[vid] = len(local_vocab)
                        raw_str = vocab[vid] if 0 <= vid < len(vocab) else f"<{vid}>"
                        # Clean leading sentencepiece/BPE space markers for readable UI display
                        cleaned = raw_str.replace("▁", " ").replace("Ġ", " ").strip()
                        local_vocab.append(cleaned if cleaned else repr(raw_str)[1:-1])
                    return local_vocab_idx[vid]

                stages_payload = {}
                for st_name in stage_order:
                    st = enc.stages[st_name]
                    pos = st.pos.to(dev)
                    cells = st.boxes.to(dev).float()  # [N, 4] xyxy in original image coords
                    n_tok = int(pos.numel())

                    if has_gt:
                        crowd = None if sample.crowd is None else sample.crowd.to(dev)
                        labels_t, _ = geometry.mask_labels(cells, sample.masks.to(dev), sample.classes.to(dev), None, crowd)
                    else:
                        labels_t = torch.full((n_tok,), -1, dtype=torch.long, device=dev)
                    labels_list = labels_t.cpu().tolist()

                    p_stage = int(patches[st_name]) if st_name in patches else None
                    truth_pix, valid_pix = (
                        geometry.pixel_targets(target_canon, cells, p_stage) if p_stage is not None else (None, None)
                    )

                    # Store boxes rounded to 4 decimals (only once per stage!)
                    boxes_list = [[round(v, 4) for v in row] for row in cells.cpu().tolist()]

                    sites_payload = {}
                    for site in sites_by_stage[st_name]:
                        h = acts[site].flatten(0, -2)[pos]
                        site_rec: dict = {"depth": depth_map[site]}

                        # 1) Dense reconstruction WebP + per-image R2 metrics
                        if site in ridge_W and p_stage is not None:
                            pred_pix = Ridge._bias(h, torch.float32) @ ridge_W[site]
                            d_metrics = _dense_image_metrics(pred_pix, truth_pix, valid_pix)
                            canvas = geometry.paste_patches(
                                pred_pix.clamp(0.0, 1.0).view(-1, 3, p_stage, p_stage), cells, res
                            )
                            rel_webp = f"recon/{args.model_id}/{img_key}/{site}.webp"
                            _save_tensor_webp(canvas, args.out_dir / rel_webp, quality=84)
                            site_rec["dense"] = {**d_metrics, "webp": rel_webp}

                        # 2) Semantic probe top-5 + p_true
                        if sem is not None:
                            try:
                                logits = sem.logits(site, h)
                            except KeyError:
                                logits = None
                            if logits is not None:
                                probs = logits.softmax(-1)
                                top_p, top_i = probs.topk(args.topk, dim=-1)
                                if has_gt:
                                    p_tr = probs.gather(1, labels_t.clamp(min=0)[:, None]).squeeze(1)
                                    p_true_list = [
                                        _quant_p(float(pv)) if y >= 0 else -1
                                        for pv, y in zip(p_tr.cpu().tolist(), labels_list)
                                    ]
                                else:
                                    p_true_list = [-1] * n_tok
                                sem_top = [
                                    [x for pair in zip(ids, [_quant_p(p) for p in ps]) for x in pair]
                                    for ids, ps in zip(top_i.cpu().tolist(), top_p.cpu().tolist())
                                ]
                                site_rec["sem"] = {"pt": p_true_list, "top": sem_top}

                        # 3) Verbalization (Logit & Text lens top-5 + p_true)
                        if site in lens_sites:
                            for lname, lmod in lenses.items():
                                logp = lmod.logp(site, h, adapter.unembed)
                                top_lp, top_vi = logp.topk(args.topk, dim=-1)
                                top_p = top_lp.exp()
                                if has_gt:
                                    eff = tuned_lens.effective_mask(top_vi, name_mask, syn_mask)
                                    p_tr = (logp.exp() * eff[labels_t.clamp(min=0)]).sum(-1)
                                    v_ok = verbal_cls[labels_t.clamp(min=0)].cpu().tolist()
                                    p_true_list = [
                                        _quant_p(float(pv)) if (y >= 0 and ok) else -1
                                        for pv, y, ok in zip(p_tr.cpu().tolist(), labels_list, v_ok)
                                    ]
                                else:
                                    p_true_list = [-1] * n_tok

                                lens_top = [
                                    [x for pair in zip([intern_tok(v) for v in vids], [_quant_p(p) for p in ps]) for x in pair]
                                    for vids, ps in zip(top_vi.cpu().tolist(), top_p.cpu().tolist())
                                ]
                                site_rec[f"lens_{lname}"] = {"pt": p_true_list, "top": lens_top}

                        sites_payload[site] = site_rec

                    stages_payload[st_name] = {
                        "sites": sites_by_stage[st_name],
                        "n_tokens": n_tok,
                        "boxes": boxes_list,
                        "labels": labels_list,
                        "data": sites_payload,
                    }

                bundle = {
                    "model_id": args.model_id,
                    "img_id": img_key,
                    "width": w_img,
                    "height": h_img,
                    "has_gt": has_gt,
                    "topk": args.topk,
                    "classes": names,
                    "vocab": local_vocab,
                    "stage_order": stage_order,
                    "stages": stages_payload,
                }
                bundle_path = args.out_dir / "bundles" / args.model_id / f"{img_key}.json.gz"
                bundle_path.parent.mkdir(parents=True, exist_ok=True)
                raw_bytes = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
                with gzip.open(bundle_path, "wb", compresslevel=6) as gz:
                    gz.write(raw_bytes)

    elapsed = round(time.time() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None
    print(f"DONE microscope {args.model_id} ({len(gallery['images'])} images) in {elapsed}s (peak {peak_gb} GB)", flush=True)


if __name__ == "__main__":
    main()
