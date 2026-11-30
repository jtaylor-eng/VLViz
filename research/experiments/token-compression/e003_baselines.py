"""e003: exact CPU label-only and pixel-only oracle baselines on COCO val2017 test split
(split_seed=0) for InternVL3.5-8B-Flash tiling geometries (vit 32x32, force_256 16x16,
force_64 8x8, and optional router route_log.jsonl), using VLViz's own geometry and labelling code.

Usage:
  VLVIZ_DATA=<datasets dir> uv run python e003_baselines.py out.json [--patch 14] [--route-log path.jsonl]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from vlviz.core import geometry
from vlviz.core.semantic import confusion, macro_f1
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical

C = 80
RES = 224


def dynamic_regions(
    w: int, h: int, min_num: int = 2, max_num: int = 4, image_size: int = 448, use_thumbnail: bool = True
) -> tuple[list[tuple[float, float, float, float]], bool]:
    """Exact replica of models/internvl35_flash/adapter.py dynamic_preprocess_with_regions."""
    aspect_ratio = w / h
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    best_diff, best_ratio, area = float("inf"), (1, 1), w * h
    for ratio in target_ratios:
        diff = abs(aspect_ratio - ratio[0] / ratio[1])
        if diff < best_diff:
            best_diff, best_ratio = diff, ratio
        elif diff == best_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    cols, rows = best_ratio
    blocks = cols * rows
    regions = [(i % cols / cols, i // cols / rows, (i % cols + 1) / cols, (i // cols + 1) / rows) for i in range(blocks)]
    has_thumb = use_thumbnail and blocks != 1
    if has_thumb:
        regions.append((0.0, 0.0, 1.0, 1.0))
    return regions, has_thumb


def _new_acc():
    return {
        "tokens": 0,
        "labelled": 0,
        "conf": torch.zeros(C, C, dtype=torch.long),
        "within_n": 0,
        "within_chance": 0.0,
        "within_major": 0,
        "images": 0,
        "images_multi": 0,
        "ysum": None,
        "sq": 0.0,
        "sse_detail": 0.0,
        "n_pix_tok": 0,
    }


def _update_acc(acc: dict, labels: torch.Tensor, pix: torch.Tensor, valid: torch.Tensor) -> None:
    acc["tokens"] += len(labels)
    y = labels[labels >= 0]
    acc["labelled"] += len(y)
    if len(y):
        present, n = torch.unique(y, return_counts=True)
        major = present[n.argmax()]
        acc["conf"] += confusion(major.expand_as(y), y, C)
        acc["images"] += 1
        if len(present) >= 2:
            acc["images_multi"] += 1
            acc["within_n"] += len(y)
            acc["within_chance"] += len(y) / len(present)
            acc["within_major"] += int((y == major).sum())
    pv = pix[valid].double()
    if len(pv):
        acc["ysum"] = pv.sum(0) if acc["ysum"] is None else acc["ysum"] + pv.sum(0)
        acc["sq"] += float((pv**2).sum())
        v3 = pv.view(len(pv), 3, -1)
        acc["sse_detail"] += float(((v3 - v3.mean(-1, keepdim=True)) ** 2).sum())
        acc["n_pix_tok"] += len(pv)


def _finalize(acc: dict, patch_px: int, n_images: int, n_tiles: int) -> dict:
    sst = acc["sq"] - float((acc["ysum"] ** 2).sum()) / acc["n_pix_tok"]
    return {
        "images": n_images,
        "tiles": n_tiles,
        "tokens": acc["tokens"],
        "labelled_tokens": acc["labelled"],
        "frac_mask_labelled": acc["labelled"] / acc["tokens"],
        "patch_px_at_224": patch_px,
        "var_mean_frac": 1.0 - acc["sse_detail"] / sst,
        "oracle_acc": float(acc["conf"].diag().sum() / acc["conf"].sum()),
        "oracle_macro_f1": macro_f1(acc["conf"]),
        "within_chance": acc["within_chance"] / acc["within_n"],
        "within_major": acc["within_major"] / acc["within_n"],
        "frac_multiclass_tokens": acc["within_n"] / int(acc["conf"].sum()),
        "images_labelled": acc["images"],
        "images_multiclass": acc["images_multi"],
    }


def eval_geometry(data: Coco, name: str, grid_fn, patch_px: int) -> dict:
    accs = {"all": _new_acc(), "crop": _new_acc(), "thumb": _new_acc()}
    n_tiles = {"all": 0, "crop": 0, "thumb": 0}
    for i in range(len(data)):
        s = data[i]
        w, h = s.image.size
        regions, has_thumb = dynamic_regions(w, h)
        grids = grid_fn(i, w, h, regions, has_thumb)
        assert len(grids) == len(regions)
        cell_chunks, is_thumb_chunks = [], []
        for idx, (r, g) in enumerate(zip(regions, grids)):
            c = geometry.grid_boxes(g, g, r).float()
            cell_chunks.append(c)
            is_thumb = has_thumb and idx == len(regions) - 1
            is_thumb_chunks.append(torch.full((len(c),), is_thumb, dtype=torch.bool))
            n_tiles["all"] += 1
            n_tiles["thumb" if is_thumb else "crop"] += 1
        cells = torch.cat(cell_chunks, dim=0)
        is_thumb_mask = torch.cat(is_thumb_chunks, dim=0)
        labels, _ = geometry.mask_labels(cells, s.masks, s.classes)
        pix, valid = geometry.pixel_targets(canonical(s.image, RES), cells, patch_px)
        _update_acc(accs["all"], labels, pix, valid)
        _update_acc(accs["crop"], labels[~is_thumb_mask], pix[~is_thumb_mask], valid[~is_thumb_mask])
        if is_thumb_mask.any():
            _update_acc(accs["thumb"], labels[is_thumb_mask], pix[is_thumb_mask], valid[is_thumb_mask])
    return {k: _finalize(accs[k], patch_px, len(data), n_tiles[k]) for k in ("all", "crop", "thumb")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patch", type=int, default=14)
    ap.add_argument("--route-log", type=Path, default=None)
    args = ap.parse_args()

    data = Coco("test", args.seed, masks=True)
    specs = [
        ("vit_32x32_p14", lambda i, w, h, r, t: [32] * len(r), args.patch),
        ("force_256_p14", lambda i, w, h, r, t: [16] * len(r), args.patch),
        ("force_64_p14", lambda i, w, h, r, t: [8] * len(r), args.patch),
        ("force_256_p7", lambda i, w, h, r, t: [16] * len(r), 7),
    ]
    if args.route_log is not None:
        lines = [json.loads(line) for line in args.route_log.read_text().splitlines() if line.strip()]
        test_recs = lines[-len(data) :]
        assert len(test_recs) == len(data), f"route_log too short: {len(lines)} < {len(data)}"
        for i, rec in enumerate(test_recs):
            assert list(data[i].image.size) == rec["size"], f"size mismatch at test[{i}]"

        def router_grids(i, w, h, r, t):
            flags = test_recs[i]["compress_flags"]
            assert len(flags) == len(r)
            return [8 if f else 16 for f in flags]

        specs.append(("router_p14", router_grids, args.patch))

    out = {}
    for name, fn, p in specs:
        res = eval_geometry(data, name, fn, p)
        out[name] = res
        a = res["all"]
        print(
            f"{name:16s} tokens={a['tokens']:7d} lbl={a['labelled_tokens']:6d} ({100*a['frac_mask_labelled']:.1f}%) "
            f"vmf={a['var_mean_frac']:.4f} of1={a['oracle_macro_f1']:.4f} wmaj={a['within_major']:.4f} wch={a['within_chance']:.4f}",
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
