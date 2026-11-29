"""`vlviz cache`: store a few sites' activations at every image token of the three splits, with
the labels and pixel targets `vlviz run` would build, for probes that need many passes over the
same tokens (MLP, L-BFGS). One forward per image; nothing is trained here.

Files in <out>/<model name>/ (N images, T tokens of the site's stage):
  <split>_<site>.npy           float16 [N, T, d]
  <split>_<stage>_pix.npy      float16 [N, T, 3*p*p]   pixel targets (geometry.pixel_targets)
  <split>_<stage>_valid.npy    bool    [N, T]          cell inside the image (dense readout mask)
  <split>_<stage>_box.npy      int16   [N, T]          box labels, -1 = unlabelled
  <split>_<stage>_mask.npy     int16   [N, T]          mask labels (background excluded)
  <split>_<stage>_cells.npy    float32 [N, T, 4]       token cells, xyxy in the original image
  <split>_present.npy          bool    [N, C]          classes annotated in the image
  meta.json
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from vlviz.adapter import Adapter, stage_of
from vlviz.core import geometry
from vlviz.data.coco import Coco
from vlviz.data.transforms import MASK_VIEWS, canonical
from vlviz.hooks import capture


def cache(adapter: Adapter, out: str, sites: tuple[str, ...], split_seed: int = 0, limit: int | None = None, res: int = 224, data_root: str | None = None, patch: int | None = None) -> Path:
    if unknown := set(sites) - set(adapter.sites):
        raise ValueError(f"unknown sites: {sorted(unknown)}")
    dev = adapter.device
    adapter.model.requires_grad_(False)
    out = Path(out) / adapter.name
    out.mkdir(parents=True, exist_ok=True)
    taps = {s: adapter.tap(s) for s in sites}
    stages = sorted({stage_of(s) for s in sites})
    patches: dict[str, int] = {st: patch for st in stages} if patch is not None else geometry.nominal_patch_size(adapter, res)
    dims: dict[str, int] = {}
    max_abs = {s: 0.0 for s in sites}
    n_images, names = {}, None
    t_start = time.time()
    for split in ("train", "val", "test"):
        data = Coco(split, split_seed, data_root, limit, masks=True)
        names, n = data.names, len(data)
        n_images[split] = n
        files: dict[str, np.ndarray] = {}

        def put(name, i, x, dtype):
            if name not in files:
                files[name] = np.lib.format.open_memmap(out / f"{split}_{name}.npy", mode="w+", dtype=dtype, shape=(n, *x.shape))
            if files[name].shape[1:] != x.shape:
                raise ValueError(f"{name}: token count or width changed between images ({files[name].shape[1:]} vs {tuple(x.shape)})")
            files[name][i] = x.cpu().numpy().astype(dtype, copy=False)

        present = np.zeros((n, len(names)), dtype=bool)
        t0 = time.time()
        for i in range(n):
            sample = data[i]
            enc = adapter.encode(sample.image)
            target = canonical(sample.image, res).to(dev)
            classes = sample.classes.to(dev)
            present[i, sample.classes.numpy()] = True
            with torch.no_grad(), capture(taps) as acts:
                adapter.forward(enc)
            for st in stages:
                stage = enc.stages[st]
                if stage.boxes is None:
                    raise ValueError(f"stage {st!r} has no token boxes: only spatial stages can be cached")
                cells = stage.boxes.to(dev).float()
                p = patches.setdefault(st, geometry.patch_size(cells, res))
                pix, valid = geometry.pixel_targets(target, cells, p)
                crowd = None if sample.crowd is None else MASK_VIEWS["none"](sample.crowd).to(dev)
                put(f"{st}_pix", i, pix.half(), np.float16)
                put(f"{st}_valid", i, valid, bool)
                put(f"{st}_box", i, geometry.box_labels(cells, sample.boxes.to(dev), classes)[0], np.int16)
                put(f"{st}_mask", i, geometry.mask_labels(cells, MASK_VIEWS["none"](sample.masks).to(dev), classes, None, crowd)[0], np.int16)
                put(f"{st}_cells", i, cells, np.float32)
            for s in sites:
                h = acts[s].flatten(0, -2)[enc.stages[stage_of(s)].pos.to(dev)].float()
                dims[s] = h.shape[-1]
                max_abs[s] = max(max_abs[s], float(h.abs().max()))
                put(s, i, h.half(), np.float16)
            if (i + 1) % 100 == 0 or i + 1 == n:
                rate = (i + 1) / (time.time() - t0)
                print(f"[cache {split}] {i + 1}/{n}  {rate:.2f} img/s  eta {(n - i - 1) / rate / 60:.1f} min", flush=True)
        for f in files.values():
            f.flush()
        np.save(out / f"{split}_present.npy", present)
    if (over := {s: v for s, v in max_abs.items() if v > 65504}):
        raise ValueError(f"activations beyond the float16 range: {over}")
    meta = {
        "model": adapter.name, "sites": list(sites), "site_dims": dims, "stage": {s: stage_of(s) for s in sites},
        "patch": patches, "res": res, "split_seed": split_seed, "limit": limit, "n_images": n_images, "classes": names,
        "max_abs": max_abs, "walltime_s": round(time.time() - t_start, 1),
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out} in {meta['walltime_s']} s")
    return out
