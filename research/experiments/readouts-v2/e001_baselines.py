"""e001: label-only and pixel-only baselines on the frozen test split (split seed 0), per
token geometry, with the package's own labelling code. CPU only.
usage: VLVIZ_DATA=<datasets dir> PYTHONPATH=src python e001_baselines.py out.json
Geometries reproduce each adapter's Stage.boxes arithmetic (models/prismatic/adapter.py
`letterbox`, models/llava15/adapter.py `encode`) without loading a model."""
import json
import sys

import torch

from vlviz.core import geometry
from vlviz.core.semantic import confusion, macro_f1
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical


def letterbox_region(w, h, size):
    m = max(w, h)
    px, py = int((m - w) / 2), int((m - h) / 2)
    pw, ph = w + 2 * px, h + 2 * py
    rw, rh = (size, int(size * ph / pw)) if pw <= ph else (int(size * pw / ph), size)  # torchvision resize(int)
    left, top = int(round((rw - size) / 2.0)), int(round((rh - size) / 2.0))
    sx, sy = rw / pw, rh / ph
    return ((left / sx - px) / w, (top / sy - py) / h, ((left + size) / sx - px) / w, ((top + size) / sy - py) / h)


def crop_region(w, h, size):
    fx, fy = min(1.0, h / w), min(1.0, w / h)
    return (0.5 - fx / 2, 0.5 - fy / 2, 0.5 + fx / 2, 0.5 + fy / 2)


GEOMETRIES = {  # name: (region fn, model size, grid), and the models that use it
    "prismatic_224_16x16 (clip, siglip, dinov2)": (letterbox_region, 224, 16),
    "prismatic_224_14x14 (in1k)": (letterbox_region, 224, 14),
    "prismatic_336_24x24 (one_stage, full_ft_one_stage)": (letterbox_region, 336, 24),
    "llava15_336_24x24": (crop_region, 336, 24),
}
C, RES = 80, 224
data = Coco("test", 0, masks=True)
out = {}
for gname, (region, size, grid) in GEOMETRIES.items():
    acc = {k: 0.0 for k in ("tokens", "box", "mask", "box_centre_on_own_mask", "box_centre_on_class_mask", "both", "agree", "sse_detail", "sq", "n_pix_tok")}
    lab = {kind: {"conf": torch.zeros(C, C, dtype=torch.long), "within_n": 0, "within_chance": 0.0, "within_major": 0, "images": 0, "images_multi": 0} for kind in ("box", "mask")}
    ysum, p = None, None
    for i in range(len(data)):
        s = data[i]
        w, h = s.image.size
        cells = geometry.grid_boxes(grid, grid, region(w, h, size)).float()
        box, inst = geometry.box_labels(cells, s.boxes, s.classes)
        mask, _ = geometry.mask_labels(cells, s.masks, s.classes)
        acc["tokens"] += len(cells)
        acc["box"] += int((box >= 0).sum())
        acc["mask"] += int((mask >= 0).sum())
        both = (box >= 0) & (mask >= 0)
        acc["both"] += int(both.sum())
        acc["agree"] += int((box[both] == mask[both]).sum())
        if len(s.classes):
            centre = geometry.cell_samples(s.masks, cells, 1)[0][..., 0] > 0  # [M, N]: cell centre on each mask
            m = box >= 0
            own = centre[inst.clamp(min=0), torch.arange(len(cells))]
            same = (centre & (s.classes[:, None] == box[None])).any(0)
            acc["box_centre_on_own_mask"] += int(own[m].sum())
            acc["box_centre_on_class_mask"] += int(same[m].sum())
        for kind, y in (("box", box), ("mask", mask)):
            y = y[y >= 0]
            if not len(y):
                continue
            L = lab[kind]
            present, n = torch.unique(y, return_counts=True)
            major = present[n.argmax()]
            L["conf"] += confusion(major.expand_as(y), y, C)
            L["images"] += 1
            if len(present) >= 2:
                L["images_multi"] += 1
                L["within_n"] += len(y)
                L["within_chance"] += len(y) / len(present)
                L["within_major"] += int((y == major).sum())
        p = p or geometry.patch_size(cells, RES)
        pix, valid = geometry.pixel_targets(canonical(s.image, RES), cells, p)
        pix = pix[valid].double()
        ysum = pix.sum(0) if ysum is None else ysum + pix.sum(0)
        acc["sq"] += float((pix**2).sum())
        acc["sse_detail"] += float(((pix.view(len(pix), 3, -1) - pix.view(len(pix), 3, -1).mean(-1, keepdim=True)) ** 2).sum())
        acc["n_pix_tok"] += len(pix)
    sst = acc["sq"] - float((ysum**2).sum()) / acc["n_pix_tok"]
    r = {
        "grid": grid, "patch_px_at_224": p, "images": len(data),
        "frac_tokens_box_labelled": acc["box"] / acc["tokens"],
        "frac_tokens_mask_labelled": acc["mask"] / acc["tokens"],
        "box_tokens_centre_on_own_instance_mask": acc["box_centre_on_own_mask"] / acc["box"],
        "box_tokens_centre_on_any_mask_of_class": acc["box_centre_on_class_mask"] / acc["box"],
        "box_tokens_with_a_mask_label": acc["both"] / acc["box"],
        "box_mask_agreement_where_both": acc["agree"] / acc["both"],
        "patch_mean_oracle_r2": 1 - acc["sse_detail"] / sst,
    }  # fmt: skip
    for kind, L in lab.items():
        r[f"{kind}_oracle_acc"] = float(L["conf"].diag().sum() / L["conf"].sum())
        r[f"{kind}_oracle_macro_f1"] = macro_f1(L["conf"])
        r[f"{kind}_within_chance"] = L["within_chance"] / L["within_n"]
        r[f"{kind}_within_major"] = L["within_major"] / L["within_n"]
        r[f"{kind}_frac_labelled_tokens_in_multiclass_images"] = L["within_n"] / int(L["conf"].sum())
        r[f"{kind}_images_labelled"], r[f"{kind}_images_multiclass"] = L["images"], L["images_multi"]
    out[gname] = r
    print(gname, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
