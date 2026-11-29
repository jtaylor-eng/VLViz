"""COCO val2017 with a fixed seeded 3k/1k/1k split shared by every experiment."""

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import Tensor

SIZES = {"train": 3000, "val": 1000, "test": 1000}

# Synonym fallback for the verbalizability readout: used only when the class name itself is
# decoded nowhere in the image. Hand-written; the VisLens paper does not publish its table.
SYNONYMS = {
    "person": ["man", "woman", "people", "boy", "girl", "child", "player"],
    "bicycle": ["bike"],
    "car": ["vehicle", "taxi"],
    "motorcycle": ["motorbike", "bike"],
    "airplane": ["plane", "aircraft", "jet"],
    "boat": ["ship"],
    "traffic light": ["light", "signal"],
    "fire hydrant": ["hydrant"],
    "stop sign": ["sign", "stop"],
    "parking meter": ["meter"],
    "couch": ["sofa"],
    "potted plant": ["plant"],
    "dining table": ["table"],
    "tv": ["television", "monitor", "screen"],
    "laptop": ["computer"],
    "cell phone": ["phone"],
    "remote": ["controller"],
    "sports ball": ["ball"],
    "baseball bat": ["bat"],
    "baseball glove": ["glove"],
    "tennis racket": ["racket"],
    "wine glass": ["glass"],
    "hot dog": ["hotdog", "sausage"],
    "donut": ["doughnut"],
    "teddy bear": ["teddy", "bear"],
    "hair drier": ["dryer", "hairdryer"],
    "handbag": ["bag", "purse"],
    "suitcase": ["luggage"],
    "refrigerator": ["fridge"],
    "skis": ["ski"],
    "scissors": ["scissor"],
}


def default_root() -> Path:
    """$VLVIZ_DATA/COCO2017VAL, else <repo>/datasets/COCO2017VAL (editable install)."""
    env = os.environ.get("VLVIZ_DATA")
    return (Path(env) if env else Path(__file__).parents[3] / "datasets") / "COCO2017VAL"


@dataclass
class Sample:
    image_id: int
    image: Image.Image  # RGB
    boxes: Tensor  # [M, 4] xyxy normalized to the image
    classes: Tensor  # [M] long, index into Coco.names
    masks: Tensor | None = None  # [M, H, W] uint8 instance masks (Coco(masks=True)), same order as boxes
    crowd: Tensor | None = None  # [H, W] uint8 union of the image's crowd regions (never labelled)


def rasterize(segmentation, w: int, h: int) -> Tensor:
    """[H, W] uint8 mask of one COCO segmentation: polygons, or the uncompressed RLE of crowd regions."""
    if isinstance(segmentation, dict):
        counts = segmentation["counts"]
        if not isinstance(counts, list):
            raise NotImplementedError("compressed RLE masks are not supported")
        runs = torch.tensor(counts)
        bits = torch.repeat_interleave(torch.arange(len(runs)) % 2, runs).to(torch.uint8)
        return bits.view(w, h).T.contiguous()  # RLE is column-major
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in segmentation:
        if len(poly) >= 6:
            draw.polygon(poly, fill=1)
    return torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8).view(h, w)


class Coco:
    """Expects <root>/val2017/*.jpg and <root>/annotations/instances_val2017.json."""

    def __init__(self, split: str, seed: int = 0, root: str | Path | None = None, limit: int | None = None, masks: bool = False):
        self.masks = masks
        self.root = Path(root) if root else default_root()
        coco = json.loads((self.root / "annotations" / "instances_val2017.json").read_text())
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        self.names = [c["name"] for c in cats]
        self.synonyms = [SYNONYMS.get(n, []) for n in self.names]
        cat_idx = {c["id"]: i for i, c in enumerate(cats)}

        self.images = {im["id"]: im for im in coco["images"]}
        ids = sorted(self.images)
        random.Random(seed).shuffle(ids)
        start = 0
        for name, size in SIZES.items():
            if name == split:
                break
            start += size
        else:
            raise ValueError(f"split must be one of {list(SIZES)}, got {split!r}")
        self.ids = ids[start : start + SIZES[split]][:limit]

        keep = set(self.ids)
        self.anns: dict[int, list] = {i: [] for i in self.ids}
        self.segs: dict[int, list] = {i: [] for i in self.ids}  # parallel to anns (masks=True)
        self.crowds: dict[int, list] = {i: [] for i in self.ids}
        for a in coco["annotations"]:
            if a["image_id"] in keep and not a.get("iscrowd") and a["bbox"][2] > 1 and a["bbox"][3] > 1:
                self.anns[a["image_id"]].append((a["bbox"], cat_idx[a["category_id"]]))
                if masks:
                    self.segs[a["image_id"]].append(a["segmentation"])
            elif masks and a["image_id"] in keep and a.get("iscrowd"):
                self.crowds[a["image_id"]].append(a["segmentation"])

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> Sample:
        image_id = self.ids[i]
        meta = self.images[image_id]
        image = Image.open(self.root / "val2017" / meta["file_name"]).convert("RGB")
        w, h = meta["width"], meta["height"]
        anns = self.anns[image_id]
        boxes = torch.tensor([[x / w, y / h, (x + bw) / w, (y + bh) / h] for (x, y, bw, bh), _ in anns]).reshape(-1, 4)
        classes = torch.tensor([c for _, c in anns], dtype=torch.long)
        if not self.masks:
            return Sample(image_id, image, boxes, classes)
        masks = torch.stack([rasterize(seg, w, h) for seg in self.segs[image_id]]) if anns else torch.zeros(0, h, w, dtype=torch.uint8)
        crowd = None
        if self.crowds[image_id]:
            crowd = torch.stack([rasterize(seg, w, h) for seg in self.crowds[image_id]]).amax(0)
        return Sample(image_id, image, boxes, classes, masks, crowd)
