"""Canonical target image and the flip / rot180 position-control views."""

import torch
from PIL import Image
from torch import Tensor


def canonical(img: Image.Image, res: int) -> Tensor:
    """Squash-resize to res x res; returns [3, res, res] float in [0, 1]."""
    img = img.convert("RGB").resize((res, res), Image.Resampling.BICUBIC, reducing_gap=3.0)
    x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(res, res, 3)
    return x.permute(2, 0, 1).float() / 255


def _none(img, boxes):
    return img, boxes


def _hflip(img, boxes):
    x0, y0, x1, y1 = boxes.unbind(-1)
    return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT), torch.stack([1 - x1, y0, 1 - x0, y1], -1)


def _rot180(img, boxes):
    x0, y0, x1, y1 = boxes.unbind(-1)
    return img.transpose(Image.Transpose.ROTATE_180), torch.stack([1 - x1, 1 - y1, 1 - x0, 1 - y0], -1)


# name -> fn(image, normalized xyxy boxes [M,4]) -> (image, boxes)
VIEWS = {"none": _none, "hflip": _hflip, "rot180": _rot180}

# name -> fn(masks [..., H, W]) -> masks under the same view (mask labels)
MASK_VIEWS = {"none": lambda m: m, "hflip": lambda m: m.flip(-1), "rot180": lambda m: m.flip(-1, -2)}
