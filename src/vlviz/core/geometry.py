"""Token <-> image geometry. All boxes are xyxy, normalized to the original image."""

import torch
import torch.nn.functional as F
from torch import Tensor


def grid_boxes(h: int, w: int, region: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)) -> Tensor:
    """Boxes [h*w, 4] of a regular raster-order token grid.

    region: the grid's extent in normalized image coords. (0,0,1,1) for a squashed
    resize; inside the unit square for a center crop; extending past it for pad-to-square.
    """
    x0, y0, x1, y1 = region
    xs = torch.linspace(x0, x1, w + 1)
    ys = torch.linspace(y0, y1, h + 1)
    left, top = xs[:-1].expand(h, w), ys[:-1, None].expand(h, w)
    right, bottom = xs[1:].expand(h, w), ys[1:, None].expand(h, w)
    return torch.stack([left, top, right, bottom], -1).reshape(h * w, 4)


def box_labels(cells: Tensor, boxes: Tensor, classes: Tensor) -> tuple[Tensor, Tensor]:
    """Assign each token the smallest annotation box containing its cell center.

    cells [N,4], boxes [M,4], classes [M] -> (labels [N], inst [N]); both -1 where no box.
    """
    n = cells.shape[0]
    none = torch.full((n,), -1, dtype=torch.long, device=cells.device)
    if boxes.shape[0] == 0:
        return none, none.clone()
    c = (cells[:, :2] + cells[:, 2:]) / 2
    inside = (
        (c[:, None, 0] >= boxes[None, :, 0])
        & (c[:, None, 0] <= boxes[None, :, 2])
        & (c[:, None, 1] >= boxes[None, :, 1])
        & (c[:, None, 1] <= boxes[None, :, 3])
    )
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    inst = torch.where(inside, area[None], torch.inf).argmin(1)
    hit = inside.any(1)
    inst = torch.where(hit, inst, none)
    labels = torch.where(hit, classes[inst.clamp(min=0)], none)
    return labels, inst


def cell_samples(masks: Tensor, cells: Tensor, q: int = 8) -> tuple[Tensor, Tensor]:
    """Sample every mask at a q x q lattice inside every token's cell (nearest pixel).

    masks [M,H,W] (0/1, the original image), cells [N,4] -> (samples [M, N, q*q] float,
    inside [N, q*q] bool: whether the sample point lies in the image). Points outside the
    image read 0, so padding counts as uncovered."""
    n = cells.shape[0]
    t = (torch.arange(q, device=cells.device, dtype=cells.dtype) + 0.5) / q
    xs = cells[:, 0, None] + t * (cells[:, 2] - cells[:, 0])[:, None]  # [N,q]
    ys = cells[:, 1, None] + t * (cells[:, 3] - cells[:, 1])[:, None]
    grid = torch.stack([xs[:, None, :].expand(n, q, q), ys[:, :, None].expand(n, q, q)], -1)  # [N,q,q,2] in [0,1]
    inside = ((grid >= 0) & (grid <= 1)).all(-1).reshape(n, q * q)
    if masks.shape[0] == 0:
        return torch.zeros(0, n, q * q, device=cells.device), inside
    # One batch element with an [N*q, q] sampling lattice: no per-token copy of the masks.
    y = F.grid_sample(masks[None].float(), (grid.float() * 2 - 1).reshape(1, n * q, q, 2), mode="nearest", align_corners=False)
    return y[0].reshape(-1, n, q * q), inside


def mask_labels(
    cells: Tensor, masks: Tensor, classes: Tensor, background: int | None = None, crowd: Tensor | None = None,
    q: int = 8, thresh: float = 0.5,
) -> tuple[Tensor, Tensor]:  # fmt: skip
    """Assign each token the instance whose mask covers at least `thresh` of its cell
    (largest coverage wins; ties go to the first instance).

    cells [N,4], masks [M,H,W], classes [M] -> (labels [N], inst [N]); both -1 where no
    instance qualifies. With `background` set to a class index, a token whose cell is at
    least `thresh` free of every mask (instances and `crowd` [H,W], which is otherwise
    ignored) and inside the image gets that class (inst stays -1)."""
    n = cells.shape[0]
    none = torch.full((n,), -1, dtype=torch.long, device=cells.device)
    samples, inside = cell_samples(masks, cells, q)  # [M,N,q*q]
    labels, inst = none.clone(), none.clone()
    if masks.shape[0]:
        cov, best = samples.mean(-1).max(0)  # [N]
        hit = cov >= thresh
        inst = torch.where(hit, best, none)
        labels = torch.where(hit, classes[best], none)
    if background is not None:
        union = samples.amax(0) if masks.shape[0] else torch.zeros(n, q * q, device=cells.device)
        if crowd is not None:
            union = torch.maximum(union, cell_samples(crowd[None], cells, q)[0][0])
        free = (inside.float() - union).clamp(min=0).mean(-1)
        labels = torch.where((labels < 0) & (free >= thresh), torch.full_like(labels, background), labels)
    return labels, inst


def pixel_targets(img: Tensor, cells: Tensor, p: int) -> tuple[Tensor, Tensor]:
    """Each token's cell, bilinearly sampled to p x p from the canonical image.

    img [3,R,R] in [0,1], cells [N,4] -> (y [N, 3*p*p], valid [N]). A token is valid
    when its cell lies inside the image. Choose p near the cell's size in pixels
    (see patch_size) so sampling is not aliased.
    """
    n = cells.shape[0]
    t = (torch.arange(p, device=cells.device, dtype=cells.dtype) + 0.5) / p
    xs = cells[:, 0, None] + t * (cells[:, 2] - cells[:, 0])[:, None]  # [N,p]
    ys = cells[:, 1, None] + t * (cells[:, 3] - cells[:, 1])[:, None]
    grid = torch.stack([xs[:, None, :].expand(n, p, p), ys[:, :, None].expand(n, p, p)], -1) * 2 - 1
    y = F.grid_sample(img[None].expand(n, -1, -1, -1), grid.to(img.dtype), mode="bilinear", align_corners=False)
    eps = 1e-4
    valid = (cells[:, :2] >= -eps).all(1) & (cells[:, 2:] <= 1 + eps).all(1)
    return y.reshape(n, -1), valid


def patch_size(cells: Tensor, res: int) -> int:
    """Median cell side in pixels of the res x res canonical image, at least 1."""
    side = ((cells[:, 2] - cells[:, 0]) * (cells[:, 3] - cells[:, 1])).clamp(min=0).sqrt().median()
    return max(1, round(float(side) * res))


def nominal_patch_size(adapter, res: int) -> dict[str, int]:
    """Deterministic target patch size per spatial stage from a square dummy image,
    so dense targets never drift with split_seed or data['train'][0]'s aspect ratio."""
    from PIL import Image

    enc = adapter.encode(Image.new("RGB", (512, 512)))
    return {name: patch_size(st.boxes.float(), res) for name, st in enc.stages.items() if st.boxes is not None}


def grid_bins(cells: Tensor, grid: int) -> Tensor:
    """[N] long: row * grid + col of the image grid cell holding each token's centre.
    Tokens centred outside the image (padding) get grid * grid."""
    cx, cy = (cells[:, 0] + cells[:, 2]) / 2, (cells[:, 1] + cells[:, 3]) / 2
    inside = (cx >= 0) & (cx < 1) & (cy >= 0) & (cy < 1)
    idx = (cy * grid).long() * grid + (cx * grid).long()
    return torch.where(inside, idx, torch.full_like(idx, grid * grid))


def paste_patches(patches: Tensor, cells: Tensor, res: int, fill: float = 0.5) -> Tensor:
    """Inverse of pixel_targets: lay each token's [3, p, p] patch over its cell on a
    [3, res, res] canvas. Tokens whose cell is not inside the image are skipped;
    uncovered pixels keep `fill`."""
    canvas = torch.full((3, res, res), fill)
    px = (cells.float().cpu() * res).round().long()
    for patch, (x0, y0, x1, y1) in zip(patches.float().cpu(), px.tolist()):
        if x0 < 0 or y0 < 0 or x1 > res or y1 > res or x1 <= x0 or y1 <= y0:
            continue
        canvas[:, y0:y1, x0:x1] = F.interpolate(patch[None], size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)[0]
    return canvas
