"""Probe validity controls. The flip / rot180 position control lives in data.transforms
(it is a view of the input); the layer-0 baseline is just the first site."""

import torch
from torch import Tensor


def control_labels(inst: Tensor, n_inst: int, n_classes: int, image_id: int, seed: int) -> Tensor:
    """Shuffled-label control task: every object instance gets a fixed random class.

    Tokens of one object still share a label, so the task has the same structure as the
    real one but can only be solved by memorization. Selectivity = real - control.
    inst [N] is the per-token instance index from geometry.box_labels (-1 = none).
    """
    g = torch.Generator().manual_seed(seed * 1_000_003 + image_id)
    rand = torch.randint(n_classes, (max(n_inst, 1),), generator=g).to(inst.device)
    return torch.where(inst >= 0, rand[inst.clamp(min=0)], inst)
