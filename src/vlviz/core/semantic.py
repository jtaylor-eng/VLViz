"""Semantic recoverability: one multinomial logistic probe per site, token -> object class."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def key(site: str) -> str:
    return site.replace(".", "-")  # ModuleDict keys cannot contain "."


class LinearProbes(nn.Module):
    """Inputs pass through a parameter-free LayerNorm so one learning rate works across
    sites and models whose residual norms differ by orders of magnitude."""

    def __init__(self, dims: dict[str, int], n_classes: int):
        super().__init__()
        self.heads = nn.ModuleDict({key(s): nn.Linear(d, n_classes) for s, d in dims.items()})

    def logits(self, site: str, h: Tensor) -> Tensor:
        h = h.float()
        return self.heads[key(site)](F.layer_norm(h, h.shape[-1:]))

    def backward(self, site: str, h: Tensor, labels: Tensor) -> Tensor | None:
        """Accumulate cross-entropy gradients over the labelled tokens (labels >= 0).
        Returns the loss, or None when no token is labelled."""
        m = labels >= 0
        if not m.any():
            return None
        loss = F.cross_entropy(self.logits(site, h[m]), labels[m])
        loss.backward()
        return loss.detach()


def confusion(pred: Tensor, target: Tensor, n_classes: int) -> Tensor:
    """[C, C] counts, rows = target, cols = prediction."""
    return torch.bincount(target * n_classes + pred, minlength=n_classes**2).view(n_classes, n_classes)


def macro_f1(conf: Tensor) -> float:
    """Mean F1 over classes with at least one target token."""
    conf = conf.double()
    tp = conf.diag()
    support = conf.sum(1)
    denom = support + conf.sum(0)  # 2tp + fn + fp
    f1 = 2 * tp / denom.clamp(min=1)
    present = support > 0
    return float(f1[present].mean()) if present.any() else float("nan")
