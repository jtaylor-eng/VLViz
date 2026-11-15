"""Semantic recoverability: one multinomial logistic probe per site, token -> object class."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vlviz.core.dense import Ridge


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


class LstsqProbes:
    """Closed-form alternative to LinearProbes (`--semantic-solver lstsq`): ridge least
    squares onto one-hot class targets, from streamed X^T X over the labelled tokens, on the
    same parameter-free LayerNorm inputs. One pass over train, no learning rate. Per site
    two fits, unweighted ("plain") and inverse-class-frequency weighted ("balanced", when
    class weights are given); the (fit, lambda) pair is chosen on val by macro-F1."""

    def __init__(self, dims: dict[str, int], n_classes: int, lambdas, class_weight: dict[str, Tensor | None], device):
        self.n_classes, self.cw = n_classes, class_weight
        self.fits = {
            s: {name: Ridge(d, n_classes, lambdas, device) for name in ("plain", "balanced") if name == "plain" or class_weight.get(s) is not None}
            for s, d in dims.items()
        }  # fmt: skip
        self.conf: dict = {}  # (site, fit) -> [L, C, C] val confusion
        self.best: dict[str, tuple[str, int]] = {}
        self.val_f1: dict[str, float] = {}

    @staticmethod
    def _x(h: Tensor) -> Tensor:
        h = h.float()
        return F.layer_norm(h, h.shape[-1:])

    def update(self, site: str, h: Tensor, labels: Tensor) -> None:
        m = labels >= 0
        if not m.any():
            return
        x, y = self._x(h[m]), labels[m]
        onehot = F.one_hot(y, self.n_classes)
        for name, r in self.fits[site].items():
            r.update(x, onehot, self.cw[site][y] if name == "balanced" else None)

    def solve(self) -> None:
        for fits in self.fits.values():
            for r in fits.values():
                r.solve()

    def val_update(self, site: str, h: Tensor, labels: Tensor) -> None:
        m = labels >= 0
        if not m.any():
            return
        x, y = Ridge._bias(self._x(h[m]), torch.float32), labels[m]
        for name, r in self.fits[site].items():
            pred = torch.einsum("nd,ldc->lnc", x, r.W).argmax(-1)  # [L, n]
            c = torch.stack([confusion(p, y, self.n_classes) for p in pred])
            self.conf[(site, name)] = self.conf.get((site, name), 0) + c

    def select(self) -> None:
        for site, fits in self.fits.items():
            scores = {(name, i): macro_f1(self.conf[(site, name)][i]) for name in fits if (site, name) in self.conf for i in range(len(fits[name].lambdas))}
            if not scores:  # no labelled val token at this site
                self.best[site], self.val_f1[site] = ("plain", 0), float("nan")
                continue
            self.best[site] = max(scores, key=scores.get)  # ties: plain first, then the smallest lambda
            self.val_f1[site] = scores[self.best[site]]

    def weight(self, site: str) -> Tensor:
        name, i = self.best.get(site, ("plain", 0))
        return self.fits[site][name].W[i]

    def logits(self, site: str, h: Tensor) -> Tensor:
        """Least-squares class scores (not log-probabilities)."""
        return Ridge._bias(self._x(h), torch.float32) @ self.weight(site)

    def chosen(self, site: str) -> tuple[str, float]:
        name, i = self.best[site]
        return name, self.fits[site][name].lambdas[i]

    def state_dict(self) -> dict:
        return {s: {"W": self.weight(s).cpu(), "fit": self.chosen(s)[0], "lambda": self.chosen(s)[1]} for s in self.best}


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
