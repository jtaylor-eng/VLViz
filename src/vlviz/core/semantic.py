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


class LogisticProbes:
    """Multinomial logistic regression fit until the loss stops changing
    (`--semantic-solver logistic`): the labelled train tokens of one pass are kept on the CPU in
    the model's dtype, then each site is fit on the GPU with L-BFGS on the same parameter-free
    LayerNorm inputs as LinearProbes. Loss: mean cross-entropy + l2 / 2 * |W|^2 (bias not
    penalized). One fit per l2, warm started in the given order (largest first); l2 is chosen
    on val by macro-F1. Same interface as LstsqProbes. Host memory: labelled train tokens x d
    x 2 bytes per site (1.4 GB for 168k tokens at d = 4096)."""

    def __init__(self, dims: dict[str, int], n_classes: int, l2s, device, max_iter: int = 600):
        self.dims, self.n_classes, self.l2s, self.dev, self.max_iter = dims, n_classes, tuple(l2s), device, max_iter
        self.x: dict[str, list] = {s: [] for s in dims}
        self.y: dict[str, list] = {s: [] for s in dims}
        self.W: dict[str, Tensor] = {}  # site -> [L, d+1, C]
        self.fit: dict[str, list] = {}  # site -> per l2: train loss, max abs gradient, iterations
        self.conf: dict = {}
        self.best: dict[str, int] = {}
        self.val_f1: dict[str, float] = {}
        self.val_scores: dict[str, list] = {}  # site -> val macro-F1 per l2

    def update(self, site: str, h: Tensor, labels: Tensor) -> None:
        m = labels >= 0
        if m.any():
            self.x[site].append(h[m].cpu())
            self.y[site].append(labels[m].cpu())

    def solve(self) -> None:
        for site, d in self.dims.items():
            if not self.x[site]:
                self.W[site], self.fit[site] = torch.zeros(len(self.l2s), d + 1, self.n_classes, device=self.dev), []
                continue
            # one site at a time on the GPU, float32 after the LayerNorm
            chunks = self.x.pop(site)
            x, i = torch.empty(sum(len(c) for c in chunks), d, device=self.dev), 0
            while chunks:
                c = chunks.pop(0)
                x[i : i + len(c)] = LstsqProbes._x(c.to(self.dev))
                i += len(c)
            y = torch.cat(self.y.pop(site)).to(self.dev)
            W = torch.zeros(d + 1, self.n_classes, device=self.dev, requires_grad=True)
            ws, info = [], []
            with torch.enable_grad():
                for l2 in self.l2s:
                    opt = torch.optim.LBFGS([W], lr=1.0, max_iter=self.max_iter, max_eval=2 * self.max_iter, history_size=20, tolerance_grad=1e-5, tolerance_change=1e-10, line_search_fn="strong_wolfe")

                    def closure():
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(x @ W[:-1] + W[-1], y) + 0.5 * l2 * (W[:-1] ** 2).sum()
                        loss.backward()
                        return loss

                    opt.step(closure)
                    loss = float(closure().detach())
                    info.append({"l2": l2, "train_loss": loss, "grad_max": float(W.grad.abs().max()), "iters": opt.state[opt._params[0]]["n_iter"]})
                    ws.append(W.detach().clone())
            self.W[site], self.fit[site] = torch.stack(ws), info
            del x, y, W

    def val_update(self, site: str, h: Tensor, labels: Tensor) -> None:
        m = labels >= 0
        if not m.any():
            return
        x, y = Ridge._bias(LstsqProbes._x(h[m]), torch.float32), labels[m]
        pred = torch.einsum("nd,ldc->lnc", x, self.W[site]).argmax(-1)  # [L, n]
        self.conf[site] = self.conf.get(site, 0) + torch.stack([confusion(p, y, self.n_classes) for p in pred])

    def select(self) -> None:
        for site in self.dims:
            if site not in self.conf:  # no labelled val token at this site
                self.best[site], self.val_f1[site] = 0, float("nan")
                continue
            scores = [macro_f1(c) for c in self.conf[site]]
            self.best[site] = max(range(len(scores)), key=scores.__getitem__)  # ties: the first (largest) l2
            self.val_f1[site] = scores[self.best[site]]
            self.val_scores[site] = scores

    def weight(self, site: str) -> Tensor:
        return self.W[site][self.best.get(site, 0)]

    def logits(self, site: str, h: Tensor) -> Tensor:
        return Ridge._bias(LstsqProbes._x(h), torch.float32) @ self.weight(site)

    def chosen(self, site: str) -> tuple[str, float]:
        return "logistic", self.l2s[self.best[site]]

    def state_dict(self) -> dict:
        return {s: {"W": self.weight(s).cpu(), "l2": self.chosen(s)[1], "fit": self.fit[s], "val_f1": self.val_scores.get(s, [])} for s in self.best}


class SavedProbes:
    """Eval-only wrapper for LogisticProbes / LstsqProbes weights loaded from probes.pt."""

    def __init__(self, weights: dict[str, Tensor], device):
        self.W = {s: w.to(device).float() for s, w in weights.items()}

    def logits(self, site: str, h: Tensor) -> Tensor:
        return Ridge._bias(LstsqProbes._x(h), torch.float32) @ self.W[site]


def load_semantic(state: dict, dims: dict[str, int], n_classes: int, device):
    """Load any saved semantic probe state (LinearProbes, LogisticProbes, or LstsqProbes)."""
    if any(k.startswith("heads.") for k in state):
        p = LinearProbes(dims, n_classes).to(device)
        p.load_state_dict(state)
        return p
    return SavedProbes({s: v["W"] for s, v in state.items()}, device)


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
