"""Verbalizability: a tuned lens per site, trained at image positions to match the
model's own final-layer distribution, read out as top-k hits on the object class."""

from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vlviz.core.semantic import key


class TunedLens(nn.Module):
    """Per-site residual translator h -> h + T(h), zero-initialised so it starts as the
    logit lens. Sites not in `dims` (the final site) are passed through unchanged.

    rank=None gives a full d x d translator (d=4096: 16.8M params per site);
    an integer gives a low-rank one for small GPUs.
    """

    def __init__(self, dims: dict[str, int], rank: int | None = None):
        super().__init__()
        self.t = nn.ModuleDict()
        for site, d in dims.items():
            if rank is None:
                t = nn.Linear(d, d)
                last = t
            else:
                last = nn.Linear(rank, d)
                t = nn.Sequential(nn.Linear(d, rank, bias=False), last)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            self.t[key(site)] = t

    def logp(self, site: str, h: Tensor, unembed: Callable[[Tensor], Tensor]) -> Tensor:
        """Log-probs over the vocab, [N, V] float32."""
        if key(site) in self.t:
            z = h.float()
            h = (z + self.t[key(site)](z)).to(h.dtype)
        return F.log_softmax(unembed(h).float(), -1)

    def backward(self, site: str, h: Tensor, target_logp: Tensor, unembed) -> None:
        """Accumulate gradients of KL(final || lens), averaged over tokens."""
        F.kl_div(self.logp(site, h, unembed), target_logp, log_target=True, reduction="batchmean").backward()


def kl_per_token(logp: Tensor, target_logp: Tensor) -> Tensor:
    return (target_logp.exp() * (target_logp - logp)).sum(-1)


def class_vocab_mask(word_ids: Callable[[str], list[int]], words: list[list[str]], vocab: int, device) -> Tensor:
    """[C, V] bool: which vocab ids verbalize each class (its name or any synonym)."""
    mask = torch.zeros(len(words), vocab, dtype=torch.bool, device=device)
    for c, ws in enumerate(words):
        ids = sorted({i for w in ws for i in word_ids(w)})
        mask[c, ids] = True
    return mask


def topk_hit(logp: Tensor, labels: Tensor, mask: Tensor, k: int) -> Tensor:
    """[N] bool: is any of the top-k decoded ids a verbalization of the token's class."""
    top = logp.topk(k, -1).indices
    return mask[labels[:, None], top].any(-1)
