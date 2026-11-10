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

    def backward(self, site: str, h: Tensor, target_logp: Tensor, unembed) -> Tensor:
        """Accumulate gradients of KL(final || lens), averaged over tokens. Returns the loss."""
        loss = F.kl_div(self.logp(site, h, unembed), target_logp, log_target=True, reduction="batchmean")
        loss.backward()
        return loss.detach()


def kl_per_token(logp: Tensor, target_logp: Tensor) -> Tensor:
    return (target_logp.exp() * (target_logp - logp)).sum(-1)


# ---- matching decoded tokens to object classes (VisLens, arXiv 2608.30705, sec. 3) ----


def word_token_ids(vocab: list[str], word: str, min_prefix: int = 3) -> list[int]:
    """Ids that verbalize `word`: every token equal to it (any case, word-initial or not).
    If the vocab has no such token, the longest word-initial token that is a prefix of the
    word, provided it has at least `min_prefix` characters."""
    word = word.lower()
    exact = [i for i, t in enumerate(vocab) if t.strip().lower() == word]
    if exact:
        return exact
    for n in range(len(word) - 1, min_prefix - 1, -1):
        ids = [i for i, t in enumerate(vocab) if t.startswith(" ") and t[1:].lower() == word[:n]]
        if ids:
            return ids
    return []


def class_vocab_masks(vocab: list[str], names: list[str], synonyms: list[list[str]], size: int, device):
    """(name_mask, syn_mask), each [C, size] bool. A phrase is verbalized by any of its
    words ("traffic light" -> traffic | light). syn_mask excludes ids already in name_mask."""
    vocab = vocab[:size]
    name_mask = torch.zeros(len(names), size, dtype=torch.bool)
    syn_mask = torch.zeros_like(name_mask)
    for c, (name, syns) in enumerate(zip(names, synonyms)):
        name_mask[c, [i for w in name.split() for i in word_token_ids(vocab, w)]] = True
        syn_mask[c, [i for s in syns for w in s.split() for i in word_token_ids(vocab, w)]] = True
    syn_mask &= ~name_mask
    return name_mask.to(device), syn_mask.to(device)


def effective_mask(topk: Tensor, name_mask: Tensor, syn_mask: Tensor) -> Tensor:
    """[C, V] mask for one image: a class is matched by its name; its synonyms apply only
    when the name is decoded nowhere in the image. topk [N, k] covers all image tokens."""
    found = name_mask[:, topk.flatten()].any(1)
    return torch.where(found[:, None], name_mask, syn_mask)
