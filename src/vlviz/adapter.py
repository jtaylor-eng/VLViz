"""The contract a model implements. Core never imports a model class; it only sees this."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

import torch
from PIL import Image
from torch import Tensor, nn


@dataclass
class Stage:
    """Where the image tokens are within one stage's sequence (e.g. "vit" or "llm")."""

    pos: Tensor  # [N] long, rows of that stage's activations once flattened to [-1, d]
    #              (for [1, S, d] that is the sequence index; for [tiles, S, d] it is tile * S + s)
    boxes: Tensor | None  # [N, 4] xyxy of each token, normalized to the ORIGINAL image
    #                       ((0,0)=top-left, (1,1)=bottom-right). Tokens on padding fall
    #                       outside [0,1]. None if the stage has no spatial layout.


@dataclass
class Encoded:
    inputs: dict  # whatever Adapter.forward needs
    stages: dict[str, Stage]  # keyed by site prefix: site "llm.12" -> stages["llm"]


def stage_of(site: str) -> str:
    return site.split(".")[0]


def site_preset(adapter: "Adapter", preset: str) -> list[str]:
    """Resolve a named site subset for any adapter without hardcoding layer counts.
    - 'all': every site in adapter.sites.
    - '14': 5 evenly spaced depths (0/25/50/75/100%) per non-lens stage and 9 evenly spaced
      depths (0/12.5/.../100%) for the lens stage (matches Axis 1's 14-site subset exactly)."""
    if preset == "all":
        return list(adapter.sites)
    if preset != "14":
        raise ValueError(f"unknown site_preset {preset!r} (expected 'all' or '14')")
    lens_set = set(adapter.lens_sites)
    by_stage: dict[str, list[str]] = {}
    for s in adapter.sites:
        by_stage.setdefault(stage_of(s), []).append(s)
    chosen: list[str] = []
    for peers in by_stage.values():
        fracs = [i / 8 for i in range(9)] if any(s in lens_set for s in peers) else [0.0, 0.25, 0.5, 0.75, 1.0]
        n = len(peers)
        for d in fracs:
            s = peers[int(d * (n - 1) + 0.5)] if n > 1 else peers[0]
            if s not in chosen:
                chosen.append(s)
    return chosen


class Adapter(Protocol):
    name: str
    model: nn.Module  # frozen by the runner
    device: torch.device
    sites: list[str]  # all readout points in depth order, "<stage>.<i>"
    lens_sites: list[str]  # sites living in unembed's input space, depth order. The last one
    #                        is the final residual: unembed(it) must equal the model's logits.
    #                        Empty list disables the lens.
    conditions: dict[str, Callable[[], AbstractContextManager]]  # named interventions

    def encode(self, img: Image.Image) -> Encoded: ...

    def forward(self, enc: Encoded) -> None:
        """Run one image (batch size 1) through the model. Outputs are read via hooks."""

    def tap(self, site: str) -> tuple[nn.Module, Literal["in", "out"]] | tuple[nn.Module, Literal["in", "out"], Callable]:
        """Module to hook for a site, and whether to read its input or its output. An
        optional third element maps what the hook sees to a [..., d] activation, for
        modules whose output is not a tensor (or a tuple with the tensor first), or is
        laid out differently (e.g. [B, C, H, W] -> [B, H*W, C])."""

    def unembed(self, h: Tensor) -> Tensor:
        """Final norm + LM head: [..., d] -> [..., vocab]."""

    # Optional, used only by `vlviz check`:
    # def logits(self, enc: Encoded) -> Tensor:
    #     """The model's own output logits at the lens stage's positions, [N, vocab]."""

    # Optional, used only by `vlviz textlens`:
    # def encode_text(self, texts: list[str]) -> Encoded:
    #     """A text-only batch (no image) that `forward` accepts. stages["llm"].pos lists the
    #     text positions (BOS and padding excluded) in the activations flattened to [-1, d]."""

    def vocab(self) -> list[str]:
        """Text of every vocab id, with one leading space when the token starts a word
        (e.g. sentencepiece "\u2581cat" -> " cat", continuation "ira" -> "ira")."""
