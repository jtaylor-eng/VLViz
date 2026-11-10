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

    pos: Tensor  # [N] long, indices into the sequence dim of that stage's activations
    boxes: Tensor | None  # [N, 4] xyxy of each token, normalized to the ORIGINAL image
    #                       ((0,0)=top-left, (1,1)=bottom-right). Tokens on padding fall
    #                       outside [0,1]. None if the stage has no spatial layout.


@dataclass
class Encoded:
    inputs: dict  # whatever Adapter.forward needs
    stages: dict[str, Stage]  # keyed by site prefix: site "llm.12" -> stages["llm"]


def stage_of(site: str) -> str:
    return site.split(".")[0]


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

    def tap(self, site: str) -> tuple[nn.Module, Literal["in", "out"]]:
        """Module to hook for a site, and whether to read its input or its output."""

    def unembed(self, h: Tensor) -> Tensor:
        """Final norm + LM head: [..., d] -> [..., vocab]."""

    def vocab(self) -> list[str]:
        """Text of every vocab id, with one leading space when the token starts a word
        (e.g. sentencepiece "\u2581cat" -> " cat", continuation "ira" -> "ira")."""
