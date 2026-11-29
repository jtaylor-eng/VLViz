"""A tiny random "VLM" that satisfies the Adapter protocol on CPU, for end-to-end tests of
`vlviz run` without weights: `vlviz run --adapter tests/fake_adapter.py:make --limit 40`."""

import torch
from torch import nn

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes
from vlviz.data.transforms import canonical

WORDS = ["person", "car", "dog", "cat", "chair", "bottle", "cup", "table", "light", "the", "a", "of", "1", "2", ".", ","]


class Fake:
    conditions: dict = {}
    name = "fake"

    def __init__(self, grid=8, d_vit=32, d_llm=48, n_vit=3, n_llm=3, device="cpu"):
        g = torch.Generator().manual_seed(0)
        self.grid, self.device = grid, torch.device(device)
        lin = lambda i, o: nn.Linear(i, o)  # noqa: E731
        self.embed = lin(3 * 8 * 8, d_vit)
        self.vit = nn.ModuleList([nn.Sequential(lin(d_vit, d_vit), nn.Tanh()) for _ in range(n_vit)])
        self.proj = lin(d_vit, d_llm)
        self.llm = nn.ModuleList([nn.Sequential(lin(d_llm, d_llm), nn.Tanh()) for _ in range(n_llm)])
        self.head = lin(d_llm, len(WORDS))
        self.model = nn.ModuleDict({"embed": self.embed, "vit": self.vit, "proj": self.proj, "llm": self.llm, "head": self.head}).to(self.device)
        for p in self.model.parameters():
            p.data = torch.randn(p.shape, generator=g) / max(p.shape[-1], 1) ** 0.5
        self.sites = [f"vit.{i}" for i in range(n_vit + 1)] + [f"llm.{i}" for i in range(n_llm + 1)]
        self.lens_sites = [s for s in self.sites if s.startswith("llm.")]

    def encode(self, img):
        x = canonical(img, self.grid * 8)  # squash resize: the grid covers the whole image
        x = x.unfold(1, 8, 8).unfold(2, 8, 8).permute(1, 2, 0, 3, 4).reshape(self.grid**2, -1)
        boxes = grid_boxes(self.grid, self.grid)
        n = len(boxes)
        return Encoded({"x": x[None].to(self.device)}, {"vit": Stage(torch.arange(n), boxes), "llm": Stage(1 + torch.arange(n), boxes)})

    def encode_text(self, texts):
        """Text only (`vlviz textlens`): one row per text, a BOS-like slot then one token per word
        (embedded with the head's rows), zero padded. The "llm" stage is the word positions."""
        ids = [[WORDS.index(w) if w in WORDS else len(w) % len(WORDS) for w in t.lower().split()][:12] or [0] for t in texts]
        h = torch.zeros(len(ids), 1 + max(map(len, ids)), self.head.in_features)
        keep = torch.zeros(h.shape[:2], dtype=torch.bool)
        for b, row in enumerate(ids):
            h[b, 1 : 1 + len(row)] = self.head.weight[row].detach().cpu()
            keep[b, 1 : 1 + len(row)] = True
        return Encoded({"h": h.to(self.device)}, {"llm": Stage(keep.flatten().nonzero().squeeze(1), None)})

    def _run(self, enc):
        if "h" in enc.inputs:  # text only
            h = enc.inputs["h"]
        else:
            h = self.embed(enc.inputs["x"])
            for layer in self.vit:
                h = h + layer(h)
            h = self.proj(h)
            h = torch.cat([torch.zeros_like(h[:, :1]), h], 1)  # a BOS-like slot before the image tokens
        for layer in self.llm:
            h = h + layer(h)
        return self.head(h)

    def forward(self, enc):
        self._run(enc)

    def tap(self, site):
        stage, i = site.split(".")
        layers = self.vit if stage == "vit" else self.llm
        # Residual blocks: the stream after block i-1 is the input of block i; the last one is
        # read at the input of the next module (projector or head).
        i = int(i)
        if i < len(layers):
            return layers[i], "in"
        return (self.proj, "in") if layers is self.vit else (self.head, "in")

    def unembed(self, h):
        return self.head(h)

    def logits(self, enc):
        return self._run(enc)[0, enc.stages["llm"].pos]

    def vocab(self):
        return [" " + w for w in WORDS]


def make(device="cpu", **kw):
    return Fake(device=device, **{k: int(v) for k, v in kw.items()})
