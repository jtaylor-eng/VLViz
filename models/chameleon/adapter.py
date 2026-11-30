"""Chameleon-7B (HF port, ungated `nopperl/chameleon-7b-hf`): early-fusion discrete VQ-VAE
(512x512 -> 32x32 = 1024 discrete image tokens) fed directly into a 32-layer causal LLM.

Sites: vq.0 (continuous pre-quantization VQ-VAE encoder output, 256-d, 32x32 grid) and
llm.0..llm.32 (causal LLM residual stream, pre final norm)."""

import math

import torch
from transformers import ChameleonForConditionalGeneration, ChameleonProcessor

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes


class Chameleon7B:
    conditions: dict = {}

    def __init__(self, model, processor, name="chameleon_7b", prompt="<image>Describe the image."):
        self.model, self.processor, self.name, self.prompt = model, processor, name, prompt
        self.device = model.device
        self.llm_layers = model.model.layers
        self.norm = model.model.norm
        self.head = model.lm_head
        self.quant_conv = model.model.vqmodel.quant_conv
        self.image_token_id = processor.image_token_id
        self.image_tokens = torch.tensor(
            model.model.vocabulary_mapping.image_tokens, dtype=torch.long, device=self.device
        )

        self.grid = int(math.isqrt(processor.image_seq_length))
        if self.grid * self.grid != processor.image_seq_length:
            raise ValueError(f"expected square image grid, got {processor.image_seq_length} tokens")

        ip = processor.image_processor
        if not (ip.do_center_crop and "shortest_edge" in ip.size):
            raise ValueError("adapter assumes shortest-edge resize + center crop preprocessing")

        self.sites = ["vq.0"] + [f"llm.{i}" for i in range(len(self.llm_layers) + 1)]
        self.lens_sites = [s for s in self.sites if s.startswith("llm.")]

    def encode(self, img) -> Encoded:
        inputs = self.processor(images=img, text=self.prompt, return_tensors="pt").to(self.device, self.model.dtype)
        pos = (inputs["input_ids"][0] == self.image_token_id).nonzero().squeeze(1)
        w, h = img.size
        fx, fy = min(1.0, h / w), min(1.0, w / h)
        boxes = grid_boxes(self.grid, self.grid, (0.5 - fx / 2, 0.5 - fy / 2, 0.5 + fx / 2, 0.5 + fy / 2))
        if len(pos) != len(boxes):
            raise ValueError(f"{len(pos)} image tokens but a {self.grid}x{self.grid} grid")
        vq_pos = torch.arange(len(boxes), dtype=torch.long)
        return Encoded(dict(inputs), {"vq": Stage(vq_pos, boxes), "llm": Stage(pos, boxes)})

    def encode_text(self, texts: list[str]) -> Encoded:
        """Text only, for `vlviz textlens`: [BOS] + text per row, right-padded."""
        tok = self.processor.tokenizer
        side, tok.padding_side = tok.padding_side, "right"
        try:
            t = tok(list(texts), return_tensors="pt", padding=True).to(self.device)
        finally:
            tok.padding_side = side
        if (t.input_ids[:, 0] != tok.bos_token_id).any():
            raise ValueError("expected BOS first in every row")
        keep = t.attention_mask.bool()
        keep[:, 0] = False
        return Encoded(
            {"input_ids": t.input_ids, "attention_mask": t.attention_mask},
            {"llm": Stage(keep.flatten().nonzero().squeeze(1), None)},
        )

    def forward(self, enc: Encoded) -> None:
        self.model(**enc.inputs, use_cache=False)

    def tap(self, site: str):
        stage, i = site.split(".")
        if stage == "vq":
            # quant_conv output is [1, 256, 32, 32] -> flatten spatial dims in raster order to [1, 1024, 256].
            return (self.quant_conv, "out", lambda y: y.flatten(2).transpose(1, 2))
        return (self.llm_layers[0], "in") if i == "0" else (self.llm_layers[int(i) - 1], "out")

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.norm(h))
        # Match ChameleonForConditionalGeneration.forward: suppress discrete image token ids.
        logits[..., self.image_tokens] = torch.finfo(logits.dtype).min
        return logits

    def logits(self, enc: Encoded) -> torch.Tensor:
        return self.model(**enc.inputs, use_cache=False).logits[0, enc.stages["llm"].pos]

    def vocab(self) -> list[str]:
        tok = self.processor.tokenizer
        pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
        return [" " + p[1:] if p and p.startswith("Ġ") else (p or "") for p in pieces]


def make(model_id="nopperl/chameleon-7b-hf", dtype="bfloat16", device="cuda"):
    processor = ChameleonProcessor.from_pretrained(model_id)
    model = ChameleonForConditionalGeneration.from_pretrained(
        model_id, dtype=getattr(torch, dtype), device_map=device
    )
    return Chameleon7B(model.eval(), processor)
