"""Qwen3-VL (HF port). Sites: vit.0..vit.27 (SigLIP2-style ViT blocks, 2x2 merge-block patch
order) and llm.0..llm.36 (LLM residual stream, post-DeepStack at llm.1..3, pre final norm)."""

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes


class Qwen3VL:
    conditions: dict = {}

    def __init__(self, model, processor, name="qwen3vl_8b", prompt="Describe the image."):
        self.model, self.processor, self.name = model, processor, name
        self.device = model.device
        lm = model.model.language_model
        vis = model.model.visual
        self.vit_layers = vis.blocks
        self.llm_layers, self.norm, self.head = lm.layers, lm.norm, model.lm_head
        self.merge_size = int(model.config.vision_config.spatial_merge_size)
        self.sites = [f"vit.{i}" for i in range(len(self.vit_layers) + 1)] + [
            f"llm.{i}" for i in range(len(self.llm_layers) + 1)
        ]
        self.lens_sites = [s for s in self.sites if s.startswith("llm.")]

        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        self.chat_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def encode(self, img):
        img = img.convert("RGB")
        raw = self.processor(text=[self.chat_prompt], images=[img], return_tensors="pt")
        inputs = {
            k: (
                v.to(self.device, dtype=self.model.dtype)
                if torch.is_tensor(v) and v.is_floating_point()
                else (v.to(self.device) if torch.is_tensor(v) else v)
            )
            for k, v in raw.items()
        }
        pos = (inputs["input_ids"][0] == self.model.config.image_token_id).nonzero().squeeze(1)
        t, gh, gw = (int(x) for x in inputs["image_grid_thw"][0].tolist())
        m = self.merge_size
        if t != 1 or gh % m != 0 or gw % m != 0:
            raise ValueError(f"unexpected image_grid_thw {(t, gh, gw)} for merge_size={m}")
        mh, mw = gh // m, gw // m
        # smart_resize resizes the entire image without cropping or padding -> region (0, 0, 1, 1).
        llm_boxes = grid_boxes(mh, mw)
        if len(pos) != len(llm_boxes):
            raise ValueError(f"{len(pos)} image tokens but a {mh}x{mw} merged grid")
        # Qwen2VLImageProcessor.patchify orders unmerged ViT patches by (bh, bw, rh, rw).
        vit_boxes = grid_boxes(gh, gw).view(mh, m, mw, m, 4).permute(0, 2, 1, 3, 4).reshape(gh * gw, 4)
        vit_pos = torch.arange(gh * gw, dtype=torch.long)
        return Encoded(inputs, {"vit": Stage(vit_pos, vit_boxes), "llm": Stage(pos, llm_boxes)})

    def encode_text(self, texts):
        """Text only, for `vlviz textlens`: right-padded captions (causal attention, so padding
        cannot reach text). Position 0 of every row is excluded (no prior context)."""
        tok = self.processor.tokenizer
        side, tok.padding_side = tok.padding_side, "right"
        try:
            t = tok(list(texts), return_tensors="pt", padding=True)
        finally:
            tok.padding_side = side
        keep = t["attention_mask"].bool()
        keep[:, 0] = False
        pos = keep.flatten().nonzero().squeeze(1)
        if len(pos) == 0:
            raise ValueError("no text tokens after excluding position 0")
        inputs = {"input_ids": t["input_ids"].to(self.device), "attention_mask": t["attention_mask"].to(self.device)}
        return Encoded(inputs, {"llm": Stage(pos, None)})

    def forward(self, enc):
        self.model.model.rope_deltas = None
        self.model(**enc.inputs, use_cache=False)

    def tap(self, site):
        stage, idx_s = site.split(".")
        idx = int(idx_s)
        if stage == "vit":
            return (self.vit_layers[0], "in") if idx == 0 else (self.vit_layers[idx - 1], "out")
        # Tap layer `idx` input for llm.0..llm.(L-1) so llm.1..llm.3 capture post-DeepStack
        # hidden states (DeepStack injects after decoder layers 0, 1, 2).
        if idx < len(self.llm_layers):
            return (self.llm_layers[idx], "in")
        return (self.llm_layers[-1], "out")

    def unembed(self, h):
        return self.head(self.norm(h))

    def logits(self, enc):
        self.model.model.rope_deltas = None
        return self.model(**enc.inputs, use_cache=False).logits[0, enc.stages["llm"].pos]

    def vocab(self):
        tok = self.processor.tokenizer
        pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
        return [(" " + p[1:] if p.startswith("Ġ") else p) if p is not None else "" for p in pieces]


def make(
    model_id="Qwen/Qwen3-VL-8B-Instruct",
    dtype="bfloat16",
    device="cuda",
    name="qwen3vl_8b",
    min_pixels=None,
    max_pixels=None,
):
    proc_kwargs = {}
    if min_pixels is not None:
        proc_kwargs["min_pixels"] = int(min_pixels)
    if max_pixels is not None:
        proc_kwargs["max_pixels"] = int(max_pixels)
    processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=getattr(torch, dtype), device_map=device)
    return Qwen3VL(model.eval(), processor, name=name)
