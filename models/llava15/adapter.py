"""LLaVA-1.5 (HF port). Sites: vit.0..vit.23 (CLIP residual stream up to the layer LLaVA
reads, CLS dropped) and llm.0..llm.32 (LLM residual stream, pre final norm)."""

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes


class Llava15:
    conditions: dict = {}

    def __init__(self, model, processor, name="llava15_7b", prompt="USER: <image>\nDescribe the image. ASSISTANT:"):
        self.model, self.processor, self.name, self.prompt = model, processor, name, prompt
        self.device = model.device
        cfg = model.config
        if cfg.vision_feature_select_strategy != "default" or not isinstance(cfg.vision_feature_layer, int):
            raise ValueError("adapter assumes one vision feature layer with CLS dropped")
        lm = model.model.language_model
        self.llm_layers, self.norm, self.head = lm.layers, lm.norm, model.lm_head
        vit_layers = model.model.vision_tower.encoder.layers
        # hidden_states[k] of the tower = output of layer k-1; LLaVA reads hidden_states[feature_layer].
        n_vit = cfg.vision_feature_layer % (len(vit_layers) + 1)
        self.vit_layers = vit_layers[:n_vit]
        self.grid = cfg.vision_config.image_size // cfg.vision_config.patch_size
        self.sites = [f"vit.{i}" for i in range(n_vit + 1)] + [f"llm.{i}" for i in range(len(lm.layers) + 1)]
        self.lens_sites = [s for s in self.sites if s.startswith("llm.")]

        ip = processor.image_processor
        if not (ip.do_center_crop and "shortest_edge" in ip.size):
            raise ValueError("adapter assumes shortest-edge resize + center crop preprocessing")

    def encode(self, img):
        inputs = self.processor(images=img, text=self.prompt, return_tensors="pt").to(self.device, self.model.dtype)
        pos = (inputs["input_ids"][0] == self.model.config.image_token_id).nonzero().squeeze(1)
        # Shortest edge is resized to the crop size, then the long side is center-cropped.
        w, h = img.size
        fx, fy = min(1.0, h / w), min(1.0, w / h)
        boxes = grid_boxes(self.grid, self.grid, (0.5 - fx / 2, 0.5 - fy / 2, 0.5 + fx / 2, 0.5 + fy / 2))
        if len(pos) != len(boxes):
            raise ValueError(f"{len(pos)} image tokens but a {self.grid}x{self.grid} grid")
        vit_pos = torch.arange(1, 1 + len(boxes))  # index 0 is CLS
        return Encoded(dict(inputs), {"vit": Stage(vit_pos, boxes), "llm": Stage(pos, boxes)})

    def forward(self, enc):
        self.model(**enc.inputs)

    def tap(self, site):
        stage, i = site.split(".")
        layers = self.vit_layers if stage == "vit" else self.llm_layers
        return (layers[0], "in") if i == "0" else (layers[int(i) - 1], "out")

    def unembed(self, h):
        return self.head(self.norm(h))

    def word_ids(self, word):
        """First sub-token of the word, lower and capitalized; pieces under 3 characters
        (e.g. "▁g" for giraffe) are too generic to count as a verbalization."""
        tok = self.processor.tokenizer
        ids = {tok.encode(w, add_special_tokens=False)[0] for w in (word, word.capitalize())}
        return [i for i in ids if len(tok.convert_ids_to_tokens(i).lstrip("▁")) >= 3]


def make(model_id="llava-hf/llava-1.5-7b-hf", dtype="bfloat16", device="cuda"):
    processor = AutoProcessor.from_pretrained(model_id)
    model = LlavaForConditionalGeneration.from_pretrained(model_id, dtype=getattr(torch, dtype), device_map=device)
    return Llava15(model.eval(), processor)
