"""HiDream-O1-Image-8B (condition-token path).

HiDream-O1-Image is initialized from Qwen3-VL-8B-Instruct and trained for pixel-space flow-matching
image generation. On the SigLIP2 condition-image + text AR prefix (token_types == 0), its forward
pass is identical to Qwen3VLForConditionalGeneration (causal attention + DeepStack at ViT layers
8, 16, 24 injected after LLM layers 0, 1, 2); the 9 flow-matching head/embedder weights are unused
on the AR condition path.

Optional `--arg unembed_from=qwen` (or a HF model id) swaps only `language_model.norm` and
`lm_head` from Qwen3-VL-8B-Instruct so internal HiDream representations can be read out in Qwen's
original vocabulary space without altering any vit.0..27 or llm.0..36 activation.
"""

import json
import os

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes

QWEN_BASE_ID = "Qwen/Qwen3-VL-8B-Instruct"


def _load_tensors_from_hf(repo_id: str, keys: list[str]) -> dict[str, torch.Tensor]:
    offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    idx_path = hf_hub_download(repo_id, "model.safetensors.index.json", local_files_only=offline)
    weight_map = json.loads(open(idx_path).read())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k in keys:
        if k not in weight_map:
            raise KeyError(f"{k!r} not found in {repo_id} safetensors index")
        by_shard.setdefault(weight_map[k], []).append(k)
    out: dict[str, torch.Tensor] = {}
    for shard, ks in by_shard.items():
        shard_path = hf_hub_download(repo_id, shard, local_files_only=offline)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in ks:
                out[k] = f.get_tensor(k)
    return out


class HiDreamO1:
    conditions: dict = {}

    def __init__(self, model, processor, name="hidream_o1_8b", prompt="Describe the image."):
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
        llm_boxes = grid_boxes(mh, mw)
        if len(pos) != len(llm_boxes):
            raise ValueError(f"{len(pos)} image tokens but a {mh}x{mw} merged grid")
        vit_boxes = grid_boxes(gh, gw).view(mh, m, mw, m, 4).permute(0, 2, 1, 3, 4).reshape(gh * gw, 4)
        vit_pos = torch.arange(gh * gw, dtype=torch.long)
        return Encoded(inputs, {"vit": Stage(vit_pos, vit_boxes), "llm": Stage(pos, llm_boxes)})

    def encode_text(self, texts):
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
    model_id="HiDream-ai/HiDream-O1-Image",
    dtype="bfloat16",
    device="cuda",
    name=None,
    unembed_from=None,
    min_pixels=None,
    max_pixels=None,
):
    proc_kwargs = {}
    if min_pixels is not None:
        proc_kwargs["min_pixels"] = int(min_pixels)
    if max_pixels is not None:
        proc_kwargs["max_pixels"] = int(max_pixels)
    processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
    torch_dtype = getattr(torch, dtype)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=torch_dtype, device_map=device)
    if unembed_from:
        src_id = QWEN_BASE_ID if unembed_from == "qwen" else unembed_from
        if model.config.tie_word_embeddings:
            raise ValueError("cannot swap lm_head when tie_word_embeddings=True")
        tensors = _load_tensors_from_hf(src_id, ["model.language_model.norm.weight", "lm_head.weight"])
        with torch.no_grad():
            model.model.language_model.norm.weight.copy_(
                tensors["model.language_model.norm.weight"].to(device=model.device, dtype=torch_dtype)
            )
            model.lm_head.weight.copy_(
                tensors["lm_head.weight"].to(device=model.device, dtype=torch_dtype)
            )
        if name is None:
            name = "hidream_o1_8b_qwen_unembed"
    elif name is None:
        name = "hidream_o1_8b"
    return HiDreamO1(model.eval(), processor, name=name)
