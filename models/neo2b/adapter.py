"""NEO-2B (Paranioar/NEO1_0-2B-SFT): native encoder-free VLM with bidirectional image
attention and 2D+1D native RoPE across 40 Qwen3 layers (12 pre-buffer + 28 post-LLM).

Preprocessing follows EvolvingLMMs-Lab/NEO (VLMEvalKit/vlmeval/vlm/neo/utils.py):
smart_resize with factor=32, ImageNet normalization, 16x16 patchification fed to
NEOVisionModel (patch conv + 2D RoPE + 2x2 downsample conv), inserted at <IMG_CONTEXT>
positions in the neo1_0 ChatML template.

Sites: llm.0..llm.40 (pre-transformer visual embeddings through final residual, pre norm)."""

import math

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from transformers.cache_utils import Cache

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _round_by_factor(n: int, factor: int) -> int:
    return round(n / factor) * factor


def _ceil_by_factor(n: int, factor: int) -> int:
    return math.ceil(n / factor) * factor


def _floor_by_factor(n: int, factor: int) -> int:
    return math.floor(n / factor) * factor


def smart_resize(height: int, width: int, factor: int = 32, min_pixels: int = 65536, max_pixels: int = 4194304) -> tuple[int, int]:
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"aspect ratio must be <= 200, got {max(height, width) / min(height, width):.1f}")
    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, _floor_by_factor(height / beta, factor))
        w_bar = max(factor, _floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


class _NoOpCache(Cache):
    """Satisfies NEO's `assert past_key_values is not None` without retaining KV states."""

    def __init__(self):
        super().__init__(layers=[])

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return key_states, value_states

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0


class Neo2B:
    conditions: dict = {}

    def __init__(self, model, tokenizer, name="neo2b", prompt="Describe the image."):
        self.model, self.tokenizer, self.name, self.prompt = model, tokenizer, name, prompt
        self.device = model.device
        self.dtype = model.dtype
        self.lm = model.language_model
        self.llm_layers = self.lm.model.layers
        self.norm = self.lm.model.norm
        self.head = self.lm.lm_head

        self.patch_size = int(model.config.patch_size)
        self.downsample_ratio = float(model.config.downsample_ratio)
        self.size_factor = int(round(self.patch_size / self.downsample_ratio))
        self.min_pixels = int(getattr(model.config, "min_pixels", 65536))
        self.max_pixels = int(getattr(model.config, "max_pixels", 4194304))

        self.img_start_token = "<img>"
        self.img_end_token = "</img>"
        self.img_context_token = "<IMG_CONTEXT>"
        self.img_context_token_id = tokenizer.convert_tokens_to_ids(self.img_context_token)
        self.img_start_token_id = tokenizer.convert_tokens_to_ids(self.img_start_token)
        model.img_context_token_id = self.img_context_token_id
        model.img_start_token_id = self.img_start_token_id

        self.bos_token_id = self.lm.config.bos_token_id
        if self.bos_token_id is None:
            self.bos_token_id = tokenizer.pad_token_id

        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

        self.sites = [f"llm.{i}" for i in range(len(self.llm_layers) + 1)]
        self.lens_sites = list(self.sites)

    def _preprocess_image(self, img: Image.Image):
        img = img.convert("RGB")
        h_bar, w_bar = smart_resize(
            img.height, img.width, factor=self.size_factor, min_pixels=self.min_pixels, max_pixels=self.max_pixels
        )
        resized = img.resize((w_bar, h_bar))
        arr = np.array(resized, dtype=np.float32) / 255.0  # [H, W, 3]
        tensor = (torch.from_numpy(arr).permute(2, 0, 1) - self.mean) / self.std  # [3, H, W]

        p = self.patch_size
        grid_h, grid_w = h_bar // p, w_bar // p
        pixel_values = (
            tensor.view(3, grid_h, p, grid_w, p)
            .permute(1, 3, 0, 2, 4)
            .reshape(grid_h * grid_w, 3 * p * p)
            .to(self.device, self.dtype)
        )
        grid_hw = torch.tensor([[grid_h, grid_w]], dtype=torch.long, device=self.device)
        tok_h = int(round(grid_h * self.downsample_ratio))
        tok_w = int(round(grid_w * self.downsample_ratio))
        return pixel_values, grid_hw, tok_h, tok_w

    def encode(self, img: Image.Image) -> Encoded:
        pixel_values, grid_hw, tok_h, tok_w = self._preprocess_image(img)
        num_tok = tok_h * tok_w
        img_str = self.img_start_token + self.img_context_token * num_tok + self.img_end_token
        query = f"<|im_start|>user\n{img_str}\n{self.prompt}<|im_end|>\n<|im_start|>assistant\n"
        input_ids = self.tokenizer(query, return_tensors="pt").input_ids.to(self.device)
        pos = (input_ids[0] == self.img_context_token_id).nonzero().squeeze(1)
        if len(pos) != num_tok:
            raise ValueError(f"expected {num_tok} image tokens, got {len(pos)}")
        indexes = self.model.get_thw_indexes(input_ids[0], grid_hw)
        boxes = grid_boxes(tok_h, tok_w)
        return Encoded(
            {"input_ids": input_ids, "pixel_values": pixel_values, "grid_hw": grid_hw, "indexes": indexes},
            {"llm": Stage(pos, boxes)},
        )

    def encode_text(self, texts: list[str]) -> Encoded:
        """Text-only batch for `vlviz textlens`: prepend BOS token, right-padded.
        With monotonic 1D indexes[0] = 0..L-1, create_block_causal_mask is strictly causal
        so right-side padding cannot influence any earlier real token."""
        tok = self.tokenizer
        side, tok.padding_side = tok.padding_side, "right"
        try:
            t = tok(list(texts), return_tensors="pt", padding=True, add_special_tokens=False)
        finally:
            tok.padding_side = side
        bsz = t.input_ids.shape[0]
        bos = torch.full((bsz, 1), self.bos_token_id, dtype=t.input_ids.dtype)
        ones = torch.ones((bsz, 1), dtype=t.attention_mask.dtype)
        input_ids = torch.cat([bos, t.input_ids], dim=1).to(self.device)
        attn_mask = torch.cat([ones, t.attention_mask], dim=1).to(self.device)
        seq_len = input_ids.shape[1]
        indexes = torch.zeros((3, seq_len), dtype=torch.long, device=self.device)
        indexes[0] = torch.arange(seq_len, device=self.device)
        keep = attn_mask.bool()
        keep[:, 0] = False
        return Encoded(
            {"input_ids": input_ids, "indexes": indexes},
            {"llm": Stage(keep.flatten().nonzero().squeeze(1), None)},
        )

    def _run(self, enc: Encoded, with_head: bool = False):
        input_ids = enc.inputs["input_ids"]
        input_embeds = self.lm.get_input_embeddings()(input_ids)
        if "pixel_values" in enc.inputs:
            vit_embeds = self.model.extract_feature(enc.inputs["pixel_values"], grid_hw=enc.inputs["grid_hw"])
            selected = input_ids[0] == self.img_context_token_id
            input_embeds = input_embeds.clone()
            input_embeds[0, selected] = vit_embeds.to(input_embeds.device, input_embeds.dtype)
        seq_len = input_embeds.shape[1]
        pos = torch.arange(seq_len, device=self.device)
        runner = self.lm if with_head else self.lm.model
        return runner(
            inputs_embeds=input_embeds,
            indexes=enc.inputs["indexes"],
            position_ids=pos.unsqueeze(0),
            cache_position=pos,
            past_key_values=_NoOpCache(),
            use_cache=False,
        )

    def forward(self, enc: Encoded) -> None:
        self._run(enc, with_head=False)

    def tap(self, site: str):
        _, i = site.split(".")
        return (self.llm_layers[0], "in") if i == "0" else (self.llm_layers[int(i) - 1], "out")

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(h))

    def logits(self, enc: Encoded) -> torch.Tensor:
        return self._run(enc, with_head=True).logits[0, enc.stages["llm"].pos.to(self.device)]

    def vocab(self) -> list[str]:
        pieces = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
        return [" " + p[1:] if p and p.startswith("Ġ") else (p or "") for p in pieces]


def make(model_id="Paranioar/NEO1_0-2B-SFT", dtype="bfloat16", device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_id, trust_remote_code=True, dtype=getattr(torch, dtype), device_map=device
    )
    return Neo2B(model.eval(), tokenizer)
