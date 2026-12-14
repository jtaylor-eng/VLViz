"""InternVL3.5-8B-Flash adapter with Visual Resolution Router conditions.

Sites:
- vit.0..vit.24: InternViT-300M residual stream (CLS dropped, 32x32 patches per 448px tile).
- llm.0..llm.36: Qwen3-8B residual stream (pre final norm), 256 (16x16) or 64 (8x8) tokens per tile.

Routing modes / conditions on the exact same weights:
- force_256: every 448px tile projected through mlp1 (pixel_shuffle 0.5 -> 256 tokens, 16x16).
- force_64:  every 448px tile projected through mlp2 (pixel_shuffle 0.25 -> 64 tokens, 8x8).
- router:    the model's native Visual Resolution Router (pooling_before_gating + gating)
             with its configured flash_relative_threshold and flash_absolute_threshold.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
VALID_MODES = ("force_256", "force_64", "router")


def _build_transform(image_size: int = 448) -> T.Compose:
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: list[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    best_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        diff = abs(aspect_ratio - ratio[0] / ratio[1])
        if diff < best_diff:
            best_diff = diff
            best_ratio = ratio
        elif diff == best_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio


def dynamic_preprocess_with_regions(
    image: Image.Image,
    min_num: int = 2,
    max_num: int = 4,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> tuple[list[Image.Image], list[tuple[float, float, float, float]], tuple[int, int]]:
    """InternVL dynamic tiling returning (tile_images, normalized_xyxy_regions, (cols, rows))."""
    orig_w, orig_h = image.size
    aspect_ratio = orig_w / orig_h
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    cols, rows = _find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_w, orig_h, image_size)
    target_w, target_h = image_size * cols, image_size * rows
    blocks = cols * rows

    resized = image.convert("RGB").resize((target_w, target_h))
    tiles: list[Image.Image] = []
    regions: list[tuple[float, float, float, float]] = []
    for i in range(blocks):
        c, r = i % cols, i // cols
        tiles.append(resized.crop((c * image_size, r * image_size, (c + 1) * image_size, (r + 1) * image_size)))
        regions.append((c / cols, r / rows, (c + 1) / cols, (r + 1) / rows))
    if use_thumbnail and blocks != 1:
        tiles.append(image.convert("RGB").resize((image_size, image_size)))
        regions.append((0.0, 0.0, 1.0, 1.0))
    return tiles, regions, (cols, rows)


class InternVL35Flash:
    def __init__(
        self,
        model,
        tokenizer,
        name: str = "internvl35_8b_flash",
        mode: str = "force_256",
        min_num: int = 2,
        max_num: int = 4,
        use_thumbnail: bool = True,
        prompt: str = "<image>\nDescribe the image.",
        route_log: str | None = None,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {VALID_MODES}")
        self.model = model
        self.tokenizer = tokenizer
        self.name = name
        self._mode = mode
        self.min_num = min_num
        self.max_num = max_num
        self.use_thumbnail = use_thumbnail
        self.prompt = prompt
        self.route_log = Path(route_log) if route_log else None
        if self.route_log is not None:
            self.route_log.parent.mkdir(parents=True, exist_ok=True)

        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        cfg = model.config
        if cfg.select_layer != -1 or cfg.ps_version != "v2":
            raise ValueError(f"unexpected InternVL config: select_layer={cfg.select_layer}, ps_version={cfg.ps_version}")

        self.image_size = cfg.force_image_size or cfg.vision_config.image_size
        self.patch_size = cfg.vision_config.patch_size
        self.vit_grid = self.image_size // self.patch_size  # 32
        self.vit_patches = self.vit_grid * self.vit_grid  # 1024
        self.grid_256 = int(self.vit_grid * cfg.downsample_ratio)  # 16
        self.grid_64 = int(self.vit_grid * (cfg.downsample_ratio ** 2))  # 8
        self.transform = _build_transform(self.image_size)

        self.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        model.img_context_token_id = self.img_context_token_id
        self.bos_id = cfg.llm_config.bos_token_id if cfg.llm_config.bos_token_id is not None else tokenizer.pad_token_id

        # Disable activation checkpointing inside the gating MLP during eval inference.
        if hasattr(model, "gating") and hasattr(model.gating, "use_checkpoint"):
            model.gating.use_checkpoint = False
        # Prefer SDPA over eager for Qwen3 when flash_attn is absent.
        if getattr(model.language_model.config, "_attn_implementation", None) == "eager":
            model.language_model.config._attn_implementation = "sdpa"

        self.vit_layers = model.vision_model.encoder.layers
        lm = model.language_model.model
        self.llm_layers = lm.layers
        self.norm = lm.norm
        self.head = model.language_model.lm_head

        self.sites = [f"vit.{i}" for i in range(len(self.vit_layers) + 1)] + [
            f"llm.{i}" for i in range(len(self.llm_layers) + 1)
        ]
        self.lens_sites = [s for s in self.sites if s.startswith("llm.")]

        # Precompute prompt prefix/suffix token ids around the contiguous <IMG_CONTEXT> span.
        template = model.conv_template.copy()
        template.system_message = model.system_message
        template.append_message(template.roles[0], prompt)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        if "<image>" not in query:
            raise ValueError("prompt must contain '<image>'")
        pre_str, post_str = query.split("<image>", 1)
        self._prefix_ids = tokenizer.encode(pre_str + IMG_START_TOKEN, add_special_tokens=False)
        self._suffix_ids = tokenizer.encode(IMG_END_TOKEN + post_str, add_special_tokens=False)

        # Interventions relative to the adapter's default mode (every condition in `conditions`
        # must alter activations relative to baseline for `vlviz check`).
        self.conditions = {m: (lambda m=m: self._use_mode(m)) for m in VALID_MODES if m != mode}

    @contextmanager
    def _use_mode(self, mode: str):
        prev = self._mode
        self._mode = mode
        try:
            yield
        finally:
            self._mode = prev

    def _build_input_ids(self, n_img_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self._prefix_ids + [self.img_context_token_id] * n_img_tokens + self._suffix_ids
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)
        return input_ids, attention_mask

    @torch.no_grad()
    def _route_from_vit_spatial(self, vit_spatial: torch.Tensor) -> tuple[list[bool], list[list[float]]]:
        """Apply InternVL3.5-Flash's exact Visual Resolution Router to [T, 32, 32, 1024] ViT features."""
        t_count = vit_spatial.shape[0]
        merged = [vit_spatial[i].reshape(-1, vit_spatial.shape[-1]) for i in range(t_count)]
        pooled = self.model.pooling_before_gating(merged)
        probs = self.model.gating(pooled)  # [T, 2], col 0 = compress (64), col 1 = keep (256)
        p_compress = probs[:, 0].float()
        rel_thresh = torch.quantile(p_compress, self.model.flash_relative_threshold)
        compress = (p_compress > rel_thresh) & (p_compress >= self.model.flash_absolute_threshold)
        return [bool(x) for x in compress.tolist()], [[float(a), float(b)] for a, b in probs.float().tolist()]

    @torch.no_grad()
    def route_image(self, img: Image.Image) -> dict:
        """Compute exact per-tile router probabilities and decisions for one image."""
        tiles, regions, grid_shape = dynamic_preprocess_with_regions(
            img, self.min_num, self.max_num, self.image_size, self.use_thumbnail
        )
        pixel_values = torch.stack([self.transform(t) for t in tiles]).to(self.device, self.dtype)
        vit_out = self.model.vision_model(pixel_values=pixel_values, output_hidden_states=False, return_dict=True).last_hidden_state
        vit_spatial = vit_out[:, 1:, :].reshape(len(tiles), self.vit_grid, self.vit_grid, -1)
        compress_flags, gate_probs = self._route_from_vit_spatial(vit_spatial)
        has_thumb = self.use_thumbnail and (grid_shape[0] * grid_shape[1] != 1)
        return {
            "width": img.size[0],
            "height": img.size[1],
            "grid_shape": list(grid_shape),
            "has_thumbnail": has_thumb,
            "n_tiles": len(tiles),
            "tile_regions": [list(r) for r in regions],
            "gate_probs": gate_probs,
            "compress_flags": compress_flags,
        }

    def encode(self, img: Image.Image) -> Encoded:
        tiles, regions, grid_shape = dynamic_preprocess_with_regions(
            img, self.min_num, self.max_num, self.image_size, self.use_thumbnail
        )
        pixel_values = torch.stack([self.transform(t) for t in tiles]).to(self.device, self.dtype)
        t_count = len(tiles)

        gate_probs = None
        if self._mode == "force_256":
            compress_flags = [False] * t_count
        elif self._mode == "force_64":
            compress_flags = [True] * t_count
        else:
            with torch.no_grad():
                vit_out = self.model.vision_model(
                    pixel_values=pixel_values, output_hidden_states=False, return_dict=True
                ).last_hidden_state
                vit_spatial = vit_out[:, 1:, :].reshape(t_count, self.vit_grid, self.vit_grid, -1)
                compress_flags, gate_probs = self._route_from_vit_spatial(vit_spatial)
            if self.route_log is not None:
                rec = {
                    "size": list(img.size),
                    "grid_shape": list(grid_shape),
                    "n_tiles": t_count,
                    "tile_regions": [list(r) for r in regions],
                    "gate_probs": gate_probs,
                    "compress_flags": compress_flags,
                }
                with self.route_log.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

        # ViT stage: 1024 patch tokens per tile (skipping CLS at offset 0 of each 1025-token tile).
        seq_per_tile = self.vit_patches + 1
        vit_pos = torch.cat(
            [torch.arange(t * seq_per_tile + 1, (t + 1) * seq_per_tile, dtype=torch.long) for t in range(t_count)]
        )
        vit_boxes = torch.cat([grid_boxes(self.vit_grid, self.vit_grid, r) for r in regions], dim=0)

        # LLM stage: 256 (16x16) or 64 (8x8) tokens per tile depending on compress_flags.
        llm_box_list = []
        n_img_tokens = 0
        for r, is_64 in zip(regions, compress_flags):
            g = self.grid_64 if is_64 else self.grid_256
            llm_box_list.append(grid_boxes(g, g, r))
            n_img_tokens += g * g
        llm_boxes = torch.cat(llm_box_list, dim=0)
        input_ids, attention_mask = self._build_input_ids(n_img_tokens)
        llm_pos = (input_ids[0] == self.img_context_token_id).nonzero().squeeze(1).cpu()

        inputs = {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "encoded_mode": self._mode,
            "compress_flags": compress_flags,
            "gate_probs": gate_probs,
            "is_text": False,
        }
        return Encoded(inputs, {"vit": Stage(vit_pos, vit_boxes), "llm": Stage(llm_pos, llm_boxes)})

    def encode_text(self, texts: list[str]) -> Encoded:
        tok = self.tokenizer
        side, tok.padding_side = tok.padding_side, "right"
        try:
            t = tok(list(texts), return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        finally:
            tok.padding_side = side
        bsz = t.input_ids.shape[0]
        bos = torch.full((bsz, 1), self.bos_id, dtype=t.input_ids.dtype, device=self.device)
        ones = torch.ones((bsz, 1), dtype=t.attention_mask.dtype, device=self.device)
        input_ids = torch.cat([bos, t.input_ids], dim=1)
        attention_mask = torch.cat([ones, t.attention_mask], dim=1)
        keep = attention_mask.bool()
        keep[:, 0] = False
        pos = keep.flatten().nonzero().squeeze(1).cpu()
        return Encoded(
            {"input_ids": input_ids, "attention_mask": attention_mask, "is_text": True},
            {"llm": Stage(pos, None)},
        )

    def _forward_out(self, enc: Encoded):
        if enc.inputs.get("is_text", False):
            return self.model.language_model(
                input_ids=enc.inputs["input_ids"],
                attention_mask=enc.inputs["attention_mask"],
                use_cache=False,
            )

        pixel_values = enc.inputs["pixel_values"]
        t_count = pixel_values.shape[0]
        vit_out = self.model.vision_model(
            pixel_values=pixel_values, output_hidden_states=False, return_dict=True
        ).last_hidden_state
        vit_spatial = vit_out[:, 1:, :].reshape(t_count, self.vit_grid, self.vit_grid, -1)

        if self._mode == enc.inputs["encoded_mode"]:
            compress_flags = enc.inputs["compress_flags"]
        elif self._mode == "force_256":
            compress_flags = [False] * t_count
        elif self._mode == "force_64":
            compress_flags = [True] * t_count
        else:
            compress_flags, _ = self._route_from_vit_spatial(vit_spatial)

        cfg = self.model.config
        idx_64 = [i for i, c in enumerate(compress_flags) if c]
        idx_256 = [i for i, c in enumerate(compress_flags) if not c]
        embeds_by_tile: list[torch.Tensor | None] = [None] * t_count

        if idx_64:
            x64 = vit_spatial[idx_64]
            x64 = self.model.pixel_shuffle(x64, scale_factor=cfg.downsample_ratio ** 2)
            x64 = x64.reshape(x64.shape[0], -1, x64.shape[-1])
            x64 = self.model.mlp2(x64)
            for k, tile_idx in enumerate(idx_64):
                embeds_by_tile[tile_idx] = x64[k]

        if idx_256:
            x256 = vit_spatial[idx_256]
            x256 = self.model.pixel_shuffle(x256, scale_factor=cfg.downsample_ratio)
            x256 = x256.reshape(x256.shape[0], -1, x256.shape[-1])
            x256 = self.model.mlp1(x256)
            for k, tile_idx in enumerate(idx_256):
                embeds_by_tile[tile_idx] = x256[k]

        vit_embeds = torch.cat(embeds_by_tile, dim=0)  # [N_img, C]
        n_img = vit_embeds.shape[0]

        if compress_flags == enc.inputs["compress_flags"]:
            input_ids = enc.inputs["input_ids"]
            attention_mask = enc.inputs["attention_mask"]
        else:
            input_ids, attention_mask = self._build_input_ids(n_img)

        input_embeds = self.model.language_model.get_input_embeddings()(input_ids).clone()
        selected = input_ids[0] == self.img_context_token_id
        input_embeds[0, selected] = vit_embeds.to(device=input_embeds.device, dtype=input_embeds.dtype)

        return self.model.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        )

    def forward(self, enc: Encoded) -> None:
        self._forward_out(enc)

    def tap(self, site: str):
        stage, i = site.split(".")
        layers = self.vit_layers if stage == "vit" else self.llm_layers
        return (layers[0], "in") if i == "0" else (layers[int(i) - 1], "out")

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(h))

    def logits(self, enc: Encoded) -> torch.Tensor:
        return self._forward_out(enc).logits[0, enc.stages["llm"].pos]

    def vocab(self) -> list[str]:
        tok = self.tokenizer
        pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
        return [p.replace("Ġ", " ") if p else "" for p in pieces]


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes")


def make(
    model_id: str = "OpenGVLab/InternVL3_5-8B-Flash",
    mode: str = "force_256",
    min_num: int | str = 2,
    max_num: int | str = 4,
    use_thumbnail: bool | str = True,
    dtype: str = "bfloat16",
    device: str = "cuda",
    route_log: str | None = None,
) -> InternVL35Flash:
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_flash_attn=False,
        trust_remote_code=True,
    ).eval().to(device)
    return InternVL35Flash(
        model,
        tokenizer,
        mode=mode,
        min_num=int(min_num),
        max_num=int(max_num),
        use_thumbnail=_as_bool(use_thumbnail),
        route_log=route_log,
    )
