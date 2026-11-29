"""Mini-InternVL-Chat-2B-V1-5 (modular InternViT-300M + pixel unshuffle + MLP + InternLM2-Chat-1.8B).

Sites:
- vit.0..vit.24: InternViT residual stream across dynamic 448px tiles (32x32 patches/tile, CLS dropped)
- llm.0..llm.24: InternLM2 residual stream at <IMG_CONTEXT> positions (16x16 tokens/tile, pre final norm)
"""

import re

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


def _parse_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "y")


def build_transform(input_size: int = 448):
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def find_closest_aspect_ratio(aspect_ratio: float, target_ratios: list[tuple[int, int]], width: int, height: int, image_size: int) -> tuple[int, int]:
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = 4,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> tuple[list[Image.Image], list[tuple[float, float, float, float]]]:
    """Upstream InternVL dynamic tiling, returning both PIL tiles and each tile's normalized
    (x0, y0, x1, y1) extent in the original image."""
    image = image.convert("RGB")
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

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
    nx, ny = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width, target_height = image_size * nx, image_size * ny
    blocks = nx * ny

    resized_img = image.resize((target_width, target_height))
    tiles: list[Image.Image] = []
    regions: list[tuple[float, float, float, float]] = []
    for i in range(blocks):
        col, row = i % nx, i // nx
        box = (col * image_size, row * image_size, (col + 1) * image_size, (row + 1) * image_size)
        tiles.append(resized_img.crop(box))
        regions.append((col / nx, row / ny, (col + 1) / nx, (row + 1) / ny))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
        regions.append((0.0, 0.0, 1.0, 1.0))
    return tiles, regions


class MiniInternVL:
    conditions: dict = {}

    def __init__(
        self,
        model,
        tokenizer,
        name: str = "mini_internvl_2b",
        prompt: str = "Describe the image.",
        max_num: int = 4,
        use_thumbnail: bool = True,
    ):
        self.model, self.tokenizer, self.name, self.prompt = model, tokenizer, name, prompt
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.max_num = max_num
        self.use_thumbnail = use_thumbnail

        cfg = model.config
        if cfg.select_layer != -1:
            raise ValueError(f"adapter expects select_layer=-1, got {cfg.select_layer}")
        if cfg.ps_version != "v2":
            raise ValueError(f"adapter expects ps_version='v2' (non-transposed raster order), got {cfg.ps_version!r}")

        self.image_size = cfg.force_image_size or cfg.vision_config.image_size
        self.patch_size = cfg.vision_config.patch_size
        self.vit_grid = self.image_size // self.patch_size  # 32
        self.vit_patches = self.vit_grid * self.vit_grid  # 1024
        self.llm_grid = int(round(self.vit_grid * cfg.downsample_ratio))  # 16
        self.num_image_token = model.num_image_token  # 256
        if self.llm_grid * self.llm_grid != self.num_image_token:
            raise ValueError(f"llm_grid^2 ({self.llm_grid**2}) != num_image_token ({self.num_image_token})")

        self.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        model.img_context_token_id = self.img_context_token_id
        self.transform = build_transform(self.image_size)

        self.vit_layers = model.vision_model.encoder.layers
        self.llm_layers = model.language_model.model.layers
        self.norm = model.language_model.model.norm
        self.head = model.language_model.output

        self.sites = [f"vit.{i}" for i in range(len(self.vit_layers) + 1)] + [
            f"llm.{i}" for i in range(len(self.llm_layers) + 1)
        ]
        self.lens_sites = [s for s in self.sites if s.startswith("llm.")]

    def _build_query(self, num_tiles: int) -> str:
        template = self.model.conv_template.copy()
        template.system_message = self.model.system_message
        template.append_message(template.roles[0], f"<image>\n{self.prompt}")
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * (self.num_image_token * num_tiles) + IMG_END_TOKEN
        return query.replace("<image>", image_tokens, 1)

    def encode(self, img: Image.Image) -> Encoded:
        tiles, regions = dynamic_preprocess(
            img, min_num=1, max_num=self.max_num, image_size=self.image_size, use_thumbnail=self.use_thumbnail
        )
        num_tiles = len(tiles)
        pixel_values = torch.stack([self.transform(t) for t in tiles]).to(self.device, self.dtype)
        query = self._build_query(num_tiles)
        tok = self.tokenizer(query, return_tensors="pt")
        input_ids = tok["input_ids"].to(self.device)
        attention_mask = tok["attention_mask"].to(self.device)
        image_flags = torch.ones((num_tiles, 1), dtype=torch.long, device=self.device)

        llm_pos = (input_ids[0] == self.img_context_token_id).nonzero().squeeze(1)
        llm_boxes = torch.cat([grid_boxes(self.llm_grid, self.llm_grid, r) for r in regions], 0)
        if len(llm_pos) != len(llm_boxes):
            raise ValueError(f"{len(llm_pos)} LLM image tokens but {len(llm_boxes)} boxes ({num_tiles} tiles)")

        # ViT activation shape is [num_tiles, 1 + vit_patches, d]; index 0 of each tile is CLS.
        tile_offsets = torch.arange(num_tiles, dtype=torch.long)[:, None] * (self.vit_patches + 1)
        vit_pos = (tile_offsets + 1 + torch.arange(self.vit_patches, dtype=torch.long)[None, :]).reshape(-1)
        vit_boxes = torch.cat([grid_boxes(self.vit_grid, self.vit_grid, r) for r in regions], 0)

        inputs = {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image_flags": image_flags,
        }
        return Encoded(inputs, {"vit": Stage(vit_pos, vit_boxes), "llm": Stage(llm_pos, llm_boxes)})

    def encode_text(self, texts: list[str]) -> Encoded:
        """Text only, for `vlviz textlens`: [BOS] + text per row, right padded."""
        side, self.tokenizer.padding_side = self.tokenizer.padding_side, "right"
        try:
            t = self.tokenizer(list(texts), return_tensors="pt", padding=True).to(self.device)
        finally:
            self.tokenizer.padding_side = side
        if (t.input_ids[:, 0] != self.tokenizer.bos_token_id).any():
            raise ValueError("expected BOS first in every row")
        keep = t.attention_mask.bool()
        keep[:, 0] = False
        return Encoded(
            {"input_ids": t.input_ids, "attention_mask": t.attention_mask},
            {"llm": Stage(keep.flatten().nonzero().squeeze(1), None)},
        )

    def forward(self, enc: Encoded) -> None:
        if "pixel_values" in enc.inputs:
            self.model(**enc.inputs, use_cache=False)
        else:
            self.model.language_model(**enc.inputs, use_cache=False)

    def tap(self, site: str):
        stage, i = site.split(".")
        layers = self.vit_layers if stage == "vit" else self.llm_layers
        return (layers[0], "in") if i == "0" else (layers[int(i) - 1], "out")

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(h))

    def logits(self, enc: Encoded) -> torch.Tensor:
        return self.model(**enc.inputs, use_cache=False).logits[0, enc.stages["llm"].pos]

    def vocab(self) -> list[str]:
        pieces = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
        return ["" if p is None else (" " + p[1:] if p.startswith("▁") else p) for p in pieces]


def make(
    model_id: str = "OpenGVLab/Mini-InternVL-Chat-2B-V1-5",
    dtype: str = "bfloat16",
    device: str = "cuda",
    max_num: int = 4,
    use_thumbnail: bool = True,
    prompt: str = "Describe the image.",
):
    max_num = int(max_num)
    use_thumbnail = _parse_bool(use_thumbnail)
    dt = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    model = (
        AutoModel.from_pretrained(
            model_id,
            torch_dtype=dt,
            low_cpu_mem_usage=True,
            use_flash_attn=False,
            trust_remote_code=True,
        )
        .eval()
        .to(device)
    )
    model.language_model.config.output_hidden_states = False
    name = "mini_internvl_2b" if model_id == "OpenGVLab/Mini-InternVL-Chat-2B-V1-5" else re.sub(r"[^a-z0-9]+", "_", model_id.split("/")[-1].lower()).strip("_")
    if max_num != 4:
        name = f"{name}_t{max_num}"
    print(f"{name}: {model_id}, max_num={max_num}, use_thumbnail={use_thumbnail}, dtype={dtype}", flush=True)
    return MiniInternVL(model, tokenizer, name=name, prompt=prompt, max_num=max_num, use_thumbnail=use_thumbnail)
