"""Janus-Pro-7B dual-route adapter (SigLIP continuous understanding vs LlamaGen VQ discrete
generation-context), loaded directly from `deepseek-ai/Janus-Pro-7B` without the legacy `janus`
package (which requires Python <3.10 `attrdict` and transformers 4.x).

Reproduces `github.com/deepseek-ai/Janus` (`janus/models/{modeling_vlm,image_processing_vlm,
processing_vlm,clip_encoder,projector,siglip_vit,vq_model}.py` and `demo/app_januspro.py`):
- Image transform (`VLMImageProcessor`): bicubic resize with `antialias=True` so the longest edge
  is 384 (clamped >= 14), pad to 384x384 square with RGB (127, 127, 127), rescale 1/255, normalize
  mean=0.5 std=0.5 (range [-1, 1]). Both routes share this exact 384x384 -> 24x24 (576-token) grid.
- Route `siglip` (understanding): SigLIP-L/16-384 (24 blocks + final norm) -> 2-layer GELU MLP
  aligner (1024 -> 4096) -> DeepSeek-LLM-7B (30 Llama layers).
  Prompt: DeepSeek understanding SFT template (`<system>\n\n<|User|>: <begin_of_image>[576 tokens]
  <end_of_image>\nDescribe the image.\n\n<|Assistant|>:`).
  Sites: `vit.0..vit.24` (residual stream + post-norm encoder output entering aligner) and
  `llm.0..llm.30` (pre final norm).
- Route `vq` (generation context): LlamaGen VQ-16 encoder + 16384-entry L2-normalized codebook
  (dim 8) -> `gen_embed` (16384 -> 8) -> 2-layer GELU MLP `gen_aligner` (8 -> 4096) -> same
  DeepSeek-LLM-7B backbone.
  Prompt: DeepSeek generation template (`<|User|>: A photograph.\n\n<|Assistant|>:<begin_of_image>
  [576 tokens]<end_of_image>`).
  Sites: `vq.0` (continuous conv encoder out, 256-d), `vq.1` (pre-quant `quant_conv` out, 8-d),
  `vq.2` (quantized codebook vector, 8-d), `vq.3` (`gen_embed` out, 8-d), and `llm.0..llm.30`.
"""

import importlib.util
import json
import re
from pathlib import Path

import torch
from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TVF
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes

SYSTEM_UNDERSTANDING = (
    "You are a helpful language and vision assistant. "
    "You are able to understand the visual content that the user provides, "
    "and assist the user with a variety of tasks using natural language."
)
KNOWN_PREFIXES = {
    "vision_model",
    "aligner",
    "gen_vision_model",
    "gen_embed",
    "gen_aligner",
    "gen_head",
    "language_model",
}


def _load_sibling(name: str):
    path = Path(__file__).parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_janus_pro_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mlp_projector(params: dict) -> nn.Module:
    if params["projector_type"] != "mlp_gelu":
        raise ValueError(f"unsupported projector_type: {params['projector_type']!r}")
    depth = params.get("depth", 1)
    layers: list[nn.Module] = [nn.Linear(params["input_dim"], params["n_embed"])]
    for _ in range(1, depth):
        layers.append(nn.GELU())
        layers.append(nn.Linear(params["n_embed"], params["n_embed"]))
    mod = nn.Module()
    mod.layers = nn.Sequential(*layers)
    return mod


def _bchw_to_bhwc(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 3, 1).contiguous()


def _preprocess_image(
    img: Image.Image,
    image_size: int = 384,
    min_size: int = 14,
    bg: tuple[int, int, int] = (127, 127, 127),
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Exact `VLMImageProcessor.resize` + `expand2square`, returning the square PIL image
    and its extent `(x0, y0, x1, y1)` in normalized coordinates of the original image."""
    img = img.convert("RGB")
    w, h = img.size
    m = max(w, h)
    rh = max(int(h / m * image_size), min_size)
    rw = max(int(w / m * image_size), min_size)
    resized = TVF.resize(img, [rh, rw], interpolation=InterpolationMode.BICUBIC, antialias=True)
    side = max(rw, rh)
    if rw == rh:
        sq = resized
        px, py = 0, 0
    elif rw > rh:
        sq = Image.new("RGB", (rw, rw), bg)
        px, py = 0, (rw - rh) // 2
        sq.paste(resized, (px, py))
    else:
        sq = Image.new("RGB", (rh, rh), bg)
        px, py = (rh - rw) // 2, 0
        sq.paste(resized, (px, py))
    region = (-px / rw, -py / rh, (side - px) / rw, (side - py) / rh)
    return sq, region


class JanusPro:
    conditions: dict = {}

    def __init__(
        self,
        name: str,
        route: str,
        llm: LlamaForCausalLM,
        tokenizer,
        prefix_ids: torch.Tensor,
        suffix_ids: torch.Tensor,
        image_size: int,
        grid: int,
        min_size: int,
        bg: tuple[int, int, int],
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        device: str,
        dtype: torch.dtype,
        vit: nn.Module | None = None,
        aligner: nn.Module | None = None,
        vq: nn.Module | None = None,
        gen_embed: nn.Module | None = None,
        gen_aligner: nn.Module | None = None,
    ):
        self.name = name
        self.route = route
        self.llm = llm
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.dtype = dtype
        self.image_size = image_size
        self.grid = grid
        self.min_size = min_size
        self.bg = bg
        self.mean = mean
        self.std = std
        self.prefix_ids = prefix_ids.to(self.device)
        self.suffix_ids = suffix_ids.to(self.device)

        self.llm_layers = llm.model.layers
        self.norm = llm.model.norm
        self.head = llm.lm_head

        if route == "siglip":
            assert vit is not None and aligner is not None
            self.vit, self.aligner = vit, aligner
            self.model = nn.ModuleDict({"vit": vit, "aligner": aligner, "llm": llm})
            self.sites = [f"vit.{i}" for i in range(len(vit.blocks) + 1)] + [
                f"llm.{i}" for i in range(len(self.llm_layers) + 1)
            ]
        elif route == "vq":
            assert vq is not None and gen_embed is not None and gen_aligner is not None
            self.vq, self.gen_embed, self.gen_aligner = vq, gen_embed, gen_aligner
            self.model = nn.ModuleDict({"vq": vq, "gen_embed": gen_embed, "gen_aligner": gen_aligner, "llm": llm})
            self.sites = ["vq.0", "vq.1", "vq.2", "vq.3"] + [
                f"llm.{i}" for i in range(len(self.llm_layers) + 1)
            ]
        else:
            raise ValueError(f"unknown route {route!r} (expected 'siglip' or 'vq')")

        self.lens_sites = [s for s in self.sites if s.startswith("llm.")]

    def encode(self, img: Image.Image) -> Encoded:
        sq, region = _preprocess_image(img, self.image_size, self.min_size, self.bg)
        pixels = TVF.normalize(TVF.to_tensor(sq), self.mean, self.std)[None].to(self.device, self.dtype)
        boxes = grid_boxes(self.grid, self.grid, region)
        n = len(boxes)
        llm_pos = self.prefix_ids.shape[1] + torch.arange(n)
        enc_stage = "vit" if self.route == "siglip" else "vq"
        stages = {
            enc_stage: Stage(torch.arange(n), boxes),
            "llm": Stage(llm_pos, boxes),
        }
        return Encoded({"pixel_values": pixels}, stages)

    def encode_text(self, texts: list[str]) -> Encoded:
        """Text only, for `vlviz textlens`: [BOS] + caption per row, right padded."""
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

    def _run(self, enc: Encoded):
        pixels = enc.inputs["pixel_values"]
        if self.route == "siglip":
            feats = self.vit(pixels)
            img_embeds = self.aligner.layers(feats)
        else:
            _, _, (_, _, indices) = self.vq.encode(pixels)
            img_embeds = self.gen_aligner.layers(self.gen_embed(indices.view(1, -1)))
        emb = self.llm.get_input_embeddings()
        parts = [emb(self.prefix_ids), img_embeds]
        if self.suffix_ids.numel() > 0:
            parts.append(emb(self.suffix_ids))
        inputs_embeds = torch.cat(parts, dim=1)
        return self.llm(inputs_embeds=inputs_embeds, use_cache=False)

    def forward(self, enc: Encoded) -> None:
        if "input_ids" in enc.inputs:
            self.llm(**enc.inputs, use_cache=False)
        else:
            self._run(enc)

    def tap(self, site: str):
        stage, idx_str = site.split(".")
        idx = int(idx_str)
        if stage == "llm":
            return (self.llm_layers[0], "in") if idx == 0 else (self.llm_layers[idx - 1], "out")
        if stage == "vit":
            if idx == 0:
                return (self.vit.blocks[0], "in")
            if idx == len(self.vit.blocks):
                return (self.vit.norm, "out")
            return (self.vit.blocks[idx - 1], "out")
        if stage == "vq":
            if idx == 0:
                return (self.vq.encoder, "out", _bchw_to_bhwc)
            if idx == 1:
                return (self.vq.quant_conv, "out", _bchw_to_bhwc)
            if idx == 2:
                return (self.vq.quantize, "out", lambda out: _bchw_to_bhwc(out[0]))
            if idx == 3:
                return (self.gen_embed, "out")
        raise ValueError(f"unknown site {site!r}")

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(h))

    def logits(self, enc: Encoded) -> torch.Tensor:
        return self._run(enc).logits[0, enc.stages["llm"].pos.to(self.device)]

    def vocab(self) -> list[str]:
        pieces = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
        # DeepSeek-LLM uses ByteLevel BPE where U+0120 ('Ġ') marks a leading space.
        return [" " + p[1:] if p and p.startswith("Ġ") else (p or "") for p in pieces]


def _load_sharded_state(model_id: str, wanted_prefixes: set[str]) -> dict[str, dict[str, torch.Tensor]]:
    index_path = hf_hub_download(model_id, "pytorch_model.bin.index.json")
    weight_map: dict[str, str] = json.loads(Path(index_path).read_text())["weight_map"]
    unknown = {k.split(".")[0] for k in weight_map} - KNOWN_PREFIXES
    if unknown:
        raise ValueError(f"unexpected checkpoint prefixes: {sorted(unknown)}")

    by_shard: dict[str, list[str]] = {}
    for k, shard in weight_map.items():
        if k.split(".")[0] in wanted_prefixes:
            by_shard.setdefault(shard, []).append(k)

    buckets: dict[str, dict[str, torch.Tensor]] = {p: {} for p in wanted_prefixes}
    for shard, keys in sorted(by_shard.items()):
        shard_path = hf_hub_download(model_id, shard)
        sd = torch.load(shard_path, map_location="cpu", weights_only=True)
        for k in keys:
            prefix, _, rest = k.partition(".")
            buckets[prefix][rest] = sd[k]
        del sd
    return buckets


def _build_prompts(tokenizer, route: str, prompt: str, gen_prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
    boi = tokenizer.convert_tokens_to_ids("<begin_of_image>")
    eoi = tokenizer.convert_tokens_to_ids("<end_of_image>")
    placeholder = tokenizer.convert_tokens_to_ids("<image_placeholder>")
    if any(x is None or x < 0 for x in (boi, eoi, placeholder)):
        raise ValueError(f"missing image special tokens: boi={boi}, eoi={eoi}, placeholder={placeholder}")

    if route == "siglip":
        sft = f"{SYSTEM_UNDERSTANDING}\n\n<|User|>: <image_placeholder>\n{prompt}\n\n<|Assistant|>:"
        ids = tokenizer.encode(sft)
        hits = [i for i, tok in enumerate(ids) if tok == placeholder]
        if len(hits) != 1 or ids[0] != tokenizer.bos_token_id:
            raise ValueError(f"unexpected siglip prompt tokenization: bos={ids[0]}, hits={hits}")
        idx = hits[0]
        prefix = ids[:idx] + [boi]
        suffix = [eoi] + ids[idx + 1 :]
    else:
        sft = f"<|User|>: {gen_prompt}\n\n<|Assistant|>:<begin_of_image>"
        ids = tokenizer.encode(sft)
        if ids[0] != tokenizer.bos_token_id or ids[-1] != boi:
            raise ValueError(f"unexpected vq prompt tokenization: bos={ids[0]}, last={ids[-1]}, boi={boi}")
        prefix = ids
        suffix = [eoi]
    return torch.tensor([prefix], dtype=torch.long), torch.tensor([suffix], dtype=torch.long)


def make(
    model_id: str = "deepseek-ai/Janus-Pro-7B",
    route: str = "siglip",
    dtype: str = "bfloat16",
    device: str = "cuda",
    prompt: str = "Describe the image.",
    gen_prompt: str = "A photograph.",
) -> JanusPro:
    if route not in ("siglip", "vq"):
        raise ValueError(f"route must be 'siglip' or 'vq', got {route!r}")

    cfg = json.loads(Path(hf_hub_download(model_id, "config.json")).read_text())
    pre = json.loads(Path(hf_hub_download(model_id, "preprocessor_config.json")).read_text())
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<｜▁pad▁｜>"
    if tokenizer.bos_token_id is None:
        raise ValueError("tokenizer has no bos_token_id")

    image_size = int(pre["image_size"])
    min_size = int(pre.get("min_size", 14))
    bg = tuple(int(c) for c in pre.get("background_color", [127, 127, 127]))
    mean = tuple(float(c) for c in pre["image_mean"])
    std = tuple(float(c) for c in pre["image_std"])
    grid = image_size // 16

    wanted = {"language_model"} | ({"vision_model", "aligner"} if route == "siglip" else {"gen_vision_model", "gen_embed", "gen_aligner"})
    buckets = _load_sharded_state(model_id, wanted)

    lang_cfg = LlamaConfig(**cfg["language_config"])
    with init_empty_weights():
        llm = LlamaForCausalLM(lang_cfg)
    llm.load_state_dict(buckets["language_model"], strict=True, assign=True)
    if any(p.is_meta for p in llm.parameters()):
        raise ValueError("LLM parameters left unassigned by checkpoint")
    dt = getattr(torch, dtype)
    llm = llm.to(device=device, dtype=dt).eval()

    vit = aligner = vq = gen_embed = gen_aligner = None
    if route == "siglip":
        siglip_mod = _load_sibling("siglip_vit")
        vparams = cfg["vision_config"]["params"]
        vit = siglip_mod.create_siglip_vit(**vparams)
        vit.load_state_dict(
            {k.removeprefix("vision_tower."): v for k, v in buckets["vision_model"].items()},
            strict=True,
        )
        vit = vit.to(device=device, dtype=dt).eval()
        aligner = _mlp_projector(cfg["aligner_config"]["params"])
        aligner.load_state_dict(buckets["aligner"], strict=True)
        aligner = aligner.to(device=device, dtype=dt).eval()
    else:
        vq_mod = _load_sibling("vq_model")
        vq_cls_name = cfg["gen_vision_config"]["cls"]
        vq = vq_mod.VQ_models[vq_cls_name]()
        vq.load_state_dict(buckets["gen_vision_model"], strict=True)
        vq = vq.to(device=device, dtype=dt).eval()
        gv = cfg["gen_vision_config"]["params"]
        gen_embed = nn.Embedding(gv["image_token_size"], gv["n_embed"])
        gen_embed.load_state_dict(buckets["gen_embed"], strict=True)
        gen_embed = gen_embed.to(device=device, dtype=dt).eval()
        gen_aligner = _mlp_projector(cfg["gen_aligner_config"]["params"])
        gen_aligner.load_state_dict(buckets["gen_aligner"], strict=True)
        gen_aligner = gen_aligner.to(device=device, dtype=dt).eval()

    prefix_ids, suffix_ids = _build_prompts(tokenizer, route, prompt, gen_prompt)
    slug = re.sub(r"[^a-z0-9]+", "_", model_id.split("/")[-1].lower()).strip("_")
    name = f"{slug}_{route}"
    print(
        f"{name}: {image_size}px ({grid}x{grid}={grid * grid} tokens), "
        f"prefix={prefix_ids.shape[1]} tok, llm={len(llm.model.layers)}L",
        flush=True,
    )
    return JanusPro(
        name=name,
        route=route,
        llm=llm,
        tokenizer=tokenizer,
        prefix_ids=prefix_ids,
        suffix_ids=suffix_ids,
        image_size=image_size,
        grid=grid,
        min_size=min_size,
        bg=bg,
        mean=mean,
        std=std,
        device=device,
        dtype=dt,
        vit=vit,
        aligner=aligner,
        vq=vq,
        gen_embed=gen_embed,
        gen_aligner=gen_aligner,
    )
