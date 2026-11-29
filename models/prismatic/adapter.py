"""Prismatic VLMs (hub repo TRI-ML/prismatic-vlms), loaded without the `prismatic` package.

What is reproduced here was read from github.com/TRI-ML/prismatic-vlms at 874c5bb
(prismatic/models/{load.py, vlms/prismatic.py, backbones/vision/base_vision.py,
backbones/llm/{base_llm,llama2}.py}, prismatic/util/nn_utils.py) and each checkpoint's config.json:
- vision: a timm ViT (timm pinned to upstream's 0.9.10), `get_intermediate_layers(n={depth - 2})`:
  the patch tokens of the SECOND-TO-LAST block, prefix tokens (CLS, registers) dropped, no final norm.
- image transform "letterbox": pad to square with the rounded normalization mean, resize the
  shortest edge to the model size (bicubic), center crop, normalize.
- projector "gelu-mlp": Linear, GELU, Linear.
- LLM: LlamaForCausalLM built from the base config with the vocab padded to a multiple of 64
  (one <PAD> token added), weights from the checkpoint.
- sequence: [BOS] + image patches + the rest of the prompt, so image tokens are LLM positions
  1..N and all prompt text comes after them (it cannot influence the image positions).
The vision weights come from timm's pretrained hub files unless the checkpoint carries a
"vision_backbone" entry (fine-tuned backbones), in which case that is loaded strictly.
(Upstream `PrismaticVLM.from_pretrained` at 874c5bb loads only projector and LLM.)

Sites: vit.0..vit.{depth-1} (residual stream; vit.{depth-1} is what the projector reads) and
llm.0..llm.{L} (pre final norm)."""

import json
import re

import huggingface_hub
import torch
from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download

if not hasattr(huggingface_hub, "repo_type_and_id_from_hf_id"):
    # timm 0.9.10 imports this name (used only by its upload path) and silently disables all
    # hub loading when it is missing; current huggingface_hub no longer exports it.
    huggingface_hub.repo_type_and_id_from_hf_id = None
import timm  # noqa: E402
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TVF
from transformers import AutoConfig, AutoTokenizer, LlamaForCausalLM

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes

HUB_REPO = "TRI-ML/prismatic-vlms"
# vision_backbone_id -> (timm name, image size, act_layer override), from upstream's registries.
VISION = {
    "clip-vit-l": ("vit_large_patch14_clip_224.openai", 224, "quick_gelu"),
    "clip-vit-l-336px": ("vit_large_patch14_clip_336.openai", 336, "quick_gelu"),
    "siglip-vit-so400m": ("vit_so400m_patch14_siglip_224", 224, None),
    "dinov2-vit-l": ("vit_large_patch14_reg4_dinov2.lvd142m", 224, None),
    "in1k-vit-l": ("vit_large_patch16_224.augreg_in21k_ft_in1k", 224, None),
}
LLM = {"vicuna-v15-7b": "lmsys/vicuna-7b-v1.5"}
SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


def letterbox(img, size: int, fill: tuple[int, int, int]):
    """Upstream's letterbox transform up to (not including) normalization. Returns the
    size x size PIL image and its extent (x0, y0, x1, y1) in normalized coordinates of `img`."""
    w, h = img.size
    m = max(w, h)
    px, py = int((m - w) / 2), int((m - h) / 2)  # LetterboxPad; the padded image can be 1 px off square
    out = TVF.pad(img, (px, py, px, py), fill=fill, padding_mode="constant")
    pw, ph = out.size
    out = TVF.resize(out, size, interpolation=InterpolationMode.BICUBIC)  # shortest edge -> size
    rw, rh = out.size
    left, top = int(round((rw - size) / 2.0)), int(round((rh - size) / 2.0))  # torchvision center_crop
    out = TVF.center_crop(out, size)
    sx, sy = rw / pw, rh / ph
    region = ((left / sx - px) / w, (top / sy - py) / h, ((left + size) / sx - px) / w, ((top + size) / sy - py) / h)
    return out, region


class Prismatic:
    conditions: dict = {}

    def __init__(self, name, vit, projector, llm, tokenizer, size, mean, std, prompt, device, dtype):
        self.name, self.vit, self.projector, self.llm, self.tokenizer = name, vit, projector, llm, tokenizer
        self.model = nn.ModuleDict({"vit": vit, "projector": projector, "llm": llm})
        self.device, self.dtype = torch.device(device), dtype
        self.size, self.mean, self.std = size, mean, std
        self.fill = tuple(int(x * 255) for x in mean)
        self.read = len(vit.blocks) - 2  # index of the block whose output feeds the projector
        self.prefix = vit.num_prefix_tokens
        self.grid = vit.patch_embed.grid_size  # (rows, cols)
        self.llm_layers, self.norm, self.head = llm.model.layers, llm.model.norm, llm.lm_head
        self.sites = [f"vit.{i}" for i in range(self.read + 2)] + [f"llm.{i}" for i in range(len(self.llm_layers) + 1)]
        self.lens_sites = [s for s in self.sites if s.startswith("llm.")]
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        if ids[0, 0] != tokenizer.bos_token_id or (ids[0, 1:] == tokenizer.bos_token_id).any():
            raise ValueError("the tokenizer must put exactly one BOS first; image patches go right after it")
        self.input_ids = ids.to(self.device)

    def encode(self, img):
        img = img.convert("RGB")
        sq, region = letterbox(img, self.size, self.fill)
        pixels = TVF.normalize(TVF.to_tensor(sq), self.mean, self.std)[None].to(self.device, self.dtype)
        boxes = grid_boxes(self.grid[0], self.grid[1], region)
        n = len(boxes)
        stages = {"vit": Stage(self.prefix + torch.arange(n), boxes), "llm": Stage(1 + torch.arange(n), boxes)}
        return Encoded({"pixel_values": pixels}, stages)

    def _run(self, enc):
        feats = self.vit.get_intermediate_layers(enc.inputs["pixel_values"], n={self.read})[0]  # as upstream
        patches = self.projector(feats)
        emb = self.llm.get_input_embeddings()(self.input_ids)
        return self.llm(inputs_embeds=torch.cat([emb[:, :1], patches, emb[:, 1:]], 1), use_cache=False)

    def encode_text(self, texts):
        """Text only, for `vlviz textlens`: [BOS] + text per row, right padded (causal attention,
        so padding cannot reach the text). The "llm" stage is every text position after BOS."""
        tok = self.tokenizer(list(texts), return_tensors="pt", padding=True).to(self.device)
        if (tok.input_ids[:, 0] != self.tokenizer.bos_token_id).any():
            raise ValueError("expected BOS first in every row")
        keep = tok.attention_mask.bool()
        keep[:, 0] = False
        return Encoded({"input_ids": tok.input_ids, "attention_mask": tok.attention_mask}, {"llm": Stage(keep.flatten().nonzero().squeeze(1), None)})

    def forward(self, enc):
        if "input_ids" in enc.inputs:  # text only (encode_text): the LLM alone
            self.llm(**enc.inputs, use_cache=False)
        else:
            self._run(enc)

    def tap(self, site):
        stage, i = site.split(".")
        layers = self.vit.blocks if stage == "vit" else self.llm_layers
        return (layers[0], "in") if i == "0" else (layers[int(i) - 1], "out")

    def unembed(self, h):
        return self.head(self.norm(h))

    def logits(self, enc):
        return self._run(enc).logits[0, enc.stages["llm"].pos.to(self.device)]

    def vocab(self):
        pieces = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
        return [" " + p[1:] if p.startswith("▁") else p for p in pieces]


def build_vit(vision_id):
    timm_name, size, act = VISION[vision_id]
    kwargs = {"act_layer": act} if act else {}
    vit = timm.create_model(timm_name, pretrained=True, num_classes=0, img_size=size, **kwargs)
    cfg = timm.data.resolve_model_data_config(vit)
    if cfg["interpolation"] != "bicubic":
        raise ValueError(f"adapter assumes a bicubic resize, {timm_name} wants {cfg['interpolation']}")
    return vit, size, tuple(cfg["mean"]), tuple(cfg["std"])


def build_llm(hub_path, max_length=2048):
    tokenizer = AutoTokenizer.from_pretrained(hub_path, model_max_length=max_length, padding_side="right")
    tokenizer.add_special_tokens({"pad_token": "<PAD>"})
    config = AutoConfig.from_pretrained(hub_path)
    config.vocab_size = -(-len(tokenizer) // 64) * 64  # resize_token_embeddings(len, pad_to_multiple_of=64)
    config.pad_token_id = tokenizer.pad_token_id
    with init_empty_weights():  # parameters are assigned from the checkpoint below
        llm = LlamaForCausalLM(config)
    return llm, tokenizer


def make(model_id="clip-224px+7b", dtype="bfloat16", device="cuda", prompt="Describe the image."):
    cfg = json.load(open(hf_hub_download(HUB_REPO, f"{model_id}/config.json")))["model"]
    if cfg["image_resize_strategy"] != "letterbox" or not cfg["arch_specifier"].endswith("gelu-mlp"):
        raise ValueError(f"adapter covers letterbox + gelu-mlp only, got {cfg['image_resize_strategy']}, {cfg['arch_specifier']}")
    if "fused" in cfg["arch_specifier"]:
        raise ValueError("fused projectors are not implemented")
    path = hf_hub_download(HUB_REPO, f"{model_id}/checkpoints/latest-checkpoint.pt")
    try:
        state = torch.load(path, map_location="cpu", mmap=True)["model"]
    except RuntimeError:  # not a zipfile checkpoint
        state = torch.load(path, map_location="cpu")["model"]
    # Entries with parameters must all be accounted for (the released files also carry an
    # empty "downsampler" entry that no module at 874c5bb reads).
    extra = {k for k, v in state.items() if len(v)} - {"projector", "llm_backbone", "vision_backbone"}
    if extra or not {"projector", "llm_backbone"} <= set(state):
        raise ValueError(f"unexpected checkpoint entries: { {k: len(v) for k, v in state.items()} }")

    vit, size, mean, std = build_vit(cfg["vision_backbone_id"])
    vision_from = "timm pretrained"
    if state.get("vision_backbone"):
        vit.load_state_dict({k.removeprefix("featurizer."): v for k, v in state["vision_backbone"].items()}, strict=True)
        vision_from = "checkpoint"
    llm, tokenizer = build_llm(LLM[cfg["llm_backbone_id"]], cfg.get("llm_max_length", 2048))
    llm.load_state_dict({k.removeprefix("llm."): v for k, v in state["llm_backbone"].items()}, strict=True, assign=True)
    if any(p.is_meta for p in llm.parameters()):
        raise ValueError("LLM parameters left unassigned by the checkpoint")
    projector = nn.Sequential(nn.Linear(vit.embed_dim, llm.config.hidden_size), nn.GELU(), nn.Linear(llm.config.hidden_size, llm.config.hidden_size))
    projector.load_state_dict({k.removeprefix("projector."): v for k, v in state["projector"].items()}, strict=True)
    print(f"prismatic {model_id}: vision {cfg['vision_backbone_id']} ({vision_from}), {size}px letterbox, llm {cfg['llm_backbone_id']}", flush=True)

    dt = getattr(torch, dtype)
    name = "prismatic_" + re.sub(r"[^a-z0-9]+", "_", model_id.removesuffix("+7b"))
    text = f"{SYSTEM} USER: {prompt} ASSISTANT:"  # VicunaV15ChatPromptBuilder, one human turn
    adapter = Prismatic(name, vit.to(device, dt).eval(), projector.to(device, dt).eval(), llm.to(device, dt).eval(), tokenizer, size, mean, std, text, device, dt)
    return adapter
