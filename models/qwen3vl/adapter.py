"""Qwen3-VL adapter (HF transformers).

Sites in depth order:
- vit.0..vit.{D}: ViT residual stream (vit.0 = input to block 0; vit.k = output of block k-1).
  For Qwen3-VL-8B (D=27, deepstack_visual_indexes=[8, 16, 24]), vit.9, vit.17, vit.25 feed
  deepstack_merger_list[0, 1, 2] and vit.27 feeds visual.merger -> llm.0.
- ds.0..ds.{K-1}: DeepStack merged injection vectors (outputs of visual.deepstack_merger_list[k]),
  each added to the visual positions of the LLM residual stream immediately after llm layer k.
- pre.0..pre.{K-1}: LLM residual stream at visual positions immediately BEFORE ds.k is added
  (outputs of language_model.layers[k]).
- llm.0..llm.{L}: LLM residual stream entering layer i (after ds.{i-1} for i in 1..K), and
  llm.{L} = output of the last layer (pre final norm, so unembed(llm.{L}) == model logits).

Conditions:
- zero_ds0, zero_ds1, zero_ds2, zero_ds_all: zero out the corresponding DeepStack merger output(s).
- mean_ds0, mean_ds1, mean_ds2, mean_ds_all (registered when `mean_path` is passed to `make`):
  replace the corresponding DeepStack merger output(s) with saved train-split mean vectors.
"""

from contextlib import ExitStack, contextmanager
import re

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from vlviz.adapter import Encoded, Stage
from vlviz.core.geometry import grid_boxes
from vlviz.hooks import patch


@contextmanager
def _patch_many(modules, fns):
    with ExitStack() as stack:
        for mod, fn in zip(modules, fns):
            stack.enter_context(patch(mod, fn))
        yield


def _default_name(model_id: str) -> str:
    base = model_id.rstrip("/").split("/")[-1].lower()
    m = re.match(r"qwen3[-_]?vl[-_](\d+b)", base)
    if m:
        return f"qwen3vl_{m.group(1)}"
    return re.sub(r"[^a-z0-9]+", "_", base).strip("_")


class Qwen3VL:
    def __init__(
        self,
        model,
        processor,
        name: str = "qwen3vl_8b",
        prompt: str = "Describe the image.",
        ds_means: list[torch.Tensor] | None = None,
    ):
        self.model, self.processor, self.name = model, processor, name
        self.device = model.device
        cfg = model.config
        vcfg, tcfg = cfg.vision_config, cfg.text_config

        self.visual = model.model.visual
        self.lm = model.model.language_model
        self.vit_blocks = self.visual.blocks
        self.deepstack_mergers = self.visual.deepstack_merger_list
        self.deepstack_indexes = list(vcfg.deepstack_visual_indexes)
        if not self.deepstack_indexes or len(self.deepstack_indexes) != len(self.deepstack_mergers):
            raise ValueError(
                f"expected matching deepstack_visual_indexes ({self.deepstack_indexes}) "
                f"and deepstack_merger_list ({len(self.deepstack_mergers)})"
            )
        self.llm_layers, self.norm, self.head = self.lm.layers, self.lm.norm, model.lm_head
        self.merge = int(vcfg.spatial_merge_size)
        self.image_token_id = int(cfg.image_token_id)

        n_vit = len(self.vit_blocks)
        n_ds = len(self.deepstack_mergers)
        n_llm = len(self.llm_layers)
        self.sites = (
            [f"vit.{i}" for i in range(n_vit + 1)]
            + [f"ds.{i}" for i in range(n_ds)]
            + [f"pre.{i}" for i in range(n_ds)]
            + [f"llm.{i}" for i in range(n_llm + 1)]
        )
        self.lens_sites = [f"llm.{i}" for i in range(n_llm + 1)]

        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        self.prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        self.conditions = {}
        zero = lambda x: torch.zeros_like(x)  # noqa: E731
        for k in range(n_ds):
            mod = self.deepstack_mergers[k]
            self.conditions[f"zero_ds{k}"] = lambda m=mod: patch(m, zero)
        self.conditions["zero_ds_all"] = lambda ms=list(self.deepstack_mergers): _patch_many(ms, [zero] * len(ms))

        if ds_means is not None:
            if len(ds_means) != n_ds:
                raise ValueError(f"expected {n_ds} DeepStack mean vectors, got {len(ds_means)}")
            self.ds_means = [mu.to(self.device, self.model.dtype).reshape(1, -1) for mu in ds_means]
            for k, mu in enumerate(self.ds_means):
                if mu.shape[-1] != tcfg.hidden_size:
                    raise ValueError(f"ds.{k} mean has dim {mu.shape[-1]}, expected {tcfg.hidden_size}")
                mod = self.deepstack_mergers[k]
                fn = lambda x, m=mu: m.to(x.device, x.dtype).expand_as(x)  # noqa: E731
                self.conditions[f"mean_ds{k}"] = lambda mod=mod, fn=fn: patch(mod, fn)
            fns = [lambda x, m=mu: m.to(x.device, x.dtype).expand_as(x) for mu in self.ds_means]  # noqa: E731
            self.conditions["mean_ds_all"] = lambda ms=list(self.deepstack_mergers), fns=fns: _patch_many(ms, fns)

    def encode(self, img):
        img = img.convert("RGB")
        inputs = self.processor(text=[self.prompt], images=[img], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        pos = (inputs["input_ids"][0] == self.image_token_id).nonzero().squeeze(1)
        t, grid_h, grid_w = (int(x) for x in inputs["image_grid_thw"][0].tolist())
        m = self.merge
        if t != 1 or grid_h % m != 0 or grid_w % m != 0:
            raise ValueError(f"unexpected image_grid_thw {(t, grid_h, grid_w)} for merge_size={m}")
        # Qwen2VLImageProcessor packs patches in m x m spatial-merge-block order:
        # (block_row, block_col, in_row, in_col), matching Qwen3VLVisionPatchMerger.
        vit_boxes = (
            grid_boxes(grid_h, grid_w)
            .reshape(grid_h // m, m, grid_w // m, m, 4)
            .permute(0, 2, 1, 3, 4)
            .reshape(-1, 4)
        )
        merged_boxes = grid_boxes(grid_h // m, grid_w // m)
        if len(pos) != len(merged_boxes):
            raise ValueError(f"{len(pos)} image tokens in prompt vs {len(merged_boxes)} merged grid cells")
        vit_pos = torch.arange(len(vit_boxes), dtype=torch.long)
        ds_pos = torch.arange(len(merged_boxes), dtype=torch.long)
        return Encoded(
            inputs,
            {
                "vit": Stage(vit_pos, vit_boxes),
                "ds": Stage(ds_pos, merged_boxes),
                "pre": Stage(pos, merged_boxes),
                "llm": Stage(pos, merged_boxes),
            },
        )

    def encode_text(self, texts):
        """Text only, for `vlviz textlens`: right-padded captions with position 0 excluded
        (Qwen3 has no automatic BOS; position 0 is excluded as the attention-sink slot)."""
        tok = self.processor.tokenizer
        side, tok.padding_side = tok.padding_side, "right"
        try:
            t = tok(list(texts), return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        finally:
            tok.padding_side = side
        keep = t.attention_mask.bool()
        keep[:, 0] = False
        return Encoded(
            {"input_ids": t.input_ids, "attention_mask": t.attention_mask},
            {"llm": Stage(keep.flatten().nonzero().squeeze(1), None)},
        )

    def forward(self, enc):
        if "pixel_values" not in enc.inputs:
            self.lm(**enc.inputs, use_cache=False)
        else:
            self.model.model.rope_deltas = None
            self.model.model(**enc.inputs, use_cache=False)

    def tap(self, site):
        stage, idx = site.split(".")
        i = int(idx)
        if stage == "vit":
            return (self.vit_blocks[0], "in") if i == 0 else (self.vit_blocks[i - 1], "out")
        if stage == "ds":
            return (self.deepstack_mergers[i], "out")
        if stage == "pre":
            return (self.llm_layers[i], "out")
        if stage == "llm":
            # Layer i input captures the residual stream AFTER ds.{i-1} is added for i in 1..K.
            return (self.llm_layers[i], "in") if i < len(self.llm_layers) else (self.llm_layers[-1], "out")
        raise ValueError(f"unknown site {site!r}")

    def unembed(self, h):
        return self.head(self.norm(h))

    def logits(self, enc):
        self.model.model.rope_deltas = None
        return self.model(**enc.inputs, use_cache=False).logits[0, enc.stages["llm"].pos]

    def vocab(self):
        tok = self.processor.tokenizer
        pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
        return [" " + p[1:] if (p and p.startswith("Ġ")) else (p or "") for p in pieces]


def _load_means(path: str, n_ds: int) -> list[torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        keys = [f"ds.{k}" for k in range(n_ds)]
        if all(k in obj for k in keys):
            return [obj[k] for k in keys]
        if all(k in obj for k in range(n_ds)):
            return [obj[k] for k in range(n_ds)]
        raise ValueError(f"mean_path {path!r} missing keys {keys}; found {sorted(map(str, obj))}")
    if isinstance(obj, (list, tuple)) and len(obj) == n_ds:
        return list(obj)
    raise ValueError(f"unsupported mean_path payload type {type(obj).__name__} in {path!r}")


def make(
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    dtype: str = "bfloat16",
    device: str = "cuda",
    mean_path: str | None = None,
    name: str | None = None,
    prompt: str = "Describe the image.",
    min_pixels: int | None = None,
    max_pixels: int | None = None,
):
    proc_kwargs = {}
    if min_pixels is not None:
        proc_kwargs["min_pixels"] = int(min_pixels)
    if max_pixels is not None:
        proc_kwargs["max_pixels"] = int(max_pixels)
    processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=getattr(torch, dtype),
        device_map=device,
    )
    n_ds = len(model.config.vision_config.deepstack_visual_indexes)
    ds_means = _load_means(mean_path, n_ds) if mean_path else None
    adapter = Qwen3VL(model.eval(), processor, name=name or _default_name(model_id), prompt=prompt, ds_means=ds_means)
    print(
        f"qwen3vl {adapter.name}: vit={len(adapter.vit_blocks)} deepstack={adapter.deepstack_indexes} "
        f"llm={len(adapter.llm_layers)} sites={len(adapter.sites)} conditions={sorted(adapter.conditions)}",
        flush=True,
    )
    return adapter
