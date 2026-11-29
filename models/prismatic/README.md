# Prismatic VLMs (encoder-prior axis)

Adapter project for the Prismatic checkpoints (`TRI-ML/prismatic-vlms` on the Hugging Face hub).
Same layout as `models/llava15`: its own `pyproject.toml` depending on `vlviz` by path, and an
`adapter.py` whose `make(...)` returns an object satisfying `vlviz.adapter.Adapter`.

`make(model_id=<hub folder>)`, e.g. `--arg model_id=siglip-224px+7b`. Covers the letterbox,
`gelu-mlp`, Vicuna-v1.5-7B checkpoints with a single timm backbone. The `prismatic` package is not
a dependency: the adapter builds the timm ViT (timm pinned to upstream's 0.9.10), the projector and
the LLM itself and loads the checkpoint's state dicts strictly (see the docstring in `adapter.py`).
Run name: `prismatic_<folder without +7b, non-alphanumerics as _>`.

Sites: `vit.0..vit.{depth-1}` (`vit.{depth-1}` feeds the projector; 23 for the ViT-L backbones,
26 for SigLIP so400m) and `llm.0..llm.32`. Image tokens: 256 (224px, patch 14), 196 (IN1K, patch 16),
576 (336px). Tokens on the letterbox padding have boxes outside [0, 1].

Offline prefetch (login node), besides the checkpoint folders:
`lmsys/vicuna-7b-v1.5` (`*.json`, `tokenizer.model`) and the timm repos
`timm/vit_large_patch14_clip_224.openai`, `timm/vit_large_patch14_clip_336.openai`,
`timm/ViT-SO400M-14-SigLIP`, `timm/vit_large_patch14_reg4_dinov2.lvd142m`,
`timm/vit_large_patch16_224.augreg_in21k_ft_in1k` (`*.json`, `*.safetensors`, `*.bin`).
