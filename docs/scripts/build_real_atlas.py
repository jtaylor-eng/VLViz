#!/usr/bin/env python3
"""Assemble 19 rescored per-model JSON files into docs/data/atlas_data.json (real data only)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEPTHS = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]

METRICS_META = {
    "semantic_acc": {
        "readout": "semantic",
        "label": "Per-Cell Accuracy",
        "short": "Semantic Acc",
        "unit": "",
        "format": ".3f",
        "fixed_domain": [0.25, 0.90],
        "diff_domain": [-0.25, 0.25],
        "higher_better": True,
        "description": "Fraction of foreground COCO mask cells classified into the ground-truth object category at each (LLM depth, 1D visual sequence position).",
    },
    "semantic_margin": {
        "readout": "semantic",
        "label": "Local Margin (within − major)",
        "short": "Local Margin",
        "unit": "",
        "format": "+.3f",
        "fixed_domain": [-0.15, 0.28],
        "diff_domain": [-0.18, 0.18],
        "higher_better": True,
        "description": "Within-image classification accuracy minus per-image majority-class baseline (Protocol v2 local semantic readout).",
    },
    "dense_r2_mean": {
        "readout": "dense",
        "label": "Cell-Mean RGB R²",
        "short": "Dense R² (mean)",
        "unit": "",
        "format": ".3f",
        "fixed_domain": [0.10, 0.98],
        "diff_domain": [-0.35, 0.35],
        "higher_better": True,
        "description": "Closed-form ridge R² reconstructing cell-average RGB color from each visual token representation.",
    },
    "dense_r2_detail": {
        "readout": "dense",
        "label": "Residual Detail R²",
        "short": "Dense R² (detail)",
        "unit": "",
        "format": ".3f",
        "fixed_domain": [0.00, 0.55],
        "diff_domain": [-0.35, 0.35],
        "higher_better": True,
        "description": "Closed-form ridge R² reconstructing within-cell high-frequency pixel residuals beyond the cell mean.",
    },
    "lens_logit": {
        "readout": "verbalize",
        "label": "Logit Lens Top-5 Hit",
        "short": "Logit Lens Top-5",
        "unit": "",
        "format": ".3f",
        "fixed_domain": [0.00, 0.33],
        "diff_domain": [-0.22, 0.22],
        "higher_better": True,
        "description": "Untuned unembedding (logit lens) top-5 hit rate on ground-truth COCO object names and synonyms.",
    },
    "lens_text": {
        "readout": "verbalize",
        "label": "Text-Tuned Lens Top-5 Hit",
        "short": "Text Lens Top-5",
        "unit": "",
        "format": ".3f",
        "fixed_domain": [0.00, 0.26],
        "diff_domain": [-0.16, 0.16],
        "higher_better": True,
        "description": "Caption-trained text-only tuned lens top-5 hit rate applied zero-shot to visual token positions.",
    },
}

GROUPS = [
    {
        "id": "group:all",
        "name": "All Models",
        "category": "Overview",
        "description": "Unweighted mean across all 19 model/route configurations in the 7-axis Protocol v2 atlas.",
        "filter": {},
    },
    {
        "id": "group:vit",
        "name": "Modular ViT",
        "category": "Input Integration",
        "description": "Models with a dedicated pretrained vision encoder (CLIP, SigLIP, DINOv2, IN1k, InternViT, Qwen3-ViT) projected into the LLM.",
        "filter": {"integration": "Modular ViT"},
    },
    {
        "id": "group:encoder_free",
        "name": "Encoder-Free",
        "category": "Input Integration",
        "description": "Models embedding raw patches or discrete VQ codes directly into the language transformer (Mono-InternVL-2B, NEO-2B, Janus-Pro VQ, Chameleon-7B).",
        "filter": {"integration": "Encoder-Free"},
    },
    {
        "id": "group:strictly_causal",
        "name": "Strictly Causal",
        "category": "Sequence Mixing",
        "description": "Early-fusion autoregressive visual processing with strictly causal attention from token 0 onward (Chameleon-7B).",
        "filter": {"mixing": "Strictly Causal"},
    },
    {
        "id": "group:hybrid_causal",
        "name": "Hybrid (Bidir ViT + Causal LLM)",
        "category": "Sequence Mixing",
        "description": "Bidirectional vision encoding (or visual prefix) followed by causal self-attention inside the LLM.",
        "filter": {"mixing": "Hybrid Causal"},
    },
    {
        "id": "group:bidirectional",
        "name": "Native Bidirectional",
        "category": "Sequence Mixing",
        "description": "Bidirectional self-attention across all image tokens throughout the entire LLM depth (NEO-2B).",
        "filter": {"mixing": "Bidirectional"},
    },
    {
        "id": "group:continuous",
        "name": "Continuous Tokens",
        "category": "Token Representation",
        "description": "Continuous visual token embeddings entering the LLM.",
        "filter": {"tokens": "Continuous"},
    },
    {
        "id": "group:vq",
        "name": "Discrete VQ Tokens",
        "category": "Token Representation",
        "description": "Discrete vector-quantized image codebooks fed into the LLM (Janus-Pro VQ route, Chameleon-7B).",
        "filter": {"tokens": "Discrete VQ"},
    },
    {
        "id": "group:understanding",
        "name": "Understanding Objective",
        "category": "Output Objective",
        "description": "Models trained primarily for visual-to-text understanding and instruction following.",
        "filter": {"objective": "Understanding"},
    },
    {
        "id": "group:generation",
        "name": "Generation / Unified Objective",
        "category": "Output Objective",
        "description": "Models tuned or unified with image generation heads (HiDream-O1-8B, Janus-Pro VQ, Chameleon-7B).",
        "filter": {"objective": "Generation"},
    },
]

PRESETS = [
    {
        "id": "ef_vs_vit",
        "label": "Encoder-Free vs. Modular ViT",
        "primary": "group:encoder_free",
        "compare": "group:vit",
        "viewMode": "diff",
        "metric": "dense_r2_detail",
        "note": "Encoder-free models enter llm.0 with high pixel detail intact and shed it inside the LLM, whereas Modular ViT models have already discarded pixel residuals inside the vision encoder.",
    },
    {
        "id": "causal_ramp",
        "label": "Causal Ramp (Chameleon-7B)",
        "primary": "chameleon_7b",
        "compare": "none",
        "viewMode": "single",
        "metric": "semantic_acc",
        "note": "Under strictly causal attention, early visual tokens (top of y-axis) lack downstream context while later tokens (bottom) climb sharply in semantic accuracy across mid-LLM layers.",
    },
    {
        "id": "bidir_neo",
        "label": "Bidirectional Symmetry (NEO-2B)",
        "primary": "neo2b",
        "compare": "chameleon_7b",
        "viewMode": "diff",
        "metric": "semantic_acc",
        "note": "Comparing native bidirectional NEO-2B against strictly causal Chameleon-7B highlights the top-of-sequence advantage where bidirectional image attention removes the causal blind spot.",
    },
    {
        "id": "vq_rebound",
        "label": "Discrete VQ Rebound (Janus-Pro)",
        "primary": "janus_pro_7b_vq",
        "compare": "janus_pro_7b_siglip",
        "viewMode": "diff",
        "metric": "dense_r2_detail",
        "note": "On the same Janus-Pro-7B LLM, discrete VQ tokens rebound strongly in pixel detail through early-to-mid LLM self-attention while remaining non-verbalizable.",
    },
    {
        "id": "gen_collapse",
        "label": "Generation Collapse (HiDream vs. Qwen3)",
        "primary": "hidream_o1_8b",
        "compare": "qwen3vl_8b",
        "viewMode": "diff",
        "metric": "lens_logit",
        "note": "Generation-tuning Qwen3-VL-8B (HiDream-O1-8B) suppresses late-layer verbalization and collapses semantic readout at the final LLM layer.",
    },
    {
        "id": "deepstack_spike",
        "label": "DeepStack Injection (Qwen3-VL-8B)",
        "primary": "qwen3vl_8b",
        "compare": "llava15_7b",
        "viewMode": "diff",
        "metric": "dense_r2_detail",
        "note": "Continual multi-scale ViT injection (DeepStack) produces a localized early-LLM spike in residual pixel detail around 12.5% depth.",
    },
]

# Curated catalog in display order matching all 7 axes of final_experiment_results.pdf
MODEL_SPECS = [
    ("llava15_7b", "LLaVA-1.5-7B (CLIP 336)", "LLaVA-1.5-7B", "Axis 1 & 7 · Reference", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "CLIP-ViT-L/14 @ 336px (Vicuna-1.5-7B)",
     "Canonical modular VLM: semantic representations enter llm.0 formed, with a mild causal sequence ramp and strong late-layer verbalization."),
    ("prismatic_clip_224px", "CLIP-ViT-L 224 (Vicuna-7B)", "CLIP 224", "Axis 1 · Encoder Prior", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "CLIP-ViT-L/14 @ 224px (Prismatic)",
     "Contrastive language-aligned encoder prior: strong mid-LLM local semantics and late logit-lens verbalizability."),
    ("prismatic_siglip_224px", "SigLIP-SO400M 224 (Vicuna-7B)", "SigLIP 224", "Axis 1 · Encoder Prior", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "SigLIP-SO400M/14 @ 224px (Prismatic)",
     "Language-aligned sigmoid contrastive prior: top Axis-1 local semantic margin, cell-mean color retention, and verbalization."),
    ("prismatic_dinov2_224px", "DINOv2-ViT-L 224 (Vicuna-7B)", "DINOv2 224", "Axis 1 · Encoder Prior", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "DINOv2-ViT-L/14 reg4 @ 224px (Prismatic)",
     "Self-supervised visual prior: preserves strong dense geometry and local semantics, while staying near-zero on untuned logit-lens verbalization."),
    ("prismatic_in1k_224px", "IN1k-ViT-L 224 (Vicuna-7B)", "IN1k ViT 224", "Axis 1 · Encoder Prior", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "ImageNet-1k ViT-L/16 @ 224px (Prismatic)",
     "Supervised ImageNet prior: solid semantic discrimination and moderate late verbalization."),
    ("prismatic_one_stage", "CLIP-ViT-L 336 Frozen (Vicuna-7B)", "CLIP 336 Frozen", "Axis 1 · Encoder Prior", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "CLIP-ViT-L/14 @ 336px frozen (Prismatic)",
     "One-stage Prismatic VLM with frozen CLIP-336 backbone (576 visual tokens)."),
    ("prismatic_full_ft_one_stage", "CLIP-ViT-L 336 Full-FT (Vicuna-7B)", "CLIP 336 Full-FT", "Axis 1 · Encoder Prior", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "CLIP-ViT-L/14 @ 336px unfrozen (Prismatic)",
     "End-to-end fine-tuned CLIP-336 backbone + Vicuna-7B LLM (576 visual tokens)."),
    ("mini_internvl_2b", "Mini-InternVL-2B (Modular ViT)", "Mini-InternVL-2B", "Axis 2 · Input Integration", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "InternViT-300M (dynamic multi-tile)",
     "Modular ViT counterpart to Mono-InternVL-2B sharing the InternLM2-1.8B backbone."),
    ("mono_internvl_2b", "Mono-InternVL-2B (Encoder-Free)", "Mono-InternVL-2B", "Axis 2 · Input Integration", "Encoder-Free", "Hybrid Causal", "Continuous", "Understanding", "None (linear patch embed + visual-expert FFNs)",
     "Encoder-free monolithic VLM: enters llm.0 with raw pixel detail intact and builds semantic recognition across visual-expert FFN layers."),
    ("qwen3vl_2b", "Qwen3-VL-2B (ViT + DeepStack)", "Qwen3-VL-2B", "Axis 2 · Input Integration", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "Qwen3-ViT + 3-layer DeepStack",
     "Compact modular ViT with early-layer DeepStack feature injection, paired against NEO-2B."),
    ("neo2b", "NEO-2B (Encoder-Free Bidirectional)", "NEO-2B", "Axis 2 & 7 · Encoder-Free + Bidir", "Encoder-Free", "Bidirectional", "Continuous", "Understanding", "None (12 visual pre-buffer + 28 unified LLM layers, bidir mask)",
     "Encoder-free with native bidirectional image attention: raw pixels at llm.0 and flat, symmetric sequence-position profile without a causal ramp."),
    ("qwen3vl_8b", "Qwen3-VL-8B-Instruct (DeepStack)", "Qwen3-VL-8B", "Axis 3 & 6 · DeepStack / Understanding", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "Qwen3-ViT + 3-layer DeepStack",
     "8B understanding baseline with DeepStack continual injection; shows early-LLM residual detail spike and strong late verbalization."),
    ("hidream_o1_8b", "HiDream-O1-Image-8B (Generation)", "HiDream-O1-8B", "Axis 6 · Output Objective", "Modular ViT", "Hybrid Causal", "Continuous", "Generation", "Qwen3-ViT (generation-tuned LLM)",
     "Generation-tuned counterpart of Qwen3-VL-8B: exhibits late-layer de-verbalization and final-layer semantic collapse."),
    ("internvl35_8b_f256", "InternVL3.5-8B-Flash (256 tok/tile)", "InternVL3.5 (256)", "Axis 4 · Token Compression", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "InternViT-300M (force_256)",
     "Uncompressed 256 tokens/tile route of InternVL3.5-8B-Flash."),
    ("internvl35_8b_f64", "InternVL3.5-8B-Flash (64 tok/tile)", "InternVL3.5 (64)", "Axis 4 · Token Compression", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "InternViT-300M (force_64, 4× compressed)",
     "4× compressed 64 tokens/tile route of InternVL3.5-8B-Flash."),
    ("internvl35_8b_router", "InternVL3.5-8B-Flash (Native Router)", "InternVL3.5 (Router)", "Axis 4 · Token Compression", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "InternViT-300M (dynamic router)",
     "Adaptive visual token routing between 256 and 64 tokens per tile."),
    ("janus_pro_7b_siglip", "Janus-Pro-7B (SigLIP Route)", "Janus-Pro SigLIP", "Axis 5 · Token Representation", "Modular ViT", "Hybrid Causal", "Continuous", "Understanding", "SigLIP-L/16 @ 384px (understanding route)",
     "Continuous understanding pathway of Janus-Pro-7B: high local semantics and strong late verbalization."),
    ("janus_pro_7b_vq", "Janus-Pro-7B (Discrete VQ Route)", "Janus-Pro VQ", "Axis 5 · Token Representation", "Encoder-Free", "Hybrid Causal", "Discrete VQ", "Generation", "VQ-GAN 16384-code codebook (generation route)",
     "Discrete VQ pathway on the same Janus-Pro-7B LLM: pixel detail rebounds in early-to-mid LLM layers via self-attention; non-verbalizable."),
    ("chameleon_7b", "Chameleon-7B (Strictly Causal VQ)", "Chameleon-7B", "Axis 7 · Sequence Mixing", "Encoder-Free", "Strictly Causal", "Discrete VQ", "Generation", "None (8192-code VQ tokenizer, strictly causal LLM)",
     "Early-fusion strictly causal VQ transformer: pronounced top-to-bottom sequence gradient across LLM depth."),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build real docs/data/atlas_data.json from rescored per-model JSONs.")
    ap.add_argument("--raw-dir", type=Path, required=True, help="Directory holding <id>.json files from rescore_atlas.py")
    ap.add_argument("-o", "--out", type=Path, default=Path("docs/data/atlas_data.json"))
    args = ap.parse_args()

    models = []
    worst_parity = 0.0
    missing = []

    for spec in MODEL_SPECS:
        mid, name, short, axis, integration, mixing, tokens, objective, encoder, summary = spec
        p = args.raw_dir / f"{mid}.json"
        if not p.is_file():
            missing.append(mid)
            continue
        raw = json.loads(p.read_text())
        for v in raw.get("parity_max_abs_diff", {}).values():
            if v is not None and v > worst_parity:
                worst_parity = v

        n_tok = int(raw["n_tokens_median"])
        grid_side = max(1, round(math.sqrt(n_tok)))

        metrics_clean = {k: raw["metrics"][k] for k in METRICS_META}
        spatial_clean = {k: raw["spatial"][k] for k in METRICS_META}

        models.append({
            "id": mid,
            "name": name,
            "short": short,
            "axis": axis,
            "meta": {
                "integration": integration,
                "mixing": mixing,
                "tokens": tokens,
                "objective": objective,
                "n_layers": int(raw["n_layers"]),
                "n_tokens": n_tok,
                "n_tokens_range": [int(raw["n_tokens_min"]), int(raw["n_tokens_max"])],
                "grid_side": grid_side,
                "encoder": encoder,
            },
            "site_labels": raw["sites"],
            "summary": summary,
            "metrics": metrics_clean,
            "spatial": spatial_clean,
            "aggregates": {k: [raw["aggregates"][k][s] for s in raw["sites"]] for k in METRICS_META},
            "parity_max_abs_diff": raw.get("parity_max_abs_diff", {}),
        })

    if missing:
        raise SystemExit(f"Missing rescored model JSONs: {missing}")

    atlas = {
        "schema_version": "1.0",
        "is_sample": False,
        "source_note": f"Real Protocol v2 data rescored from saved probes.pt on COCO val2017 test split (split_seed=0, n=1,000 images, 19 models, 24 1D visual-token sequence bins; max site-aggregate diff vs metrics.csv = {worst_parity:.6f}).",
        "depths": DEPTHS,
        "n_seq_bins": 24,
        "metrics_meta": METRICS_META,
        "groups": GROUPS,
        "presets": PRESETS,
        "models": models,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(atlas, separators=(",", ":")))
    print(f"Wrote {args.out} ({len(models)} real models, worst parity diff={worst_parity:.6f}, {args.out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
