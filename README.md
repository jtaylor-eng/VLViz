<div align="center">

# VLViz: Recognize, Reconstruct, Verbalize

**An Architectural Atlas for Where Multimodal Models Encode Perceptual Information**

[![Interactive Atlas](https://img.shields.io/badge/Interactive_Atlas-Live_Site-0052D9?style=for-the-badge)](https://jtaylor-eng.github.io/VLViz/)
[![Report PDF](https://img.shields.io/badge/Report-PDF_(4.9_MB)-1C2B33?style=for-the-badge)](https://jtaylor-eng.github.io/VLViz/report.pdf)
[![Research Logbook](https://img.shields.io/badge/Research-Logbook_%26_Records-2E7D32?style=for-the-badge)](research/README.md)

<br/>

<a href="https://jtaylor-eng.github.io/VLViz/">
  <img src="docs/teaser.png" alt="VLViz Framework, Perceptual Decoupling, and Signature Mechanisms" width="98%"/>
</a>

</div>

---

Modern multimodal LLMs span wildly different architectures—separate ViTs vs. encoder-free transformers, continuous patches vs. discrete VQ codes, continual multi-layer injection, adaptive token compression, pixel-space flow matching, and causal vs. bidirectional image attention. Yet most VLM interpretability work evaluates only LLaVA-style modular models.

**VLViz** is a model-agnostic probing and causal-intervention harness that maps how **17 open-weight models / 18 native pathways** across **7 architectural design axes** encode perceptual information across layer depth and 2D sequence position on held-out COCO `val2017` (`3k / 1k / 1k` train/val/test, 3 split seeds, ~81 GPU-h).

## Three Decoupled Perceptual Readouts

Every visual token is probed across normalized encoder and LLM depth on three deliberately simple, confound-controlled readouts:

1. **Recognize (Local Semantics):** L-BFGS multinomial logistic regression over COCO instance masks ($\ge 50\%$ cell coverage, removing ~61.6% bounding-box background leakage). Reports `macro-F1` against a mask-only context oracle and **local semantic margin** (`within_acc - within_major`) to isolate per-patch identity from majority-class priors.
2. **Reconstruct (Dense Pixels):** Closed-form ridge regression predicting per-token RGB patches, orthogonally decomposed into cell-mean color ($R^2_{\text{mean}}$) and within-cell fine detail ($R^2_{\text{detail}}$), paired with 2048-GELU MLP nonlinear capacity controls.
3. **Verbalize (Vocabulary Alignment):** Top-5 object-name hit under both the untrained **logit lens** and a disjoint **text-trained tuned lens** (fit exclusively on COCO `captions_train2017`), with shuffled-class baselines.

## Headline Mechanistic Discoveries

- **Causal LLM layers spontaneously implement an implicit neural VQ decoder (Axis 5):** Inside `Janus-Pro-7B`'s identical `DeepSeek-LLM-7B` weights, continuous SigLIP stays semantic and verbalizable with near-zero pixel detail, whereas discrete VQ *rebounds* sharply in pixel detail from `llm.0 → llm.8` ($R^2_{\text{detail}}: 0.174 \to 0.428$). A 16,384-code empirical-Bayes lookup and a 30-layer self-only attention mask prove **98.9%** of this rebound comes from cross-token causal self-attention—nonlinearly recovering **97.7%** of LlamaGen's native `vq.decode`.
- **Distilled token compressors inject into orthogonal subspaces unified by depth (Axis 4):** In `InternVL3.5-8B-Flash`, the distilled 64-token projector (`mlp2`) enters `llm.0` nearly orthogonal ($\cos = +0.0006$, $4.1\times$ norm mismatch) to the 256-token branch (`mlp1`), causing catastrophic zero-shot probe transfer before mid-to-late LLM layers rotate both branches into a shared linear basis ($\cos = +0.893$) with $\le 0.003$ cross-tile spillover. Adaptive routing cuts **38.7%** of visual tokens with zero F1 loss.
- **No encoder-free semantic tax—late visual-expert FFNs cause the drop (Axis 2):** Shared-weight pre-buffer `NEO-2B` tracks modular `Qwen3-VL-2B` on total depth and reaches full final-layer parity ($\Delta\text{margin} = +0.002$). By contrast, `Mono-InternVL-2B` trails `Mini-InternVL`; a same-weights expert-swap sweep reveals text FFNs act as near no-ops on visual tokens while late visual-expert FFNs ($L \ge 12$) trade local semantic separability for verbalizability.
- **DeepStack breaks the modular dense ceiling, yet late layers self-correct (Axes 3 & 6):** `Qwen3-VL-8B`'s DeepStack lifts early LLM $R^2_{\text{detail}}$ roughly $5\times$ (`0.044 → 0.211`), and 987-pair cross-image resample patching shows transient early semantic takeover (`P_donor = 0.679` at `llm.3`) followed by late self-correction back to the host (`0.091` at `llm.36`). Fine-tuning for pixel-space flow matching (`HiDream-O1-Image-8B`, with all 576.4M `visual.*` parameters bit-for-bit frozen) suppresses early DeepStack detail, retains late coarse color, and collapses 99.6% of visual tokens onto `<|boi_token|>` via a $10.8\times$ norm spike at `llm.36`.
- **Attention masks induce a strict three-tier spatial gradient (Axis 7):** Under `rot180` and `hflip` symmetry controls that cancel scene priors, bottom-minus-top semantic accuracy peaks at **+0.137** (`+40 pp` top-to-bottom climb) in strictly causal `Chameleon-7B`, **+0.023** in hybrid `LLaVA-1.5-7B`, and **+0.005** (95% CI straddling zero) in bidirectional `NEO-2B`.
- **Semantics do not imply verbalizability (Axis 1):** Across controlled Prismatic VLMs sharing `Vicuna-v1.5-7B`, self-supervised `DINOv2` achieves the highest linear semantic margin (`+0.154`) yet remains flat zero (`0.001`) under both logit and text-trained lenses.

## 7-Axis Architectural Atlas

Every experiment brief, hypothesis, pre-registered prediction, and outcome log lives in [`research/`](research/README.md):

| Axis | Models / Pathways | Controlled Comparison / Causal Intervention | Logbook |
| :--- | :--- | :--- | :--- |
| **Protocol** | `LLaVA-1.5-7B` + 6 Prismatic | Confound audit (`v1 → v2`), 2048-GELU MLP & lens controls | [brief](research/directions/readouts-v2.md) · [report](research/experiments/readouts-v2/REPORT.md) |
| **1. Encoder Prior** | Prismatic `CLIP`, `SigLIP`, `DINOv2`, `IN1k` (224px); `CLIP-336` frozen vs. full-ft | Shared `Vicuna-v1.5-7B` + identical recipe, vision backbone varied | [brief](research/directions/encoder-prior.md) · [report](research/experiments/encoder-prior/REPORT.md) |
| **2. Input Integration** | `Mini-InternVL-2B` vs. `Mono-InternVL-2B`; `Qwen3-VL-2B` vs. `NEO-2B` | Modular vs. encoder-free on total depth; `Mono` visual-expert FFN swap | [brief](research/directions/input-integration.md) · [report](research/experiments/input-integration/REPORT.md) |
| **3. Continual Injection** | `Qwen3-VL-8B-Instruct` (DeepStack) | 8-condition mean/zero ablation matrix + 987-pair cross-image resample patching | [brief](research/directions/continual-injection.md) · [report](research/experiments/continual-injection/REPORT.md) |
| **4. Token Compression** | `InternVL3.5-8B-Flash` | `force_256` vs. `force_64` vs. native `router`; subspace & spillover audit | [brief](research/directions/token-compression.md) · [report](research/experiments/token-compression/REPORT.md) |
| **5. Token Representation** | `Janus-Pro-7B` (SigLIP vs. VQ) | Same image via continuous vs. discrete route; 16k lookup + self-only attn mask | [brief](research/directions/token-representation.md) · [report](research/experiments/token-representation/REPORT.md) |
| **6. Output Objective** | `Qwen3-VL-8B` vs. `HiDream-O1-Image-8B` | Bit-for-bit frozen `visual.*` before/after pixel flow matching; cross-lens controls | [brief](research/directions/output-objective.md) · [report](research/experiments/output-objective/REPORT.md) |
| **7. Sequence Mixing** | `Chameleon-7B`, `LLaVA-1.5-7B`, `NEO-2B` | Strictly causal vs. hybrid vs. bidirectional under `none / hflip / rot180` | [brief](research/directions/sequence-mixing.md) · [report](research/experiments/sequence-mixing/REPORT.md) |

## Quickstart

Each model family runs in its own isolated [`uv`](https://docs.astral.sh/uv/) environment under `models/<family>/` so conflicting `transformers` / vision-backbone versions never collide with the core `vlviz` harness.

```bash
# 1. Verify an adapter against the VLViz contract (no dataset needed)
uv run --project models/llava15 vlviz check \
  --adapter models/llava15/adapter.py:make

# 2. Train a disjoint text-only tuned lens on COCO train2017 captions
uv run --project models/llava15 vlviz textlens \
  --adapter models/llava15/adapter.py:make \
  --site-preset 14 \
  --out runs/llava15/text_lens.pt

# 3. Run all three readouts (semantic, dense, verbalize) across 14 sites
uv run --project models/llava15 vlviz run \
  --adapter models/llava15/adapter.py:make \
  --site-preset 14 \
  --lens-mode logit,text \
  --text-lens runs/llava15/text_lens.pt \
  --split-seed 0 \
  --out runs/

# 4. Plot readout curves vs. normalized depth
uv run vlviz curves runs/llava15_7b/baseline/*/metrics.csv -o curves.png
```

### Adding a New Model

Core VLViz code (`src/vlviz/`) never imports any model class directly. To evaluate a new VLM, create `models/<name>/adapter.py` implementing the `Adapter` protocol in [`src/vlviz/adapter.py`](src/vlviz/adapter.py):
- `sites` and `lens_sites` — ordered readout hook names (`"<stage>.<i>"`).
- `encode(img)` — returns model inputs plus per-stage visual token indices (`pos`) and normalized `[0, 1]` patch boxes (`boxes`).
- `forward(enc)` — single-image forward pass; hooks capture hidden states automatically.
- `unembed(h)` and optional `conditions` — project residual states to vocabulary logits and register causal interventions.

Validate any new adapter with `vlviz check --adapter models/<name>/adapter.py:make`.

## Repository Structure

```text
.
├── docs/                  # Interactive companion site (GitHub Pages) & final report PDF
│   ├── index.html         # Representation Atlas + Token Microscope web app
│   ├── report.pdf         # Final report (Recognize, Reconstruct, Verbalize)
│   └── teaser.png         # Figure 1 overview graphic
├── models/                # 10 isolated model-family uv projects & VLViz adapters
│   ├── chameleon/         # Chameleon-7B (strictly causal discrete VQ)
│   ├── hidream_o1/        # HiDream-O1-Image-8B (pixel-space flow matching)
│   ├── internvl35_flash/  # InternVL3.5-8B-Flash (256/64/routed compression)
│   ├── janus_pro/         # Janus-Pro-7B (dual SigLIP + VQ pathways)
│   ├── llava15/           # LLaVA-1.5-7B
│   ├── mini_internvl/     # Mini-InternVL-Chat-2B-V1-5
│   ├── mono_internvl/     # Mono-InternVL-2B (visual-expert FFNs + swap hook)
│   ├── neo2b/             # NEO-2B (12-layer pre-buffer + bidirectional image attn)
│   ├── prismatic/         # Prismatic 7B suite (CLIP, SigLIP, DINOv2, IN1k, 336px)
│   └── qwen3vl/           # Qwen3-VL-2B / 8B (DeepStack ablations & resample patching)
├── research/              # Version-controlled experiment logbook (8 directions, 48 records)
│   ├── directions/        # Direction briefs, hypotheses, budgets, and job logs
│   └── experiments/       # Per-experiment records, RESULTS.md, REPORT.md, figures, scripts
├── src/vlviz/             # Core model-agnostic probing, lens, caching, and plotting harness
│   ├── adapter.py         # Adapter protocol & normalized site presets
│   ├── cli.py             # CLI entry point (run, rescore, textlens, cache, check, curves, ...)
│   ├── run.py             # Probe training/evaluation loop & controls
│   └── core/ & data/      # Linear/MLP probes, COCO val2017 mask & caption loaders
├── slurm/                 # OSC Slurm submission templates
└── tests/                 # Unit tests for core readouts and contracts
```

## Citation

```bibtex
@misc{taylor2026vlviz,
  title  = {Recognize, Reconstruct, Verbalize: An Architectural Atlas for Where Multimodal Models Encode Perceptual Information},
  author = {Taylor, Jack},
  year   = {2026},
  url    = {https://jtaylor-eng.github.io/VLViz/}
}
```
