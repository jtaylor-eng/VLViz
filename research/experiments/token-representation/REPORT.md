# token-representation: Do discrete VQ image tokens retain more dense detail and less early semantic/verbalizable signal than continuous SigLIP features inside Janus-Pro-7B?

Final report, 2026-11-30. Records `e001` to `e005` (`e005` is this synthesis). **4.39 of 15.0 GPU-h** spent on `ascend` (14 Slurm jobs, 100 % exit `0:0`, 0 NaN/inf across all runs). **13 of 20** experiment-record predictions hit. One model (`deepseek-ai/Janus-Pro-7B`), two native visual input routes into the exact same 30-layer DeepSeek-LLM-7B backbone on identical `24×24 = 576`-token spatial grids (`patch = 9` px):

1. **Continuous understanding route (`janus_pro_7b_siglip`):** fine-tuned SigLIP-L/16-384 + 2-layer `aligner`, 14 preset sites (`vit.0, 6, 12, 18, 24` + 9 `llm.*`).
2. **Discrete generation-context route (`janus_pro_7b_vq`):** LlamaGen VQ-16 (16,384-entry 8-d codebook) + `gen_embed` + 2-layer `gen_aligner`, 13 preset sites (`vq.0..3` + 9 `llm.*`).

Both routes share one `captions_train2017` text-trained lens (`v2_lens`, mean val KL `0.349` across 8 sites) and frozen protocol v2 (`COCO val2017`, `3k/1k/1k` split across seeds `0, 1, 2`; test split everywhere; nothing below was selected on test).

Figures:
- [`figures/e003_siglip_vs_vq_3seed.png`](figures/e003_siglip_vs_vq_3seed.png) — 3-seed depth curves (`macro_f1`, `within_margin`, `r2_mean`, `r2_detail`, `logit_top5`, `text_top5`).
- [`figures/e003_recon_siglip_vs_vq.png`](figures/e003_recon_siglip_vs_vq.png) — side-by-side `vlviz recon` ridge pixel reconstructions on 4 COCO test images across depth.
- [`figures/e004_mechanistic_decomp.png`](figures/e004_mechanistic_decomp.png) — mechanistic decomposition of VQ's `llm.0 -> llm.8` rebound (`codebook_lookup`, `llm_self_only`, full causal LLM, native `vq.decode`) + symmetric linear-vs-MLP detail controls on both routes.

---

## Executive Verdict

**Yes — and the mechanism inside the LLM is much sharper than predicted.** Feeding the exact same COCO images into the exact same 7B LLM along its two native visual routes produces completely opposite perceptual regimes at every single LLM layer across all 3 split seeds:

| readout / question | SigLIP continuous route (3-seed mean) | VQ discrete route (3-seed mean) | verdict |
|---|---|---|---|
| **Dense: within-cell detail (`r2_detail`)** | `0.008` (`llm.0`) -> `0.014` (`llm.8`) -> `0.007` (`llm.30`). 2048-GELU MLP confirms genuine erasure (`vit.12: 0.256` -> `vit.24: 0.018` -> `llm.8: 0.015`, `llm.30: 0.007`). | `0.174` (`llm.0`) -> **`0.428`** (`llm.8`) -> `0.382` (`llm.30`). MLP reaches **`0.488`** (`llm.8`, **97.7 %** of native `vq.decode` `0.499`) and **`0.478`** (`llm.30`, **95.8 %**). | **VQ retains 34× (`llm.8`) to 68× (`llm.30`) more nonlinear within-cell detail.** Contrary to brief prediction #2, VQ *gains* detail inside the LLM rather than losing it. |
| **Dense: cell-mean colour (`r2_mean`)** | Drops `0.861 -> 0.352 -> 0.261` across `vit.18 -> vit.24 -> llm.0` (end-to-end ViT fine-tuning discards colour before the LLM); `0.283` at `llm.30`. | Jumps `0.500` (`llm.0`) -> **`0.916`** (`llm.11..23`) -> `0.901` (`llm.30`). Visual `vlviz recon` snaps from scrambled mosaic to crisp scenes (`R2 = 0.71–0.86`). | **VQ preserves ~91 % of cell-mean colour through the entire LLM; SigLIP preserves ~28–33 %.** |
| **Mechanism of VQ's `llm.0 -> llm.8` rebound** | N/A (flat near zero everywhere inside the LLM). | Exact 16,384-code lookup `E[Y\|c_i]` = `0.165` detail / `0.498` mean; 30-layer **self-only LLM** (zero img-img attn) = `0.176` / `0.515` (**+1.1 %** of rebound); **causal img-img attn** = **`+0.248` detail (98.9 %)** & **`+0.399` mean (96.9 %)**. | **Layers 1–8 of the causal LLM act as an implicit neural VQ decoder**, inverting LlamaGen's overlapping convolutional VQ encoder via causal cross-token self-attention. |
| **Semantic: local identity (`within_margin`, `macro_f1`)** | Starts high at `llm.0` (`+0.104`, F1 `0.578`), rises mildly to peak `+0.133` (F1 `0.687`) at `llm.11`, stays flat (`+0.123` at `llm.30`). | Blind at `llm.0` (`-0.181`, F1 `0.006`), climbs steeply to **`+0.081`** (F1 `0.426`) at `llm.15..19` (**61 %** of SigLIP's peak margin!), then falls to `+0.024` (F1 `0.244`) at `llm.30`. | **VQ starts blind, constructs real mid-LLM object semantics from raw VQ codes alone, then discards them before the generation head.** |
| **Verbalizability (`lens_logit`, `lens_text` top-5 hit)** | Peaks at **`0.149`** (`llm.26`, logit) and **`0.127`** (`llm.15`, text); drops to `0.067` at `llm.30`. Matches Axis 1 depth profile. | Near zero throughout: peaks at **`0.004`** (logit) and **`0.011`** (text) at `llm.19` (aligned with its semantic peak, ~18× above `0.0002–0.0007` control), drops to `0.0002` at `llm.30`. | **VQ almost never aligns to `lm_head` even when encoding local semantics**, reflecting generation-context routing vs language-aligned understanding. |

---

## 1. Three-Seed Test-Split Readouts (`split_seed = 0, 1, 2`)

All cells below are **mean (std)** across COCO val2017 split seeds `0, 1, 2` (`3k/1k/1k`, `n_test = 1,000`, `patch = 9`, `var_mean_frac = 0.8353`). Shared test-split baselines across the 3 seeds: `oracle_macro_f1 = 0.5866 / 0.5732 / 0.5794` (mean `0.5797`), `within_major = 0.7267 / 0.7415 / 0.7374` (mean `0.7352`).

### Table 1A — Route 1: Continuous SigLIP understanding (`janus_pro_7b_siglip`)

| site | dim | r2_mean | r2_detail | macro_f1 | within_margin | logit_top5 | text_top5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vit.0 | 1024 | 0.9999 (0.0000) | 0.9879 (0.0001) | 0.0204 (0.0026) | -0.1646 (0.0082) | — | — |
| vit.6 | 1024 | 0.9802 (0.0006) | 0.4597 (0.0011) | 0.2984 (0.0137) | +0.0301 (0.0073) | — | — |
| vit.12 | 1024 | 0.9080 (0.0026) | 0.0990 (0.0016) | 0.5388 (0.0056) | +0.1188 (0.0097) | — | — |
| vit.18 | 1024 | 0.8612 (0.0033) | 0.0325 (0.0010) | 0.6614 (0.0102) | +0.1335 (0.0111) | — | — |
| vit.24 | 1024 | 0.3516 (0.0094) | 0.0129 (0.0006) | 0.6598 (0.0042) | +0.1245 (0.0094) | — | — |
| llm.0 | 4096 | 0.2610 (0.0081) | 0.0075 (0.0009) | 0.5783 (0.0039) | +0.1044 (0.0098) | 0.0282 (0.0004) | 0.0373 (0.0007) |
| llm.4 | 4096 | 0.3358 (0.0094) | 0.0137 (0.0008) | 0.6373 (0.0030) | +0.1231 (0.0122) | 0.0258 (0.0003) | 0.0530 (0.0019) |
| llm.8 | 4096 | 0.3312 (0.0084) | 0.0141 (0.0006) | 0.6769 (0.0017) | +0.1319 (0.0099) | 0.0265 (0.0009) | 0.0927 (0.0052) |
| llm.11 | 4096 | 0.3257 (0.0082) | 0.0130 (0.0005) | 0.6868 (0.0053) | +0.1334 (0.0110) | 0.0237 (0.0019) | 0.0680 (0.0019) |
| llm.15 | 4096 | 0.3129 (0.0089) | 0.0117 (0.0004) | 0.6726 (0.0015) | +0.1272 (0.0135) | 0.0211 (0.0019) | 0.1266 (0.0033) |
| llm.19 | 4096 | 0.3101 (0.0085) | 0.0106 (0.0005) | 0.6718 (0.0038) | +0.1281 (0.0115) | 0.0458 (0.0028) | 0.0915 (0.0022) |
| llm.23 | 4096 | 0.2970 (0.0073) | 0.0094 (0.0005) | 0.6686 (0.0030) | +0.1245 (0.0115) | 0.1262 (0.0039) | 0.1058 (0.0017) |
| llm.26 | 4096 | 0.2871 (0.0073) | 0.0082 (0.0004) | 0.6658 (0.0041) | +0.1212 (0.0116) | 0.1493 (0.0026) | 0.1049 (0.0011) |
| llm.30 | 4096 | 0.2831 (0.0072) | 0.0073 (0.0004) | 0.6648 (0.0026) | +0.1226 (0.0118) | 0.0673 (0.0006) | 0.0673 (0.0006) |

### Table 1B — Route 2: Discrete VQ generation-context (`janus_pro_7b_vq`)

| site | dim | r2_mean | r2_detail | macro_f1 | within_margin | logit_top5 | text_top5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vq.0 | 256 | 0.9270 (0.0014) | 0.3881 (0.0014) | 0.0527 (0.0026) | -0.1036 (0.0136) | — | — |
| vq.1 | 8 | 0.4633 (0.0029) | 0.1313 (0.0005) | 0.0057 (0.0003) | -0.1905 (0.0051) | — | — |
| vq.2 | 8 | 0.4519 (0.0029) | 0.1070 (0.0003) | 0.0056 (0.0002) | -0.1911 (0.0052) | — | — |
| vq.3 | 8 | 0.4742 (0.0025) | 0.1071 (0.0003) | 0.0056 (0.0002) | -0.1912 (0.0050) | — | — |
| llm.0 | 4096 | 0.5004 (0.0021) | 0.1742 (0.0007) | 0.0062 (0.0003) | -0.1806 (0.0072) | 0.0001 (0.0000) | 0.0031 (0.0001) |
| llm.4 | 4096 | 0.8886 (0.0010) | 0.4056 (0.0032) | 0.1390 (0.0070) | -0.0647 (0.0108) | 0.0001 (0.0000) | 0.0051 (0.0001) |
| llm.8 | 4096 | 0.9133 (0.0012) | 0.4277 (0.0030) | 0.2486 (0.0095) | +0.0019 (0.0071) | 0.0001 (0.0000) | 0.0094 (0.0002) |
| llm.11 | 4096 | 0.9162 (0.0014) | 0.4219 (0.0027) | 0.3252 (0.0132) | +0.0453 (0.0066) | 0.0002 (0.0000) | 0.0043 (0.0002) |
| llm.15 | 4096 | 0.9131 (0.0016) | 0.4053 (0.0024) | 0.4088 (0.0116) | +0.0806 (0.0072) | 0.0004 (0.0001) | 0.0071 (0.0005) |
| llm.19 | 4096 | 0.9117 (0.0017) | 0.3767 (0.0017) | 0.4257 (0.0058) | +0.0809 (0.0069) | 0.0037 (0.0005) | 0.0105 (0.0017) |
| llm.23 | 4096 | 0.9169 (0.0017) | 0.3753 (0.0014) | 0.3911 (0.0044) | +0.0734 (0.0086) | 0.0023 (0.0005) | 0.0019 (0.0003) |
| llm.26 | 4096 | 0.9157 (0.0015) | 0.3768 (0.0013) | 0.3589 (0.0058) | +0.0514 (0.0086) | 0.0006 (0.0000) | 0.0003 (0.0001) |
| llm.30 | 4096 | 0.9005 (0.0014) | 0.3819 (0.0018) | 0.2440 (0.0051) | +0.0242 (0.0113) | 0.0002 (0.0000) | 0.0002 (0.0000) |

### Seed stability (matches `readouts-v2` Axis 1 precision)

| quantity across 18 (route, LLM site) pairs | raw std (median, max) | paired `SigLIP - VQ` std (median, max) |
|---|---|---|
| `semantic.macro_f1` | 0.0042, 0.0132 | 0.0068, 0.0114 |
| `semantic.within_margin` | 0.0103, 0.0135 | **0.0046, 0.0068** |
| `dense.r2_mean` | 0.0046, 0.0094 | 0.0068, 0.0084 |
| `dense.r2_detail` | 0.0009, 0.0032 | 0.0022, 0.0039 |
| `lens_logit.topk_hit` | 0.0005, 0.0039 | 0.0019, 0.0034 |
| `lens_text.topk_hit` | 0.0006, 0.0052 | 0.0019, 0.0053 |

Every primary SigLIP-vs-VQ separation exceeds the paired seed std by **10× to 180×** and holds identically on all three seeds.

---

## 2. Dense Reconstruction & Mechanistic Decomposition (`e002`–`e004`)

### 2.1 Opposite regimes inside one backbone
- **SigLIP route:** Like the six Prismatic checkpoints and LLaVA-1.5 in `readouts-v2`, within-cell detail starts near-exact at `vit.0` (`0.988`), drops steeply across ViT depth (`vit.6: 0.460`, `vit.12: 0.099`, `vit.18: 0.033`, `vit.24: 0.013`), and stays near zero throughout the LLM (`0.007–0.014`). Unlike frozen Prismatic SigLIP-224px (`llm.0 r2_mean = 0.924`), Janus-Pro-7B's end-to-end fine-tuned SigLIP-384px also discards most cell-mean colour between `vit.18` (`0.861`), `vit.24` (`0.352`), and `llm.0` (`0.261`), matching LLaVA-1.5 (`0.269`).
- **VQ route:** Enters the LLM at `llm.0` with `r2_mean = 0.500` and `r2_detail = 0.174` (23× SigLIP's `0.0075`), then **rebounds sharply** across the first 4–8 LLM layers to `r2_mean = 0.913` and `r2_detail = 0.428` at `llm.8`, exceeding even the pre-quantization 256-d continuous conv features (`vq.0: r2_detail = 0.388`) and staying high (`r2_mean = 0.901`, `r2_detail = 0.382`) through `llm.30`.
- **Visual `vlviz recon` (`figures/e003_recon_siglip_vs_vq.png`):** On 4 COCO test images (`248314` laptop/desk, `10977` bathroom, `395701` motorcycle, `291791` living room), SigLIP's LLM layers produce unrecognizable low-frequency colour mosaics (`image R2 = -0.26 to +0.20`), whereas VQ snaps from a noisy single-code grid at `llm.0` (`R2 = 0.21–0.47`) into sharp, recognizable scenes with intact object contours and textures across `llm.8..llm.30` (`R2 = 0.71–0.86`).

### 2.2 What causes VQ's `llm.0 -> llm.8` pixel rebound? (`e003` + `e004`)
In `e002`, we hypothesized two candidate mechanisms: (i) per-token nonlinear unpacking of the 8-d discrete codebook by `gen_aligner` / LLM SwiGLU FFNs, vs (ii) cross-token causal self-attention inverting LlamaGen's overlapping convolutional VQ encoder. `e003` and `e004` (`vq_decomp.py`, `split_seed = 0`, `patch = 9`, `n_tokens = 400,392`) settle this cleanly:

| representation / intervention | r2 | r2_mean | r2_detail | share of `llm.0 -> llm.8` detail jump |
|---|---:|---:|---:|---:|
| `vq.2` linear ridge (8-d quantized vector) | 0.3963 | 0.4532 | 0.1071 | — |
| `vq.2` 2048-GELU MLP (per-token nonlinear) | — | — | 0.1731 | — |
| `codebook_lookup` `E[Y \| c_i]` (all 16,384 codes, cov 1.000) | 0.4432 | 0.4981 | 0.1647 | single-code Bayes ceiling |
| `llm.0` linear ridge (`gen_aligner(gen_embed(c_i))`) | 0.4482 | 0.5024 | 0.1734 | baseline (`0.0 %`) |
| `llm.0` 2048-GELU MLP | — | — | 0.1747 | `+0.0013` (`0.5 %`) |
| `llm.4` **self-only** LLM attn (zero img-img attn) | 0.4604 | 0.5162 | 0.1776 | `+0.0041` (`1.6 %`) |
| `llm.8` **self-only** LLM attn (zero img-img attn) | 0.4594 | 0.5153 | 0.1762 | **`+0.0028` (`1.1 %`)** |
| `llm.30` **self-only** LLM attn (zero img-img attn) | 0.4517 | 0.5074 | 0.1693 | `-0.0042` (`-1.7 %`) |
| `llm.8` **full causal** LLM ridge | 0.8338 | 0.9146 | 0.4243 | **`+0.2509` (98.9 % from img-img attn)** |
| `llm.8` **full causal** LLM 2048-GELU MLP | — | — | **0.4875** | **97.7 % of native `vq.decode`** |
| `llm.30` **full causal** LLM 2048-GELU MLP | — | — | **0.4784** | **95.8 % of native `vq.decode`** |
| **Native LlamaGen `vq.decode`** (bidirectional conv+attn) | **0.9046** | **0.9845** | **0.4992** | tokenizer ceiling (`100 %`) |

Four mechanistic conclusions follow directly from this table:
1. **A single LlamaGen VQ code does NOT determine its own patch's pixels (or even its mean colour).** Despite 100 % test coverage across all 16,384 codes (median 67 train occurrences/code), the exact empirical-Bayes lookup `E[Y | c_i]` stalls at `r2_mean = 0.498` and `r2_detail = 0.165` — matching both `llm.0` ridge (`0.502 / 0.173`) and `llm.0` 2048-GELU MLP (`0.175`). Because LlamaGen's convolutional+attention VQ encoder mixes neighboring receptive fields before quantization, a patch's pixels are distributed across a spatial neighborhood of codes.
2. **98.9 % of the `llm.0 -> llm.8` detail rebound (and 96.9 % of the `r2_mean` rebound) comes from cross-token causal image-to-image self-attention.** Masking image-to-image attention while keeping the entire 30-layer LLM intact (`llm_self_only`, each token attending to the 11-token prefix + itself) eliminates the rebound completely (`r2_detail: 0.1734 -> 0.1762` at `llm.8`, `r2_mean: 0.5024 -> 0.5153`). Applying the full-causal `llm.8` ridge probe to `llm_self_only` activations collapses `r2_detail` to `-0.0371`, confirming the causal LLM rotates into a spatially deconvolved multi-token subspace. Spatial raster geometry in `v2_s0/metrics.csv` independently confirms this: at `llm.0`, interior tokens (4-sided conv mixing) sit at `r2 = 0.4226`, far below top-left `tok0 = 0.6940`; by `llm.8`, interior tokens jump `+0.4054` to `0.8280`, overtaking `tok0` (`0.7721`).
3. **Layers 1–8 of the causal LLM spontaneously implement an implicit neural VQ decoder.** Using only causal attention over prior raster tokens (no access to `vq.decode` or future tokens), `llm.8` recovers **85.0 % linearly (`0.4243 / 0.4992`) and 97.7 % nonlinearly (`0.4875 / 0.4992`)** of LlamaGen's dedicated bidirectional VQ decoder detail ceiling.
4. **Late LLM layers nonlinearly re-encode VQ detail rather than erasing it, while SigLIP genuinely erases detail before the LLM.** Between `llm.8` and `llm.30`, VQ's linear `r2_detail` dips `-0.0445` (`0.4243 -> 0.3798`), whereas nonlinear `detail_mlp` retains **98.1 %** (`0.4875 -> 0.4784`, widening `mlp - ridge` from `+0.0632` to `+0.0986`). Conversely, the symmetric `detail_mlp` control on SigLIP (`e004`) reproduces Axis 1 (`readouts-v2` e005): nonlinear detail is abundant at mid-ViT (`vit.12`: ridge `0.1006`, MLP `0.2564`, `+0.1557`), then genuinely erased by `vit.24` (`0.0175`) and absent everywhere inside the LLM (`llm.0 = 0.0026`, `llm.8 = 0.0145`, `llm.30 = 0.0070`).

---

## 3. Semantic Recoverability (`e002`–`e003`)

- **SigLIP route:** Matches Axis 1 Prismatic checkpoints (`readouts-v2` `llm.0` margins `+0.108` to `+0.154`): `within_margin` jumps from `-0.165` at `vit.0` to `+0.134` by `vit.18`, enters the LLM at `+0.104` (`macro_f1 = 0.578`), rises modestly to peak `+0.133` (`macro_f1 = 0.687`, `+0.107` above the `0.580` mask oracle) at `llm.11`, and stays flat through `llm.30` (`+0.123`, `macro_f1 = 0.665`).
- **VQ route — inverted-U mid-LLM semantic emergence:** Enters completely non-semantic (`vq.1..3`: `macro_f1 = 0.006`, `within_margin = -0.191`; `llm.0`: `macro_f1 = 0.006`, `within_margin = -0.181`). Across `llm.4 -> llm.19`, the LLM builds genuine local object semantics from pure VQ pixel codes alone: `macro_f1` climbs to **`0.426`** and `within_margin` climbs `+0.262` to **`+0.081`** (`within_acc = 0.816` vs `0.735` majority oracle) — recovering **61 % of SigLIP's peak local margin** without ever touching SigLIP features! Then from `llm.19` to `llm.30`, semantics drop sharply back to `macro_f1 = 0.244` and `within_margin = +0.024` as the final layers specialize for autoregressive next-VQ-code prediction via `gen_head`.

---

## 4. Verbalizability (`lens_logit` & `lens_text`, `e002`–`e003`)

Both routes share the exact same DeepSeek-LLM-7B `lm_head`, `norm`, and `captions_train2017` text lens (`v2_lens`, `15,004` train / `5,007` val captions, val KL reduced at 8/8 sites from `14.39 -> 0.842` at `llm.0` to `2.46 -> 0.071` at `llm.26`, mean `0.349`).
- **SigLIP route:** Follows the exact Axis 1 two-lens profile: `text_top5` leads in early/middle layers (`llm.8: 0.093`, peaking **`0.127`** at `llm.15`), `logit_top5` rises sharply in the upper third to peak **`0.149`** at `llm.26` (above `text_top5 = 0.105`), and both converge to `0.067` at `llm.30` (`ctrl <= 0.003`).
- **VQ route:** Stays near zero under both lenses at every depth (`logit_top5 <= 0.0037`, `text_top5 <= 0.0105`, dropping to `0.0002` at `llm.30`). Notably, its tiny peak (`0.0037` logit / `0.0105` text) lands at **`llm.19`** — the exact layer where VQ's semantic probe peaks (`macro_f1 = 0.426`) — and sits ~18× above its shuffled-class control (`0.0002–0.0007`), indicating faint leakage into the shared vocabulary subspace, while confirming that generation-context VQ representations remain overwhelmingly unaligned with `lm_head` (mirroring DINOv2 in Axis 1, which had strong local semantics but near-zero lens verbalizability).

---

## 5. Confounds & Scope of Claims

Addressing the direction brief's counter-argument directly:
1. **What IS isolated cleanly:** Because both routes feed the exact same frozen LLM weights on identical `24×24` token grids and identical COCO splits, the contrast proves that **one shared LLM backbone simultaneously supports two opposite representational regimes** — a dense, spatially deconvolved, near-lossless pixel-detail stream (VQ) and a detail-free, language-aligned semantic stream (SigLIP) — and our `e004` causal-mask + codebook-lookup intervention mechanistically proves that **convolutional VQ tokenization + causal LLM self-attention** drives 98.9 % of the mid-LLM pixel reconstruction rebound.
2. **What remains confounded:** Inside Janus-Pro-7B, the two routes vary *both* token representation (continuous vs discrete VQ) and encoder/task training objective (contrastive understanding SigLIP vs reconstruction/generation-context LlamaGen VQ). Thus:
   - The near-zero verbalizability and late-LLM semantic drop (`llm.19 -> llm.30`) on VQ almost certainly reflect **generation-context training** (predicting next VQ codes through `gen_head` rather than text through `lm_head`), not an inherent impossibility of verbalizing discrete tokens.
   - Disentangling discreteness from generation-only training requires probing an **understanding-trained discrete-token model** (e.g., Chameleon-7B in Axis 7 / `sequence-mixing`).

---

## 6. Prediction Audit & Calibration

### 6.1 Pre-committed direction-brief & `experiment_plan.tex` §4.5 predictions

| # | pre-committed prediction | measured (3-seed mean) | verdict |
|---|---|---|---|
| 1 | At `llm.0`, VQ has higher `r2_detail` (`>= 0.15` vs `<= 0.04` SigLIP) and lower semantic margin (`<= 0.02` vs `>= +0.10` SigLIP) | `r2_detail`: VQ `0.174` vs SigLIP `0.008`; `within_margin`: VQ `-0.181` vs SigLIP `+0.104` | **HIT** |
| 2 | Across LLM depth, VQ loses dense detail while closing part of the semantic gap (`llm.final` margin `>= +0.05` over `llm.0`); SigLIP stays flat | Semantic: VQ rises `+0.205` (`-0.181 -> +0.024`, peaking `+0.081` at `llm.19`), SigLIP flat (`+0.104 -> +0.123`). **Dense:** VQ **gains** `+0.254` (`0.174 -> 0.428`) and retains `0.382` (ridge) / `0.478` (MLP) at `llm.30`! | **PARTIAL** (semantic HIT; dense loss **FALSIFIED** in the opposite direction) |
| 3 | VQ verbalizes later and worse under both logit and text lenses (peak top-5 hit `>= 0.05` lower than SigLIP) | VQ peak `0.004` (logit) / `0.011` (text) vs SigLIP `0.149` / `0.127` (gaps `0.146` and `0.116`) | **HIT** |

### 6.2 Experiment-record predictions (`e001`–`e004`: **13 of 20 hit**, 65.0 %)

| stated confidence | predictions | hit | hit rate |
|---|---:|---:|---:|
| 80 % or more | 16 | 13 | **81.3 %** |
| 65 to 79 % | 4 | 0 | **0.0 %** |
| **Total** | **20** | **13** | **65.0 %** |

Well-calibrated at `>= 80 %` (`81.3 %` empirical hit rate); all four misses in the `65–79 %` bucket (`e003` c/d, `e004` a/b) reflected our initial overestimation of single-code nonlinear unpacking relative to cross-token causal self-attention — which `e004` resolved decisively (`98.9 %` causal attention vs `1.1 %` per-token FFN).

| record | prediction | conf | outcome |
|---|---|---:|---|
| e001 (a) | both routes `vlviz check` OK, 0 core edits, identical 24×24 grids (`patch=9`) | 80 % | **hit** |
| e001 (b) | `LIMIT=300` `textlens` <= 5 min and beats logit lens val KL at 8/8 sites | 85 % | **hit** (`4.4 min`, 8/8) |
| e001 (c) | `LIMIT=300` VQ v2 <= 8 min, peak GPU <= 26 GB, finite 13 sites | 80 % | **hit** (`6.1 min`, `16.3 GB`) |
| e002 (a) | `llm.0` `r2_detail`: VQ >= 0.15 vs SigLIP <= 0.04 | 80 % | **hit** (`0.173` vs `0.009`) |
| e002 (b) | `llm.0` `within_margin`: VQ <= 0.02 vs SigLIP >= +0.10 | 85 % | **hit** (`-0.174` vs `+0.116`) |
| e002 (c) | `within_margin` `llm.30 - llm.0`: VQ >= +0.05, SigLIP <= 0.05 | 80 % | **hit** (`+0.210`, `+0.021`) |
| e002 (d) | VQ `r2_detail` rises >= 0.35 and stays >= 0.30 at `llm.30`; SigLIP <= 0.05 | 80 % | **hit** (`0.424`, `0.380`, `<= 0.015`) |
| e002 (e) | verbalizability gap >= 0.05 both lenses; VQ <= 0.03, SigLIP logit >= 0.15 | 85 % | **hit** (`0.004/0.013` vs `0.152/0.130`) |
| e002 (f) | full textlens <= 40 min, beats logit lens 8/8, mean val KL < 0.70 | 85 % | **hit** (`28.3 min`, 8/8, `0.349`) |
| e003 (a) | 3-seed margin std <= 0.015 (med <= 0.012); all primary gaps hold on 3/3 seeds | 85 % | **hit** (`med 0.0103`, `max 0.0135`) |
| e003 (b) | VQ `detail_mlp - ridge >= +0.10` at `vq.2` and `llm.0` | 80 % | **miss** (`+0.066`, `+0.001`) |
| e003 (c) | single-token `detail_mlp(llm.0)` in `[0.30, 0.40]` | 65 % | **miss** (`0.175`) |
| e003 (d) | VQ `detail_mlp - ridge <= +0.06` at `llm.8` and `llm.30` | 70 % | **miss** (`+0.063`, `+0.099`) |
| e003 (e) | quantization drop `detail_mlp(vq.0) - detail_mlp(vq.2) >= +0.08` | 80 % | **hit** (`+0.361`) |
| e003 (f) | `vlviz recon` <= 8 min, finite 4-image grids (crisp VQ vs blurry SigLIP) | 90 % | **hit** (`1.2 min`) |
| e004 (a) | `codebook_lookup` `r2_mean >= 0.65` and `r2_detail` in `[0.20, 0.38]` | 65 % | **miss** (`0.498`, `0.165`) |
| e004 (b) | `llm_self_only` `llm.8` `r2_detail` >= `llm.0 + 0.04` (while >= 0.08 below causal) | 65 % | **miss** (`+0.003` gain, `-0.248` gap) |
| e004 (c) | native `vq.decode` `r2_mean >= 0.95` and `r2_detail >= 0.60` | 85 % | **miss** (`0.985`, `0.499`) |
| e004 (d) | SigLIP `detail_mlp - ridge >= +0.10` at `vit.12`, `detail_mlp <= 0.04` at `vit.24, llm.*` | 80 % | **hit** (`+0.156`, `<= 0.018`) |
| e004 (e) | walltimes <= 18/25 min, align >= 0.99, `llm0_diff=0`, `tok0_max_diff <= 1e-4` | 85 % | **miss** (all passed except 1-ULP bf16 `tok0` diff at `llm.8/30`) |

---

## 7. Reproducibility & Artifact Inventory

- **Adapter (zero core edits to `src/vlviz/`):** [`models/janus_pro/adapter.py`](../../../models/janus_pro/adapter.py), [`models/janus_pro/pyproject.toml`](../../../models/janus_pro/pyproject.toml), [`models/janus_pro/siglip_vit.py`](../../../models/janus_pro/siglip_vit.py), [`models/janus_pro/vq_model.py`](../../../models/janus_pro/vq_model.py).
- **Analysis & plotting scripts:** `plot_curves.py`, `plot_mechanistic.py`, `vq_decomp.py`, `e003_detail_mlp.sh`, `e003_recon.sh`, `e004_vq_decomp.sh`, `e004_detail_mlp_siglip.sh`.
- **Committed aggregate outputs:** `agg/janus_pro_7b_{siglip,vq}/v2_s{0,1,2}/{metrics_agg.csv,manifest.json}`, `agg/janus_pro_7b_siglip/v2_lens/lens.json`, `agg/janus_pro_7b_{siglip,vq}/v2_detail_mlp_check.json`, `agg/janus_pro_7b_vq/v2_vq_decomp.json`.
- **Compute ledger (`ascend`, account `PAS2836`):**
  - `e001` (`a7f8a2d`, jobs `8811460–8811463`): `0.20 GPU-h` (checks + smoke)
  - `e002` (`2d0abb8`, jobs `8812111–8812114`): `1.68 GPU-h` (SigLIP smoke + shared text lens + seed 0 both routes)
  - `e003` (`2e1537b`, jobs `8813998–8814001`): `2.15 GPU-h` (seeds 1–2 both routes + VQ `detail_mlp` + `vlviz recon`)
  - `e004` (`c55c6df`, jobs `8814940–8814941`): `0.36 GPU-h` (`vq_decomp` + SigLIP `detail_mlp`)
  - **Total:** **`4.39 GPU-h`** (29.3 % of `15.0 GPU-h` budget).
