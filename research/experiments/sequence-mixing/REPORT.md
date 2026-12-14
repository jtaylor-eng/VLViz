# sequence-mixing: Does causal image attention induce a flip-invariant raster-position gradient in recoverability that disappears under bidirectional image attention?

**Status: Settled** (2026-11-30). Complete 3-architecture × 3-seed (`split_seed=0, 1, 2`) flip/rotation-controlled evaluation on COCO val2017 (`--views none,hflip,rot180`, Frozen Protocol v2).
Records: `e001` (`LLaVA-1.5-7B` s0 + HF availability), `e002`–`e003` (`NEO-2B` & `Chameleon-7B` adapters, checks & smokes), `e004` (`NEO-2B` s0), `e005` (`Chameleon-7B` s0), `e006` (`NEO-2B` + `LLaVA-1.5-7B` s1,2), `e007` (`Chameleon-7B` s1,2). Total compute: **9.56 / 15.0 GPU-h** on OSC Ascend (A100-PCIE-40GB). Core changes to `src/vlviz/`: **none**.

---

## Executive Verdict

**Yes — decisively confirmed across 3 independent COCO val2017 splits (`split_seed=0, 1, 2`).** Attention masking over visual tokens governs whether a flip-invariant vertical raster-position gradient emerges in semantic recoverability, with a strict three-tier hierarchy:

| Architecture | Visual attention mask | Visual encoder | Peak semantic `avg(N,R)` B−T (3-seed mean ± SD) | LLM shift `Δ(B−T)` vs `llm.0` (mean ± SD) | 288-cell mirror bootstrap 95% CI on `Δ(B−T)` | Row OLS slope (`0→23`) | Row Pearson `r` |
|---|---|---|---:|---:|---:|---:|---:|
| **`Chameleon-7B`** (`llm.8`, 25% depth) | **Strictly causal** | None (1024 discrete VQ tokens) | **`+0.1367 ± 0.0174`** | **`+0.1367 ± 0.0174`** | `[+0.1248, +0.1491]` | `+0.274 ± 0.034` | `+0.819 ± 0.024` |
| **`LLaVA-1.5-7B`** (`llm.32`, 100% depth) | **Causal LLM** | Bidirectional CLIP ViT-L/336 (576 tokens) | **`+0.0354 ± 0.0069`** | **`+0.0231 ± 0.0014`** | `[+0.0182, +0.0283]` | `+0.076 ± 0.012` | `+0.713 ± 0.025` |
| **`NEO-2B`** (`llm.40`, 100% depth) | **Bidirectional** | Native patchify inside 40-layer Qwen3 LLM | **`+0.0048 ± 0.0026`** | **`+0.0045 ± 0.0021`** | `[-0.0038, +0.0137]` | `+0.006 ± 0.002` | `+0.054 ± 0.018` |

*Paired per-seed contrasts (same COCO split `s0, s1, s2`):*
- `Chameleon(llm.8) − NEO(llm.40)` `Δ(B−T)`: **`+0.1322 ± 0.0159`** (`[+0.1356, +0.1461, +0.1149]`); at matched 50% depth (`llm.16 − llm.20`): **`+0.0888 ± 0.0062`**.
- `LLaVA(llm.32) − NEO(llm.40)` `Δ(B−T)`: **`+0.0186 ± 0.0031`** (`[+0.0152, +0.0197, +0.0210]`); raw B−T gap: **`+0.0306 ± 0.0091`**.
- `Chameleon(llm.8) − LLaVA(llm.32)` `Δ(B−T)`: **`+0.1136 ± 0.0173`** (`[+0.1205, +0.1264, +0.0939]`), separating pure causal attention without a bidirectional vision encoder from causal LLM refinement atop bidirectional CLIP features.

**Direction brief predictions (`sequence-mixing.md` & `experiment_plan.tex` §4.7):**
1. **Causal positive raster gradient (`>= +0.03` in `avg(none, rot180)` B−T):** **CONFIRMED** in both causal models — `Chameleon-7B` peaks at `+0.1367 ± 0.0174` (`llm.8`, staying `>= +0.0717` across `llm.4`–`llm.20`) and `LLaVA-1.5-7B` reaches `+0.0354 ± 0.0069` (`llm.32`; `+0.0349 ± 0.0078` at `llm.28`, `Δ = +0.0231 ± 0.0014`).
2. **Bidirectional flatness (`|bottom − top| < 0.015` across all LLM layers):** **CONFIRMED** in `NEO-2B` — across all 9 sampled layers (`llm.0`–`llm.40`) and all 3 seeds, `|avg(N,R) B−T| <= 0.0067` (3-seed means `-0.0021` to `+0.0048`), and the 95% paired bootstrap CI straddles zero at **every single layer**.
3. **Horizontal-flip (`hflip`) negative control for row slope & positive test for within-row causal slope:** **PARTIALLY CONFIRMED WITH A MECHANISTIC REFINEMENT** — `hflip` faithfully preserves `none`'s top-vs-bottom prior across all 3 models, and interior within-row `avg(N,H) R−L` rises under causal attention (`Chameleon` `llm.4`–`llm.12`: `+0.0069` to `+0.0078` vs `0.0000` at `llm.0`), **but raw `avg(N,H) R−L` is dominated by two non-causal boundary mechanisms**: (i) a left-edge (`cols 0..3`, token `(0,0)`) attention-sink / RoPE-origin suppression in both `NEO-2B` (`edg_RL = +0.0489`) and `LLaVA-1.5` (`edg_RL = +0.0335`), and (ii) a late-layer right-border **scanline-wrap cliff** in `Chameleon-7B` (`edg_RL = -0.0547` semantic, `-0.1239` dense `R²` at `llm.32`).

---

## Experimental Setup & Protocol

- **Protocol:** Frozen VLViz Protocol v2 (`AGENTS.md`), zero modifications to `src/vlviz/`, root `pyproject.toml`, or `models/llava15/`.
- **Data & splits:** COCO val2017 (`3000 train / 1000 val / 1000 test` per seed, `split_seed ∈ {0, 1, 2}`, single pass, `--site-preset 14`). Probes are trained strictly on `view=none` and evaluated on `--views none,hflip,rot180` on the held-out test split (never used for selection). Text-only tuned lenses (`--lens-mode logit,text`, `LENS_TAG=sm_tl`) are trained once per model on disjoint `captions_train2017.json` (`15,004 train / 5,007 val` captions, 8 epochs, LR ∈ `{1e-4, 3e-4, 1e-3, 3e-3}`).
- **Models & new adapters:**
  - `models/llava15/` (`llava-hf/llava-1.5-7b-hf`): existing reference adapter (24-layer bidirectional CLIP ViT-L/336 + 32-layer causal Vicuna-7B; 576 visual tokens).
  - `models/neo2b/` (`Paranioar/NEO1_0-2B-SFT`, pinned `transformers>=4.56,<5`): new adapter (40-layer Qwen3 LLM with native bidirectional image attention, 12 pre-buffer layers + 28 LLM layers, 2D+1D native RoPE, dynamic patch count `~196–256` tokens). `vlviz check` `OK`.
  - `models/chameleon/` (`nopperl/chameleon-7b-hf`, ungated official HF conversion after confirming `facebook/chameleon-7b` is HTTP 403 gated): new adapter (VQ-VAE 32×32 = 1024 discrete tokens at `512×512` center-cropped, 32-layer strictly causal transformer). `vlviz check` `OK`.
- **Why `avg(none, rot180) B−T` and `Δ(B−T)` isolate raster position:** Under `rot180`, the exact same object pixel `(x, y)` in test image `i` moves from raster bin `(r, c)` to mirror bin `(23 − r, 23 − c)`. Taking `0.5 * (M_none[23−r, 23−c] + M_rot[23−r, 23−c]) − 0.5 * (M_none[r, c] + M_rot[r, c])` cancels both top-vs-bottom scene priors (sky vs foreground) and the global upside-down orientation penalty. Subtracting `llm.0` (`Δ(B−T) = B−T(site) − B−T(llm.0)`) further removes any residual pre-LLM orientation × content interaction (`+0.0123 ± 0.0066` at `LLaVA-1.5` `llm.0`), cutting `LLaVA-1.5`'s cross-seed SD by 5× (`0.0069 -> 0.0014`).
- **Interior vs edge decomposition:** On the `24×24` image-space grid, *interior* = rows/cols `4..19` (middle 16×24 strip, `4..11` vs `12..19`) and *edge* = outer 4 rows/cols (`0..3` vs `20..23`). Paired 95% CIs are computed by 10,000 bootstrap resamples over the `288` exact mirror cell pairs `((r, c), (23−r, 23−c))` on the 3-seed mean map.

---

## Visual Overview

![3-Model x 3-Seed Gradients vs Depth](figures/final_3model_gradients_vs_depth.png)

![2D Semantic Heatmaps and Row Profiles](figures/final_3model_heatmaps_and_rows.png)

![Mechanistic Signatures Across Architectures](figures/final_mechanistic_signatures.png)

---

## Core Results Tables (3-Seed Mean ± Sample SD, `split_seed = 0, 1, 2`)

### 1. Flip/Rotation-Controlled Semantic Accuracy Gradients (`semantic.acc`, `24×24` grid)

**`Chameleon-7B` (strictly causal discrete VQ, 1024 tokens):**

| Site | `avg(N,R)` B−T | `Δ(B−T)` vs `llm.0` | `int_BT` (`4..19`) | `edg_BT` (`0..3/20..23`) | `avg(N,H)` R−L | `int_RL` / `edg_RL` | `slope_row` | `r_row` | `semantic.ce` B−T (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vq.0` | `-0.0001 ± 0.0005` | `-0.0001 ± 0.0005` | `-0.0003 ± 0.0001` | `+0.0004 ± 0.0013` | `+0.0002 ± 0.0003` | `+0.0004` / `-0.0000` | `+0.000 ± 0.001` | `+0.002` | `+0.002 ± 0.001` |
| `llm.0` | `+0.0000 ± 0.0000` | `+0.0000 ± 0.0000` | `-0.0000 ± 0.0000` | `+0.0001 ± 0.0002` | `+0.0000 ± 0.0001` | `+0.0000` / `+0.0001` | `+0.000 ± 0.000` | `+0.001` | `+0.003 ± 0.001` |
| `llm.4` | **`+0.1016 ± 0.0118`** | `+0.1016 ± 0.0118` | `+0.0529 ± 0.0082` | `+0.1991 ± 0.0198` | `+0.0131 ± 0.0037` | `+0.0078` / `+0.0237` | `+0.211 ± 0.023` | `+0.836` | `-0.558 ± 0.058` |
| **`llm.8`** | **`+0.1367 ± 0.0174`** | **`+0.1367 ± 0.0174`** | **`+0.0795 ± 0.0112`** | `+0.2512 ± 0.0301` | `+0.0101 ± 0.0024` | `+0.0069` / `+0.0166` | **`+0.274 ± 0.034`** | **`+0.819`** | **`-0.614 ± 0.127`** |
| `llm.12` | **`+0.1126 ± 0.0124`** | `+0.1126 ± 0.0124` | `+0.0667 ± 0.0087` | `+0.2044 ± 0.0217` | `-0.0001 ± 0.0008` | `+0.0069` / `-0.0142` | `+0.225 ± 0.024` | `+0.728` | `-0.530 ± 0.067` |
| `llm.16` | **`+0.0863 ± 0.0108`** | `+0.0863 ± 0.0108` | `+0.0496 ± 0.0083` | `+0.1599 ± 0.0187` | `-0.0145 ± 0.0058` | `+0.0006` / `-0.0447` | `+0.173 ± 0.020` | `+0.683` | `-0.452 ± 0.063` |
| `llm.20` | `+0.0717 ± 0.0085` | `+0.0717 ± 0.0085` | `+0.0413 ± 0.0059` | `+0.1327 ± 0.0153` | `-0.0185 ± 0.0047` | `-0.0004` / `-0.0547` | `+0.144 ± 0.017` | `+0.672` | `-0.372 ± 0.042` |
| `llm.24` | `+0.0241 ± 0.0039` | `+0.0241 ± 0.0039` | `+0.0137 ± 0.0019` | `+0.0447 ± 0.0155` | `-0.0184 ± 0.0050` | `-0.0060` / `-0.0434` | `+0.049 ± 0.012` | `+0.514` | `-0.137 ± 0.018` |
| `llm.28` | `+0.0185 ± 0.0025` | `+0.0185 ± 0.0025` | `+0.0090 ± 0.0020` | `+0.0376 ± 0.0094` | `-0.0108 ± 0.0012` | `-0.0047` / `-0.0231` | `+0.039 ± 0.007` | `+0.465` | `-0.108 ± 0.014` |
| `llm.32` | `-0.0034 ± 0.0016` | `-0.0034 ± 0.0016` | `-0.0011 ± 0.0019` | `-0.0079 ± 0.0037` | `-0.0083 ± 0.0025` | `-0.0028` / `-0.0192` | `-0.008 ± 0.003` | `-0.143` | `-0.005 ± 0.003` |

**`LLaVA-1.5-7B` (bidirectional CLIP ViT-L/336 + causal Vicuna-7B, 576 tokens):**

| Site | `avg(N,R)` B−T | `Δ(B−T)` vs `llm.0` | `int_BT` (`4..19`) | `edg_BT` (`0..3/20..23`) | `avg(N,H)` R−L | `int_RL` / `edg_RL` | `slope_row` | `r_row` | `semantic.ce` B−T (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vit.0` | `+0.0025 ± 0.0031` | `-0.0097 ± 0.0086` | `+0.0006 ± 0.0045` | `+0.0064 ± 0.0009` | `+0.0008 ± 0.0014` | `-0.0002` / `+0.0029` | `+0.006 ± 0.004` | `+0.158` | `-0.013 ± 0.015` |
| `vit.23` | `+0.0103 ± 0.0037` | `-0.0020 ± 0.0030` | `+0.0040 ± 0.0035` | `+0.0228 ± 0.0058` | `+0.0055 ± 0.0020` | `+0.0043` / `+0.0079` | `+0.022 ± 0.006` | `+0.213` | `-0.031 ± 0.011` |
| `llm.0` | `+0.0123 ± 0.0066` | `+0.0000 ± 0.0000` | `+0.0054 ± 0.0060` | `+0.0261 ± 0.0084` | `+0.0041 ± 0.0026` | `+0.0032` / `+0.0059` | `+0.026 ± 0.010` | `+0.292` | `-0.049 ± 0.039` |
| `llm.8` | `+0.0166 ± 0.0100` | `+0.0044 ± 0.0035` | `+0.0060 ± 0.0056` | `+0.0379 ± 0.0189` | `+0.0116 ± 0.0016` | `+0.0026` / `+0.0294` | `+0.037 ± 0.020` | `+0.441` | `-0.092 ± 0.026` |
| `llm.16` | `+0.0299 ± 0.0097` | `+0.0177 ± 0.0034` | `+0.0138 ± 0.0078` | `+0.0622 ± 0.0135` | `+0.0097 ± 0.0046` | `+0.0030` / `+0.0231` | `+0.065 ± 0.016` | `+0.619` | `-0.138 ± 0.034` |
| `llm.24` | `+0.0299 ± 0.0074` | `+0.0177 ± 0.0015` | `+0.0144 ± 0.0060` | `+0.0610 ± 0.0104` | `+0.0119 ± 0.0033` | `+0.0038` / `+0.0282` | `+0.063 ± 0.014` | `+0.668` | `-0.135 ± 0.027` |
| `llm.28` | **`+0.0349 ± 0.0078`** | `+0.0226 ± 0.0019` | `+0.0179 ± 0.0062` | `+0.0689 ± 0.0112` | `+0.0130 ± 0.0049` | `+0.0032` / `+0.0326` | `+0.073 ± 0.015` | `+0.710` | `-0.150 ± 0.028` |
| **`llm.32`** | **`+0.0354 ± 0.0069`** | **`+0.0231 ± 0.0014`** | `+0.0157 ± 0.0055` | `+0.0748 ± 0.0102` | `+0.0129 ± 0.0044` | `+0.0026` / `+0.0335` | **`+0.076 ± 0.012`** | **`+0.713`** | **`-0.167 ± 0.029`** |

**`NEO-2B` (native bidirectional image attention across all 40 Qwen3 layers):**

| Site | `avg(N,R)` B−T | `Δ(B−T)` vs `llm.0` | `int_BT` (`4..19`) | `edg_BT` (`0..3/20..23`) | `avg(N,H)` R−L | `int_RL` / `edg_RL` | `slope_row` | `r_row` | `semantic.ce` B−T (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm.0` | `+0.0003 ± 0.0034` | `+0.0000 ± 0.0000` | `-0.0027 ± 0.0056` | `+0.0063 ± 0.0064` | `+0.0069 ± 0.0026` | `+0.0101` / `+0.0006` | `+0.008 ± 0.005` | `+0.132` | `-0.026 ± 0.017` |
| `llm.5` | `+0.0039 ± 0.0024` | `+0.0036 ± 0.0055` | `+0.0015 ± 0.0007` | `+0.0086 ± 0.0062` | `+0.0019 ± 0.0014` | `+0.0036` / `-0.0014` | `+0.011 ± 0.005` | `+0.186` | `+0.010 ± 0.012` |
| `llm.10` | `-0.0004 ± 0.0053` | `-0.0007 ± 0.0053` | `+0.0034 ± 0.0091` | `-0.0078 ± 0.0024` | `+0.0073 ± 0.0034` | `+0.0033` / `+0.0155` | `+0.000 ± 0.006` | `-0.000` | `+0.007 ± 0.004` |
| `llm.15` | `-0.0017 ± 0.0033` | `-0.0021 ± 0.0057` | `+0.0084 ± 0.0051` | `-0.0220 ± 0.0058` | `+0.0189 ± 0.0063` | `+0.0078` / `+0.0412` | `-0.008 ± 0.007` | `-0.083` | `-0.002 ± 0.013` |
| `llm.20` | `-0.0021 ± 0.0040` | `-0.0024 ± 0.0059` | `+0.0061 ± 0.0046` | `-0.0184 ± 0.0047` | `+0.0212 ± 0.0041` | `+0.0087` / `+0.0462` | `-0.007 ± 0.008` | `-0.074` | `-0.003 ± 0.011` |
| `llm.30` | `-0.0012 ± 0.0006` | `-0.0015 ± 0.0031` | `+0.0050 ± 0.0028` | `-0.0135 ± 0.0042` | `+0.0224 ± 0.0023` | `+0.0092` / **`+0.0489`** | `-0.005 ± 0.004` | `-0.049` | `-0.001 ± 0.009` |
| `llm.35` | `-0.0004 ± 0.0038` | `-0.0007 ± 0.0072` | `+0.0050 ± 0.0017` | `-0.0111 ± 0.0097` | `+0.0172 ± 0.0025` | `+0.0060` / `+0.0398` | `-0.004 ± 0.010` | `-0.041` | `-0.004 ± 0.038` |
| `llm.40` | **`+0.0048 ± 0.0026`** | **`+0.0045 ± 0.0021`** | `+0.0092 ± 0.0051` | `-0.0039 ± 0.0063` | `+0.0193 ± 0.0002` | `+0.0081` / `+0.0418` | `+0.006 ± 0.002` | `+0.054` | `-0.019 ± 0.009` |

*(Token-index OLS slopes `slope_tok` match `slope_row` to within 5%: Chameleon `llm.8` `+0.286 ± 0.035`, LLaVA `llm.32` `+0.080 ± 0.013`, NEO `llm.40` `+0.007 ± 0.002`.)*

### 2. Dense Reconstruction & Verbalizability Gradients (3-Seed Mean ± SD)

| Model | Site | Dense `r2` B−T | Dense `r2` `int_RL` / `edg_RL` | `lens_logit` `topk_hit` B−T (`r_row`) | `lens_text` `topk_hit` B−T (`r_row`) |
|---|---|---:|---:|---:|---:|
| **`Chameleon-7B`** | `llm.0` | `+0.0047 ± 0.0006` | `+0.0013` / `+0.0018` | `-0.0000 ± 0.0000` (`-0.15`) | `+0.0000 ± 0.0000` (—) |
| | `llm.8` | **`+0.0254 ± 0.0005`** | `+0.0032` / `+0.0175` | `-0.0000 ± 0.0000` (`-0.03`) | `+0.0024 ± 0.0008` (`+0.18`) |
| | `llm.16` | **`+0.0244 ± 0.0006`** | `+0.0012` / `-0.0320` | `-0.0001 ± 0.0000` (`-0.24`) | `-0.0026 ± 0.0008` (`-0.34`) |
| | `llm.32` | `+0.0020 ± 0.0011` | `-0.0033` / **`-0.1239`** | `+0.0000 ± 0.0000` (—) | `+0.0000 ± 0.0000` (—) |
| **`LLaVA-1.5-7B`** | `llm.0` | `-0.0127 ± 0.0005` | `+0.0056` / `+0.0101` | `+0.0001 ± 0.0005` (`-0.07`) | `-0.0004 ± 0.0007` (`-0.14`) |
| | `llm.4` | **`-0.0365 ± 0.0051`** | `+0.0012` / `+0.0070` | `-0.0004 ± 0.0004` (`-0.28`) | `-0.0000 ± 0.0007` (`+0.00`) |
| | `llm.8` | `-0.0293 ± 0.0035` | `+0.0014` / `+0.0091` | `-0.0112 ± 0.0024` (`-0.87`) | **`+0.0460 ± 0.0024`** (`+0.82`) |
| | `llm.16` | `-0.0053 ± 0.0019` | `+0.0038` / `+0.0136` | **`-0.0269 ± 0.0026`** (`-0.90`) | `+0.0029 ± 0.0022` (`+0.13`) |
| | `llm.24` | `-0.0109 ± 0.0037` | `+0.0024` / `+0.0112` | `+0.0060 ± 0.0025` (`+0.26`) | **`+0.0213 ± 0.0011`** (`+0.74`) |
| | `llm.32` | `-0.0117 ± 0.0052` | `+0.0006` / `+0.0075` | **`+0.0141 ± 0.0019`** (`+0.60`) | **`+0.0141 ± 0.0019`** (`+0.60`) |
| **`NEO-2B`** | `llm.0` | `-0.0001 ± 0.0000` | `-0.0001` / `+0.0003` | `+0.0002 ± 0.0000` (`+0.44`) | `-0.0004 ± 0.0014` (`-0.01`) |
| | `llm.15` | `+0.0133 ± 0.0020` | `-0.0051` / `+0.0026` | `-0.0051 ± 0.0002` (`-0.81`) | **`-0.0301 ± 0.0023`** (`-0.82`) |
| | `llm.20` | `+0.0104 ± 0.0018` | `-0.0046` / `+0.0028` | `-0.0061 ± 0.0008` (`-0.78`) | `-0.0146 ± 0.0006` (`-0.79`) |
| | `llm.35` | `-0.0038 ± 0.0040` | `-0.0017` / `+0.0197` | **`-0.0191 ± 0.0015`** (`-0.79`) | **`-0.0312 ± 0.0014`** (`-0.83`) |
| | `llm.40` | `-0.0077 ± 0.0021` | `-0.0029` / `+0.0220` | **`-0.0229 ± 0.0019`** (`-0.83`) | **`-0.0229 ± 0.0019`** (`-0.83`) |

### 3. Protocol v2 Aggregate Readout Baselines (`view=none`, 3-Seed Mean ± SD)

| Model | Site | `macro_f1` | `oracle_macro_f1` | `within_acc − within_major` | `dense.r2` | `r2_mean` / `r2_detail` | `lens_logit` hit | `lens_text` hit | `lens_text` KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Chameleon-7B`** | `llm.0` | `0.0055 ± 0.0002` | `0.5954 ± 0.0137` | `-0.2066 ± 0.0013` | `0.4265 ± 0.0021` | `0.474` / `0.063` | `0.0004` | `0.0000` | `2.852` |
| | `llm.8` | **`0.5611 ± 0.0167`** | `0.5954 ± 0.0137` | **`+0.1037 ± 0.0033`** | `0.8325 ± 0.0012` | `0.903` / `0.300` | `0.0005` | **`0.0378 ± 0.0007`** | `5.659` |
| | `llm.16` | `0.4099 ± 0.0181` | `0.5954 ± 0.0137` | `+0.0619 ± 0.0088` | `0.8465 ± 0.0006` | `0.913` / `0.343` | `0.0005` | `0.0029 ± 0.0001` | `3.190` |
| | `llm.32` | `0.0409 ± 0.0023` | `0.5954 ± 0.0137` | `-0.1554 ± 0.0067` | `0.6897 ± 0.0034` | `0.765` / `0.115` | `0.0000` | `0.0000` | `0.000` |
| **`LLaVA-1.5-7B`** | `vit.23` | `0.6398 ± 0.0069` | `0.5990 ± 0.0082` | `+0.0794 ± 0.0073` | `0.2211 ± 0.0050` | `0.254` / `0.016` | — | — | — |
| | `llm.0` | `0.6201 ± 0.0087` | `0.5990 ± 0.0082` | `+0.0768 ± 0.0054` | `0.2344 ± 0.0060` | `0.269` / `0.016` | `0.0019` | `0.0240 ± 0.0012` | `5.386` |
| | `llm.16` | `0.6777 ± 0.0136` | `0.5990 ± 0.0082` | `+0.1232 ± 0.0067` | `0.2772 ± 0.0075` | `0.319` / `0.014` | `0.0265` | `0.0580 ± 0.0030` | `2.344` |
| | `llm.32` | **`0.7099 ± 0.0121`** | `0.5990 ± 0.0082` | **`+0.1243 ± 0.0065`** | `0.2510 ± 0.0090` | `0.290` / `0.008` | `0.1463` | `0.1463 ± 0.0066` | `0.000` |
| **`NEO-2B`** | `llm.0` | `0.0612 ± 0.0044` | `0.5818 ± 0.0083` | `-0.1241 ± 0.0071` | `0.9918 ± 0.0001` | `0.999` / `0.964` | `0.0003` | `0.0079 ± 0.0009` | `13.775` |
| | `llm.20` | `0.5863 ± 0.0118` | `0.5818 ± 0.0083` | `+0.1099 ± 0.0083` | `0.3819 ± 0.0058` | `0.448` / `0.106` | `0.0234` | `0.0629 ± 0.0020` | `6.367` |
| | `llm.40` | **`0.6399 ± 0.0179`** | `0.5818 ± 0.0083` | `+0.1067 ± 0.0049` | `0.2495 ± 0.0059` | `0.306` / `0.015` | `0.1086` | `0.1086 ± 0.0038` | `0.000` |

---

## Mechanistic Findings

1. **Causal attention without bidirectional vision pre-encoding induces an extreme, monotonic raster ramp (`Chameleon-7B`).** At pre-causal `llm.0`, `avg(none, rot180)` row accuracy is identically symmetric (`row 0 = 0.246`, `row 23 = 0.246`, `B−T = +0.0000 ± 0.0000`). Once causal self-attention activates (`llm.4`–`llm.8`), semantic accuracy climbs by **+40 percentage points** from row 0 (`0.308`) to rows 14–18 (`0.702–0.711`), yielding `B−T = +0.1367 ± 0.0174` (`int_BT = +0.0795 ± 0.0112`, `semantic.ce = −0.614 ± 0.127` nats). Even pixel reconstruction benefits from causal context denoising (`dense.r2` rises from `0.427` to `0.850`, with `B−T = +0.0254 ± 0.0005` at `llm.8` and `+0.0261 ± 0.0006` at `llm.12`).
2. **Bidirectional CLIP pre-encoding damps — but does not eliminate — causal LLM raster accumulation (`LLaVA-1.5-7B`).** Because CLIP ViT already lifts `llm.0` semantic accuracy to `0.745`, the causal Vicuna-7B backbone adds a smaller (~6× smaller than Chameleon) but rock-solid monotonic shift across all three views individually (`none +0.019`, `hflip +0.019`, `rot180 +0.027`), raising `avg(N,R) B−T` from `+0.0123` (`llm.0`) to `+0.0354` (`llm.32`, `Δ(B−T) = +0.0231 ± 0.0014`, `r_row = +0.713`). In contrast to Chameleon's dense denoising, early causal layers of LLaVA *mix away* local pixel detail faster on late tokens (`dense.r2` B−T dips to `-0.0365 ± 0.0051` at `llm.4`, `r_row = -0.767`) because late tokens attend over a larger pool of semantic visual keys.
3. **Native bidirectional image attention eliminates the vertical semantic gradient across the entire LLM (`NEO-2B`).** Across all 40 Qwen3 layers, `NEO-2B`'s `avg(N,R)` row profile remains a symmetric center-peaked bell (`row 0 = 0.642`, `rows 11–13 = 0.738–0.750`, `row 23 = 0.623` at `llm.40`), with `|avg(N,R) B−T| <= 0.0048` and 95% bootstrap CIs overlapping zero at every layer (`llm.20`: `[-0.0095, +0.0052]`; `llm.30`: `[-0.0096, +0.0068]`; `llm.40`: `[-0.0033, +0.0127]`). Critically, raw `none` and `hflip` B−T drift slightly upward in `NEO-2B` (`+0.012` / `+0.018` from `llm.0` to `llm.40`) purely because foreground accuracy rises faster than sky accuracy, while `rot180` stays flat (`-0.002`) — directly proving why the `rot180` flip control is indispensable.
4. **Opposite-sign verbalizability gradients expose text-prefix RoPE proximity vs causal accumulation.** Under bidirectional image attention (`NEO-2B`), all image tokens share `t=5` while the text prefix sits at 2D-RoPE origin `(h=0, w=0)`. Once visual tokens enter the pretrained LLM layers (`llm.15`–`llm.40`), tokens closer to `h=0` (top rows) verbalize **better** than bottom rows (`lens_text` B−T = `-0.0312 ± 0.0014` at `llm.35`, `lens_logit` = `-0.0229 ± 0.0019` at `llm.40`, `r_row = -0.83`). Under causal attention (`LLaVA-1.5`), the same text-prefix proximity initially causes an **inverted** `lens_logit` gradient at mid-depth (`llm.16`: `-0.0269 ± 0.0026`, `r_row = -0.90`), while the learned affine `lens_text` translator reads out richer late-token semantics positively (`+0.0460` at `llm.8`, `+0.0213` at `llm.24`, converging to `+0.0141` at `llm.32`).
5. **Chameleon-7B's late autoregressive VQ-prediction pivot creates a scanline-wrap cliff and a transient cross-modal text subspace.** Because Chameleon predicts next VQ tokens autoregressively over image positions, semantic recoverability peaks early at `llm.8` (`macro_f1 = 0.5611 ± 0.0167`) alongside a transient affine-translatable text subspace (`lens_text` `topk_hit = 0.0378 ± 0.0007` vs `lens_logit <= 0.0005`), then collapses by `llm.32` (`macro_f1 = 0.0409`, `lens_text = 0.0000`). In `llm.16`–`llm.32`, representations pivot from encoding patch `t` to predicting patch `t+1`. For interior tokens `t+1` is adjacent (`16 px` right), whereas at the rightmost VQ column (`col 31`) `t+1` wraps to `col 0` of row `r+1` on the opposite side of the image, carving sharp cliffs at `col 20` (`dense.r2 = 0.555`, 4:3 landscape center-crop right edge) and `col 23` (`0.365`, 1:1/portrait right edge) vs `~0.701` everywhere else (`edg_RL = -0.1239 ± 0.0092` vs `int_RL = -0.0033 ± 0.0003` across all 3 seeds).
6. **Left-edge corner sink explains non-causal horizontal asymmetry (`avg(N,H) R−L`).** Both `NEO-2B` (`llm.30`: `edg_RL = +0.0489` vs `int_RL = +0.0092`, turning on abruptly after the 12 pre-buffer layers) and `LLaVA-1.5` (`llm.32`: `edg_RL = +0.0335` vs `int_RL = +0.0026`) exhibit depressed accuracy at `cols 0..3` and especially token `(0,0)` (an attention-sink / RoPE-origin register effect), proving that interior-vs-edge spatial decomposition is required to separate global causal mixing from boundary sinks.

---

## Prediction Scoreboard & Compute Ledger

| Record | Description | Predictions scored | GPU-h |
|---|---|---|---:|
| `e001` | `LLaVA-1.5-7B` full s0 + HF availability check | 4 HIT, 2 PARTIAL (`lens_logit` mid-depth inverted; runtime +25%) | 1.36 |
| `e002` | `NEO-2B` & `Chameleon-7B` adapters + checks/smokes | FAILED on `NEO-2B` (`transformers 5.24.1` `ROPE_INIT_FUNCTIONS` break); `Chameleon` check + textlens smoke HIT | 0.12 |
| `e003` | `NEO-2B` `transformers<5` pin + full check/smoke suite | 5 HIT (both adapters `OK`, smokes matched directional hierarchy) | 0.49 |
| `e004` | `NEO-2B` full textlens + `protocol_v2` s0 | 4 HIT, 1 MISS (`avg(N,H) R−L` `+0.0236` -> discovered left-edge corner sink) | 1.00 |
| `e005` | `Chameleon-7B` full textlens + `protocol_v2` s0 | 4 HIT, 1 PARTIAL (`lens_text` transiently `0.0373 > 0.01` at `llm.8`) | 1.55 |
| `e006` | `NEO-2B` + `LLaVA-1.5-7B` multi-seed replication (`s1, 2`) | 3 HIT, 1 PARTIAL (`LLaVA` `s2` lower pre-LLM baseline nudged raw `llm.16`/`24` just below `+0.025`; `Δ(B−T)` HIT on all 3 seeds) | 2.51 |
| `e007` | `Chameleon-7B` multi-seed replication (`s1, 2`) | 2 HIT, 2 PARTIAL (`s2` `llm.8` `+0.1173` vs `+0.120` & `llm.16` `+0.0740` vs `+0.075`; `s1` walltime `82.6` vs `82 min`) | 2.52 |
| **Total** | **3 models × 3 seeds + 3 full text lenses + checks/smokes** | **22 HIT, 6 PARTIAL, 1 MISS, 1 infra failure (fixed)** | **9.56 / 15.0** |

---

## Confounds, Limitations & Follow-Ups

- **Cross-model confounds:** `Chameleon-7B`, `LLaVA-1.5-7B`, and `NEO-2B` differ in scale, training corpus, positional encoding (1D RoPE vs 2D+1D RoPE), and vision tokenization (discrete VQ vs CLIP ViT vs native patchify). The `rot180`/`hflip` control makes every raster gradient a strictly **within-model** measurement, and including `LLaVA-1.5-7B` confirms that causal attention induces a positive gradient on continuous tokens as well as discrete VQ tokens; however, cross-model magnitude differences remain descriptive rather than an isolated attention-mask ablation inside one pretrained checkpoint.
- **Suggested follow-up (outside current scope):** An exact within-checkpoint attention-mask intervention (e.g., flipping `NEO-2B`'s image-token attention mask to causal at inference or probing a causal-vs-bidirectional matched training pair) would directly separate the architecture's mask effect from its training-time adaptation to causal context.
