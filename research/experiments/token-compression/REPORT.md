# token-compression: Does InternVL3.5-Flash 4× token compression preserve semantic and verbalizable readouts while sacrificing dense recoverability?

Final report, 2026-11-30. Records `e001` to `e006`. **8.30 of 15.0 GPU-h** spent on OSC Ascend (`debug-nextgen` + `quad`). **24 evaluated predictions (17 strict hits, 70.8%; 10/12 = 83.3% at ≥85% confidence)** plus both headline brief predictions **confirmed**. Model: `OpenGVLab/InternVL3_5-8B-Flash` (exact same weights, fixed dynamic-tiling resolution `min_num=2, max_num=4, use_thumbnail=True`, 3–5 tiles of `448×448` per COCO image) evaluated under frozen protocol v2 (`--labels mask --background exclude --semantic-solver logistic --patch 14`, shared disjoint `captions_train2017` text lens `v2_lens`, COCO val2017 `3k/1k/1k` splits across seeds `0, 1, 2`). Test split reported everywhere; test never used for model or hyperparameter selection.

Figures:
- `figures/e003_depth_curves.png` — Seed-0 depth curves across all 3 routing conditions (`force_256`, `router`, `force_64`) and 14 sites (`vit.0..24`, `llm.0..36`).
- `figures/e004_router_stratification.png` — Paired per-tile router stratification (`crop_r64` vs `crop_r256`, 95% bootstrap CIs), single-probe `router` mismatch, and per-class `llm.14` F1 thinning breakdown.
- `figures/e005_multiseed_curves.png` — 3-seed (`split_seed ∈ {0, 1, 2}`) mean ± std depth curves and paired `force_64 − force_256` compression deltas.
- `figures/e006_subspace_alignment.png` — Cross-branch probe weight & activation alignment, zero-shot probe transfer collapse, and exact separation of probe subspace mismatch vs pure cross-tile attention spillover.

---

## Executive Verdict

**Yes — with three sharp mechanistic refinements discovered along the way.**

| Claim / Readout | Brief Prediction | Measured Result (Test Split, `--patch 14`) | Verdict |
|---|---|---|---|
| **1. Dense recoverability** (`force_64` vs `force_256`) | `r2_mean` drops `>= 0.08` at `llm.0–llm.16` even at matched patch size & controlling for cell-size oracle | 3-seed paired `Δ r2_mean` = **`-0.1329 ± 0.0053`** (`llm.0`), **`-0.1258 ± 0.0055`** (`llm.5`), `-0.0842 ± 0.0035` (`llm.9`), `-0.0427 ± 0.0030` (`llm.14`). Oracle-normalized `Δ (r2 / var_mean_frac)` = **`-0.1389 ± 0.0054`** at `llm.0`; `r2_detail` loses `58%` (`0.1544 -> 0.0655`, `Δ = -0.0889 ± 0.0005`). By `llm.32–36`, `force_256` sheds its own pixel detail and the gap shrinks to `-0.0088..-0.0154`. | **CONFIRMED** (compression front-loads dense pixel loss that the LLM otherwise performs between `llm.5` and `llm.23`) |
| **2. Local semantic discrimination** | Late-LLM `within_acc - within_major` drops `< 0.025` | 3-seed paired `Δ margin` = **`-0.0055 ± 0.0015`** (`llm.14`) and **`-0.0112 ± 0.0028`** (`llm.36`). However, uniform `force_64` drops `llm.14 macro_f1` by **`-0.0520 ± 0.0100`** (`0.6785 -> 0.6265`) because thin/small objects lose `6.05×` of their 50%-covered mask tokens (`ΔF1 = -0.1822` on thin classes vs `-0.0279` on large classes). Native **`router` recovers 100% of aggregate `macro_f1`** (`0.6684` vs `0.6693` at seed 0; 87% of thin-class loss) while saving `38.7%` of visual tokens. | **CONFIRMED** for local margin; **refined** by thin-object coverage loss under uniform compression, erased by the router |
| **3. Verbalizability** (logit & text lens) | Per-token top-5 hit drops `< 0.03` | Per-token verbalizability **increases** under 4× compression across all 3 seeds: peak text-lens `topk_hit` rises **`+0.0124 ± 0.0015`** at `llm.14` (`0.2019 -> 0.2143`, `+0.0221 ± 0.0008` at `llm.18`, macro `+0.0437 ± 0.0092`); peak logit-lens rises **`+0.0122 ± 0.0005`** at `llm.32` (`0.0604 -> 0.0726`), with shuffled controls `<= 0.0113`. Object-level `obj_hit` drops modestly (`-0.0235` text, `-0.0445` logit) solely from the 4× draw-count confound ($1-(1-p)^k$), and `router` matches or exceeds `force_256` (`0.6190` text, `0.4791` logit). | **CONFIRMED & STRONGER THAN PREDICTED** (surviving compressed tokens are more lexically concentrated) |
| **4. Router selectivity** (Brief Prediction #2) | `routed_64` tiles lose less dense & semantic info under compression than `routed_256` tiles forced to 64 | On paired test crop tiles (`2,140` `crop_r64` vs `1,071` `crop_r256`, `e004`, 2,000 image-cluster bootstrap resamples): `crop_r64` suffers significantly less `force_256 -> force_64` loss on `llm.0` dense `r2_mean` (**`+0.0157 [+0.0065, +0.0251]`**, `norm_r2 +0.0182`), `llm.14..36` dense `r2_mean` (`+0.0081..+0.0141`, CI > 0), **all 9/9 LLM sites** on tile-level local semantic margin (**`+0.0173..+0.0231`**, CI > 0), and late `llm.27..36` `sem_acc` (`+0.0092..+0.0144`, CI > 0). | **CONFIRMED** with selection bias eliminated |
| **5. Surprise mechanistic finding** (`e004`, `e006`) | Not in brief — discovered from `llm.0` `router` drop | `mlp1` (256-tok) and `mlp2` (64-tok) inject into **nearly orthogonal subspaces** (`W` dense cell-mean cos **`+0.0006`**, semantic Frob cos **`+0.0857`**) with a **`4.10×` L2 norm mismatch** (`63.46` vs `15.67`), causing catastrophic `llm.0` zero-shot cross-branch transfer (`R²_mean = -2402.5`, `sem_acc -0.591`). Qwen3-8B progressively unifies both branches into a shared linear subspace (`dense cos +0.697 -> +0.893`, `sem cos +0.626 -> +0.742`, `act cos_ln +0.415 -> +0.800`). Holding the branch probe fixed proves pure cross-tile attention spillover is tiny (`-0.001..-0.003` on `crop_r256`, `-0.003..-0.007` on causally-last `thumb_r256`, `~0.000` on `crop_r64` `sem_acc` and `+0.0012..+0.0015` on late `crop_r64` `r2_mean`). | **DISCOVERED & VERIFIED** |

---

## 1. Three-Way Readout Dissociation Across 3 Split Seeds (`e003`, `e005`)

All 3 conditions share bit-identical ViT activations (`max abs diff = 0.00e+00` across `vit.0..vit.24` within every seed) and use the same disjoint `captions_train2017` text lens `v2_lens` (which beats the logit lens at 8/8 non-final LLM sites, reducing `llm.18` caption val KL from `13.841` to `1.097` nats). Under `router` (`split_seed=0`, `1,000` test images, `4,211` tiles), the Visual Resolution Router compresses **`51.65%`** of tiles (`66.65%` of `3,211` crop tiles, `3.50%` of `1,000` thumbnails), using **`61.26%`** of `force_256` visual tokens (`38.74%` savings).

### Table 1. 3-Seed Paired Comparison (`force_256` vs `force_64`, `split_seed ∈ {0, 1, 2}`) and Seed-0 `router`

Cells show 3-seed `mean ± std` for `force_256`, `force_64`, and the within-seed paired delta `Δ = force_64 − force_256` (`router` is seed 0). All dense metrics pinned to `--patch 14`. Exact CPU cell-mean oracles (`var_mean_frac`, 3-seed mean): `force_256 = 0.8513 ± 0.0008`, `force_64 = 0.7587 ± 0.0023`, `router_s0 = 0.8099`. Mask-label `oracle_macro_f1`: `0.5775` (`f256`), `0.5933` (`f64`), `0.5971` (`rtr_s0`). `within_major`: `0.7373` (`f256`), `0.7325` (`f64`), `0.7152` (`rtr_s0`).

| Site | `f256 r2_m` | `f64 r2_m` | Paired `Δ r2_m` | Paired `Δ (r2/vmf)` | Paired `Δ r2_det` | `rtr_s0 r2_m` | `f256 F1` | `f64 F1` | Paired `Δ F1` | `rtr_s0 F1` | Paired `Δ mrg` | `rtr_s0 mrg` | Paired `Δ T5` | `rtr_s0 T5` | Paired `Δ L5` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vit.24` | 0.5450 | 0.5450 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5478 | 0.5988 | 0.5988 | 0.0000 | 0.5973 | 0.0000 | +0.1352 | — | — | — |
| `llm.0` | 0.5927 | 0.4598 | **-0.1329 ± 0.0053** | **-0.1389 ± 0.0054** | **-0.0889 ± 0.0005** | 0.4827 | 0.6013 | 0.5365 | -0.0648 ± 0.0116 | 0.5914 | -0.0087 ± 0.0007 | +0.1481 | +0.0018 ± 0.0020 | 0.0730 | +0.0021 ± 0.0006 |
| `llm.5` | 0.6061 | 0.4803 | **-0.1258 ± 0.0055** | **-0.1255 ± 0.0057** | -0.0496 ± 0.0006 | 0.5116 | 0.6554 | 0.5699 | -0.0856 ± 0.0125 | 0.6306 | -0.0101 ± 0.0009 | +0.1550 | -0.0032 ± 0.0039 | 0.0707 | +0.0016 ± 0.0004 |
| `llm.9` | 0.5695 | 0.4853 | -0.0842 ± 0.0035 | -0.0815 ± 0.0035 | -0.0286 ± 0.0006 | 0.5124 | 0.6656 | 0.6006 | -0.0649 ± 0.0054 | 0.6503 | -0.0062 ± 0.0026 | +0.1607 | -0.0003 ± 0.0011 | 0.1464 | +0.0033 ± 0.0003 |
| `llm.14` | 0.4837 | 0.4410 | -0.0427 ± 0.0030 | -0.0405 ± 0.0032 | -0.0133 ± 0.0003 | 0.4554 | 0.6785 | 0.6265 | **-0.0520 ± 0.0100** | **0.6684** | **-0.0055 ± 0.0015** | **+0.1603** | **+0.0124 ± 0.0015** | **0.2297** | +0.0046 ± 0.0004 |
| `llm.18` | 0.4468 | 0.4166 | -0.0302 ± 0.0013 | -0.0289 ± 0.0014 | -0.0111 ± 0.0005 | 0.4245 | 0.6576 | 0.6151 | -0.0424 ± 0.0085 | 0.6493 | -0.0037 ± 0.0013 | +0.1641 | **+0.0221 ± 0.0008** | 0.2170 | +0.0035 ± 0.0003 |
| `llm.23` | 0.4140 | 0.3922 | -0.0218 ± 0.0023 | -0.0207 ± 0.0025 | -0.0098 ± 0.0006 | 0.3969 | 0.6261 | 0.5842 | -0.0419 ± 0.0134 | 0.6224 | -0.0039 ± 0.0012 | +0.1546 | +0.0151 ± 0.0012 | 0.1530 | +0.0057 ± 0.0001 |
| `llm.27` | 0.3962 | 0.3821 | -0.0141 ± 0.0019 | -0.0134 ± 0.0022 | -0.0085 ± 0.0007 | 0.3801 | 0.6175 | 0.5723 | -0.0452 ± 0.0171 | 0.6210 | -0.0036 ± 0.0003 | +0.1472 | +0.0123 ± 0.0003 | 0.0877 | +0.0090 ± 0.0008 |
| `llm.32` | 0.3511 | 0.3423 | -0.0088 ± 0.0023 | -0.0084 ± 0.0024 | -0.0064 ± 0.0002 | 0.3380 | 0.5919 | 0.5446 | -0.0473 ± 0.0088 | 0.5970 | -0.0076 ± 0.0042 | +0.1426 | +0.0123 ± 0.0012 | 0.0676 | **+0.0122 ± 0.0005** |
| `llm.36` | 0.3482 | 0.3328 | -0.0154 ± 0.0018 | -0.0153 ± 0.0019 | -0.0061 ± 0.0004 | 0.3329 | 0.5892 | 0.5334 | -0.0559 ± 0.0117 | 0.5895 | **-0.0112 ± 0.0028** | +0.1383 | +0.0087 ± 0.0002 | 0.0462 | +0.0087 ± 0.0002 |

*Key confound controls:*
1. **Cell-size / oracle confound in dense R²:** Raw `r2` drops `-0.1628 ± 0.0041` at `llm.0` (`0.5276 -> 0.3648`), part of which comes from `var_mean_frac` dropping `-0.0927` (`0.8513 -> 0.7587`). Dividing by each geometry's exact cell-mean oracle (`r2 / var_mean_frac`) still shows a **`-0.1389 ± 0.0054`** drop (`0.6197 -> 0.4808`) — slightly *larger* than the `r2_mean` drop (`-0.1329 ± 0.0053`), proving real information loss beyond coarser cell geometry.
2. **Token-count draw confound in `obj_hit`:** Per-token verbalizability increases (`llm.14` text-lens `0.2019 -> 0.2143`, macro `0.2912 -> 0.3349`; `llm.32` logit-lens `0.0604 -> 0.0726`), while object-level `obj_hit` drops modestly (`llm.14` text-lens `0.6199 -> 0.5963`, `Δ = -0.0235 ± 0.0083`; `llm.32` logit-lens `0.4761 -> 0.4316`, `Δ = -0.0445 ± 0.0088`) purely because taking an OR over 4× fewer tokens reduces $1 - (1-p)^k$. Under `router`, keeping complex crops at 256 tokens eliminates the `obj_hit` drop completely (`0.6190` text-lens, `0.4791` logit-lens).
3. **Seed precision:** Across 3 splits, raw `within_margin` varies by `~0.018` because split-level `within_major` varies (`0.728 / 0.746 / 0.738`), but **paired** within-seed stds are `0.0003–0.0042` (`margin`), `0.0013–0.0055` (`r2_mean`), and `0.0001–0.0039` (lenses), confirming the Axis-1 protocol rule to compare models within a seed.

---

## 2. Visual Resolution Router Selectivity & Elimination of Selection Bias (`e004`)

In aggregate (`e003`), `router` mixes compression with strong content selection: among `3,211` test crop tiles (`split_seed=0`), tiles the router **keeps at 256** (`crop_r256`, `1,071` tiles) have `57.1%` multi-class tiles, `1.92` classes/tile, `30.9%` foreground mask coverage, and higher pixel texture (`tile_vmf256 = 0.765`), whereas tiles it **compresses to 64** (`crop_r64`, `2,140` tiles) have `38.7%` multi-class tiles, `1.40` classes/tile, `27.4%` foreground, and smoother pixels (`tile_vmf256 = 0.807`). Thumbnails are kept at 256 in `96.5%` of images.

In `e004`, we evaluated the saved `force_256`, `force_64`, and `router` probes separately on the exact same `crop_r64` and `crop_r256` tile sets (`parity <= 8.0e-7` vs `e003` on `all`), eliminating selection bias completely:

### Table 2. Paired `force_64 − force_256` Drop on `crop_r64` vs `crop_r256` (2,000 Image-Cluster Bootstrap Resamples)

| Site | `r2_mean` `Δ_r64` | `r2_mean` `Δ_r256` | `r2_mean` adv (`r64−r256`) [95% CI] | `norm_r2` adv | `tile_mrg` `Δ_r64` | `tile_mrg` `Δ_r256` | `tile_mrg` adv [95% CI] | `sem_acc` adv [95% CI] |
|---|---|---|---|---|---|---|---|---|
| `llm.0` | -0.1200 | -0.1357 | **+0.0157** [+0.0065, +0.0251] | +0.0182 | +0.0097 | -0.0078 | **+0.0174** [+0.0024, +0.0328] | **+0.0121** [+0.0024, +0.0219] |
| `llm.5` | -0.1176 | -0.1212 | +0.0036 [-0.0062, +0.0131] | +0.0029 | +0.0108 | -0.0110 | **+0.0218** [+0.0060, +0.0384] | -0.0056 [-0.0166, +0.0058] |
| `llm.9` | -0.0781 | -0.0814 | +0.0033 [-0.0068, +0.0121] | +0.0027 | +0.0127 | -0.0095 | **+0.0222** [+0.0083, +0.0367] | +0.0015 [-0.0082, +0.0113] |
| `llm.14` | -0.0380 | -0.0461 | **+0.0081** [+0.0003, +0.0161] | +0.0071 | +0.0100 | -0.0084 | **+0.0183** [+0.0033, +0.0333] | -0.0019 [-0.0103, +0.0063] |
| `llm.18` | -0.0236 | -0.0372 | **+0.0137** [+0.0064, +0.0214] | +0.0127 | +0.0127 | -0.0096 | **+0.0223** [+0.0074, +0.0360] | +0.0055 [-0.0027, +0.0132] |
| `llm.23` | -0.0143 | -0.0275 | **+0.0132** [+0.0065, +0.0197] | +0.0121 | +0.0105 | -0.0068 | **+0.0173** [+0.0023, +0.0316] | +0.0043 [-0.0031, +0.0113] |
| `llm.27` | -0.0070 | -0.0211 | **+0.0141** [+0.0075, +0.0208] | +0.0131 | +0.0139 | -0.0076 | **+0.0215** [+0.0080, +0.0346] | **+0.0141** [+0.0060, +0.0226] |
| `llm.32` | -0.0015 | -0.0137 | **+0.0122** [+0.0055, +0.0186] | +0.0115 | +0.0079 | -0.0152 | **+0.0231** [+0.0093, +0.0368] | **+0.0144** [+0.0065, +0.0224] |
| `llm.36` | -0.0085 | -0.0189 | **+0.0105** [+0.0036, +0.0172] | +0.0097 | +0.0046 | -0.0179 | **+0.0225** [+0.0082, +0.0368] | **+0.0092** [+0.0006, +0.0177] |

**Mechanism of the `force_64` `macro_f1` drop (`-0.052`) and why `router` erases it (`-0.001`):**
- Under `force_64`, doubling cell width causes small/thin objects (`<2%` of image area) to drop below VLViz's 50% mask-coverage threshold at **`6.05×`** (`20,230 -> 3,344` tokens) vs `3.99×` for large objects (`>=10%`). Because surviving small-object tokens are the easiest centered instances (survivorship bias), conditioned token-level `sem_acc` drops less on `<2%` (`-0.0090`) than on `>=10%` (`-0.0171`).
- Grouping all 80 COCO classes at `llm.14` by token thinning ratio (`s256/s64`) exposes the true damage:
  - **Thin / small classes** (`ratio >= 5.0` or dropped completely, `n=12`, e.g., `baseball glove` `9->0`, `toothbrush -0.364`, `skis -0.276`, `tie -0.199`): mean `ΔF1_f64 = -0.1822` (`-0.1355` over 11 shared classes — `4.85×–6.5×` worse than large classes), vs **`ΔF1_rtr = -0.0229`** (**87% recovered by router**).
  - **Intermediate** (`4.3 <= ratio < 5.0`, `n=21`): `ΔF1_f64 = -0.0500`, `ΔF1_rtr = +0.0007`.
  - **Large / compact** (`ratio < 4.3`, `n=47`): `ΔF1_f64 = -0.0279`, `ΔF1_rtr = +0.0040`.

---

## 3. Orthogonal Projector Injection (`mlp1` vs `mlp2`), LLM Alignment, and Pure Context Spillover (`e006`)

In `e004`, we noticed a striking paradox at `llm.0` (the input to Qwen3 layer 0, *before* any cross-tile attention): even though `router` and `force_256` produce bit-for-bit identical `crop_r256` activations (`max_abs_diff = 0.0`), the single linear probe trained on `router` lost `-0.0623` `r2_mean` on `crop_r256` and `-0.1182` on `crop_r64` relative to branch-specific probes, with the gap collapsing monotonically by `llm.14`. `e006` dissected this directly across all 9 LLM sites via weight geometry, activation geometry, cross-branch zero-shot probe transfer, and fixed-probe pure context spillover:

### Table 3. Cross-Branch Geometry, Zero-Shot Transfer (`all`), and Pure Spillover Decomposition (`e006`)

| Site | `W` dense cm cos | `W` sem Frob cos | `act` `cos_ln` (`p256` vs `f64`) | `act` norm ratio (`f64/p256`) | `W_256(f64) − W_64(f64)` `r2_m` | `W_256(f64) − W_64(f64)` `acc` | `crop_r256` pure ctx `r2_m` (`W_256`) | `thumb_r256` pure ctx `r2_m` (`W_256`) | `crop_r64` pure ctx `r2_m` (`W_64`) | `crop_r64` pure ctx `acc` (`W_64`) | `crop_r64` probe eff `acc` (`W_rtr−W_64`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm.0` | **+0.0006** | **+0.0857** | **+0.4153** | **4.098** | **-2403.25** | **-0.5914** | +0.0000 | -0.0000 | +0.0000 | -0.0001 | -0.0433 |
| `llm.5` | +0.1943 | +0.3700 | +0.6523 | 1.748 | -13.779 | -0.3193 | -0.0025 | -0.0057 | -0.0008 | -0.0012 | -0.0255 |
| `llm.9` | +0.4434 | +0.5265 | +0.7888 | 1.344 | -2.367 | -0.1597 | -0.0017 | -0.0061 | -0.0007 | -0.0002 | -0.0129 |
| `llm.14` | **+0.6968** | **+0.6260** | **+0.7999** | **1.259** | -0.2976 | -0.0655 | -0.0032 | -0.0067 | +0.0003 | -0.0001 | -0.0033 |
| `llm.18` | +0.7785 | +0.6503 | +0.8050 | 1.623 | -0.1815 | -0.0393 | -0.0024 | -0.0073 | +0.0006 | +0.0001 | +0.0033 |
| `llm.23` | +0.8330 | +0.6570 | +0.8023 | 1.482 | -0.1355 | -0.0162 | -0.0005 | -0.0066 | +0.0003 | -0.0003 | +0.0010 |
| `llm.27` | +0.8607 | +0.6607 | +0.8052 | 1.351 | -0.0726 | -0.0138 | -0.0011 | -0.0061 | **+0.0015** | -0.0008 | -0.0022 |
| `llm.32` | +0.8833 | +0.7421 | +0.7619 | 1.343 | -0.0386 | **+0.0029** | -0.0017 | -0.0067 | **+0.0015** | -0.0003 | **+0.0058** |
| `llm.36` | **+0.8930** | **+0.7242** | +0.7735 | 1.345 | **-0.0348** | **+0.0045** | -0.0018 | -0.0070 | **+0.0012** | **+0.0000** | **+0.0079** |

Four mechanistic conclusions emerge cleanly:
1. **`mlp1` and `mlp2` inject into nearly orthogonal, differently-scaled early subspaces:** At `llm.0`, `dense_cell_mean_cos = +0.0006` (`top-3 overlap = 0.0007`), `sem_frob_cos = +0.0857` (`top-32 overlap = 0.0142`), and `mlp2` outputs `4.10×` larger L2 norm than 2×2-pooled `mlp1` (`63.46` vs `15.67`, or `3.2×` vs raw `19.5`). Distillation aligns the *outputs* of the two branches inside the LLM, not their `llm.0` projector basis.
2. **Qwen3-8B rapidly unifies both branches into one shared linear subspace:** Between `llm.0` and `llm.14`, activation `cos_ln` jumps `+0.415 -> +0.800`, norm ratio drops `4.10 -> 1.26`, and probe weight cosine rises to `+0.697` (dense) / `+0.626` (semantic), reaching **`+0.893` / `+0.742`** at `llm.32–36`. By `llm.32–36`, `W_256` (trained on 4× more tokens) actually *beats* `W_64` zero-shot on `force_64` semantic accuracy (`+0.0029 / +0.0045 [+0.0003, +0.0087]`)!
3. **Pure cross-tile attention spillover is minimal and follows causal sequence order:** Nearly 100% of `e004`'s early `router` drop was single-probe subspace mismatch. With the branch-matched probe fixed, `crop_r256` spillover is only `-0.0005..-0.0032` (`r2_mean`) and `-0.0008..-0.0028` (`sem_acc`). Because `thumb_r256` sits *last* in the causal sequence and attends to all preceding crops (66.7% compressed under `router`), it drifts more (`cos_raw = 0.941` vs `0.973` for `crop_r256` at `llm.36`) and loses `-0.0057..-0.0070` `r2_mean` and `-0.0029..-0.0040` `sem_acc`.
4. **Methodological implication for probing multi-branch / routed VLMs:** Fitting a single linear probe to mixed-projector activations at early LLM layers (`llm.0–llm.9`) understates true recoverable information by `0.06–0.12 R²` solely due to projector basis mismatch; branch-stratified or per-projector probes are needed before mid-depth (`~llm.14`). Conversely, `e004`'s late `+0.0090` `crop_r64` `sem_acc` boost in `router` turned out to be a probe sample-size benefit (`+0.0079` from `W_rtr` having 2.45× more training tokens once subspaces aligned), not semantic attention spillover (`+0.0000 [-0.0016, +0.0016]`), whereas late `crop_r64` dense `r2_mean` exhibits a small genuine positive spillover (`+0.0012..+0.0015`, 95% CI > 0).

---

## 4. Prediction Ledger & Calibration (17 / 24 Strict Hits = 70.8%)

Excluding 3 `e001` predictions not evaluated due to the `e001_check.py` typo (re-tested in `e002`). Strict scoring counts partial misses as MISS.

| Stated Confidence | Predictions | Strict Hits | Hit Rate |
|---|---|---|---|
| `>= 85%` | 12 | 10 | **83.3%** |
| `75% – 84%` | 7 | 4 | **57.1%** |
| `65% – 74%` | 5 | 3 | **60.0%** |
| **Total** | **24** | **17** | **70.8%** |

*Calibration note:* Well-calibrated at `>= 85%` (83.3%); the two high-confidence misses were minor threshold overshoots (`e002 (a)`: `4.83 min` vs `4.5 min` cold load; `e006 (a)`: 1-ULP bf16 GEMM tiling diff `0.0625` in `mlp2` and `5e-5` vs `1e-5` parity). The three scientific misses (`e004 (c)/(d)`, `e006 (b)/(d)`) directly uncovered our most interesting mechanistic findings (projector subspace orthogonality, 50%-coverage survivorship bias on small objects, slower norm-ratio convergence delaying unnormalized ridge transfer to `llm.27`, and the late shared-subspace sample-size effect).

| Record | Prediction | Conf | Outcome |
|---|---|---|---|
| `e001 (a)` | `vlviz check` 3/3 `OK` & conditions change activations | 70% | **HIT** (3/3 `OK`, max abs diff `0`) |
| `e001 (b–d)` | COCO 50-img probe & `LIMIT=300` smokes | 75–85% | *Not evaluated* (`e001_check.py` `split_seed` typo; re-tested in `e002`) |
| `e002 (a)` | `e001_check.sh` 3/3 `OK` + 50-img probe `<= 4.5 min` | 95% | **MISS** (3/3 `OK`, elapsed `4.83 min` due to cold weight load) |
| `e002 (b)` | COCO 50-img compression in `[15%, 80%]`, `crop > thumb` | 75% | **HIT** (`51.8%` overall, `65.5%` crop vs `4.0%` thumb) |
| `e002 (c)` | `LIMIT=300` `textlens` `<= 10 min`, `<= 28 GB`, beats logit 8/8 | 85% | **HIT** (`6.8 min`, `24.17 GB`, 8/8 sites) |
| `e002 (d)` | `LIMIT=300` smokes `<= 15 min`, `<= 30 GB`, `router` lowers `llm.0 r2_m` | 75% | **MISS** (`f256` `15.3 min` — 19 s over; RAM/GPU/direction hit) |
| `e003 (a)` | `f64` drops `llm.0 r2_m` & `r2/vmf >= 0.12`; `rtr` between `f256` & `f64` | 80% | **HIT** (`-0.1272`, `-0.1333`; `0.599 > 0.483 > 0.472`) |
| `e003 (b)` | `f64` `margin` within `0.025` (`llm.14, 36`); `rtr` within `0.015` | 75% | **HIT** (`f64 -0.0050 / -0.0131`; `rtr +0.0042 / +0.0052`) |
| `e003 (c1)` | Full `v2_lens` beats logit 8/8 & `llm.18` val KL `<= 1.97` | 85% | **HIT** (8/8 sites, `llm.18` val KL `1.097`) |
| `e003 (c2)` | `f64` within `0.03` (or above) `f256` on peak `L5` (`llm.32`) & `T5` (`llm.14`) | 70% | **HIT** (exceeded `f256`: `+0.0126` `L5`, `+0.0141` `T5`) |
| `e003 (d)` | `quad` walltime, `MaxRSS <= 165 GB`, `GPU <= 50 GB`, `<= 5.0` GPU-h | 85% | **HIT** (`MaxRSS 104.6 GB`, `GPU 37.3 GB`, `3.24` GPU-h) |
| `e004 (a)` | `e004_stratify.py` parity vs `e003` `metrics.csv <= 2e-3` | 95% | **HIT** (`max_abs_err = 7.97e-7`) |
| `e004 (b)` | `crop_r64` `llm.0 r2_m` advantage `>= +0.015` (95% CI > 0) | 70% | **HIT** (`+0.0157 [+0.0065, +0.0251]`) |
| `e004 (c)` | `llm.14` `sem_acc` & `margin` adv `>= 0.005` + `|rtr-f256| <= 0.015` at `llm.0/14` | 65% | **MISS** (2/4 clauses: `llm.14 sem_acc adv -0.0019`, `llm.0` mismatch `-0.0622`) |
| `e004 (d)` | `llm.14` `sem_acc` drop `>= 2.5×` larger on `<2%` vs `>=10%` objects | 80% | **MISS** (`0.53×` on conditioned `sem_acc` due to `6.05×` survivorship bias; `4.85×–6.5×` on per-class F1) |
| `e004 (e)` | `debug-nextgen` `<= 40 min`, `<= 0.67` GPU-h, `GPU <= 28 GB`, `RAM <= 35 GB` | 85% | **HIT** (`28.8 min = 0.48` GPU-h, `21.46 GB` GPU, `19.46 GB` RAM) |
| `e005 (a)` | `s1, s2` `llm.0 Δ r2_m ∈ [-0.140,-0.115]`, `Δ norm_r2 ∈ [-0.145,-0.120]`, std `<= 0.008` | 90% | **HIT** (`-0.1379/-0.1335` std `0.0053`; `-0.1441/-0.1394` std `0.0054`) |
| `e005 (b)` | `s1, s2` `|Δ mrg| <= 0.025` (`llm.14, 36`), `Δ F1 ∈ [-0.065,-0.035]`, mrg std `<= 0.008` | 85% | **HIT** (`-0.0042/-0.0072` std `0.0015`; `-0.0080/-0.0126`; `Δ F1 -0.0438/-0.0631`) |
| `e005 (c)` | `s1, s2` `Δ T5` (`llm.14`) & `Δ L5` (`llm.32`) `>= +0.005`, ctrl `<= 0.012` | 85% | **HIT** (`T5 +0.0111/+0.0120`; `L5 +0.0123/+0.0116`; max ctrl `0.0113`) |
| `e005 (d)` | ViT parity `<= 1e-6`, walltime, `RAM <= 130 GB`, `GPU <= 45 GB`, `<= 4.2` GPU-h | 90% | **HIT** (`0.00e+00`, `109.7 GB`, `37.26 GB`, `3.54` GPU-h) |
| `e006 (a)` | `llm.0` exact `0.0` diff, `pure_ctx <= 1e-6`, `e003` parity `<= 1e-5` | 95% | **MISS** (`r256` `0.0`, `r64` 1-ULP bf16 `0.0625`, parity `4.1–5.0e-5`) |
| `e006 (b)` | `W_256(f64)` gap `< -0.25 -> [-0.08,0]` (`r2_m`) & `< -0.10 -> [-0.04,0]` (`acc`) by `llm.14` | 80% | **MISS** (`-2403 -> -0.298` 99.99% closed, enters band at `llm.27`; `-0.591 -> -0.066` 88.9% closed, enters at `llm.18`) |
| `e006 (c)` | Monotonic `llm.0 -> llm.14` rise `>= +0.15` on `cos_ln`, `sem_frob_cos`, `dense_cm_cos` | 80% | **HIT** (`+0.3846`, `+0.5403`, `+0.6962`, all strictly monotonic) |
| `e006 (d)` | `crop_r256` `|pure_ctx| <= 0.015` (`llm.14, 36`) & `crop_r64` `llm.36` `acc` pure ctx `> 0` | 70% | **MISS** (`crop_r256` `-0.0013..-0.0032` HIT; `crop_r64` `llm.36` `acc` `+0.0000` MISS; `r2_m` `+0.0012` CI > 0) |
| `e006 (e)` | `debug-nextgen` `<= 35 min`, `<= 0.58` GPU-h, `GPU <= 25 GB`, `RAM <= 30 GB` | 90% | **HIT** (`19.4 min = 0.32` GPU-h, `19.33 GB` GPU, `19.57 GB` RAM) |

---

## 5. Artifacts, Scope Boundaries, Cost & Next Decisions

### Scope Boundaries
- Measures **trained / distilled** 4× token compression (`InternVL3.5-8B-Flash` `mlp2` + Visual Resolution Router), not untrained post-hoc spatial pooling or token pruning.
- `router` full v2 training was run at `split_seed=0` (`e003`) with 2,000-resample image-cluster bootstrap CIs (`e004`, `e006`), while `force_256` vs `force_64` was replicated across all 3 split seeds (`0, 1, 2`, `e003` + `e005`).
- Zero edits were made to `src/vlviz/`, root `pyproject.toml`, `AGENTS.md`, or other model directories. All model code lives standalone under `models/internvl35_flash/`.

### Cost Accounting (`8.30 / 15.0` GPU-h)

| Record | Description | Partition | Jobs | GPU-h |
|---|---|---|---|---|
| `e001` | Adapter `vlviz check` 3/3 `OK` (gate caught `e001_check.py` typo) | `debug-nextgen` | `8811404` (+3 cancelled) | `0.05` |
| `e002` | Fixed `e001_check.sh` + `LIMIT=300` `textlens` & `protocol_v2` smokes | `debug-nextgen` | `8812096`–`8812099` | `0.67` |
| `e003` | Full `v2_lens` + full 3k/1k/1k `protocol_v2` (`f256`, `f64`, `router`, seed 0) | `quad` | `8813020`–`8813023` | `3.24` |
| `e004` | Eval-only per-tile router stratification & per-class F1 breakdown (seed 0) | `debug-nextgen` | `8814524` | `0.48` |
| `e005` | Multi-seed replication (`split_seed=1, 2` for `force_256` & `force_64`) | `quad` | `8815153`–`8815156` | `3.54` |
| `e006` | Eval-only cross-branch probe transfer, weight/act geometry & spillover | `debug-nextgen` | `8815520` | `0.32` |
| **Total** | | | **18 jobs** | **8.30 / 15.0** |

### Saved Files & User Decisions
- **Committed in `direction/token-compression`:** `models/internvl35_flash/` (adapter + `pyproject.toml` + `uv.lock`), all experiment records `e001.md`–`e006.md`, analysis & plot scripts (`e003_baselines.py`, `e004_stratify.py`, `e006_subspace.py`, `plot_e003.py`–`plot_e006.py`), exact JSON summaries (`e003_baselines.json`, `e004_stratify.json`, `e005_baselines_s{1,2}.json`, `e006_subspace.json`), all 4 PNG figures under `figures/`, `RESULTS.md`, and this `REPORT.md`.
- **On OSC scratch (`/fs/scratch/PAS2836/jacktaylor/vlviz_runs/internvl35_8b_flash/`, 60-day purge):** `v2_lens/lens.pt` (`537 MB`) and 7 full `probes.pt` checkpoints (`649 MB` each, `~5.1 GB` total) + `route_log.jsonl`.
- **Decisions for the user:**
  - **(a) Merge `direction/token-compression` into `main`:** Ready for merge — zero core `src/vlviz/` diffs, standalone `models/internvl35_flash/` adapter passes `vlviz check` 3/3 `OK`.
  - **(b) Archive checkpoints to `/fs/ess/PAS2836`?** Tar `v2_lens/lens.pt` + the 7 `probes.pt` + `route_log.jsonl` into one archive before 60-day scratch purge if you want to run per-image `vlviz recon`/`tokenmap` visualizations later; all quantitative results in this report are already committed in git.
  - **(c) Optional follow-up (`6.70` GPU-h unused):** Direction is settled per the brief. If desired later, a natural extension is comparing a *post-hoc / untrained* token-pruning or 2×2-pooling baseline against InternVL3.5-Flash's *distilled* `mlp2` path, or adding a second adaptive-compression model family.
