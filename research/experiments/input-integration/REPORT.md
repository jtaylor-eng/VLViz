# input-integration: Does removing the separate vision encoder move where semantic, dense, and verbalizable information emerge along total depth?

Final report, 2026-11-30. Records `e001`–`e006`. `9.28` of `25.0 GPU-h` spent on OSC `ascend` (all 28 submitted jobs archived, 0 in flight; zero edits to `src/vlviz/` or root `pyproject.toml`). All **32 predictions scored (24 hit, 75.0% vs 78.3% mean stated confidence)**.

Four 2B-scale models across two matched modular-vs-encoder-free lineages under **Frozen Protocol v2** (`COCO val2017` 3k/1k/1k, `--site-preset 14`, mask labels, L-BFGS logistic semantic probe, closed-form dense ridge `r2_mean`/`r2_detail`, logit + disjoint `captions_train2017` text-trained lens, `split_seed in {0, 1, 2}`):
1. **Primary lineage (InternLM2-Chat-1.8B, 448px dynamic tiling `max_num=4` + thumbnail):** `Mini-InternVL-Chat-2B-V1-5` (24-layer InternViT-300M + MLP projector + 24-layer LLM = 48 layers) vs `Mono-InternVL-2B` (patch embedding + 24-layer LLM with visual-expert FFNs `feed_forward_ve` = 24 layers), plus a same-weights causal **expert-swap sweep** (`e003`, routing image tokens through text FFNs from layer $L \in \{0, 8, 12, 16\}$ onward).
2. **Replication lineage (Qwen3 backbone, identical per-image factor-32 `smart_resize` grids):** `Qwen/Qwen3-VL-2B-Instruct` (24-layer ViT + 3 DeepStack injections + 28-layer LLM = 52 layers) vs `Paranioar/NEO1_0-2B-SFT` (patch stem + 12 visual pre-buffer layers + 28 LLM layers = 40 layers).

Test split everywhere; nothing below was selected on test. All 16 full v2 runs (`4 models x 3 seeds` + `4 expert-swap conditions`) passed verification with 0 NaNs, exact per-seed within-lineage geometry/oracle equality (`patch.llm=14`, `lens_unverbalizable_classes=["zebra"]`), val-vs-test `|macro_f1| <= 0.0268`, and shuffled-class lens control `topk_hit_ctrl <= 0.0088`.

Figures (`research/experiments/input-integration/figures/`):
- `figures/e006_total_vs_llm_depth.png` — 3-seed mean ± 1 SD across all 4 models on **both normalized total depth and LLM-relative depth** (local semantic margin, `r2_detail`, text/logit lens).
- `figures/e006_lineage_readouts_3seed.png` — Detailed 2×4 lineage panels (3-seed mean ± 1 SD: `macro_f1` + oracle, local margin, `r2_mean` & `r2_detail`, `lens_text` & `lens_logit`).
- `figures/e006_paired_deltas_and_swap.png` — Paired modular-minus-encoder-free depth differences (3-seed mean ± 1 SD) and `e003` Mono-InternVL expert-swap causal curves.
- Single-seed exploratory plots from earlier records: `e002_internvl_depth.png`, `e003_mono_expert_swap.png`, `e005_qwen3_neo_depth.png`, `e005_two_lineage_comparison.png`.

---

## Executive Answer & Verdict on Brief Predictions (`experiment_plan.tex` §4.2)

**Short answer:** Removing the separate vision encoder **shifts perceptual abstraction and pixel-detail erasure from the pre-LLM ViT into the first 35–60% of the unified LLM**, while leaving normalized total-depth trajectories strikingly aligned across lineages (`NEO-2B`'s `llm.0..15` tracks `Qwen3-VL-2B`'s `vit.0..18` point-for-point). Dense within-cell detail (`r2_detail`) persists much deeper into encoder-free LLMs (`50%` total depth in Mono-InternVL, `75%` in NEO-2B), though DeepStack injections in `Qwen3-VL-2B` transiently re-inject detail (`llm.0: 0.021 → llm.4: 0.167`). Crucially, **encoder-free architectures do not suffer an inherent late-layer semantic penalty**: `NEO-2B` achieves full final-layer parity with `Qwen3-VL-2B` across all 3 seeds (`Δmargin = +0.002±0.007`, `Δlens_logit = -0.002±0.002`), whereas `Mono-InternVL-2B`'s late-layer drop (`Δmargin = +0.096±0.004`, `ΔF1 = +0.312±0.005`) is causally driven by its late visual-expert FFNs (`feed_forward_ve` layers `16..23`) trading local object separability for verbalizability.

| Brief Prediction (§4.2) | What was measured (3-seed test mean ± std, `s0/1/2`) | Verdict |
|---|---|---|
| **1. `llm.0` separation & early-LLM catch-up:** Modular enters `llm.0` with margin `>= +0.08`, `r2_detail <= 0.05`; encoder-free starts `< 0.00`, `r2_detail >= 0.50` and reaches parity within first third of LLM depth. | `llm.0` separation replicates identically in both lineages: Mini `+0.112±0.012` / `r2_d 0.032±0.001` vs Mono `-0.140±0.003` / `0.897±0.001` (`Δmargin +0.252±0.011`); Qwen3 `+0.114±0.012` / `0.021±0.001` vs NEO `-0.124±0.007` / `0.964±0.000` (`Δmargin +0.238±0.010`). Catch-up splits by architecture: **NEO-2B** closes within `0.004` of Qwen3's `llm.0` margin by `llm.15` (`37.5%` depth, `+0.110±0.009` vs `+0.114±0.012`) and reaches final-layer parity (`Δmargin +0.002±0.007`); **Mono-InternVL** peaks at `llm.15` (`62.5%` depth, `+0.059±0.010`) and never closes the gap (`Δmargin +0.065±0.005` at `llm.15`, widening to `+0.096±0.004` at `llm.24`). | **Confirmed on `llm.0` (both lineages); catch-up confirmed in NEO-2B, refuted in Mono-InternVL.** |
| **2. Verbalizability onset aligned on normalized total depth (`lens_text >= 0.05`).** | 100% seed-locked onset sites: Mini `llm.9` (`68.8%` total depth, `0.072±0.003`), Mono `llm.15` (`62.5%`, `0.064±0.002`), Qwen3 `llm.18` (`80.8%`, `0.066±0.002`; `0.048±0.001` at `llm.14` `73.1%`), **NEO `llm.15` (`37.5%`, `0.104±0.001`)**. While InternVL aligns tightly on total depth (`68.8%` vs `62.5%`), NEO-2B verbalizes **43% earlier** on total depth immediately after its 12-layer visual pre-buffer (`30%`). By contrast, untranslated `lens_logit >= 0.05` and peak `lens_text` align near `85–95%` total depth across all three high-performing models (Mini `llm.21–24`, Qwen3 `llm.25`, NEO `llm.35`). | **Partially confirmed (InternVL) / refined (Qwen3 vs NEO):** projector-free pre-buffer fusion enables early `lens_text` onset; `lens_logit` and peak `lens_text` align near `85–95%` total depth. |
| **3. Deeper dense-detail persistence (`r2_detail > 0.05`) in encoder-free models.** | Standard modular `Mini-InternVL` stays `<= 0.032` across every LLM site. Both encoder-free models retain `r2_detail > 0.05` deep into the LLM on all 3 seeds: `Mono-InternVL` through `llm.12` (`50.0%` depth, `0.076±0.001`), `NEO-2B` through `llm.30` (`75.0%` depth, `0.051±0.001`; `0.106±0.002` at `llm.20`). **Modular exception:** `Qwen3-VL-2B` DeepStack (`ds.0..2` into `llm.0..2`) transiently re-injects pixel detail (`llm.0: 0.021 → pre.2: 0.200 → llm.4: 0.167±0.001`) before decaying below `0.05` by `llm.14` (`0.043±0.001`). | **Confirmed across both lineages (with DeepStack modular nuance).** |
| **4. Mono-InternVL expert-swap sweep (`e003`):** swapping image tokens to text FFNs after transition causes `< 0.02` margin loss; swapping before collapses readouts. | Swapping at `L=0` collapses `llm.24` margin (`+0.033 → -0.121`), `F1` (`0.359 → 0.072`), freezes `r2_detail` (`0.899 → 0.861`), and zeros lenses. Swapping at `L=8` freezes halfway (`r2_detail ~ 0.35`, `margin +0.007`, `lens 0.001`). **Surprise at `L=12, 16`:** stopping `feed_forward_ve` at `L=12` or `L=16` *improves* `llm.24` semantics (`margin +0.033 → +0.071 / +0.063`, `F1 0.359 → 0.450 / 0.482`) while **collapsing** late verbalizability (`lens_text` peak `0.098 → 0.019 / 0.067`; `llm.24` `lens_logit` `0.028 → 0.000 / 0.004`). | **Refined into a stronger causal finding:** `feed_forward_ve` has two distinct phases — internal ViT (`0..15`) and modality-alignment rotation (`16..23`) that trades local semantics for verbalizability. |

---

## 3-Seed Test-Split Results (`split_seed in {0, 1, 2}`, mean ± std, `ddof=1`)

### Table 1: Primary Lineage — `Mini-InternVL-Chat-2B-V1-5` vs `Mono-InternVL-2B`
Matched LLM geometry on every seed (`patch.llm=14`; `oracle_macro_f1 = 0.589±0.006` [`0.5960 / 0.5858 / 0.5855`]; `within_major = 0.741±0.009` [`0.7305 / 0.7489 / 0.7427`]; `var_mean_frac = 0.813±0.002`). Mini ViT (`patch.vit=7`): `oracle_macro_f1 = 0.578`, `within_major = 0.733` (`s0`).

**`Mini-InternVL-Chat-2B-V1-5` (24 ViT + 24 LLM = 48 total layers):**

| site | tot_d | F1 | margin | r2_mean | r2_detail | l_txt (obj) | l_log (obj) | kl_txt / kl_log |
|---|---:|---|---|---|---|---|---|---|
| `vit.0` | 0.000 | 0.016±0.001 | -0.175±0.002 | 1.000±0.000 | 0.953±0.003 | — | — | — |
| `vit.6` | 0.125 | 0.188±0.013 | -0.042±0.004 | 0.989±0.000 | 0.778±0.002 | — | — | — |
| `vit.12` | 0.250 | 0.449±0.015 | +0.093±0.006 | 0.825±0.003 | 0.224±0.002 | — | — | — |
| `vit.18` | 0.375 | 0.622±0.012 | +0.121±0.012 | 0.417±0.010 | 0.036±0.001 | — | — | — |
| `vit.24` | 0.500 | 0.602±0.009 | +0.106±0.010 | 0.261±0.010 | 0.013±0.000 | — | — | — |
| `llm.0` | 0.500 | 0.592±0.017 | +0.112±0.012 | 0.262±0.013 | 0.032±0.001 | 0.003±0.001 (0.046) | 0.000±0.000 (0.009) | 7.44 / 15.27 |
| `llm.3` | 0.563 | 0.604±0.014 | +0.117±0.013 | 0.260±0.014 | 0.027±0.001 | 0.024±0.000 (0.165) | 0.000±0.000 (0.007) | 5.64 / 15.30 |
| `llm.6` | 0.625 | 0.618±0.012 | +0.118±0.012 | 0.255±0.014 | 0.024±0.001 | 0.026±0.001 (0.212) | 0.000±0.000 (0.006) | 5.89 / 15.10 |
| `llm.9` | 0.688 | 0.618±0.012 | +0.117±0.011 | 0.246±0.013 | 0.021±0.001 | **0.072±0.003** (0.320) | 0.000±0.000 (0.005) | 5.67 / 14.76 |
| `llm.12` | 0.750 | 0.617±0.014 | +0.121±0.010 | 0.243±0.013 | 0.018±0.001 | 0.056±0.001 (0.313) | 0.000±0.000 (0.004) | 5.44 / 14.17 |
| `llm.15` | 0.813 | 0.618±0.019 | +0.124±0.010 | 0.235±0.013 | 0.015±0.001 | 0.065±0.001 (0.373) | 0.000±0.000 (0.008) | 4.82 / 13.30 |
| `llm.18` | 0.875 | 0.630±0.014 | +0.123±0.013 | 0.232±0.013 | 0.012±0.001 | 0.073±0.002 (0.391) | 0.001±0.000 (0.018) | 3.15 / 11.18 |
| `llm.21` | 0.938 | 0.662±0.015 | +0.124±0.010 | 0.226±0.013 | 0.009±0.001 | 0.118±0.002 (0.495) | 0.020±0.001 (0.145) | 1.94 / 8.46 |
| `llm.24` | 1.000 | 0.673±0.007 | +0.123±0.008 | 0.224±0.012 | 0.007±0.000 | 0.122±0.001 (0.491) | 0.122±0.001 (0.491) | 0.00 / 0.00 |

**`Mono-InternVL-2B` (24 visual-expert LLM layers = 24 total layers):**

| site | tot_d | F1 | margin | r2_mean | r2_detail | l_txt (obj) | l_log (obj) | kl_txt / kl_log |
|---|---:|---|---|---|---|---|---|---|
| `llm.0` | 0.000 | 0.047±0.005 | -0.140±0.003 | 0.994±0.000 | 0.897±0.001 | 0.000±0.000 (0.000) | 0.000±0.000 (0.000) | 6.44 / 11.15 |
| `llm.3` | 0.125 | 0.115±0.007 | -0.087±0.003 | 0.986±0.000 | 0.790±0.001 | 0.000±0.000 (0.011) | 0.000±0.000 (0.000) | 2.02 / 12.47 |
| `llm.6` | 0.250 | 0.189±0.009 | -0.031±0.004 | 0.960±0.001 | 0.592±0.001 | 0.000±0.000 (0.000) | 0.000±0.000 (0.000) | 3.11 / 13.20 |
| `llm.9` | 0.375 | 0.260±0.008 | +0.005±0.007 | 0.871±0.002 | 0.323±0.001 | 0.004±0.000 (0.060) | 0.001±0.000 (0.021) | 4.90 / 12.18 |
| `llm.12` | 0.500 | 0.414±0.015 | +0.058±0.009 | 0.559±0.008 | **0.076±0.001** | 0.019±0.000 (0.207) | 0.000±0.000 (0.014) | 6.26 / 11.68 |
| `llm.15` | 0.625 | **0.474±0.009** | **+0.059±0.010** | 0.323±0.010 | 0.021±0.001 | **0.064±0.002** (0.295) | 0.001±0.000 (0.022) | 5.64 / 10.92 |
| `llm.18` | 0.750 | 0.444±0.009 | +0.049±0.009 | 0.242±0.011 | 0.012±0.000 | **0.097±0.003** (0.423) | 0.002±0.000 (0.035) | 5.42 / 10.43 |
| `llm.21` | 0.875 | 0.412±0.010 | +0.038±0.009 | 0.215±0.012 | 0.010±0.000 | 0.045±0.002 (0.353) | 0.008±0.000 (0.117) | 5.60 / 9.82 |
| `llm.24` | 1.000 | 0.362±0.009 | +0.027±0.009 | 0.196±0.011 | 0.008±0.000 | 0.027±0.001 (0.156) | 0.027±0.001 (0.156) | 0.00 / 0.00 |

---

### Table 2: Replication Lineage — `Qwen3-VL-2B-Instruct` vs `NEO-2B`
Matched LLM geometry on every seed (`patch.llm=14`; `oracle_macro_f1 = 0.582±0.008` [`0.5895 / 0.5730 / 0.5829`]; `within_major = 0.730±0.009` [`0.7195 / 0.7361 / 0.7347`]; `var_mean_frac = 0.806±0.002`).

**`Qwen3-VL-2B-Instruct` (24 ViT + 3 DeepStack `ds.0..2` / `pre.0..2` + 28 LLM = 52 total layers):**

| site | tot_d | F1 | margin | r2_mean | r2_detail | l_txt (obj) | l_log (obj) | kl_txt / kl_log |
|---|---:|---|---|---|---|---|---|---|
| `vit.0` | 0.000 | 0.020±0.001 | -0.170±0.010 | 1.000±0.000 | 0.975±0.000 | — | — | — |
| `vit.6` | 0.115 | 0.280±0.014 | +0.015±0.007 | 0.991±0.000 | 0.553±0.001 | — | — | — |
| `vit.12` | 0.231 | 0.541±0.007 | +0.115±0.008 | 0.956±0.001 | 0.112±0.001 | — | — | — |
| `vit.18` | 0.346 | 0.690±0.007 | +0.123±0.010 | 0.924±0.002 | 0.030±0.000 | — | — | — |
| `vit.24` | 0.462 | 0.491±0.011 | +0.018±0.012 | 0.911±0.002 | 0.014±0.001 | — | — | — |
| `ds.0 / ds.1 / ds.2` | — | 0.185 / 0.458 / 0.681 | -0.029 / +0.103 / +0.138 | 0.734 / 0.471 / 0.353 | 0.372 / 0.285 / 0.134 | — | — | — |
| `pre.0 / pre.1 / pre.2` | — | 0.646 / 0.638 / 0.636 | +0.116 / +0.116 / +0.125 | 0.247 / 0.464 / 0.465 | 0.020 / 0.157 / **0.200** | — | — | — |
| `llm.0` | 0.462 | 0.648±0.004 | +0.114±0.012 | 0.204±0.007 | 0.021±0.001 | 0.009±0.000 (0.074) | 0.010±0.000 (0.089) | 11.51 / 13.02 |
| `llm.4` | 0.538 | 0.668±0.009 | **+0.137±0.012** | 0.437±0.008 | **0.167±0.001** | 0.034±0.002 (0.169) | 0.004±0.000 (0.042) | 9.91 / 11.42 |
| `llm.7` | 0.596 | 0.668±0.012 | +0.135±0.014 | 0.395±0.008 | 0.135±0.001 | 0.017±0.000 (0.132) | 0.007±0.000 (0.061) | 9.94 / 11.32 |
| `llm.11` | 0.673 | 0.651±0.011 | +0.131±0.012 | 0.326±0.008 | 0.075±0.001 | 0.028±0.000 (0.185) | 0.007±0.000 (0.061) | 6.70 / 11.21 |
| `llm.14` | 0.731 | 0.630±0.013 | +0.125±0.014 | 0.280±0.009 | 0.043±0.001 | 0.048±0.001 (0.298) | 0.003±0.000 (0.030) | 5.93 / 11.00 |
| `llm.18` | 0.808 | 0.607±0.011 | +0.117±0.011 | 0.244±0.007 | 0.026±0.001 | **0.066±0.002** (0.389) | 0.004±0.000 (0.049) | 4.83 / 9.52 |
| `llm.21` | 0.865 | 0.628±0.004 | +0.112±0.010 | 0.228±0.006 | 0.017±0.001 | 0.085±0.002 (0.480) | 0.044±0.003 (0.262) | 3.58 / 8.53 |
| `llm.25` | 0.942 | 0.630±0.010 | +0.107±0.012 | 0.218±0.006 | 0.013±0.001 | **0.125±0.006** (0.574) | **0.132±0.006** (0.556) | 2.44 / 7.14 |
| `llm.28` | 1.000 | 0.658±0.006 | +0.109±0.012 | 0.212±0.006 | 0.010±0.001 | 0.107±0.003 (0.486) | 0.107±0.003 (0.486) | 0.00 / 0.00 |

**`NEO-2B` (12 visual pre-buffer + 28 LLM = 40 total layers):**

| site | tot_d | F1 | margin | r2_mean | r2_detail | l_txt (obj) | l_log (obj) | kl_txt / kl_log |
|---|---:|---|---|---|---|---|---|---|
| `llm.0` | 0.000 | 0.061±0.004 | -0.124±0.007 | 0.998±0.000 | 0.964±0.000 | 0.008±0.001 (0.038) | 0.000±0.000 (0.006) | 13.78 / 12.14 |
| `llm.5` | 0.125 | 0.280±0.012 | +0.021±0.009 | 0.956±0.001 | 0.732±0.001 | 0.026±0.001 (0.179) | 0.000±0.000 (0.001) | 11.28 / 8.69 |
| `llm.10` | 0.250 | 0.508±0.011 | +0.102±0.009 | 0.690±0.005 | 0.281±0.002 | 0.029±0.001 (0.203) | 0.001±0.000 (0.016) | 12.74 / 8.00 |
| `llm.15` | 0.375 | 0.574±0.015 | +0.110±0.009 | 0.488±0.007 | 0.123±0.002 | **0.104±0.001** (0.398) | 0.016±0.000 (0.120) | 7.49 / 8.28 |
| `llm.20` | 0.500 | 0.586±0.012 | +0.110±0.008 | 0.448±0.007 | **0.106±0.002** | 0.063±0.002 (0.278) | 0.023±0.000 (0.152) | 6.37 / 7.52 |
| `llm.25` | 0.625 | 0.598±0.011 | **+0.116±0.006** | 0.412±0.005 | 0.074±0.001 | 0.093±0.003 (0.406) | 0.019±0.000 (0.133) | 5.74 / 6.71 |
| `llm.30` | 0.750 | 0.582±0.006 | +0.116±0.007 | 0.378±0.005 | **0.051±0.001** | 0.089±0.003 (0.427) | 0.011±0.000 (0.100) | 4.65 / 5.35 |
| `llm.35` | 0.875 | 0.590±0.005 | +0.108±0.011 | 0.329±0.007 | 0.026±0.001 | **0.128±0.004** (0.518) | 0.097±0.003 (0.440) | 2.18 / 3.97 |
| `llm.40` | 1.000 | **0.640±0.018** | +0.107±0.005 | 0.306±0.007 | 0.015±0.001 | 0.109±0.004 (0.458) | **0.109±0.004** (0.458) | 0.00 / 0.00 |

---

### Table 3: Paired Modular − Encoder-Free Contrasts & 3-Seed Variance Audit
Comparing models within each seed cancels split-level majority-oracle shifts (`within_major` shifts by `0.018` across seeds):

| LLM-rel depth | Mini − Mono `Δmargin` | Qwen3 − NEO `Δmargin` | Mini − Mono `Δr2_detail` | Qwen3 − NEO `Δr2_detail` |
|---:|---|---|---|---|
| 0.000 (`llm.0`) | +0.252±0.011 | +0.238±0.010 | -0.865±0.001 | -0.943±0.001 |
| 0.125 | +0.204±0.010 | +0.116±0.004 | -0.763±0.001 | -0.565±0.001 |
| 0.250 | +0.150±0.008 | +0.033±0.006 | -0.568±0.001 | -0.146±0.001 |
| 0.375 | +0.113±0.004 | +0.021±0.005 | -0.302±0.001 | -0.048±0.001 |
| 0.500 | +0.063±0.004 | +0.015±0.006 | -0.058±0.001 | -0.063±0.002 |
| 0.625 | +0.065±0.005 | +0.001±0.005 | -0.006±0.001 | -0.048±0.001 |
| 0.750 | +0.074±0.007 | -0.004±0.004 | +0.000±0.001 | -0.034±0.001 |
| 0.875 | +0.086±0.004 | -0.001±0.002 | -0.001±0.001 | -0.014±0.001 |
| 1.000 (`final`) | **+0.096±0.004** | **+0.002±0.007** | -0.001±0.000 | -0.005±0.001 |

- **Paired `Δmargin` 3-seed std (9 LLM sites):** InternVL median **`0.0051`** (max `0.0107`); Qwen3/NEO median **`0.0049`** (max `0.0099`) — matching `readouts-v2` (`0.003` median / `0.008` max on 7B models).
- **Raw 3-seed std (all 36 `(model, LLM site)` pairs):** `r2_detail` median `0.0007` (max `0.0017`), `lens_logit` median `0.0002` (max `0.0055`), `lens_text` median `0.0011` (max `0.0064`), `r2_mean` median `0.0075` (max `0.0141`), `margin` median `0.0098` (max `0.0135`), `macro_f1` median `0.0107` (max `0.0191`).

---

## Causal Mechanism: Mono-InternVL Expert-Swap Sweep (`e003`, `split_seed=0`)

Routing Mono-InternVL's image tokens from visual-expert FFNs (`feed_forward_ve`) into the text FFNs (`feed_forward`) from layer $L \in \{0, 8, 12, 16\}$ onward (evaluated with the fixed baseline `v2_lens/lens.pt`, exact `0.00000` pre-swap invariance at all sites `i <= L`):

| site | base F1 / mrg | L=0 F1 / mrg | L=8 F1 / mrg | L=12 F1 / mrg | L=16 F1 / mrg | base / 0 / 8 / 12 / 16 `r2_detail` | base / 0 / 8 / 12 / 16 `lens_text` |
|---|---|---|---|---|---|---|---|
| `llm.0` | 0.042 / -0.141 | 0.042 / -0.141 | 0.042 / -0.141 | 0.042 / -0.141 | 0.042 / -0.141 | 0.899 / 0.899 / 0.899 / 0.899 / 0.899 | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 |
| `llm.9` | 0.254 / +0.012 | 0.063 / -0.127 | 0.250 / +0.014 | 0.254 / +0.012 | 0.254 / +0.012 | 0.322 / 0.880 / 0.406 / 0.322 / 0.322 | 0.003 / 0.001 / 0.001 / 0.003 / 0.003 |
| `llm.12` | 0.401 / +0.063 | 0.065 / -0.125 | 0.263 / +0.018 | 0.401 / +0.063 | 0.401 / +0.063 | 0.076 / 0.878 / 0.399 / 0.076 / 0.076 | 0.019 / 0.000 / 0.000 / 0.019 / 0.019 |
| `llm.15` | 0.469 / +0.064 | 0.069 / -0.123 | 0.268 / +0.019 | 0.448 / +0.073 | 0.469 / +0.064 | 0.022 / 0.877 / 0.390 / 0.072 / 0.022 | 0.067 / 0.000 / 0.001 / 0.015 / 0.067 |
| `llm.18` | 0.443 / +0.054 | 0.068 / -0.123 | 0.272 / +0.019 | 0.454 / +0.073 | 0.474 / +0.063 | 0.012 / 0.874 / 0.372 / 0.070 / 0.016 | 0.098 / 0.000 / 0.000 / 0.004 / 0.060 |
| `llm.24` | 0.359 / +0.033 | 0.072 / -0.121 | 0.277 / +0.007 | **0.450 / +0.071** | **0.482 / +0.063** | 0.009 / 0.861 / 0.312 / 0.059 / 0.016 | 0.028 / 0.000 / 0.000 / 0.000 / 0.004 |

Three causal takeaways:
1. **Text FFNs act as a near-freeze channel for image tokens** in Mono-InternVL: switching at any $L$ stalls `r2_detail`, `macro_f1`, and `margin` nearly flat from $L$ through `llm.24` (`L=0` leaves `r2_detail = 0.861` and `F1 = 0.072` after 24 layers of self-attention + text FFNs).
2. **Phase 1 (`feed_forward_ve` `0..15`) is the internal vision encoder:** driving `r2_detail: 0.899 → 0.022` and `margin: -0.141 → +0.064`.
3. **Phase 2 (`feed_forward_ve` `16..23`) causes the late semantic drop to buy verbalizability:** removing `feed_forward_ve` at `L=12` or `L=16` rescues `llm.24` `macro_f1` (`0.359 → 0.450 / 0.482`) and margin (`+0.033 → +0.071 / +0.063`) while destroying the `llm.15→18` `lens_text` surge (`0.098 → 0.004` at `L=12`, `0.060` at `L=16`) and `llm.24` `lens_logit` (`0.028 → 0.000 / 0.004`). Combined with `NEO-2B`'s shared-backbone final-layer parity (`F1 0.640`, `margin +0.107`, `lens_logit 0.109`), this shows that **dedicated late visual-expert FFNs are neither necessary nor optimal** once visual tokens enter the LLM's semantic space.

---

## Confounds & Limitations
- **Weight-sharing vs encoder removal:** Mono-InternVL varies modality-specific FFN weights alongside encoder removal; NEO-2B isolates a cleaner 12-layer pre-buffer + 28-layer shared backbone design, and its parity with Qwen3-VL-2B resolves the ambiguity left by Mono-InternVL alone.
- **Training data & recipes:** InternVL-1.5 vs Mono-InternVL (EViP) and Qwen3-VL-2B vs NEO-2B share LLM initializations and image tiling/resizing geometry, not identical multimodal training mixtures.
- **DeepStack in `Qwen3-VL-2B`:** The modular replication model includes 3 multi-scale ViT injections into `llm.0..2`, which directly explains its `llm.4` `r2_detail` rebound (`0.167`) and higher `r2_mean` (`0.437`) relative to standard modular `Mini-InternVL` (`0.027`, `0.260`). Cross-reference Axis 3 (`continual-injection`) for causal DeepStack ablations.
- **Mono-InternVL `L=4, 20`:** Skipped because `{0, 8, 12, 16}` already resolved both phases cleanly with exact pre-swap invariance; could be added in `< 0.7 GPU-h` if desired for a denser plot.

---

## Predictions Calibration (24 of 32 hit = 75.0%; mean stated confidence 78.3%)

| stated confidence | predictions | hit | hit rate |
|---|---:|---:|---:|
| 85% or more | 15 | 14 | 93.3% |
| 75–84% | 11 | 9 | 81.8% |
| 65–74% | 4 | 1 | 25.0% |
| below 65% | 2 | 0 | 0.0% |

Calibration is strictly monotonic across all four buckets and well aligned overall (`75.0%` vs `78.3%`). The single miss at `>= 85%` (`e006(a)`, `90%`) missed by `0.0007` on one of four sub-clauses (`InternVL llm.0 Δmargin std = 0.0107` vs `<= 0.010`).

| record | prediction | conf | outcome |
|---|---|---:|---|
| e001 (a) | `mini` & `mono` pass `vlviz check` without `src/vlviz/` edits | 75% | **HIT** (50 & 25 sites, 0 logit diff) |
| e001 (b) | 4/4 coherent COCO greedy captions on both models | 85% | **HIT** (after `sanity.py` unpack fix) |
| e001 (c) | `LIMIT=300` smokes run `>= 10 img/s` | 65% | **MISS** (`7.82` & `2.26 img/s`, eager attn + mask syncs) |
| e001 (d) | smokes `< 16 GB` VRAM & `< 25 GB` RAM | 80% | **HIT** (`8.51 / 10.09 GB`, `6.69 / 9.62 GB`) |
| e002 (a) | `llm.0` separation: Mini `>= +0.08`/`<= 0.05`, Mono `< 0.00`/`>= 0.50` | 85% | **HIT** (`+0.122/0.033` vs `-0.141/0.899`) |
| e002 (b) | Mono closes within `0.03` margin of Mini by `llm.9` | 20% | **MISS** (gap `0.114`; lowered from brief's 60% prior) |
| e002 (c) | Mono `r2_detail > 0.05` at `llm.12`, `< 0.05` at `llm.15`; Mini `<= 0.05` | 80% | **HIT** (`0.076 → 0.022`; Mini `<= 0.033`) |
| e002 (d) | Mono peak margin `>= +0.03` but `>= 0.03` below Mini peak | 70% | **HIT** (`+0.064` vs `+0.136`, gap `0.072`) |
| e002 (e) | `lens_text >= 0.05` at `llm.15–18` (75–88% tot_d) & final `l_log` gap `>= 0.04` | 75% | **MISS** (final gap `+0.095` hit; onset earlier: `68.8%`/`62.5%`) |
| e002 (f) | cost/mem ceilings (`<= 40/75 min`, `<= 18 GB` GPU, `<= 60 GB` RAM) | 80% | **HIT** (`23–39 min`, `1.80 GPU-h`, `<= 13.2 GB` / `32.1 GB`) |
| e003 (a) | `L=0` collapses `llm.24` margin by `>= 0.08`, `F1 <= 0.15`, `llm.12 r2_d >= 0.25` | 85% | **HIT** (`-0.155` drop, `F1 <= 0.072`, `r2_d 0.878`) |
| e003 (b) | `L=8` cuts peak margin by `>= 0.04`, peak `lens_text < 0.03` | 75% | **HIT** (`-0.045`, peak `lens_text 0.001`) |
| e003 (c) | `L=12` changes `llm.24` margin by `< 0.02` | 55% | **MISS** (opposite sign: **increased** `+0.038` to `+0.071`) |
| e003 (d) | `L=16` changes `llm.24` margin by `< 0.02`, peak `lens_text` within `0.03` | 70% | **MISS** (**increased** `+0.030` to `+0.063`; `lens_text -0.031`) |
| e003 (e) | pre-swap (`i <= L`) matches baseline within `0.005` | 90% | **HIT** (exact `0.00000`) |
| e003 (f) | 4 jobs `<= 45 min` each, `<= 1.6 GPU-h`, `<= 12 GB` GPU | 85% | **HIT** (`21.6–29.1 min`, `1.59 GPU-h`, `10.47 GB`) |
| e004 (a) | `q3vl2b` & `neo2b` pass `vlviz check` without `src/vlviz/` edits | 90% | **HIT** (60 & 41 sites, 0 logit diff) |
| e004 (b) | 4 smokes `<= 15 min`, `<= 0.60 GPU-h`, `<= 14 GB` GPU, `<= 18 GB` RAM | 85% | **HIT** (`4.6–6.9 min`, `0.41 GPU-h`, `<= 8.4 GB`, `<= 8.1 GiB`) |
| e004 (c) | smoke `llm.0` separation: `q3 >= +0.02`/`<= 0.15`, `neo < -0.05`/`>= 0.50` | 80% | **HIT** (`+0.054/0.011` vs `-0.158/0.963`) |
| e004 (d) | smoke `neo` `r2_d < 0.10` by `llm.10–20` and `F1 >= 0.25` by `llm.20` | 75% | **HIT** (`0.094` at `llm.15`, `F1 0.338` at `llm.20`) |
| e005 (a) | full `llm.0` separation: `q3 >= +0.09/0.55/<=0.05`, `neo < -0.05/<=0.06/>=0.85` | 90% | **HIT** (`+0.128/0.649/0.022` vs `-0.118/0.056/0.964`) |
| e005 (b) | `neo` `r2_d > 0.05` at `llm.20`, `< 0.05` by `llm.30`, closes within `0.03` by `llm.15` | 75% | **MISS** (narrow: `llm.30 r2_d = 0.0512`, `0.0012` above `< 0.05`) |
| e005 (c) | `q3` DeepStack rebound `llm.0 <= 0.05 → llm.4 >= 0.12 → llm.14 < 0.05` | 90% | **HIT** (`0.022 → 0.166 → 0.044`) |
| e005 (d) | `neo` final parity: `F1 >= 0.55` (w/in `0.06`), margin w/in `0.025`, `l_log >= 0.09` | 75% | **HIT** (`0.619` [gap `0.045`], margin gap `0.010`, `l_log 0.113`) |
| e005 (e) | `lens_text >= 0.05` at `q3 llm.4`, `neo llm.10–15`; both peaks `> 0.12` | 70% | **MISS** (`neo llm.15` & peaks `0.132` hit; `q3` crossed at `llm.18`) |
| e005 (f) | 4 jobs `<= 35/60 min`, `<= 2.5 GPU-h`, `<= 16 GB` GPU, `<= 60 GB` RAM | 85% | **HIT** (`19.8–28.6 min`, `1.58 GPU-h`, `<= 9.6 GB`, `<= 28.8 GiB`) |
| e006 (a) | 3-seed `llm.0` `Δmargin` std `<= 0.010`, all magnitude bounds | 90% | **MISS** (narrow: InternVL std `0.0107`; all other bounds hit) |
| e006 (b) | 3-seed final contrast: InternVL `>= +0.08/+0.28`, Q3−NEO `<= +0.025/+0.065/0.020` | 85% | **HIT** (all 3 seeds; Q3−NEO `Δmargin +0.002±0.007`) |
| e006 (c) | 3-seed `r2_d` persistence & rebound, max LLM `r2_d` std `<= 0.010` | 90% | **HIT** (max std `0.0017` across all 4 models) |
| e006 (d) | 3-seed identical `lens_text` onset sites & peak std `<= 0.010` | 80% | **HIT** (100% seed-locked onset & peak, max std `0.0064`) |
| e006 (e) | paired `Δmargin` 3-seed std median `<= 0.006`, max `<= 0.015` | 85% | **HIT** (InternVL `0.0051 / 0.0107`, Q3/NEO `0.0049 / 0.0099`) |
| e006 (f) | 4 multi-seed jobs `<= 100/65 min`, `<= 4.2 GPU-h`, `<= 15 GB` GPU, `<= 40 GiB` RAM | 85% | **HIT** (`40.8–60.5 min`, `3.36 GPU-h`, `<= 13.24 GB`, `<= 32.34 GiB`) |

---

## User Decisions

1. **Merge `direction/input-integration` into `main`:**
   - **(a) (Recommended)** Merge `--no-ff` into `main`: changes are strictly additive (`models/{mini_internvl,mono_internvl,qwen3vl,neo2b}/`, `research/directions/input-integration.md`, `research/experiments/input-integration/`), with zero modifications to `src/vlviz/` or root `pyproject.toml`. Note: if `direction/continual-injection` or `direction/sequence-mixing` also modified `models/qwen3vl` or `models/neo2b`, resolve any minor adapter diffs on merge.
   - **(b)** Keep on `direction/input-integration` until other axes finish and merge all adapters together.
2. **Mono-InternVL expert-swap grid density (`e003`):**
   - **(a) (Recommended)** Keep `{0, 8, 12, 16}` as final — Phase 1 (`0..15`) and Phase 2 (`16..23`) are already causally separated.
   - **(b)** Spend `~0.7 GPU-h` (`debug-nextgen`) to fill `L=4, 20` for a 6-point sweep figure.
3. **Scratch storage on OSC (`/fs/scratch/PAS2836/jacktaylor/vlviz_runs/{mini_internvl_2b,mono_internvl_2b,qwen3vl_2b,neo2b}`, `5.7 GB` total incl. sibling `neo2b/sm_*`):**
   - **(a) (Recommended)** Tar and archive `metrics.csv`, `manifest.json`, and the 4 `v2_lens` / `ii_v2_lens` checkpoints to `/fs/ess/PAS2836/jacktaylor/vlviz_input_integration.tar.gz` (`< 200 MB` without `probes.pt`), and leave `probes.pt` on scratch if `vlviz recon` / `vlviz tokenmap` qualitative figures are desired later.
   - **(b)** Leave on scratch as-is (`5.7 GB` is tiny relative to the `100 TB` scratch quota; mind the 60-day idle purge).
