# output-objective: Does pixel-space generation training (HiDream-O1-Image-8B vs Qwen3-VL-8B) preserve dense recoverability deeper in the LLM at the expense of verbalizability?

Final report, 2026-11-30. Records `e001`–`e004`, `4.97 / 15.0 GPU-h` on OSC Ascend (`0.47 + 2.12 + 2.38 + 0.00`), frozen protocol v2 (`3k train / 1k val / 1k test`, `--site-preset 14`, `split_seed ∈ {0, 1, 2}`). All reported numbers are on the held-out **test** split; test was never used for selection. Machine-readable summary: [e003_summary.json](e003_summary.json).

Figures:
- [figures/e004_v2_curves_3seed.png](figures/e004_v2_curves_3seed.png) — 3-seed depth curves for all three v2 readouts plus `s0` cross-lens controls.
- [figures/e004_paired_deltas_and_diag.png](figures/e004_paired_deltas_and_diag.png) — paired per-seed deltas (`HiDream − Qwen3-VL`) across `llm.0..36` and log-scale residual norm / `<|boi_token|>` collapse diagnostic.
- [figures/e004_recon_comparison.png](figures/e004_recon_comparison.png) — side-by-side `vlviz recon` strips across LLM depth (`COCO 10977`, `248314`).

---

## Executive Verdict

**Qualified yes on depth retention and verbalizability loss — with a sharper, mechanistic three-regime structure than the naive hypothesis predicted.**

Because `HiDream-O1-Image-8B` keeps all **576.4M parameters of `visual.*` (ViT blocks, spatial merger, and all three DeepStack mergers) bit-for-bit frozen** from `Qwen3-VL-8B-Instruct` (`rel_l2_diff = 0.000000`, `exact_zero_frac = 1.0000`; `vit.0..27` and `llm.0` match identically to 4 decimals across all 3 seeds), every downstream difference at `llm.5..36` isolates LLM-trunk generation training (`llm.layers` `rel_l2_diff = 1.60`, `lm_head` `rel_l2_diff = 1.03`).

| Direction Prediction (Brief) | Measured Result (3-seed paired `HiDream − Qwen3-VL`) | Verdict |
|---|---|---|
| **(1) Dense:** Generation training raises `50–100%` LLM `r2_mean` by `>= +0.05` and/or `r2_detail` by `>= +0.02`. | `50–100%` mean (`llm.18..36`) `Δ r2_mean = -0.0115 ± 0.0021` (`0.2698` vs `0.2813`); `50–89%` (`llm.18..32`) `Δ = -0.0001 ± 0.0020`. Instead of a uniform boost, generation training **reshapes the depth profile**: early DeepStack suppression (`llm.5` `-0.1185`, `llm.9` `-0.1587`), slower coarse decay (`llm.9 -> llm.32` loses `0.090` vs Qwen's `0.290`), a clean **late pre-final crossover** (`llm.27` **`+0.0107 ± 0.0002`**, `llm.32` **`+0.0413 ± 0.0017`**), and a sharp final-layer collapse (`llm.36` **`-0.0570 ± 0.0028`**). Within-cell `r2_detail` is **strictly lower** in HiDream at every LLM site (`-0.1026` at `llm.5` to `-0.0038` at `llm.32`). | **Refined / Partial** (crossover at `llm.27–32` is real and coarse-only; aggregate `50–100%` is slightly negative due to `llm.18` and `llm.36`). |
| **(2) Verbalizability:** Lower in HiDream (peak drop `>= 0.05`), even under Qwen's fixed text lens / fixed unembed. | Native logit/text lens collapse to floor everywhere (logit peak `0.0019 ± 0.0003` vs Qwen `0.0487 ± 0.0015`, `Δ = -0.0468`; own text peak `0.0026 ± 0.0001` vs `0.0820 ± 0.0033`, `Δ = -0.0794`). **Cross-lens control (`s0`) separates two effects:** HiDream's `lm_head` collapsed (`text NLL = 11.32` vs `4.35`, `logit_std = 0.29` vs `2.71`), so reading HiDream through Qwen's fixed text lens + Qwen's fixed `unembed` **recovers** substantial verbalizability at `llm.5–23` (`llm.18` `0.0428` vs Qwen `0.0517`), before **genuinely collapsing in late layers** (`llm.27` `0.0143` -> `llm.32` `0.0029` -> `llm.36` `0.0002`, with `unembed_from=qwen` logit lens `<= 0.0033` everywhere). | **Confirmed (late layers)** with critical `lm_head` separation at `llm.5–23`. |
| **(3) Local semantic margin:** Preserved (`|Δ| <= 0.03`). | Preserved tightly across `llm.5–32`: `Δ margin` ranges from **`-0.0026` to `-0.0123`** (paired seed std median `0.0025`, max `0.0068`), while HiDream actually **beats** Qwen in global `macro_f1` by `+0.0243` to `+0.0395` across `llm.5–27`. Only `llm.36` collapses (`Δ margin = -0.0798 ± 0.0059`, `Δ macro_f1 = -0.2628 ± 0.0047`). | **Confirmed** across `llm.5–32`; broken at `llm.36` by `<|boi_token|>` gate. |

---

## 1. Exact Weight Diff & Text Capability Audit (`e001`, `e003`)

Both models load into the exact `Qwen3VLForConditionalGeneration` architecture (750 shared weight tensors; identical `config.json`, `preprocessor_config.json`, `chat_template.json`; HiDream adds 9 flow-matching embedder/output weights unused on the AR condition-token path).

| Weight Group | Params | `||W||_2` Qwen | `||W||_2` HiDream | `rel_l2_diff` | `exact_zero_frac` |
|---|---:|---:|---:|---:|---:|
| `visual.*` (patch/pos/blocks/merger/DeepStack 0–2) | 576,390,416 | — | — | **0.000000** | **1.0000** |
| `llm.embed_tokens` | 622,329,856 | 528.7 | 575.3 | 0.9914 | 0.0014 |
| `llm.layers` (0..35) | 6,946,071,552 | 2221.5 | 3786.2 | 1.5968 (`1.24–2.08`/layer) | 0.0000 |
| `llm.norm` | 4,096 | 135.5 | 216.2 | 0.6420 | 0.0000 |
| `lm_head` | 622,329,856 | 622.9 | 265.6 | 1.0278 | 0.0004 |

- **4-image COCO captioning (`e001`):** Qwen3-VL produces fluent, accurate captions on 4/4 images; HiDream-O1-Image outputs 2/4 empty strings and 2/4 chat-prefix-corrupted hallucinations (`"assistant\n, the image is..."`); swapping Qwen's `norm` + `lm_head` onto HiDream yields multilingual/repetitive gibberish on 4/4.
- **50-caption text LM audit (`e003_logit_diag.py`):** Qwen3-VL next-token `NLL = 4.3457` (`ppl = 77.15`, `logit_std = 2.7098`, `H = 2.978 nats`) vs HiDream `NLL = 11.3153` (`ppl = 82,064`, `logit_std = 0.2943`, `H = 11.336 nats` out of `ln(151936) = 11.93`, top-1 token `<|boi_token|>` on `91.4%` of text tokens with `p = 0.049`).

---

## 2. Three-Seed Frozen Protocol v2 Results (`e002` + `e003`)

All runs used identical preprocessing (`patch = {vit: 7, llm: 14}`), `3000/1000/1000` COCO val2017 splits (`split_seed ∈ {0, 1, 2}`), identical CSV row counts per seed (`63828 / 63774 / 63828`), and `val`–`test` semantic `macro_f1` gaps `<= 0.0218` (mean `<= 0.0102`).

### Table 2A — Dense Reconstruction (`r2_mean`, `r2_detail`, total `r2`; 3-seed mean ± std)

| Site | Qwen `r2_mean` | HD `r2_mean` | Paired `Δ r2_mean` | Qwen `r2_det` | HD `r2_det` | Paired `Δ r2_det` | Paired `Δ r2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vit.0` | `0.9999±0.0000` | `0.9999±0.0000` | `+0.0000±0.0000` | `0.9748±0.0002` | `0.9748±0.0002` | `+0.0000±0.0000` | `+0.0000±0.0000` |
| `vit.7` | `0.9754±0.0003` | `0.9754±0.0003` | `+0.0000±0.0000` | `0.5738±0.0003` | `0.5738±0.0003` | `+0.0000±0.0000` | `+0.0000±0.0000` |
| `vit.14` | `0.7926±0.0028` | `0.7926±0.0028` | `+0.0000±0.0000` | `0.1476±0.0012` | `0.1476±0.0012` | `+0.0000±0.0000` | `+0.0000±0.0000` |
| `vit.20` | `0.6419±0.0054` | `0.6419±0.0054` | `+0.0000±0.0000` | `0.0592±0.0008` | `0.0592±0.0008` | `+0.0000±0.0000` | `+0.0000±0.0000` |
| `vit.27` | `0.4754±0.0046` | `0.4754±0.0046` | `+0.0000±0.0000` | `0.0276±0.0007` | `0.0276±0.0007` | `+0.0000±0.0000` | `+0.0000±0.0000` |
| `llm.0` | `0.2812±0.0068` | `0.2812±0.0068` | `+0.0000±0.0000` | `0.0454±0.0013` | `0.0454±0.0013` | `+0.0000±0.0000` | `+0.0000±0.0000` |
| `llm.5` | `0.5929±0.0056` | `0.4744±0.0034` | **`-0.1185±0.0043`** | `0.1582±0.0013` | `0.0556±0.0011` | **`-0.1026±0.0013`** | `-0.1154±0.0036` |
| `llm.9` | `0.5218±0.0049` | `0.3631±0.0047` | **`-0.1587±0.0027`** | `0.1203±0.0010` | `0.0222±0.0008` | **`-0.0981±0.0007`** | `-0.1469±0.0022` |
| `llm.14` | `0.4118±0.0082` | `0.3337±0.0045` | `-0.0781±0.0037` | `0.0578±0.0007` | `0.0145±0.0008` | `-0.0433±0.0000` | `-0.0714±0.0030` |
| `llm.18` | `0.3547±0.0089` | `0.3143±0.0053` | `-0.0404±0.0039` | `0.0338±0.0011` | `0.0123±0.0007` | `-0.0215±0.0005` | `-0.0368±0.0033` |
| `llm.23` | `0.3077±0.0084` | `0.2956±0.0065` | `-0.0121±0.0024` | `0.0233±0.0011` | `0.0102±0.0007` | `-0.0131±0.0006` | `-0.0123±0.0021` |
| `llm.27` | `0.2809±0.0044` | `0.2916±0.0042` | **`+0.0107±0.0002`** | `0.0165±0.0010` | `0.0094±0.0006` | `-0.0071±0.0005` | `+0.0072±0.0002` |
| `llm.32` | `0.2319±0.0050` | `0.2732±0.0033` | **`+0.0413±0.0017`** | `0.0110±0.0007` | `0.0072±0.0006` | `-0.0038±0.0002` | `+0.0325±0.0014` |
| `llm.36` | `0.2312±0.0057` | `0.1742±0.0034` | **`-0.0570±0.0028`** | `0.0079±0.0007` | `0.0009±0.0004` | `-0.0071±0.0009` | `-0.0473±0.0023` |

*(Cell-mean variance fraction `var_mean_frac` = `0.8865 ± 0.0007` on `vit`, `0.8057 ± 0.0017` on `llm`. Notice Qwen3-VL's sharp `llm.0 -> llm.5` jump `0.281 -> 0.593` comes from DeepStack injecting ViT layers 8, 16, 24 into LLM layers 0, 1, 2; HiDream receives the exact same frozen DeepStack tensors and immediately attenuates them in layers 1–9.)*

### Table 2B — Semantic Probe (`macro_f1` & local `margin = within_acc - within_major`; 3-seed mean ± std)

(`vit` `oracle_macro_f1 = 0.5774 ± 0.0107`, `within_major = 0.7360 ± 0.0064`; `llm` `oracle_macro_f1 = 0.5818 ± 0.0083`, `within_major = 0.7301 ± 0.0092`.)

| Site | Qwen `F1` | HD `F1` | Paired `Δ F1` | Qwen `margin` | HD `margin` | Paired `Δ margin` |
|---|---:|---:|---:|---:|---:|---:|
| `vit.0` | `0.0197±0.0014` | `0.0197±0.0014` | `+0.0000±0.0000` | `-0.1696±0.0099` | `-0.1696±0.0099` | `+0.0000±0.0000` |
| `vit.7` | `0.3301±0.0118` | `0.3301±0.0118` | `+0.0000±0.0000` | `+0.0443±0.0095` | `+0.0443±0.0095` | `+0.0000±0.0000` |
| `vit.14` | `0.5611±0.0070` | `0.5611±0.0070` | `+0.0000±0.0000` | `+0.1167±0.0070` | `+0.1167±0.0070` | `+0.0000±0.0000` |
| `vit.20` | `0.6770±0.0069` | `0.6770±0.0069` | `+0.0000±0.0000` | `+0.1238±0.0048` | `+0.1238±0.0048` | `+0.0000±0.0000` |
| `vit.27` | `0.4382±0.0158` | `0.4382±0.0158` | `+0.0000±0.0000` | `-0.0114±0.0108` | `-0.0114±0.0108` | `+0.0000±0.0000` |
| `llm.0` | `0.6524±0.0092` | `0.6524±0.0092` | `+0.0000±0.0000` | `+0.1221±0.0108` | `+0.1221±0.0108` | `+0.0000±0.0000` |
| `llm.5` | `0.6862±0.0099` | `0.7210±0.0106` | **`+0.0349±0.0019`** | `+0.1463±0.0103` | `+0.1437±0.0120` | `-0.0026±0.0025` |
| `llm.9` | `0.6843±0.0117` | `0.7182±0.0027` | **`+0.0339±0.0099`** | `+0.1434±0.0101` | `+0.1323±0.0126` | `-0.0111±0.0028` |
| `llm.14` | `0.6829±0.0082` | `0.7073±0.0050` | **`+0.0243±0.0034`** | `+0.1395±0.0124` | `+0.1272±0.0109` | `-0.0123±0.0020` |
| `llm.18` | `0.6583±0.0084` | `0.6898±0.0083` | **`+0.0316±0.0099`** | `+0.1327±0.0133` | `+0.1228±0.0117` | `-0.0099±0.0020` |
| `llm.23` | `0.6245±0.0046` | `0.6640±0.0101` | **`+0.0395±0.0078`** | `+0.1214±0.0126` | `+0.1148±0.0115` | `-0.0066±0.0016` |
| `llm.27` | `0.6130±0.0059` | `0.6392±0.0094` | **`+0.0262±0.0054`** | `+0.1129±0.0140` | `+0.1065±0.0078` | `-0.0064±0.0068` |
| `llm.32` | `0.5958±0.0133` | `0.5987±0.0106` | `+0.0029±0.0109` | `+0.1019±0.0118` | `+0.0958±0.0114` | `-0.0061±0.0031` |
| `llm.36` | `0.6262±0.0054` | `0.3634±0.0056` | **`-0.2628±0.0047`** | `+0.0967±0.0130` | `+0.0170±0.0089` | **`-0.0798±0.0059`** |

### Table 2C — Verbalizability (3-seed native lenses + `s0` cross-lens controls)

| Site | Qwen logit (3-seed) | Qwen text (3-seed) | HD own logit (3-seed) | HD own text (3-seed) | HD+Qlens native unembed (`s0`) | HD+Qunembed logit (`s0`) | HD+Qlens+Qunembed (`s0` `topk` / `obj`) | Qwen `kl_t` (3-seed) | HD `kl_t` (3-seed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm.0` | `0.0013±0.0004` | `0.0460±0.0016` | `0.0018±0.0005` | `0.0026±0.0001` | `0.0000` | `0.0013` | `0.0451` / `0.2901` | `8.37±0.02` | `6.83±0.04` |
| `llm.5` | `0.0021±0.0001` | `0.0747±0.0021` | `0.0009±0.0001` | `0.0004±0.0001` | `0.0005` | `0.0017` | `0.1110` / `0.5099` | `8.31±0.01` | `3.44±0.04` |
| `llm.9` | `0.0072±0.0007` | `0.0625±0.0006` | `0.0015±0.0001` | `0.0008±0.0002` | `0.0001` | `0.0011` | `0.0284` / `0.2267` | `7.62±0.00` | `4.50±0.01` |
| `llm.14` | `0.0069±0.0008` | `0.0519±0.0004` | `0.0010±0.0001` | `0.0009±0.0002` | `0.0002` | `0.0033` | `0.0287` / `0.2275` | `7.92±0.00` | `6.82±0.02` |
| `llm.18` | `0.0021±0.0002` | `0.0516±0.0005` | `0.0016±0.0000` | `0.0023±0.0002` | `0.0005` | `0.0031` | `0.0428` / `0.2809` | `6.48±0.01` | `8.09±0.02` |
| `llm.23` | `0.0112±0.0005` | `0.0820±0.0033` | `0.0008±0.0001` | `0.0010±0.0001` | `0.0009` | `0.0009` | `0.0265` / `0.2163` | `7.07±0.01` | `10.38±0.01` |
| `llm.27` | `0.0161±0.0006` | `0.0405±0.0003` | `0.0009±0.0001` | `0.0011±0.0001` | `0.0004` | `0.0009` | `0.0143` / `0.1342` | `4.36±0.01` | `11.56±0.02` |
| `llm.32` | `0.0487±0.0015` | `0.0411±0.0006` | `0.0010±0.0001` | `0.0012±0.0001` | `0.0004` | `0.0008` | `0.0029` / `0.0367` | `5.57±0.01` | `10.69±0.02` |
| `llm.36` | `0.0285±0.0001` | `0.0285±0.0001` | `0.0001±0.0001` | `0.0001±0.0001` | `0.0001` | `0.0002` | `0.0002` / `0.0020` | `0.00±0.00` | `0.00±0.00` |

*(Shuffled-image control `topk_hit_ctrl` for `HD+Qlens+Qunembed`: `0.0020–0.0033` at `llm.0..27`, `0.0003` at `llm.32`, `0.0000` at `llm.36`. Note that at `llm.5`, HiDream's `5.9×` larger residual norm `||h||_2` reduces the relative weight of Qwen's fixed translator bias `b` while preserving the true class direction at `34×` control.)*

---

## 3. Mechanistic Synthesis

Three tightly connected mechanisms explain every curve in [e004_v2_curves_3seed.png](figures/e004_v2_curves_3seed.png) and [e004_paired_deltas_and_diag.png](figures/e004_paired_deltas_and_diag.png):

1. **Early DeepStack attenuation + slower late coarse decay (Regime 1 -> Regime 2):**
   - Because `visual.*` and DeepStack mergers are frozen, both models receive the exact same pixel-level injection at LLM layers 0–2. Qwen3-VL preserves that high-frequency injection through `llm.5–14` (`r2_mean = 0.593`, `r2_detail = 0.158` at `llm.5`) and then rapidly discards coarse color by `llm.32` (`0.232`, losing `0.290` from `llm.9` to `llm.32`) as tokens convert into text-aligned representations (logit lens peaks at `llm.32` = `0.0487`).
   - HiDream-O1-Image immediately suppresses DeepStack's fine detail (`llm.5` `r2_detail = 0.056` vs `0.158`; `llm.9` `r2_mean = 0.363` vs `0.522`), while simultaneously strengthening global semantic separability (`Δ macro_f1 = +0.024` to `+0.040` across `llm.5–27`). Crucially, from `llm.9` to `llm.32` HiDream loses only `0.090` `r2_mean` (`0.363 -> 0.273`), crossing over Qwen at `llm.27` (`+0.0107`) and `llm.32` (`+0.0413`). In a unified AR+diffusion backbone, condition-image tokens serve as KV context for all layers up to `llm.32`–`34`, incentivizing late layers to retain coarse color/layout (`r2_mean`) rather than rotating toward text-token predictions.
   - Visual `vlviz recon` ([e004_recon_comparison.png](figures/e004_recon_comparison.png)) confirms both models' LLM dense representations are strictly coarse per-cell mean color (zero within-cell detail), with HiDream visibly cleaner at `llm.32` on COCO `248314` (`R² = 0.08` vs `0.02`) before washing out at `llm.36`.

2. **Two-stage verbalizability loss (`lm_head` collapse vs late internal rotation):**
   - Without a cross-lens control, HiDream appears to have zero verbalizability at every LLM layer (`<= 0.0026`). Swapping in Qwen's fixed `oo_v2_tl` + `unembed` reveals a much cleaner split:
     - **Layers `llm.5–23`:** Internal condition-token representations still live substantially in Qwen's semantic/vocabulary subspace (`0.0428` at `llm.18`, `0.0265` at `llm.23`, `obj_hit = 0.22–0.51`). The apparent zero under HiDream's native readout is caused by `lm_head` degradation (`text NLL = 11.32`, `logit_std = 0.29`).
     - **Layers `llm.27–36`:** Even under Qwen's fixed text lens + fixed unembed, verbalizability collapses monotonically (`0.0143 -> 0.0029 -> 0.0002`), and direct logit-lens alignment (`unembed_from=qwen`) never emerges (`<= 0.0033` vs Qwen `0.0503`). Notably, this late internal de-verbalization coincides layer-for-layer with the dense `r2_mean` crossover at `llm.27–32`!

3. **Final-layer `<|boi_token|>` attractor explains `llm.36` collapse and the KL paradox (Regime 3):**
   - At `llm.36`, HiDream's image-token residual norm explodes **`10.8×`** (`1833.8 -> 19,722.1`, vs Qwen `399.1 -> 589.3`), driving `lm_head` into a deterministic point mass on `<|boi_token|>` (`99.63%` top-1, `top1_prob = 0.9943`, `H = 0.019 nats`, only 2 unique top-1 tokens; `<|boi_token|>` already climbs from `4.4%` at `llm.18` to `39.2%` at `llm.32`).
   - Functionally, layer 35 (`llm.36`) operates as a mode-switching gate to emit `<|boi_token|>` and trigger the flow-matching head — overwriting both dense (`Δ r2_mean = -0.0570`) and semantic (`Δ macro_f1 = -0.2628`, `Δ margin = -0.0798`) content on condition tokens.
   - This also resolves `e002`'s KL paradox: on text captions, both `llm.18` (`H = 11.66`) and `llm.36` (`H = 11.34`) are near-uniform, so text KL is trivially small (`0.66` logit / `0.21` textlens); on image tokens, `llm.18..32` are near-uniform (`H = 11.28–11.56`) while `llm.36` is a point mass (`H = 0.019`), forcing image KL to `~ln(V) ≈ 11.5 nats`!

---

## 4. Scored Predictions Across All Records (`e001`–`e003`)

| Record | Prediction (stated before submission) | Conf. | Outcome | Score |
|---|---|---:|---|---|
| `e001` #1 | Both models + `qwen_unembed` pass `vlviz check` (`OK`) with `< 25 GB` peak VRAM | 90% | All 3 `OK`, `17.3–24.0 GB` peak | **HIT** |
| `e001` #2 | HiDream `lm_head.weight` differs from Qwen (`rel_l2_diff > 1e-3`) | 70% | `rel_l2_diff = 1.0278` (norm `622.9 -> 265.6`) | **HIT** |
| `e001` #3 | HiDream 4-image captions degraded/incoherent vs Qwen | 65% | 2/4 empty, 2/4 corrupted hallucinations; Qwen 4/4 fluent | **HIT** |
| `e001` #4 | `vit.0 r2_mean > 0.95`, each smoke `< 12 min`, total `< 0.4 GPU-h` | 85% | `vit.0 = 0.9999`, `4.3–8.9 min`, total `0.47 GPU-h` | **PARTIAL** |
| `e002` #1 | `llm.32` `Δ r2_mean >= +0.05`, `llm.27 >= +0.025`, `50–100%` in `[-0.02, +0.04]` | 75% | `+0.0395` / `+0.0105` / `-0.0140` (crossover + aggregate hit; lift smaller than smoke) | **PARTIAL** |
| `e002` #2 | `r2_detail < 0.02` at `llm.18–36` for both models (coarse-only lift) | 80% | HiDream `< 0.013` everywhere; Qwen `0.035/0.025` at `llm.18/23` | **PARTIAL** |
| `e002` #3 | Qwen peaks `>= 0.04/0.07`, HiDream `< 0.01/0.02`, HiDream textlens KL `>= +1.5` higher | 80% | Peaks hit decisively (`0.050/0.079` vs `0.002/0.003`); text KL was *lower* (`0.205` vs `0.520`) | **PARTIAL** |
| `e002` #4 | Local margin `|Δ| <= 0.02` across `llm.5–32`; `llm.36` drops `>= 0.05` within_acc, `>= 0.10` F1 | 83% | Max `|Δ| = 0.0143`; `llm.36` `-0.0855` margin, `-0.2681` F1 | **HIT** |
| `e002` #5 | All 4 jobs finish within `2:00:00` for `~2.6 GPU-h` | 85% | Finished in `28.7–34.5 min`, `2.12 GPU-h` | **HIT** |
| `e003` #1 | 3-seed replication of `llm.32` crossover (`[+0.03,+0.05]`, std `< 0.008`), early drop, `llm.36` collapse, margin std `< 0.010` | 88% | All thresholds hit (`+0.0413 ± 0.0017`, margin std max `0.0068`) | **HIT** |
| `e003` #2 | Cross-lens: `llm.0` anchor `0.0451` (99%), native `< 0.010` (85%), `qwen_unembed` `< 0.015` across `llm.5–32` (80%) | 85% | Anchor & native hit; `qwen_unembed` **refuted** at `llm.5–23` (`0.027–0.111`), confirmed at `llm.27–36` (`0.014 -> 0.0002`) | **PARTIAL** |
| `e003` #3 | Text NLL `>= +2.0`, `logit_std <= 0.5×`, image `llm.36` top-1 `> 30%` | 75% | NLL `+6.97`, `logit_std = 0.11×`, `99.63%` `<|boi_token|>` | **HIT** |
| `e003` #4 | Visual `recon`: HiDream stronger coarse color at `llm.32`, worse at `llm.36`; Qwen sharper at `llm.18` | 80% | Confirmed on `248314` (`llm.32` `0.08` vs `0.02`) & both `llm.36`; both coarse-only at `llm.18` | **PARTIAL** |
| `e003` #5 | All 4 jobs finish within walltime for `~2.30 GPU-h` | 85% | Completed cleanly for `2.38 GPU-h` | **HIT** |

Summary: **8 HIT, 6 PARTIAL, 0 complete failures** (14 scored prediction groups). Every quantitative surprise (`e002` #3 text KL sign, `e003` #2 early-mid cross-lens alignment) led directly to a verified mechanistic finding.

---

## 5. Confounds, Scope Limits, and Decisions for the User

- **Training data & schedule confound:** HiDream-O1-Image changed training data, objective, and schedule relative to Qwen3-VL-8B-Instruct, not exclusively the output loss; moreover, HiDream does not preserve text-understanding capability (`text NLL = 11.32`). A unified model trained jointly on understanding + pixel generation (preserving fluent captioning) would test whether the late `llm.27–32` coarse-retention / de-verbalization trade-off persists when text-LM supervision is retained.
- **Per-token linear readout scope:** Ridge `r2_detail` measures per-token linearly decodable within-cell detail; distributed multi-token or nonlinear pixel encodings are outside v2's scope (though `readouts-v2` `e005` showed a per-token MLP recovers no extra detail at LLM sites).
- **Decisions for the user:**
  - **(a) Merge branch `direction/output-objective` into `main`?** Adds standalone adapters `models/qwen3vl/` and `models/hidream_o1/` plus experiment records/figures; leaves `src/vlviz/`, root `pyproject.toml`, and `AGENTS.md` untouched.
  - **(b) Archive scratch runs?** Full 3-seed runs + rescores (~`vlviz_runs/{qwen3vl_8b,hidream_o1_8b,hidream_o1_8b_qwen_unembed}/baseline/oo_v2*`) sit on `/fs/scratch/PAS2836/jacktaylor/vlviz_runs` (60-day purge); all aggregate metrics and figures are committed in git (`e003_summary.json`, `figures/e004_*.png`).
  - **(c) Optional follow-up direction?** Compare a joint understanding+generation unified model (where `lm_head` stays fluent) against its understanding-only parent to separate pure generative-loss effects from text-loss removal.
