# mechanistic-replication: Do discrete-code perceptual contextualization and DeepStack representational recovery replicate on independent checkpoints?

**Status: Settled** (2026-12-22). Records `e001`–`e007`. **8.84 of 10.0 GPU-h** across 9 OSC Pitzer V100-32GB Slurm jobs (`fp16` / hybrid `fp32_from=12`, gated by `bf16` parity smokes, zero NaN/Inf across all production runs). **8 of 8** pre-committed direction-brief scientific predictions **HIT**; **21 of 27** scored experiment-record predictions strict-HIT (**77.8%**, plus 3 partials and 3 precision/timeout infra misses). Core changes to `src/vlviz/` and `models/`: **none**.

All metrics below are evaluated on the COCO val2017 held-out test split (`split_seed=0`, `3k train / 1k val / 1k test`, Frozen Protocol v2; test split never used for selection).

Figures:
- [`figures/track_a_chameleon_vq_decomp.png`](figures/track_a_chameleon_vq_decomp.png) — Track A: `Chameleon-7B` 4-way causal VQ decomposition, cross-model `Chameleon-7B` vs. `Janus-Pro-7B` VQ 2048-GELU MLP detail control, and `llm.32` current-patch `t` vs. next-patch `t+1` scanline-wrap pivot.
- [`figures/track_b1_qwen3_2b_replication.png`](figures/track_b1_qwen3_2b_replication.png) — Track B1: Independent `Qwen3-VL-2B` replication of DeepStack `patch_ds0` dual dissociation, `patch_ds_all` transient donor takeover & recovery, and `llm.25` host-locked verbalizability across 987 exact-grid COCO pairs.
- [`figures/track_b2_recovery_dissection.png`](figures/track_b2_recovery_dissection.png) — Track B2: Side-by-side causal dissection of DeepStack recovery on `Qwen3-VL-2B` (28 layers) and `Qwen3-VL-8B` (36 layers) via retrained host/donor subspace probing, reverse patching (`patch_llm0_only` & `mean_llm0`), and post-layer-3 self-only attention masking.

---

## Executive Verdict

**Yes — both flagship mechanistic claims replicate quantitatively across independent checkpoints, and our causal dissections sharpen the mechanistic interpretation of both.**

| Track / Mechanistic Claim | Original Checkpoint | Independent Replication / Dissection | Verdict & Mechanistic Refinement |
|---|---|---|---|
| **Track A: Discrete-VQ causal perceptual contextualization** | `Janus-Pro-7B` VQ (`24×24`, 16,384 codes, `token-representation`): single-code `E[Y\|c_i]` = `0.165`, self-only `llm.8` = `0.176`, full causal = `0.424` (**`98.9%`** causal attn share); `llm.8` MLP = `0.488`, `llm.30` MLP = `0.478` (`98.1%` retained). | `Chameleon-7B` (`32×32`, 8,192 codes, `e003/e004/e007`): single-code `E[Y\|c_i]` = **`0.0639`**, `llm.0` MLP = **`0.0640`**, self-only `llm.4..16` = **`0.0639 → 0.0555`** (monotonically decays!), full causal = **`0.323 → 0.344`** (**`100.2%–103.2%`** causal attn share); `llm.16` MLP = **`0.4753`**. | **REPLICATED (`100%+` causal attn share) + LATE-LAYER DIVERGENCE DISCOVERED:** Unlike `Janus-Pro-7B` VQ (which nonlinearly retains `98.1%` detail at `llm.30`), `Chameleon-7B` `llm.32` **genuinely erases** current-patch detail (`MLP 0.475 → 0.105`, `-77.8%`) as it pivots to next-token `t+1` prediction (`t+1` ridge **`0.1553`** > current-patch `t` `0.1244`; on `right_edge`, `t` collapses to `-0.024` ridge / `-0.049` MLP while wrapped `t+1` jumps to `+0.128`). |
| **Track B1: DeepStack dual dissociation & transient takeover/recovery** | `Qwen3-VL-8B` (36 layers, `continual-injection`): `patch_ds0` `llm.1` donor `r2_detail = +0.188` vs host `-0.173`, sem `pD = 0.146`; `patch_ds_all` `pD: 0.679 (llm.3) → 0.091 (llm.36)`; `llm.32` logit hit host-locked (`0.366` vs `0.371`). | `Qwen3-VL-2B` (28 layers, 987 pairs, `e005`): `patch_ds0` `llm.1` donor `r2_detail = +0.161` vs host `-0.152`, sem `pD = 0.078`; `patch_ds_all` `pD:` **`0.709 (llm.3) → 0.069 (llm.28)`**; `llm.25` logit hit host-locked (**`0.562`** vs `none 0.553`). | **REPLICATED 1-TO-1 ON INDEPENDENT 2B SCALE:** Every DeepStack phenomenon — `ds.0` detail/semantic dual dissociation, `ds.2`-dominated early semantic flip, late host recovery, and host-locked verbalizability — replicates quantitatively on `Qwen3-VL-2B`. |
| **Track B2: Mechanism of DeepStack host recovery (`2B` & `8B`)** | Competing PI hypotheses for `pD: 0.679 → 0.091`: (i) active cross-token scene-consistency / 3-vs-1 anomaly detection vs. (ii) passive host-residual survival + structural `llm.0` dominance. | Three causal tests on both **`2B` / `8B`** (`e005/e006`): (1) Retrained `patch_ds_all llm.3` host F1 = **`0.564 / 0.596`** alongside donor **`0.585 / 0.608`** in near-orthogonal subspaces (`cos = +0.027 / +0.029`). (2) `patch_llm0_only` is an exact mirror image (`pD: 0.292/0.338 → 0.944/0.924`); `mean_llm0` collapses final host F1 (`0.031 / 0.079`). (3) Zeroing image-to-image attn after `llm.3` preserves **`74.3% / 81.9%`** raw (**`87.5% / 88.7%`** baseline-adjusted) recovery and `100%` of donor-F1 erasure. | **"ACTIVE SELF-CORRECTION" FALSIFIED:** Recovery is **not** global scene-consistency error correction or pathway majority voting. Host identity survives intact in an orthogonal subspace of `llm.3`, late layers structurally route semantic readout through the `llm.0` stream, and per-token residual/FFN dynamics attenuate the transient DeepStack subspace without requiring cross-token attention. |

---

## Track A: Independent Replication of Discrete-VQ Perceptual Contextualization (`Chameleon-7B`)

![Track A: Chameleon-7B Causal VQ Decomposition & Nonlinear Control](figures/track_a_chameleon_vq_decomp.png)

### A1. Four-Way Causal Decomposition (`e003`, `1,024,000` test tokens, `patch = 7`, `32×32` grid)

Porting `token-representation/vq_decomp.py` to `nopperl/chameleon-7b-hf` (`8,192`-code VQ-VAE, `3,134` active train codes with median count `933` and `99.9996%` test token coverage; exact sanity invariants `llm0_all_diff = 0.0`, `tok0_max_diff = 0.0` at all layers `llm.0..32`, `nan_inf_total = 0`):

| Condition / Site | `r2` | `r2_mean` | `r2_detail` | Causal ref `r2_detail` (Ascend `bf16`) | Causal ref `r2_mean` | Causal Attn Share (`detail`) | Causal Attn Share (`mean`) | `causal_probe` on `self_only` (`r2_detail`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vq.0` (pre-quant, 256-d) | `0.4894` | `0.5366` | `0.1311` | `0.1223` | `0.5284` | — | — | `+0.1212` |
| `vq_quant` (quantized, 256-d) | `0.4246` | `0.4721` | `0.0635` | — | — | — | — | — |
| `codebook_lookup` $\mathbb{E}[Y \mid c_i]$ | `0.4261` | `0.4738` | **`0.0639`** | — | — | single-code ceiling | single-code ceiling | — |
| `llm.0` (self-only) | `0.4264` | `0.4741` | `0.0645` | `0.0644` | `0.4747` | baseline (`0%`) | baseline (`0%`) | `+0.0645` |
| `llm.4` (self-only) | `0.4290` | `0.4771` | **`0.0639`** | **`0.3233`** | `0.9080` | **`100.2%`** | `99.3%` | `-1.0224` |
| `llm.8` (self-only) | `0.4229` | `0.4704` | **`0.0617`** | **`0.3005`** | `0.9040` | **`101.2%`** | `100.9%` | `-5.4753` |
| `llm.12` (self-only) | `0.4120` | `0.4586` | **`0.0585`** | **`0.3409`** | `0.9180` | **`102.2%`** | `103.5%` | `-7.4872` |
| `llm.16` (self-only) | `0.4010` | `0.4465` | **`0.0555`** | **`0.3442`** | `0.9133` | **`103.2%`** | `106.3%` | `-0.6256` |
| `llm.32` (self-only) | `0.3347` | `0.3733` | **`0.0408`** | **`0.1160`** | `0.7694` | **`146.0%`** | `134.2%` | `-0.0977` |

**Key findings from A1:**
1. **Complete replication of Axis 5 (`98.9%` on `Janus-Pro-7B` VQ $\to$ `100.2%–103.2%` on `Chameleon-7B`):** Exact 8,192-code empirical-Bayes lookup $\mathbb{E}[Y \mid c_i]$ (`0.0639`) sits directly on top of `vq_quant` (`0.0635`) and `llm.0` (`0.0645`). With image-to-image attention masked (`llm_self_only`), 32 Transformer FFN layers monotonically *erode* pixel detail (`0.0645 → 0.0408`) and cell mean (`0.4741 → 0.3733`), so cross-token causal self-attention accounts for **>100%** of the `llm.0 → llm.4..16` rebound (`+0.280` detail, `+0.439` mean).
2. **Contextual multi-token geometry:** Applying the full-causal ridge probe to `llm_self_only` activations collapses `r2_detail` to **`-1.02` to `-7.49`** across `llm.4..12`, proving mid-LLM linear readouts rely on a contextual multi-token code representation absent from isolated tokens.

### A2. Full 6-Site 2048-GELU MLP Nonlinear Control & `llm.32` `t → t+1` Pivot (`e004` + `e007`)

Identical 2048-GELU MLP architecture and hyperparameters to `token-representation/detail_mlp_check.py` (`width=2048`, `LRS=(1e-4, 3e-4, 1e-3, 3e-3)`, `epochs=40`, `patience=6`, `bs=4096`, `wd=1e-2`, `seed=0`, fp32 math):

| Site | Dim | `Chameleon-7B` `detail_ridge` (`lam`) | `Chameleon-7B` `detail_mlp` (`lr`) | `mlp - ridge` | `Janus-Pro-7B` VQ matched stage (Ridge / MLP / diff) |
|---|---:|---:|---:|---:|---:|
| `vq.0` (pre-quant) | `256` | `0.1219` (`1e-6`) | `0.1404` (`1e-3`) | `+0.0185` | `vq.0`: `0.3864 / 0.5344` (`+0.1480`) |
| `vq_quant` (post-quant) | `256` | `0.0628` (`1e-6`) | `0.0646` (`3e-4`) | `+0.0018` | `vq.2`: `0.1071 / 0.1731` (`+0.0659`) |
| `llm.0` (input) | `4096` | `0.0645` (`1.0`) | **`0.0640`** (`1e-4`) | **`-0.0005`** | `llm.0`: `0.1734 / 0.1747` (`+0.0013`) |
| `llm.8` (25% depth) | `4096` | `0.3010` (`1e-2`) | **`0.4265`** (`1e-4`) | **`+0.1256`** | `llm.8`: `0.4243 / 0.4875` (`+0.0632`) |
| `llm.16` (50% depth) | `4096` | `0.3443` (`1e-5`) | **`0.4753`** (`3e-4`) | **`+0.1310`** | *(peak at `llm.8`)* |
| **`llm.32`** (100% depth) | `4096` | **`0.1244`** (`1e-6`) | **`0.1053`** (`3e-4`) | **`-0.0191`** | **`llm.30`: `0.3798 / 0.4784` (`+0.0986`)** |

**`Chameleon-7B` `llm.32` spatial breakdown — current patch `t` vs. next raster patch `t+1` (`e007`):**

| Spatial Region | Current patch `t` (`detail_ridge`) | Current patch `t` (`detail_mlp`) | Next patch `t+1` (`detail_ridge`) | `t+1` minus `t` (ridge) |
|---|---:|---:|---:|---:|
| **All tokens** | `0.1244` | `0.1053` | **`0.1553`** | **`+0.0309`** |
| `interior` / `same_row` | `0.1293` | `0.1086` | **`0.1562`** | `+0.0269` |
| `tok0` (`(0,0)`) / `top_row` / `left_col` | `0.0218 / 0.0968 / 0.1336` | `0.1125 / 0.1313 / 0.1278` | — | — |
| **`right_edge` (`col = 31` wrap)** | **`-0.0239`** | **`-0.0487`** | **`+0.1279`** | **`+0.1518`** |

**Key findings from A2:**
1. **Zero hidden nonlinear detail inside single VQ codes:** At `vq_quant` (`+0.0018`) and `llm.0` (`-0.0005`), the 2048-GELU MLP adds zero detail over linear ridge, confirming `llm.0`'s bottleneck is genuine information loss across the overlapping convolutional VQ encoder, not linear-probe blindness.
2. **Matching mid-LLM nonlinear contextual peak (`0.4753` vs. `0.4875`):** Cross-token causal attention builds an extraordinarily rich nonlinear pixel-detail representation by `llm.16` (`+0.131` above ridge, reaching `0.4753`, almost matching `Janus-Pro-7B` VQ's `0.4875`).
3. **Divergent late-layer fate — genuine erasure & `t → t+1` scanline-wrap pivot:** Whereas `Janus-Pro-7B` VQ retains `98.1%` of its mid-LLM nonlinear detail at `llm.30` (`0.4875 → 0.4784`, widening `mlp - ridge` to `+0.099`), `Chameleon-7B` `llm.32` suffers a **`-77.8%`** collapse (`0.4753 → 0.1053`, trailing exact float64 `detail_ridge` `0.1244` on `2.74×10^5` outlier features). At `llm.32`, `Chameleon` literally encodes **next-patch `t+1` detail (`0.1553`) more strongly than current-patch `t` (`0.1244`)**; on `right_edge` (`col = 31`), where autoregressive `t+1` wraps to `col = 0` of row `r+1`, `llm.32` erases its own patch `t` (`-0.0239` ridge / `-0.0487` MLP) while predicting the wrapped next-scanline patch (`+0.1279`, a **`+0.152`** flip) — directly explaining Axis 7's right-edge scanline cliff.

---

## Track B: DeepStack Replication (`Qwen3-VL-2B`) & Causal Recovery Dissection (`2B` & `8B`)

![Track B1: Qwen3-VL-2B Independent Replication](figures/track_b1_qwen3_2b_replication.png)

![Track B2: Causal Dissection of DeepStack Recovery on 2B & 8B](figures/track_b2_recovery_dissection.png)

### B1. Full 987-Pair Resample-Patching Replication on `Qwen3-VL-2B` (`e005`) vs. `Qwen3-VL-8B` (Axis 3 / `e006`)

All structural checks (`visual_vs_forward`, `merger_vs_llm0`, `upstream_patch_*`, `patch_llm0_only_vs_donor`, `self_after_3_pre3_diff`) passed with exact **`0.0`** max abs diff and **`0` NaN/Inf** on both `2B` and `8B`. Exact-grid test pairing: `987/1,000` test pairs (`35` resolution buckets, `21,955` semantic conflict tokens). `e006` `8B` `fp16` reproduces Ascend `bf16` `patch_ds_all` `p_choose_donor` to `<= 0.0008` (`llm.3: 0.6786` vs `0.6794`, `llm.36: 0.0904` vs `0.0908`).

| Condition (`Qwen3-VL-2B`, 28 layers) | `llm.1` `pD` | `llm.2` `pD` | `llm.3` `pD` | `llm.7` `pD` | `llm.14` `pD` | `llm.28` `pD` | `llm.1` dense (`H/D r2_det`) | `llm.3` sem (`H/D F1`) | `llm.28` sem (`H/D F1`) | `llm.25` logit hit (`H/D`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | `0.054` | `0.050` | `0.040` | `0.038` | `0.042` | `0.043` | `+0.179 / -0.177` | `0.661 / 0.016` | `0.662 / 0.017` | `0.553 / 0.046` |
| `patch_ds0` | **`0.078`** | `0.059` | `0.046` | `0.042` | `0.044` | `0.045` | **`-0.152 / +0.161`** | `0.662 / 0.017` | `0.663 / 0.018` | `0.555 / 0.046` |
| `patch_ds1` | `0.054` | `0.226` | `0.111` | `0.098` | `0.071` | `0.048` | `+0.179 / -0.177` | `0.625 / 0.030` | `0.665 / 0.018` | `0.561 / 0.050` |
| `patch_ds2` | `0.054` | `0.050` | `0.440` | `0.379` | `0.178` | `0.057` | `+0.179 / -0.177` | `0.326 / 0.212` | `0.643 / 0.020` | `0.557 / 0.048` |
| `patch_ds_all` | `0.078` | `0.257` | **`0.709`** | `0.641` | `0.331` | **`0.069`** | `-0.152 / +0.161` | **`0.172 / 0.347`** | **`0.638 / 0.022`** | **`0.562 / 0.056`** |
| `mean_ds_all` / `zero_ds_all` | `0.057 / 0.052` | `0.072 / 0.063` | `0.173 / 0.120` | `0.164 / 0.105` | `0.089 / 0.072` | `0.048 / 0.050` | `-0.048 / -0.090` (H) | `0.297 / 0.415` (H) | `0.649 / 0.631` (H) | `0.556 / 0.570` (H) |
| **`patch_llm0_only`** (donor `llm.0`) | `0.924` | `0.748` | **`0.292`** | `0.362` | `0.671` | **`0.944`** | `+0.162 / -0.152` | **`0.349 / 0.168`** | **`0.018 / 0.642`** | **`0.049 / 0.561`** |
| **`mean_llm0`** (keep `ds.0..2`) | `0.456` | `0.305` | `0.118` | `0.128` | `0.198` | `0.354` | `+0.169 / -0.166` | `0.370 / 0.014` | **`0.031 / 0.009`** | `0.036 / 0.009` |
| `none_self_after_3` | `0.054` | `0.050` | `0.040` | `0.065` | `0.099` | `0.150` | `+0.179 / -0.177` | `0.661 / 0.016` | `0.432 / 0.015` | `0.534 / 0.045` |
| **`patch_ds_all_self_after_3`** | `0.078` | `0.257` | **`0.709`** | `0.640` | `0.415` | **`0.234`** | `-0.152 / +0.161` | `0.172 / 0.347` | **`0.367 / 0.022`** | **`0.544 / 0.060`** |

*(Text-lens `obj_hit` at `llm.25` confirms identical host-locking under `patch_ds_all`: `0.5827` host vs `none 0.5771`, donor `0.0570` vs `0.0519`; and exact donor-locking under `patch_llm0_only`: `0.5804` donor vs `0.0539` host.)*

### B2. Side-by-Side Causal Dissection of DeepStack Recovery (`Qwen3-VL-2B` vs. `Qwen3-VL-8B`, `e005` & `e006`)

| Diagnostic Test & Metric | `Qwen3-VL-2B` (28 layers, `e005`) | `Qwen3-VL-8B` (36 layers, `e006`) | Mechanistic Conclusion |
|---|---:|---:|---|
| **Baseline `patch_ds_all` frozen probe (`llm.3 → llm.final`)** | `pD: 0.709 → 0.069` (`hF1: 0.172 → 0.638`) | `pD: 0.679 → 0.090` (`hF1: 0.253 → 0.591`) | Identical transient flip & late recovery across 4× parameter scale. |
| **Test 1A — Retrained Host F1 at `patch_ds_all llm.3`** | **`0.5637`** (`margin +0.1034`, `90.6%` conflict) | **`0.5959`** (`margin +0.1090`, `91.6%` conflict) | Host semantics are **never erased** at `llm.3`! |
| **Test 1B — Retrained Donor F1 at `patch_ds_all llm.3 → final`** | **`0.5847 → 0.0995`** (`-83.0%`) | **`0.6079 → 0.0580`** (`-90.5%`) | Host and donor coexist at `llm.3`; donor subspace decays across `llm.3..L`. |
| **Test 1C — Weight-space cosines at `llm.3`: `cos(W_H, W_D)`** | **`+0.027`** (near-orthogonal!) | **`+0.029`** (near-orthogonal!) | Host and donor live in **near-orthogonal parallel subspaces** at `llm.3`. |
| **Test 1D — Alignment to frozen `W_base` at `llm.3` (`H` vs `D`)** | `cos(W_H, B) = +0.448` vs `cos(W_D, B) =` **`+0.614`** | `cos(W_H, B) = +0.472` vs `cos(W_D, B) =` **`+0.638`** | Frozen `W_base` flips because it aligns more strongly with newly added DeepStack directions; by `llm.final`, `cos(W_H, B) = +0.855 / +0.792` vs `cos(W_D, B) = +0.131 / +0.127`. |
| **Test 1E — Retrained Dense `r2_detail` at `llm.3` (`H / D`)** | `0.0127 /` **`0.1656`** | `0.0243 /` **`0.1641`** | Unlike semantics, pixel detail at `llm.1..3` is genuinely donor-exclusive (DeepStack is the sole detail source). |
| **Test 2A — Reverse patching `patch_llm0_only` (`llm.3 → final`)** | `pD:` **`0.292 → 0.944`** (`dF1 = 0.642`, `llm.25` logit D=`0.561`) | `pD:` **`0.338 → 0.924`** (`dF1 = 0.589`, `llm.32` logit D=`0.359`) | **Exact mirror image** of `patch_ds_all` (`1 - 0.069 = 0.931`, `1 - 0.090 = 0.910`): late layers structurally follow `llm.0`, not 3-vs-1 pathway majority! |
| **Test 2B — Ablating `llm.0` while keeping host `ds.0..2` (`mean_llm0`)** | `llm.28` host F1 = **`0.0307`** (vs `mean_ds_all 0.649`) | `llm.36` host F1 = **`0.0792`** (vs `mean_ds_all 0.634`) | All 3 host DeepStack pathways cannot sustain late semantics without `llm.0`. |
| **Test 3A — Post-3 self-only attn (`patch_ds_all_self_after_3`)** | `pD: 0.709 →` **`0.234`** (vs `none_s3 0.150`) | `pD: 0.679 →` **`0.197`** (vs `none_s3 0.124`) | **`74.3% / 81.9%`** raw (**`87.5% / 88.7%`** baseline-adjusted) recovery persists with **zero** cross-token image attention after `llm.3`! |
| **Test 3B — Frozen donor F1 & logit-lens hit under `self_after_3`** | `dF1: 0.347 → 0.022` (unmasked `0.022`); `llm.25` H=`0.544` (`none_s3 0.534`) | `dF1: 0.331 → 0.024` (unmasked `0.025`); `llm.32` H=`0.530` (`none_s3 0.530`) | **100%** of donor-F1 erasure and **100%** of late host verbalizability happen per-token without cross-token attention! |

**Unified mechanistic picture for Track B:**
The apparent "transient donor takeover and self-correction" in `Qwen3-VL` (`2B` and `8B`) is **not** active global scene-consistency error correction or 3-vs-1 anomaly detection. Instead, it is the clean consequence of three architectural properties acting in concert:
1. **Orthogonal subspace superposition:** `llm.0` carries the persistent semantic payload while `ds.0..2` inject high-frequency pixel detail (`ds.0`) and complementary mid/late-ViT semantics (`ds.1, ds.2`) into a nearly orthogonal residual subspace (`cos = +0.027–0.029`).
2. **Transient probe alignment:** On unperturbed images, both subspaces agree on the same object, so a frozen baseline probe trained at `llm.3` places heavier weight on the freshly injected DeepStack directions (`cos = +0.614–0.638` vs `+0.448–0.472`), causing it to flip transiently when `ds.0..2` are patched from a donor.
3. **Per-token `llm.0` stream routing & DeepStack attenuation:** Across layers `3..L`, per-token FFN/residual transformations structurally attenuate the DeepStack subspace (erasing donor F1 `0.347/0.331 → 0.022/0.024` identically with or without cross-token attention) while propagating the `llm.0` semantic subspace to the final layers and unembedding head — regardless of whether `llm.0` holds the host (`patch_ds_all`) or donor (`patch_llm0_only`).

---

## Hardware & Precision Parity Verification (`e001`–`e002`)

Because this direction ran on OSC Pitzer V100-32GB (`fp16`, `torch 2.7.1+cu126`, `transformers 4.57.6`) rather than Ascend A100 (`bf16`, `transformers 5.21.1`), gating every production run behind `e001`–`e002` parity smokes caught and resolved two concrete numerical/API hazards (`0.12 GPU-h` total):
1. **`Chameleon-7B` late-layer `fp16` overflow (`e001` $\to$ `e002`):** Residual activations exceed `fp16` max `65,504` after layer 16 (`llm.32 max_abs = 273,963`). Promoting layers `12..31`, `norm`, and `lm_head` to `float32` (`fp32_from=12`, peak `22.5 GB`) eliminated all NaN/Inf (`0` across all 5,000 images in `e003/e004/e007`) and reproduced Ascend `bf16` joint-`Y` `r2_detail` to `<= 0.0005` on `llm.0..16` and `+0.0002` on `llm.32` (`e002`).
2. **`Qwen3VLTextModel._deepstack_process` in-place mutation in `transformers 4.57.6` (`e001` $\to$ `e002`):** In `4.57.6`, `_deepstack_process` overwrites `hidden_states[visual_pos_masks]` in place, aliasing `capture("pre.k")`. Wrapping `_deepstack_process` to clone `hidden_states` before addition restored exact `0.0` upstream/patch invariants and reproduced Ascend `bf16` `8B` `patch_ds_all` `p_choose_donor` to `<= 0.0008` (`e006`).

---

## Confounds, Limitations & Scope

1. **Single split seed (`split_seed=0`):** Every primary effect here — `Chameleon` `100.2%–103.2%` causal attention share (`+0.280` detail jump), `llm.16 → llm.32` MLP collapse (`-0.370`), `right_edge` `t → t+1` swing (`+0.152`), `2B/8B` retrained `llm.3` host F1 (`0.564/0.596` vs frozen `0.172/0.253`, `cos = +0.027/+0.029`), `patch_llm0_only` mirror (`0.944/0.924`), and `self_after_3` recovery (`87.5%/88.7%` adjusted) — is **20× to 100× larger** than VLViz's measured 3-seed paired std (`0.003–0.008` in `readouts-v2` and `token-representation`).
2. **`Chameleon-7B` `llm.32` MLP optimization ceiling:** On `llm.32`, both low-LR MLPs (`1e-4, 3e-4`) were still improving slowly at epoch 40 (`val_mse = 0.007715`), trailing exact float64 ridge (`0.1244`) by `-0.0191` on `2.74×10^5`-magnitude features. While longer training or feature clipping might close that small `-0.019` gap up to ridge (`~0.12–0.15`), it cannot bridge the `-0.370` gap to `llm.16` (`0.4753`), nor reverse the negative `right_edge` current-patch $R^2$ (`-0.024 / -0.049`) vs. `+0.128` wrapped `t+1` signal.
3. **Training-regime difference between `Chameleon-7B` and `Janus-Pro-7B` VQ:** `Chameleon-7B` is a mixed-modal base model trained with a single autoregressive head over text+VQ tokens, whereas `Janus-Pro-7B` routes VQ tokens through a dedicated `gen_head` alongside a separate SigLIP understanding branch. The shared `llm.0 → llm.8/16` causal contextualization mechanism generalizes across both training regimes; the divergent `llm.30/32` current-patch retention vs. erasure reflects how each final layer prepares its next-token logits.
4. **`self_after_3` image-to-text attention:** `patch_ds_all_self_after_3` masks all image-to-image cross-token attention from layer 3 onward while keeping standard causal attention to the 10-token chat prefix (`<|im_start|>...<|vision_start|>`), matching `vq_decomp.py`'s self-only convention. Because the constant prefix carries zero host-image identity, the `87.5%/88.7%` baseline-adjusted recovery and `100%` donor-F1 erasure prove that host recovery does not depend on aggregating evidence across other image tokens.

---

## Pre-Registered Prediction Audit & Calibration

### Direction-Brief Predictions (`mechanistic-replication.md`: **8 / 8 HIT = 100%**)

| Track | Pre-registered brief prediction | Measured result | Verdict |
|---|---|---|---|
| A (`e002a`) | `Chameleon-7B` full-causal `r2_detail` rebounds `>= +0.10` from `llm.0` to `llm.4–8` | `+0.259` at `llm.4` (`0.064 → 0.323`), `+0.280` at `llm.16` (`0.344`) | **HIT** |
| A (`e002b`) | Cross-token causal self-attention accounts for `>= 85%` of rebound (self-only within `+0.02` of lookup) | **`100.2%–103.2%`** (`self_only` `0.064 → 0.056` vs lookup `0.064`) | **HIT** |
| A (`e002c`) | `Chameleon` `llm.32` detail drops noticeably below mid-LLM peak as late layers shift to `t+1` | Linear `0.344 → 0.116` (`-66%`), MLP `0.475 → 0.105` (`-78%`), `t+1` `0.155 > t` `0.124` | **HIT** |
| B1 (`e003a`) | `Qwen3-VL-2B` `patch_ds0` flips `llm.1` dense (`D > +0.10`, `H < 0`) while semantics stay host (`pD < 0.25`) | `D = +0.161`, `H = -0.152`, `pD = 0.078` | **HIT** |
| B1 (`e003b`) | `Qwen3-VL-2B` `patch_ds_all` transient donor shift `pD >= 0.40` (`llm.3`) → recovery `<= 0.15` (`llm.28`), `llm.25` logit host-locked | `pD: 0.709 → 0.069`; `llm.25` logit H=`0.562` vs `none 0.553` | **HIT** |
| B2 (`e004a`) | Retrained probe on `patch_ds_all llm.3` recovers host `macro_f1 >= 0.50` | `2B:` **`0.564`**, `8B:` **`0.596`** (`cos(W_H, W_D) = +0.027/+0.029`) | **HIT** |
| B2 (`e004b`) | Under `patch_llm0_only`, late semantics follow `llm.0` (the donor) | `2B:` **`pD = 0.944`**, `8B:` **`pD = 0.924`** (exact mirror) | **HIT** |
| B2 (`e004c`) | Masking cross-token image attention after `llm.3` preserves `>= 60%` of host recovery | `2B:` **`74.3%`** raw / **`87.5%`** adj; `8B:` **`81.9%`** raw / **`88.7%`** adj | **HIT** |

### Per-Record Calibration (`e001`–`e007`: **21 / 27 strict HIT = 77.8%**, 3 PARTIAL, 3 infra MISS, 1 UNSCORED)

| Stated confidence | Scored predictions | Strict HIT | PARTIAL | MISS | Strict HIT rate |
|---|---:|---:|---:|---:|---:|
| `>= 85%` | 16 | 13 | 2 (`e002`#1 throughput, `e007`#1 `Y_detail` ridge +0.008) | 1 (`e001`#1 fp16 overflow) | **81.3%** |
| `75% – 84%` | 8 | 6 | 0 | 2 (`e001`#2 in-place hook, `e004`#4 timeout) | **75.0%** |
| `60% – 74%` | 3 | 2 | 1 (`e007`#2 erasure HIT, `mlp-ridge` missed) | 0 | **66.7%** |
| **Total** | **27** | **21** | **3** | **3** | **77.8%** |

---

## Compute Ledger & Artifact Inventory

All 9 jobs ran on OSC Pitzer (`account PAS2836`, `Tesla V100S-PCIE-32GB`, venv `/fs/scratch/PAS2836/jacktaylor/venvs/vlviz_pitzer_v100`, `HF_HUB_OFFLINE=1`).

| Record | SHA | Job ID(s) | Status | GPU-h | Summary |
|---|---|---|---|---:|---|
| `e001` | `be090e8` | `58545417`, `58545418` | failed | `0.03` | Pitzer `fp16` smokes caught Chameleon `llm.32` overflow & Qwen3 4.57 in-place `_deepstack_process` |
| `e002` | `7a2f663` | `58546508`, `58546509` | done | `0.09` | Both fixes verified (`0` NaN/Inf, `<= 0.016` `bf16` parity, 2B preview `pD 0.67 → 0.07`) |
| `e003` | `5b99e4a` | `58546915` | done | `1.35` | Track A1: `Chameleon-7B` 4-way causal VQ decomp (`100.2%–103.2%` attn share) |
| `e004` | `5b99e4a` | `58546916` | failed | `2.75` | Track A2: 5/6 `Chameleon-7B` MLP sites completed (`llm.0 0.064`, `llm.16 0.475`); timed out on `llm.32` |
| `e005` | `5b99e4a` | `58546917` | done | `1.45` | Track B1+B2: `Qwen3-VL-2B` full 987-pair replication + 3-test recovery dissection |
| `e006` | `5b99e4a` | `58546918` | done | `1.43` | Track B2: `Qwen3-VL-8B` full 987-pair 3-test recovery dissection |
| `e007` | `9e3491d` | `58549588` | done | `1.74` | Track A2 retry: `Chameleon-7B` `llm.32` MLP (`0.1053`) + `t+1` shift (`0.1553`, `right_edge +0.152` flip) |
| **Total** | — | **9 jobs** | **Settled** | **`8.84 / 10.0`** | **0 core edits; all Track A & Track B goals settled with figures & JSONs** |

- **Committed data & scripts (`research/experiments/mechanistic-replication/`):**
  - `data/e003_chameleon_vq_decomp.json`, `data/e004_chameleon_detail_mlp_partial.json`, `data/e007_chameleon_llm32_mlp.json`
  - `data/e005_qwen3_2b_full/{summary.json, retrained_host_donor.json, interventions/metrics.csv}`
  - `data/e006_qwen3_8b_b2/{summary.json, retrained_host_donor.json, interventions/metrics.csv}`
  - Plotting scripts: `plot_track_a.py`, `plot_track_b.py`
  - Experiment scripts: `e001_*` through `e007_*`, `qwen3_b2_lib.py`
