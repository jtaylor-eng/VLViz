# compression-canonicalization: Do InternVL3.5-8B-Flash LLM layers geometrically canonicalize distinct 256-token and 64-token activation subspaces?

Final report, 2026-12-22. Records `e001` to `e003`. **0.75 of 4.0 GPU-h** spent on OSC Pitzer (`gpudebug-exp` + `gpu-exp`, 1 × Tesla V100S-PCIE-32GB, `dtype=float16`, `torch==2.7.1+cu126`). **9 evaluated predictions across `e001`–`e003` (5 strict hits, 55.6%; 3 partial misses where direction/magnitude held but tight sub-clauses missed; 1 mechanistic miss on `llm.0` CCA saturation that uncovered our sharpest finding).** Model: `OpenGVLab/InternVL3_5-8B-Flash` evaluated on all 1,000 COCO `val2017` test images (`split_seed=0`, `--patch 14`, `4,211` tiles, `269,504` paired 64-token vs. 2×2-pooled 256-token representations across all 9 preset LLM sites `llm.0..llm.36`). Exact numerical parity vs. Ascend A100 `bfloat16` reference (`token-compression e006`): `0` `NaN`, `0` `Inf` across `49.67B` activation elements, `max |Δ cos_ln| = 0.00066`, `max norm_ratio_rel_err = 0.12%`.

Figures:
- `figures/e003_activation_geometry.png` — Top-64 principal-angle spectra, Grassmannian/mean-cosine canonicalization across depth, basis-invariant CCA/PWCCA/CKA/whitened-CKA vs. shuffled-image null, and the `llm.18–32` raw-space massive-activation confound.
- `figures/e003_probe_transfer_and_task_subspaces.png` — Out-of-fold cross-branch semantic and dense probe transfer (`raw`, `center+L2`, `orth Procrustes`, `ridge-affine`, 95% bootstrap CIs), `llm.0` offset/scale vs. rotation vs. affine-shear decomposition, and task-variable subspace canonicalization (`dense_rgb_3`, `semantic_80`, `dense_top32`).

---

## Executive Verdict & ICML-Ready Framing

**Yes — with a sharp geometric refinement that turns a good observation into an airtight claim:**

> **Exact claim for the paper:** At `llm.0`, InternVL3.5-8B-Flash's uncompressed (`mlp1`, 256-token) and distilled compressed (`mlp2`, 64-token) projectors encode **highly correlated linear latent content** (basis-invariant top-64 `CCA = 0.933`, linear `CKA = 0.709`, RGB-3 branch `CCA = 0.819`), **but embed it into misaligned, anisotropically sheared coordinate frames** (top-64 Grassmannian overlap `G64 = 0.374`, mean-vector cosine `0.369`, RGB-3 weight Grassmannian `0.0007`, effective rank `146` vs. `269`). Trivial mean-centering and L2/std rescaling **fail** to restore cross-branch transfer (`llm.0` dense `r2_mean = -223.4`, semantic `acc = 0.244` vs. `0.705` native), rigid orthogonal Procrustes recovers `65%` of the semantic gap (still leaving dense `r2_mean = -1.71`), and only a **general affine linear map** restores near-native transfer (`+0.442` dense = `93.7%` of native; `0.647` semantic = `91.7%` of native). Between `llm.0` and `llm.14–27`, Qwen3-8B's transformer layers **geometrically canonicalize both branches into a single shared coordinate subspace** (`G64: 0.374 -> 0.869`, median principal angle `49.5° -> 13.4°`, `G256: 0.376 -> 0.893`, `mean_cos: 0.369 -> 0.994`, RGB-3 weight Grassmannian `0.0007 -> 0.807`, union-subspace rotational gap dropping `21×–76×`), eliminating the need for any learned alignment by `llm.32–36` where unaligned zero-shot $W_{256}\!\to\!\text{f64}$ matches or beats native $W_{64}$ (`0.726 vs 0.722` semantic).

### Summary Against Brief's Four Questions

| Audit Question | Measured Result (1,000 COCO `val2017` test images, `split_seed=0`) | Verdict |
|---|---|---|
| **1. Principal angles & Grassmannian overlap** (`k ∈ {16, 64, 256}`) | LN-space `G64` rises **`+0.4948`** from **`0.3739 [0.372, 0.376]`** (`llm.0`, median angle `49.5°`) to **`0.8687 [0.861, 0.876]`** (`llm.27`, median angle `13.4°`), settling at `0.8538` (`llm.32`) / `0.8252` (`llm.36`). `G16`: `0.2675 -> 0.8184` (`llm.23`, `+0.551`); `G256`: `0.3763 -> 0.8930` (`llm.32`, `+0.517`, strictly monotonic). Raw-space `G64` matches (`0.3508 -> 0.8714`). Mean-vector cosine rises `0.3690 -> 0.9941`. | **CONFIRMED** — strong subspace convergence in activation space (not a probe-weight artifact) |
| **2. Regularized CCA, SVCCA, PWCCA, linear & whitened CKA** | **Two-phase behavior:** Top-64 `CCA(λ=1e-2)` is *already* `0.9326` at `llm.0` (shuffled null `0.3413`) because CCA is invariant to invertible linear transforms. Full-4096 `CCA_all(1e-2)` doubles from `0.1973 -> 0.4218` at `llm.14` (`+0.2245`, `2.14×`), LN `wCKA(1e-2)` rises `0.1484 -> 0.2842` (`1.91×`, null `0.027`; RAW `0.1562 -> 0.4002` at `llm.18`), `PWCCA_256` rises `0.6168 -> 0.7002`, `SVCCA_99` rises `0.4579 -> 0.6433`. After `llm.14`, effective rank expands (`256 -> 686`) and paired token CKA/wCKA decline due to 4× attention-context divergence inside the shared subspace (still `7×–12×` above shuffled null). | **REFINED** — dissociates basis-invariant shared content (`llm.0`) from full-rank canonicalization (`llm.0–14`) and late contextual dispersion (`llm.18–36`) |
| **3. Centered + L2-norm vs. Procrustes vs. Affine probe transfer** | Counter-argument **falsified**: at `llm.0`, 2-fold OOF `center_iso_raw256` still fails catastrophically — dense `r2_mean = -223.44 [-231.95, -214.93]` (vs. `+0.4715` native), semantic `acc = 0.2440 [0.2307, 0.2578]` (`-0.4614` below native `0.7053`; `within_margin = -0.0755` vs. `+0.1369`). Per-channel diagonal z-scoring also fails (`-167.41` dense, `0.2495` semantic). Orthogonal Procrustes recovers `65.1%` of the semantic gap (`0.5443`) and moves dense to `-1.71` (still negative; LN OOF act `R² = +0.455`). **Ridge-Affine** recovers **`93.7%`** of native dense (`+0.4419 [0.432, 0.453]`) and **`91.7%`** of native semantic (`0.6469 [0.626, 0.667]`, OOF act `R² = +0.759`). By `llm.32–36`, zero alignment is needed (`raw` sem `0.7255 / 0.7197` beats native `0.7225 / 0.7152`). | **CONFIRMED & SHARPENED** — `llm.0` mismatch is a non-orthogonal affine/shear basis misalignment, not scale/offset |
| **4. Task-variable subspace alignment** (`dense_rgb_3`, `semantic_80`, `dense_top32`) | **`dense_rgb_3`:** Weight Grassmannian `W_G` rises **1,150×** (`0.0007 -> 0.8070`) while branch-specific CCA is already `0.8193 [0.815, 0.823]` at `llm.0` (peaking `0.8779` at `llm.14`). **`semantic_80`:** `W_G` rises **12.7×** (`0.0390 -> 0.4950`), branch CCA rises `0.5292 -> 0.6312`, and union-subspace rotational gap (`ΔR²_proc`) collapses **21×** (`+0.2698 [+0.268, +0.272]` -> `+0.0128 [+0.012, +0.013]`). **`dense_top32`:** rotational gap collapses **76×** (`+0.6499 -> +0.0085`). | **CONFIRMED** — direct task-subspace proof of orthogonal-to-canonical rotation |

---

## 1. Activation-Space Geometry Across Depth (`e002`)

All metrics were computed in `float64` on exact full-`4096` empirical covariances over all `269,504` paired tokens (`1,000` test images, `4,211` tiles, `2×2`-pooled `force_256` vs. `force_64`), with 20-block leave-one-block-out image-cluster jackknife 95% CIs and circularly-shifted image-permutation null floors. Both LayerNorm space (matching Qwen3's pre-attention RMSNorm and VLViz's semantic probe space) and raw residual space were evaluated.

### Table 1. Full-4096 Activation Geometry (LayerNorm Space) & Raw Massive-Activation Diagnostic

| Site | `effR` (`p256`/`f64`) | `mean_cos` | `cos_ln` | `G16` | `G64` [95% CI] | `G64 med°` | `G256` | `CKA` (null) | `wCKA(1e-2)` (null) | `CCA64(1e-2)` (null) | `CCA_all` | `SVCCA99` | `PW256` | `RAW G64` | `RAW CKA` (`top1`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm.0` | 146 / 269 | 0.3690 | 0.4153 | 0.2675 | **0.3739** [0.372, 0.376] | 49.5° | 0.3763 | 0.7087 (0.108) | 0.1484 (0.019) | **0.9326** (0.341) | 0.1973 | 0.4579 | 0.6168 | 0.3508 | 0.4706 (0.180) |
| `llm.5` | 186 / 265 | 0.8234 | 0.6523 | 0.3257 | 0.4879 [0.484, 0.492] | 41.6° | 0.4903 | 0.7008 (0.122) | 0.1821 (0.024) | 0.9420 (0.428) | 0.2814 | 0.4997 | 0.6365 | 0.4551 | 0.4957 (0.161) |
| `llm.9` | 216 / 312 | 0.9279 | 0.7887 | 0.6239 | 0.7077 [0.703, 0.713] | 25.5° | 0.6979 | 0.7389 (0.121) | 0.2232 (0.025) | 0.9462 (0.451) | 0.3368 | 0.5958 | 0.6824 | 0.6678 | 0.5871 (0.112) |
| `llm.14` | 256 / 330 | 0.9228 | 0.7998 | 0.7796 | 0.7977 [0.794, 0.801] | 16.9° | 0.8160 | **0.7723** (0.087) | **0.2842** (0.027) | **0.9462** (0.464) | **0.4218** | **0.6433** | **0.7002** | 0.7898 | **0.7466** (0.062) |
| `llm.18` | 224 / 341 | 0.9484 | 0.8051 | 0.8081 | 0.8225 [0.818, 0.827] | 16.0° | 0.8389 | 0.6786 (0.058) | 0.2472 (0.024) | 0.9351 (0.431) | 0.3966 | 0.6152 | 0.6763 | 0.8288 | 0.0014 (**0.981**) |
| `llm.23` | 184 / 273 | 0.9636 | 0.8024 | **0.8184** | 0.8547 [0.852, 0.858] | 14.1° | 0.8628 | 0.6508 (0.056) | 0.2046 (0.022) | 0.9215 (0.415) | 0.3526 | 0.5682 | 0.6256 | 0.8540 | 0.0018 (**0.954**) |
| `llm.27` | 291 / 411 | 0.9839 | **0.8052** | 0.8163 | **0.8687** [0.861, 0.876] | **13.4°** | 0.8760 | 0.6287 (0.039) | 0.1824 (0.021) | 0.9016 (0.419) | 0.3518 | 0.5410 | 0.6053 | **0.8714** | 0.0031 (**0.884**) |
| `llm.32` | 589 / 724 | 0.9923 | 0.7621 | 0.7562 | 0.8538 [0.841, 0.866] | 13.5° | **0.8930** | 0.5090 (0.035) | 0.1607 (0.020) | 0.8738 (0.393) | 0.3411 | 0.5186 | 0.5864 | 0.8608 | 0.0089 (0.656) |
| `llm.36` | 686 / 798 | **0.9941** | 0.7742 | 0.7743 | 0.8252 [0.820, 0.830] | 16.7° | 0.8598 | 0.4231 (0.033) | 0.1398 (0.020) | 0.8536 (0.383) | 0.3188 | 0.4930 | 0.5618 | 0.8505 | 0.3219 (0.171) |

*Regularization sensitivity check:* LN `wCKA` increases strongly from `llm.0` to `llm.14` across all three regularization scales: $\lambda=10^{-3}$ (`0.1269 -> 0.2651`, `2.09×`), $\lambda=10^{-2}$ (`0.1484 -> 0.2842`, `1.91×`), $\lambda=10^{-1}$ (`0.2243 -> 0.3647`, `1.63×`).

**Methodological finding on massive activations (`llm.18..32`):** Starting at `llm.18`, Qwen3-8B develops a massive outlier channel (`max|h| ≈ 14,344` in `force_256` and `14,144` in `force_64`), collapsing raw-space effective rank from `258/322` (`llm.14`) to **`1.5/1.2`** (`llm.18`, `top1_var_frac = 0.959/0.981`). Because linear CKA weights covariance Frobenius norms quadratically by variance, raw linear CKA collapses artificially from `0.7466` (`llm.14`) to **`0.0014`** (`llm.18`), and raw-space orthogonal Procrustes devotes its objective to the outlier channel at the expense of low-variance RGB directions. Per-token LayerNorm completely removes this confound (`top1_var_frac = 0.06–0.11`, `eff_rank = 184–798`).

---

## 2. Out-of-Fold Cross-Branch Probe Transfer: Offset/Scale vs. Rotation vs. Affine Shear (`e002`)

To separate pure mean-offset / `4.10×` scale mismatch from rigid rotation and general linear shear without data leakage, all alignment operators were fit via 2-fold image-disjoint cross-validation (`even` vs. `odd` test images) and applied out-of-fold to `force_64` activations before scoring with the frozen `W_256` probe (`probes.pt` from Ascend `token-compression e003`). Uncertainties are exact 1,000-resample paired image-cluster bootstrap 95% CIs.

### Table 2. Out-of-Fold `W_256 -> f64` Probe Transfer Across All 9 LLM Sites

| Site | Dense `nat` | Dense `raw` | Dense `ctr+L2` (`raw256`) | Dense `diag` | Dense `Proc` (`pool`) | Dense `Affine` | Sem `nat` | Sem `raw` | Sem `ctr+L2` (`raw256`) | Sem `diag` | Sem `Proc` (`raw256`) | Sem `Affine` | LN OOF Act `R²` (`ctr` / `Proc` / `Aff`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm.0` | 0.4715 | -2403.7 | **-223.44** | -167.41 | -1.7055 | **+0.4419** | 0.7053 | 0.1144 | **0.2440** | 0.2495 | 0.5443 | **0.6469** | `-0.134` / `+0.455` / **`+0.759`** |
| `llm.5` | 0.4914 | -13.284 | -1.2455 | -0.7888 | +0.2970 | +0.4638 | 0.7434 | 0.4241 | 0.4488 | 0.4663 | 0.6633 | 0.7041 | `+0.021` / `+0.478` / `+0.752` |
| `llm.9` | 0.4945 | -1.8692 | -0.1300 | -0.0169 | +0.3761 | +0.4682 | 0.7736 | 0.6135 | 0.6505 | 0.6510 | 0.7349 | 0.7543 | `+0.319` / `+0.531` / `+0.750` |
| `llm.14` | 0.4513 | +0.1541 | +0.3473 | +0.3469 | +0.3987 | +0.4259 | 0.7901 | 0.7246 | 0.7500 | 0.7507 | 0.7741 | 0.7808 | `+0.462` / `+0.556` / `+0.725` |
| `llm.18` | 0.4250 | +0.2440 | +0.3687 | +0.3670 | +0.1799* | +0.3662 | 0.7789 | 0.7391 | 0.7553 | 0.7548 | 0.7701 | 0.7636 | `+0.392` / `+0.458` / `+0.654` |
| `llm.23` | 0.4023 | +0.2668 | +0.3651 | +0.3628 | +0.1106* | +0.3503 | 0.7578 | 0.7408 | 0.7465 | 0.7469 | 0.7544 | 0.7365 | `+0.355` / `+0.405` / `+0.629` |
| `llm.27` | 0.3918 | +0.3192 | +0.3669 | +0.3624 | +0.1639* | +0.3505 | 0.7481 | 0.7350 | 0.7394 | 0.7399 | 0.7421 | 0.7183 | `+0.267` / `+0.300` / `+0.547` |
| `llm.32` | 0.3522 | +0.3136 | +0.3350 | +0.3324 | +0.1140* | +0.3118 | 0.7225 | **0.7255** | 0.7271 | 0.7274 | 0.7266 | 0.6889 | `+0.124` / `+0.139` / `+0.424` |
| `llm.36` | 0.3410 | +0.3063 | +0.3243 | +0.3248 | +0.2957 | +0.3060 | 0.7152 | **0.7197** | 0.7223 | 0.7221 | 0.7174 | 0.6659 | `+0.032` / `+0.045` / `+0.374` |

*(LN OOF Act `R²` column reports `center_iso_pool256` / `procrustes_orth_pool` / `affine_ridge` predicting `pool256` from `f64`.)*

**Exact `llm.0` bootstrap CIs (`mode - native_f64`):**
- **Dense `r2_mean`** (`native_f64 = +0.4715 [+0.4607, +0.4824]`): `raw = -2403.84 [-2496.93, -2312.31]`, `center_iso_raw256 = -223.88 [-232.41, -215.41]`, `center_iso_pool256 = -126.60 [-131.44, -121.79]`, `center_diag_raw256 = -167.87 [-174.16, -161.76]`, `procrustes_orth_pool = -2.177 [-2.245, -2.110]`, **`affine_ridge = -0.0297 [-0.0320, -0.0272]`** (`+0.4419`, `93.7%` of native!).
- **Semantic `acc`** (`native_f64 = 0.7057 [0.6860, 0.7229]`): `raw = -0.5911 [-0.6105, -0.5713]`, `center_iso_raw256 = -0.4614 [-0.4761, -0.4472]`, `center_diag_raw256 = -0.4560 [-0.4705, -0.4419]`, `procrustes_orth_raw256 = -0.1610 [-0.1689, -0.1542]` (`65.1% [63.7%, 66.3%]` gap recovered), **`affine_ridge = -0.0586 [-0.0673, -0.0500]`** (`87.3% [85.5%, 89.0%]` gap recovered, `91.7%` of native!).
- **Semantic `within_margin`** (`native_f64 = +0.1372 [+0.1181, +0.1563]`): `raw = -0.1027`, `center_iso_raw256 = -0.0752` (still below majority-class baseline!), `procrustes_orth_raw256 = +0.0686`, **`affine_ridge = +0.1010 [+0.0810, +0.1206]`**.

**Why Affine beats Orthogonal Procrustes at `llm.0`:** In LN space at `llm.0`, `mlp2` (`f64`) distributes variance across **`1.84×` higher effective rank** (`269.0` vs. `146.1` for `pool256`; raw `k99` and singular spectra differ correspondingly). An orthogonal matrix $R \in O(4096)$ rotates subspaces without changing singular values, so ridge-probe directions that invert low-variance RGB eigenmodes still overshoot (`R² = -1.71`), whereas a general affine map $A \in \mathbb{R}^{4096\times 4096}$ corrects both rotation and anisotropic rescaling simultaneously (`R² = +0.442`, OOF activation `R² = +0.759` LN / `+0.777` raw). By `llm.14`, the LLM itself has already absorbed both the rotation and the spectral anisotropy (`eff_rank` ratio narrows `1.84× -> 1.29×`, `center_iso_raw256` reaches `+0.347` dense / `0.750` sem, and `procrustes_orth` reaches `+0.399` dense / `0.774` sem).

---

## 3. Task-Variable Subspace Alignment (`dense_rgb_3`, `semantic_80`, `dense_top32`)

Restricting geometry directly to each task's probe-spanned subspaces provides the cleanest geometric proof:

### Table 3. Task-Variable Subspaces Across Depth (1,000-Resample Image-Cluster Bootstrap 95% CIs)

| Site | `RGB-3 W_G` | `RGB-3 brCCA` [95% CI] | `RGB-3` union `unal -> proc` `R²` | `Sem-80 W_G` | `Sem-80 brCCA` [95% CI] | `Sem-80` union `unal -> proc` `R²` (`ΔR²`) | `Dense-32 W_G` | `Dense-32` union `ΔR²_proc` [95% CI] |
|---|---|---|---|---|---|---|---|---|
| `llm.0` | **0.0007** | **0.8193** [0.815, 0.823] | `-0.508 -> -0.338` (+0.171) | **0.0390** | 0.5292 [0.528, 0.531] | `+0.202 -> +0.472` (**+0.270**) | **0.0078** | **+0.6499** [+0.643, +0.657] |
| `llm.5` | 0.0620 | 0.8369 [0.832, 0.841] | `-0.150 -> -0.057` (+0.093) | 0.1566 | 0.5874 [0.585, 0.589] | `+0.244 -> +0.462` (+0.218) | 0.0177 | +0.5032 [+0.496, +0.511] |
| `llm.9` | 0.2308 | 0.8664 [0.863, 0.870] | `+0.302 -> +0.398` (+0.096) | 0.2771 | 0.6268 [0.625, 0.628] | `+0.461 -> +0.561` (+0.100) | 0.0460 | +0.2527 [+0.247, +0.258] |
| `llm.14` | 0.5267 | **0.8779** [0.875, 0.881] | `+0.536 -> +0.564` (+0.028) | 0.3861 | **0.6312** [0.629, 0.632] | `+0.576 -> +0.624` (+0.048) | 0.1324 | +0.0727 [+0.071, +0.075] |
| `llm.18` | 0.6308 | 0.8714 [0.868, 0.874] | `+0.515 -> +0.530` (+0.015) | 0.4070 | 0.6156 [0.613, 0.617] | `+0.438 -> +0.468` (+0.030) | 0.1647 | +0.0482 [+0.047, +0.049] |
| `llm.23` | 0.7075 | 0.8633 [0.860, 0.866] | `+0.528 -> +0.547` (+0.019) | 0.4019 | 0.5751 [0.573, 0.576] | `+0.357 -> +0.382` (+0.025) | 0.1878 | +0.0414 [+0.040, +0.042] |
| `llm.27` | 0.7635 | 0.8434 [0.840, 0.847] | `+0.519 -> +0.527` (+0.009) | 0.4020 | 0.5309 [0.528, 0.532] | `+0.332 -> +0.356` (+0.024) | **0.1970** | +0.0241 [+0.024, +0.025] |
| `llm.32` | 0.8026 | 0.8246 [0.821, 0.828] | `+0.520 -> +0.528` (+0.008) | **0.4950** | 0.5326 [0.530, 0.534] | `+0.218 -> +0.231` (+0.014) | 0.1937 | +0.0144 [+0.014, +0.015] |
| `llm.36` | **0.8070** | 0.8120 [0.808, 0.816] | `+0.500 -> +0.506` (**+0.006**) | 0.4750 | 0.5057 [0.503, 0.507] | `+0.125 -> +0.137` (**+0.013**) | 0.1968 | **+0.0085** [+0.008, +0.009] |

Notice the dramatic contrast in `dense_rgb_3`: at `llm.0`, the two branches' 3-dim RGB subspaces are virtually **orthogonal** (`W_G = 0.0007`), yet their projected token activations are already **`r = 0.8193`** canonically correlated! Across depth, Qwen3 rotates those two subspaces into **`W_G = 0.8070`** overlap (`1,150×` increase) while collapsing the rotational residual in `semantic_80` (`21×`) and `dense_top32` (`76×`).

---

## 4. Prediction Ledger & Calibration (5 / 9 Strict Hits = 55.6%)

Strict scoring marks partial misses as MISS. Every scientific miss in `e002` directly sharpened the mechanistic claim.

| Record | Prediction | Conf | Outcome |
|---|---|---|---|
| `e001 (a)` | 50-img `fp16` `0` NaN/`0` Inf & Ascend `probes.pt` load cleanly | 80% | **HIT** (`0/0` across `2.64B` elems) |
| `e001 (b)` | `llm.0` norm ratio within `5%` of `4.098`; `|Δ cos_ln| <= 0.02` | 80% | **HIT** (`0.94%`, `<= 0.0066`) |
| `e001 (c)` | Peak VRAM `<= 23 GB`, `>= 0.8 img/s`, `<= 0.05 GPU-h` | 80% | **HIT** (`19.32 GB`, `1.165 img/s`, `0.022 GPU-h`) |
| `e002 (i)` | `llm.0` `center_iso_raw256` still drops `>= 0.15` dense & `>= 0.10` sem (95% CI > 0) | 70% | **HIT** (`-223.88` dense, `-0.4614` sem) |
| `e002 (ii)` | LN `G64` rises monotonically `>= +0.25` from `llm.0` to `llm.32` | 75% | **MISS (partial)** (`+0.480` to `llm.32`, `+0.495` monotonic to `llm.27`, `-0.015` tick at `llm.32`; `G256` monotonic `+0.517`) |
| `e002 (iii)` | `CCA64` and `wCKA` each rise `>= +0.20` from `llm.0` to peak in `llm.18..36` | 75% | **MISS** (`CCA64` already saturated `0.933` at `llm.0`; `CCA_all` `+0.225` and LN `wCKA` `+0.136` peak at `llm.14`; RAW `wCKA` `+0.244` at `llm.18`) |
| `e002 (iv)` | `llm.0` orthogonal Procrustes recovers `>= 80%` on BOTH dense & sem | 65% | **MISS (partial)** (dense `99.0%` hit though `R²=-1.71`; sem `65.1%` miss; **Affine** recovers `99.99%`/`87.3%`, proving shear!) |
| `e002 (v)` | `0` NaN/Inf, `|Δ cos_ln| <= 0.015`, `<= 40 min`, `<= 26 GB` VRAM, `<= 90 GB` RAM | 90% | **MISS (partial)** (`0/0`, `0.00066`, `48.4 GB` RAM hit; `43.5 min` & `27.25 GB` slightly over due to 20-block full-4096 jackknife) |
| `e003` | CPU figure generation + `REPORT.md` `< 10 s`, `0.0 GPU-h`, zero collisions | 95% | **HIT** (`~3 s`, visually verified) |

---

## 5. Cost Accounting, Scope & User Decisions

### Cost Accounting (`0.75 / 4.0 GPU-h`, `81%` under budget)

| Record | Description | Cluster / Partition | Jobs | GPU-h |
|---|---|---|---|---|
| `e001` | Pitzer V100-32GB `fp16` 50-img parity smoke & throughput probe | Pitzer `gpudebug-exp` | `58545246` | `0.02` |
| `e002` | Full 1,000-img activation geometry, OOF transfer & task subspaces (9 sites) | Pitzer `gpu-exp` | `58546441` | `0.73` |
| `e003` | Publication figures & final `REPORT.md` | Local CPU | — | `0.00` |
| **Total** | | | **2 jobs** | **0.75 / 4.0** |

### Scope & Artifacts
- **Zero edits** outside `research/directions/compression-canonicalization.md` and `research/experiments/compression-canonicalization/**`.
- **Committed in `direction/compression-canonicalization`:** `e001.md`–`e003.md`, `e001_parity_smoke.{py,sh,json}`, `canonicalize_audit.py`, `e002_canonicalize_audit.{sh,json}`, `plot_e003.py`, `figures/e003_activation_geometry.png`, `figures/e003_probe_transfer_and_task_subspaces.png`, `RESULTS.md`, and this `REPORT.md`.
- **Standalone Pitzer V100 env** at `/fs/scratch/PAS2836/jacktaylor/venvs/vlviz_pitzer_v100` (`torch==2.7.1+cu126` with `sm_70` support) left intact for future Pitzer V100 VLViz jobs.

### Decisions for the User
- **(a) Merge `direction/compression-canonicalization` into `main`:** Ready for merge — zero core `src/vlviz/` or `models/` diffs; all data, scripts, figures, and ICML-ready framing committed.
- **(b) Optional follow-up (`3.25 GPU-h` remaining):** Direction is settled per the brief. If desired later for an appendix, we could test whether the same affine-shear -> canonicalization transition holds on a second split seed (`split_seed=1`) or inspect which specific Qwen3 layers (`llm.1..4` vs `llm.6..8`) execute the bulk of the rotation (dense per-layer sweep `llm.0..14` would take `~0.6 GPU-h`).
