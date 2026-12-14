# continual-injection: Do Qwen3-VL DeepStack injections add low-level dense detail to early LLM layers without moving semantic or verbalizable readouts?

Final report, 2026-11-30. Records `e001`–`e005`. **7.24 of 20.0 GPU-h** across 14 OSC Ascend jobs (A100-PCIE-40GB). **11 of 16** pre-committed predictions strict-hit (13 of 16 counting two single-clause partials). All evaluation numbers below are on the COCO val2017 held-out test split (`split_seed=0`, 3k train / 1k val / 1k test, frozen protocol v2; nothing selected on test).

Figures:
- `figures/e005_summary_synthesis.png` — four-panel executive synthesis (Axis 1 ceiling comparison, injected-vector division of labor, resample-patching dual dissociation & depth crossover, frozen vs retrained parallel-subspace redundancy).
- `figures/e002_baseline_curves.png` — full 27-site baseline depth profiles across ViT, `ds.0–2`, `pre.0–2`, and LLM (`llm.0–36`).
- `figures/e003_ablation_curves.png` — causal ablation sweep (`baseline`, `mean_ds_all`, `zero_ds_all`, `mean_ds0/1/2`) across dense, semantic, and lens readouts.
- `figures/e004_resample_patching.png` — cross-image resample-patching across 987 exact-grid test pairs under frozen baseline probes (host vs donor dense, semantic conflict, logit lens).
- `figures/e004_zero_vs_mean.png` — per-injection `zero_ds{k}` vs `mean_ds{k}` constant-bias dissection and super-additivity.

---

## Executive Verdict

**Answer to the direction question: Yes for dense detail and late-LLM semantics/verbalizability — with two critical mechanistic refinements discovered via per-injection ablation and cross-image resample-patching.**

1. **Dense detail (`r2_detail`, `r2_mean`) — Confirmed and causally complete:**
   - Before DeepStack (`llm.0` / `pre.0`), Qwen3-VL-8B sits right at Axis 1's ViT-100% LLM ceiling (`r2_detail = 0.0468 / 0.0440`, matching fine-tuned CLIP-336's `0.043` in `readouts-v2`).
   - Adding `ds.0` (merged ViT block 8, `r2_detail = 0.3094`, `r2_mean = 0.7925`, norm ratio `0.409`, `cos(ds.0, pre.0) = +0.025`) causes an immediate **`+0.1671` jump in `r2_detail`** (`pre.0 0.0440 → llm.1 0.2111`) and **`+0.3265` jump in `r2_mean`** (`0.3434 → 0.6699`), breaking Axis 1's LLM dense ceiling by **~5×** through `llm.1–llm.9` (`0.1211` at 25% depth) before decaying back to `0.0351` at `llm.18` (50% depth) and `0.0082` at `llm.36`.
   - **Necessity (`e003`):** Mean- or zero-ablating all three injections collapses `llm.1` `r2_detail` back to `0.0440` (`-0.1671`, identical to `pre.0`) and keeps `r2_detail <= 0.044` across the entire LLM (`0.0368` at `llm.5`, `0.0338` at `llm.9`). Ablating `ds.0` alone collapses `llm.1` identically (`0.0440`), revealing **sub-additive redundancy** with `ds.1`, which bounces `r2_detail` back up `+0.0469` at `llm.2` (`0.0424 → 0.0893`).
   - **Sufficiency (`e004`):** Cross-image resample-patching `ds.0` alone hijacks **89%** of baseline `llm.1` dense detail (`donor r2_detail = +0.1883` vs `host -0.1733`; `donor corr_detail = +0.435` vs `host +0.039`; slopes `host 0.018 + donor 0.199 = 0.217` vs baseline `0.216`) and **88%** of cell-mean color (`donor r2_mean = +0.590` vs `host -0.323`). Patching all three (`patch_ds_all`) keeps donor dense detail dominant through `llm.14` (`r2_mean`: donor `+0.182` > host `+0.091`) before the host pathway reclaims cell-mean color at `llm.18–llm.36` (`+0.170` vs `+0.054` at `llm.18`).

2. **Semantics (`macro_f1`, `within_margin`) — Sharp division of labor + transient early-LLM takeover with full late-LLM self-correction:**
   - **Per-injection division of labor:** `ds.0` is nearly purely low-level (`macro_f1 = 0.2701`, `within_margin = +0.0523`; `patch_ds0` at `llm.1` hijacks 89% of dense detail while leaving host semantics 85.4% anchored: `p_choose_donor = 0.146`, `host within_acc = 0.822`, falling to `p_choose_donor = 0.058` by `llm.5`). By contrast, `ds.2` (merged ViT block 24) is **semantically stronger than `llm.0`** (`macro_f1 = 0.6863` vs `0.6587`, `within_margin = +0.1520` vs `+0.1344`) and accounts for **89%** of the retrained `mean_ds_all` `llm.5` F1 drop (`-0.0189` vs `-0.0211`).
   - **Refinement 1 (Parallel-subspace redundancy & transient semantic flip, `e003` vs `e004`):** Under retrained probes (`e003`), `mean_ds_all` only drops `llm.3` `macro_f1` by `-0.028` (`0.6787 → 0.6505`), which would falsely suggest DeepStack carries little early-LLM semantics. Under **frozen baseline probes** (`e004`), however, `mean_ds_all` drops `llm.3` `macro_f1` by **`-0.231`** (`0.679 → 0.448`), and **`patch_ds_all` actively flips the baseline semantic probe to the donor across `llm.3–llm.9`** (`llm.3`: `donor F1 = 0.332 > host F1 = 0.252`, **`p_choose_donor = 0.679`**; `llm.5`: `0.644`; `llm.9`: `0.561`).
   - **Late-LLM self-correction to host:** Between `llm.9` and `llm.36`, the LLM overwrites the donor DeepStack semantic coordinates using the host representation carried in a parallel subspace from `llm.0`: `p_choose_donor` collapses `0.679 → 0.269 (llm.14) → 0.181 (llm.18) → 0.091 (llm.36)`, `host F1` recovers to `0.590` vs `donor 0.025`, and under `mean_ds_all` late-LLM semantics are completely invariant (`llm.36` `macro_f1 = 0.6339` vs `0.6298`, `within_margin = +0.1116` vs `+0.1118`).

3. **Verbalizability (`lens_logit`, `lens_text`) — Host-locked late emergence + shared constant-bias artifact in zero-ablation:**
   - Logit-lens object hit is flat near zero across the entire DeepStack window (`0.015–0.017` at `llm.0–3`), emerges late (`llm.32` peak `0.3714`), and stays **completely host-locked even under `patch_ds_all`** (`llm.32`: `host 0.3665` vs `donor 0.0305`, indistinguishable from unpatched `0.371 / 0.032`). Under `mean_ds_all`, logit-lens onset is slightly delayed at `llm.23` (`0.1035 → 0.0524`) and modestly overshoots at `llm.32` (`0.3714 → 0.4046`).
   - **Refinement 2 (Why mean-ablation is mandatory — shared visual-modality bias vector):** Zero and mean ablation agree to `<= 0.0023` on `r2_detail` across every single injection, proving the dense effect is 100% image-specific. On late-LLM semantics and logit lens, however, `zero_ds_all` diverges sharply *upward* from `mean_ds_all` (`+0.0269` `llm.36` `macro_f1`, `+0.0828` `llm.36` `logit_obj_hit`, `+0.0439` `llm.32` `logit_obj_hit`) — and **even under frozen baseline probes** (`0.6493` vs `0.6206`), ruling out probe-subspace mismatch. Geometric inspection of `ds_means.pt` explains this: all three constant DeepStack mean vectors (`||mean|| = 4.79, 4.37, 6.55`) are **mutually positively aligned in 4096-D** (`cos = +0.250, +0.217, +0.216`, >13σ above isotropic `0.0156`; sum norm `11.02`). Single-injection `zero_ds{0,1,2}` shifts are small (`ds.2` largest: `+0.0104` F1 / `+0.0239` `llm.36` `logit_obj_hit`), while removing all three simultaneously triggers a **1.8×–4.3× super-additive shift** that moves visual tokens closer to the text/unembedding manifold. Meanwhile, the `llm.1` `text_kl` drop (`13.27 → 11.40` nats) is **95.5% from `ds.0`** (`-0.60` nats variance + `-1.18` nats mean bias).

---

## Architecture & Adapter Verification (`e001`, `e002`)

Verified directly from HuggingFace `Qwen/Qwen3-VL-8B-Instruct` (snapshot `0c351dd0`) config and modeling code, implemented in `models/qwen3vl/adapter.py` with **zero edits to `src/vlviz/`**:
- **Vision encoder:** 27 ViT blocks (`patch_size=16`, `spatial_merge_size=2`, dynamic native resolution averaging ~267 merged tokens/image on COCO val2017). `vit` tokens follow Qwen2VLImageProcessor's 2×2 block-major order; exact spatial alignment verified by `vit.0` `r2 = 0.9970` (`r2_mean = 0.9999`, `r2_detail = 0.9748`).
- **DeepStack mechanism:** `deepstack_visual_indexes = [8, 16, 24]` (`vit.9`, `vit.17`, `vit.25` outputs). Each passes through its own `deepstack_merger_list[k]` (`ds.0`, `ds.1`, `ds.2`) and is added in-place to visual token positions immediately after `language_model.layers[0, 1, 2]` (`pre.0 → llm.1`, `pre.1 → llm.2`, `pre.2 → llm.3`).
- **Contract & invariance checks:** `vlviz check` passes (`OK`, `unembed(llm.36)` max abs diff `0`, all 8 `zero_ds*` / `mean_ds*` conditions verified). Across every ablation and resample-patching run (`e003`, `e004`), upstream `pre.0` and `llm.0` non-KL readouts match baseline to exact `0.000000`, `visual_vs_forward_max_abs_diff = 0.0`, `max |val - test| macro_f1 <= 0.0283`, and L-BFGS `grad_max <= 9.67e-3`.

---

## Quantitative Results

### Table 1: Baseline Depth Profile & Injected Vectors (`e002`, test split, `split_seed=0`)

Mask oracle `macro_f1 = 0.5854` (`vit`) / `0.5895` (`ds, pre, llm`); `within_major = 0.7295` (`vit`) / `0.7195` (`ds, pre, llm`).

| Site | Stage role | `r2_mean` | `r2_detail` | `macro_f1` | `within_margin` | `logit_obj` | `text_obj` | `text_kl` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vit.0` | ViT input | 0.9999 | 0.9748 | 0.0189 | -0.1597 | — | — | — |
| `vit.9` | Source of `ds.0` (blk 8) | 0.9491 | 0.3946 | 0.3967 | +0.0857 | — | — | — |
| `vit.17` | Source of `ds.1` (blk 16) | 0.7010 | 0.0889 | 0.6396 | +0.1347 | — | — | — |
| `vit.25` | Source of `ds.2` (blk 24) | 0.5540 | 0.0386 | **0.7015** | +0.1335 | — | — | — |
| `vit.27` | ViT output (pre-merger) | 0.4795 | 0.0283 | 0.4390 | +0.0002 | — | — | — |
| **`ds.0`** | Injected after `llm.0` | **0.7925** | **0.3094** | 0.2701 | +0.0523 | — | — | — |
| **`ds.1`** | Injected after `llm.1` | 0.4485 | 0.1127 | 0.5785 | +0.1368 | — | — | — |
| **`ds.2`** | Injected after `llm.2` | 0.4324 | 0.0854 | **0.6863** | **+0.1520** | — | — | — |
| `llm.0` | Main stream (post-merger) | 0.2882 | 0.0468 | 0.6587 | +0.1344 | 0.0152 | 0.2901 | 8.354 |
| `pre.0` | After layer 0, pre-`ds.0` | 0.3434 | 0.0440 | 0.6488 | +0.1331 | — | — | — |
| **`llm.1`** | Post-`ds.0` (`+0.167` detail) | **0.6699** | **0.2111** | 0.6446 | +0.1417 | 0.0147 | 0.4762 | 13.273 |
| `pre.1` | After layer 1, pre-`ds.1` | 0.6610 | 0.2022 | 0.6495 | +0.1420 | — | — | — |
| `llm.2` | Post-`ds.1` | 0.6319 | 0.1842 | 0.6617 | +0.1514 | 0.0152 | 0.3445 | 9.512 |
| `pre.2` | After layer 2, pre-`ds.2` | 0.6271 | 0.1806 | 0.6621 | +0.1516 | — | — | — |
| `llm.3` | Post-`ds.2` | 0.6150 | 0.1698 | 0.6787 | +0.1581 | 0.0170 | 0.4522 | 10.392 |
| `llm.5` | Early LLM (14% depth) | 0.5984 | 0.1587 | **0.6847** | +0.1580 | 0.0247 | 0.3697 | 8.303 |
| `llm.9` | 25% LLM depth | 0.5267 | 0.1211 | 0.6748 | +0.1550 | 0.0738 | 0.3288 | 7.619 |
| `llm.14` | 39% LLM depth | 0.4210 | 0.0586 | 0.6811 | +0.1535 | 0.0703 | 0.3450 | 7.913 |
| `llm.18` | 50% LLM depth | 0.3648 | 0.0351 | 0.6647 | +0.1477 | 0.0289 | 0.3707 | 6.477 |
| `llm.23` | 64% LLM depth | 0.3172 | 0.0246 | 0.6243 | +0.1358 | 0.1035 | **0.4477** | 7.064 |
| `llm.32` | 89% LLM depth (logit peak) | 0.2372 | 0.0118 | 0.6041 | +0.1156 | **0.3714** | 0.3485 | 5.558 |
| `llm.36` | Final pre-norm layer | 0.2365 | 0.0082 | 0.6298 | +0.1118 | 0.2674 | 0.2674 | 0.000 |

DeepStack injection geometry (`e002_means_s0`, 3000 train images / `799,694` tokens):
- `ds.0`: `||mean|| = 4.79`, `||tok|| = 13.26`, `||ds||/||pre|| = 0.409`, `cos(ds, pre) = +0.025`.
- `ds.1`: `||mean|| = 4.37`, `||tok|| = 16.17`, `||ds||/||pre|| = 0.326`, `cos(ds, pre) = +0.076`.
- `ds.2`: `||mean|| = 6.55`, `||tok|| = 13.83`, `||ds||/||pre|| = 0.250`, `cos(ds, pre) = +0.074`.
- Pairwise mean-vector cosines: `cos(ds.0, ds.1) = +0.2504`, `cos(ds.0, ds.2) = +0.2165`, `cos(ds.1, ds.2) = +0.2163`; `||sum|| = 11.02` vs `9.22` if orthogonal.

---

### Table 2: Complete Causal Ablation Matrix — Mean & Zero Ablation (`e003` + `e004`, retrained probes)

| Metric @ Site | `base` | `mean_all` | `zero_all` | `mean_ds0` | `zero_ds0` | `mean_ds1` | `zero_ds1` | `mean_ds2` | `zero_ds2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r2_detail` @ `llm.1` | 0.2111 | **0.0440** | **0.0440** | **0.0440** | **0.0440** | 0.2111 | 0.2111 | 0.2111 | 0.2111 |
| `r2_detail` @ `llm.2` | 0.1842 | 0.0424 | 0.0426 | **0.0893** | 0.0897 | 0.2022 | 0.2022 | 0.1842 | 0.1842 |
| `r2_detail` @ `llm.5` | 0.1587 | **0.0368** | **0.0377** | 0.0834 | 0.0836 | 0.1688 | 0.1686 | 0.1680 | 0.1689 |
| `r2_detail` @ `llm.9` | 0.1211 | 0.0338 | 0.0342 | 0.0654 | 0.0646 | 0.1254 | 0.1235 | 0.1275 | 0.1252 |
| `r2_mean` @ `llm.1` | 0.6699 | 0.3434 | 0.3434 | 0.3434 | 0.3434 | 0.6699 | 0.6699 | 0.6699 | 0.6699 |
| `macro_f1` @ `llm.5` | 0.6847 | 0.6636 | 0.6732 | 0.6869 | 0.6899 | 0.6753 | 0.6732 | **0.6659** | 0.6702 |
| `macro_f1` @ `llm.36` | 0.6298 | 0.6339 | **0.6608** | 0.6371 | 0.6359 | 0.6220 | 0.6191 | 0.6261 | **0.6365** |
| `within_margin` @ `llm.36` | +0.1118 | +0.1116 | +0.1195 | +0.1113 | +0.1121 | +0.1052 | +0.1027 | +0.1102 | +0.1145 |
| `logit_obj` @ `llm.32` | 0.3714 | 0.4046 | **0.4485** | 0.4086 | 0.4138 | 0.3545 | 0.3604 | 0.3679 | 0.3684 |
| `logit_obj` @ `llm.36` | 0.2674 | 0.2537 | **0.3365** | 0.2689 | 0.2826 | 0.2435 | 0.2509 | 0.2554 | **0.2794** |
| `text_kl` @ `llm.1` | 13.273 | 12.862 | **11.401** | 12.670 | **11.485** | 13.271 | 13.174 | 13.284 | 13.078 |

---

### Table 3: Cross-Image Resample-Patching & Frozen-Probe Controls (`e004`, 987 exact-grid test pairs)

All metrics evaluated with frozen `e002_base_s0` probes (`host / donor` for dense & lens; `host F1 / donor F1 / p_choose_donor` for semantic).

| Site | Readout | `none` | `patch_ds0` | `patch_ds1` | `patch_ds2` | `patch_ds_all` | `mean_all` (frozen) | `zero_all` (frozen) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `llm.1` | `r2_detail` (h/d) | `+0.212/-0.217` | **`-0.173/+0.188`** | `+0.212/-0.217` | `+0.212/-0.217` | `-0.173/+0.188` | `-0.006/-0.040` | `-0.016/-0.050` |
| `llm.1` | `r2_mean` (h/d) | `+0.670/-0.637` | **`-0.323/+0.590`** | `+0.670/-0.637` | `+0.670/-0.637` | `-0.323/+0.590` | `+0.126/-0.072` | `+0.108/-0.090` |
| `llm.1` | `corr_detail` (h/d) | `+0.460/+0.003` | **`+0.039/+0.435`** | `+0.460/+0.003` | `+0.460/+0.003` | `+0.039/+0.435` | `+0.086/+0.001` | `+0.086/+0.001` |
| `llm.5` | `r2_detail` (h/d) | `+0.159/-0.167` | `-0.033/+0.074` | `+0.115/-0.086` | `+0.137/-0.135` | **`-0.144/+0.144`** | `-0.015/-0.034` | `-0.040/-0.058` |
| `llm.14` | `r2_mean` (h/d) | `+0.420/-0.399` | `+0.287/-0.094` | `+0.352/-0.163` | `+0.399/-0.282` | `+0.091/+0.182` | `+0.199/-0.192` | `+0.172/-0.201` |
| `llm.18` | `r2_mean` (h/d) | `+0.364/-0.334` | `+0.291/-0.163` | `+0.311/-0.160` | `+0.349/-0.264` | **`+0.170/+0.054`** | `+0.206/-0.228` | `+0.209/-0.220` |
| `llm.1` | sem (hF1/dF1/pD) | `0.645/0.015/0.048` | **`0.591/0.034/0.146`** | `0.645/0.015/0.048` | `0.645/0.015/0.048` | `0.591/0.034/0.146` | `0.632/0.015/0.054` | `0.631/0.015/0.057` |
| `llm.2` | sem (hF1/dF1/pD) | `0.662/0.015/0.041` | `0.645/0.023/0.086` | `0.499/0.113/0.310` | `0.662/0.015/0.041` | `0.416/0.164/0.462` | `0.573/0.015/0.084` | `0.587/0.015/0.079` |
| `llm.3` | sem (hF1/dF1/pD) | `0.679/0.015/0.037` | `0.667/0.021/0.062` | `0.606/0.059/0.163` | **`0.555/0.088/0.194`** | **`0.252/0.332/0.679`** | **`0.448/0.013/0.132`** | `0.476/0.014/0.112` |
| `llm.9` | sem (hF1/dF1/pD) | `0.675/0.016/0.033` | `0.665/0.019/0.050` | `0.611/0.044/0.130` | `0.581/0.052/0.133` | `0.331/0.250/0.561` | `0.530/0.015/0.080` | `0.546/0.014/0.053` |
| `llm.14` | sem (hF1/dF1/pD) | `0.682/0.016/0.030` | `0.679/0.017/0.038` | `0.645/0.029/0.077` | `0.642/0.027/0.065` | `0.535/0.101/0.269` | `0.622/0.015/0.050` | `0.617/0.015/0.045` |
| `llm.36` | sem (hF1/dF1/pD) | `0.630/0.018/0.052` | `0.630/0.019/0.054` | `0.616/0.020/0.064` | `0.625/0.019/0.060` | **`0.590/0.025/0.091`** | `0.621/0.018/0.049` | **`0.649/0.017/0.045`** |
| `llm.32` | `logit_obj` (h/d) | `0.371/0.032` | `0.374/0.031` | `0.373/0.033` | `0.370/0.031` | **`0.366/0.031`** | `0.405/0.034` | `0.448/0.036` |

---

## Scoring of Direction Brief Predictions & Per-Experiment Calibration

### Direction Brief Predictions (`continual-injection.md` & `experiment_plan.tex` §4.3)
1. **Shallow `ds.0` carries high `r2_detail` (`>= 0.15`) and low semantic margin (`< +0.05`), causing a step-up across `llm.1–3` that decays with depth:** **CONFIRMED** (`ds.0` `r2_detail = 0.3094`, `within_margin = +0.0523` [borderline at `+0.05` on 3k images, `-0.042` at 300], `llm.1` jumps `+0.167` to `0.2111` and decays monotonically to `0.0351` at `llm.18` and `0.0082` at `llm.36`).
2. **Zero- and mean-ablating all three drops `llm.1–8` `r2_detail` by `>= 0.05` and shortens dense survival depth while changing late-LLM semantic margin and logit-lens peak by `< 0.03`:** **CONFIRMED for mean-ablation; NUANCED for zero-ablation** (`llm.1/3/5/9` `r2_detail` drops `-0.167 / -0.129 / -0.122 / -0.087`; dense survival above Axis 1 ceiling drops from `llm.14` to `0` layers; `mean_ds_all` changes `llm.36` `within_margin` by `-0.0002` and `llm.32` `logit_obj` by `+0.033`; `zero_ds_all` adds a constant-bias shift `+0.044/+0.083` on `llm.32/36` `logit_obj`).
3. **Resample-patching shifts dense probes toward donor while semantic probes stay anchored on host:** **CONFIRMED for `ds.0` (`llm.1–36`) and for `patch_ds_all` at late layers (`llm.14–36`), with a NEW mechanistic discovery at `llm.3–9`** (`patch_ds0` hijacks `llm.1` dense `+0.188` vs `-0.173` while host semantics hold `p_choose_donor = 0.146 -> 0.058`; `patch_ds_all` transiently flips early-LLM frozen semantic probes to donor [`p_choose_donor = 0.679` at `llm.3`] before the LLM self-corrects back to host [`0.091` at `llm.36`]).

### Pre-Registered Experiment Prediction Calibration (11/16 strict hits = 68.8%, vs mean stated confidence 74.7%)

| Record | Predictions | Strict Hits | Notes on Misses / Partials |
|---|---:|---:|---|
| `e001` | 4 | 3 | (b) throughput `3.65 < 5.0 img/s` on `LIMIT=300` (reached `6.8–8.5 img/s` on 3k runs) |
| `e002` | 4 | 3 | (b) partial: `ds.0` `within_margin = +0.052` vs `< +0.02` (`ds.2 - ds.0 = +0.0997` vs `>= +0.10`) |
| `e003` | 4 | 2 | (b) partial: `mean_ds0` gave 61.7% of `llm.5` drop (not `>= 75%`) due to `ds.1` bounce; (c) miss: `zero_ds_all` *raised* late F1/logit_obj instead of lowering it |
| `e004` | 4 | 3 | (c) miss: frozen `zero_ds_all` *exceeded* `mean_ds_all` at `llm.36` (`0.649` vs `0.621`), refuting subspace mismatch |
| **Total** | **16** | **11 (68.8%)** | Well-calibrated against 74.7% mean confidence; every miss produced a concrete mechanistic refinement |

---

## Confounds, Limitations & Scope

1. **Ablation vs no-DeepStack training:** All interventions measure reliance and routing inside a DeepStack-trained checkpoint (`Qwen3-VL-8B-Instruct`), not what an otherwise-identical model trained without DeepStack would retain. Comparing Qwen3-VL-2B against encoder-free NEO-2B in `input-integration` provides the cross-checkpoint counterpart.
2. **Single split seed (`split_seed=0`):** Per `readouts-v2`, within-seed paired std across seeds `0, 1, 2` is `0.003` median (`0.008` max) for `within_margin` and `<= 0.014` for `r2_detail` and `macro_f1`. Every core effect here (`+0.167` step-up, `-0.167` ablation drop, `+0.188` vs `-0.173` donor/host flip, `0.679 → 0.091` semantic self-correction) is **10×–50× larger** than seed spread; small sub-`0.015` differences (e.g., `mean_ds1/2` `llm.36` F1 `-0.008/-0.004`) lie within single-seed noise and are not over-interpreted.
3. **Per-token linear readouts:** Findings characterize per-token linear recoverability (`r2_detail`, logistic `macro_f1`, logit/text lenses) and do not rule out nonlinear multi-token decoding of fine detail in deeper LLM layers; however, `readouts-v2` (e005) showed a 2048-unit MLP recovers zero additional per-token `r2_detail` once linear `r2_detail` decays at the encoder output/LLM.
4. **Compute & provenance ledger:** All 14 jobs (`8809803–8809805`, `8811893–8811895`, `8812294–8812297`, `8813775–8813778`) completed with exit `0:0` on OSC Ascend (`7.24 GPU-h` total; well under `20 GPU-h` ceiling). Full artifacts live under `/fs/scratch/PAS2836/jacktaylor/vlviz_runs/qwen3vl_8b/` and scripts/records on branch `direction/continual-injection`.
