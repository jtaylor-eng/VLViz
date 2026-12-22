---
slug: behavioral-validation
title: Do VLViz internal perceptual readouts causally predict downstream OCR and VQA
  performance under same-weights interventions?
project: vlviz
type: direction
cluster: pitzer
status: paused
wake: on_jobs
budget_gpu_hours: 14
spent_gpu_hours: 6.82
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- 58545182
- 58545183
- 58545184
- 58546295
- 58546296
- 58546297
- 58546566
- 58546564
- 58546563
- 58546565
- 58547069
- 58548523
- 58548522
last_wake: 2026-12-22 18:35:00
next_id: 9
backend: null
model: null
effort: null
---
# Do VLViz internal perceptual readouts causally predict downstream OCR and VQA performance under same-weights interventions?

Read first: `AGENTS.md`, `research/experiments/continual-injection/REPORT.md` (Qwen3-VL-8B DeepStack), `research/experiments/token-compression/REPORT.md` (InternVL3.5-8B-Flash compression), and `research/experiments/input-integration/REPORT.md` (Mono-InternVL-2B expert-swap).

## Goal
Establish a rigorous **causal-behavioral link** showing when VLViz's internal perceptual readouts (`R²_detail`, `within_margin / macro-F1`, and vocabulary accessibility via logit/text lens) predict—or dissociate from—real downstream model outputs. To eliminate cross-model training-data confounds completely, run **three exact same-weights causal interventions** using existing VLViz adapter hooks across two complementary downstream benchmarks:
1. **OCRBench** (`echo840/OCRBench`, 1,000 fine-grained reading/OCR items — tests whether dense pixel recoverability drives real fine-grained reading).
2. **Area-Stratified COCO Test VQA** (deterministic held-out COCO `val2017` test split, `split_seed=0`: 500 **coarse/large-object** presence/naming QA items [mask area $\ge 10\%$] + 500 **small/thin-object** presence/naming QA items [mask area $0.5\%\text{--}2.5\%$], balanced yes/no + open object-naming prompts — zero benchmark leakage and exact 1-to-1 alignment with VLViz's COCO test split!).

Evaluate three models under their exact existing intervention hooks:
- **Test 1 (`Qwen/Qwen3-VL-8B-Instruct` — DeepStack transient dense spike):** `base`, `mean_ds0`, `mean_ds1`, `mean_ds2`, `mean_all`. Directly tests whether DeepStack's *transient* early pixel-detail spike (`llm.1`–`llm.9`, largely from `ds.0`, which decays back toward the modular floor by `llm.18+`) is actually consumed for OCR and small-object recognition!
- **Test 2 (`OpenGVLab/InternVL3_5-8B-Flash` — Adaptive vs. uniform token compression):** `force_256`, `force_64`, `router`. Directly tests whether uniform 4× compression degrades OCR and small-object VQA while native `router` recovers accuracy at 38.7% fewer tokens (matching VLViz's thin-object F1 and early dense predictions).
- **Test 3 (`OpenGVLab/Mono-InternVL-2B` — Late visual-expert FFN swap):** `base`, `text_ffn_from_8`, `text_ffn_from_12`, `text_ffn_from_16`. Directly tests our sharpest readout dissociation: swapping at `L=16` **increases** linear semantic probe F1 (`0.359 -> 0.482`) while **collapsing** vocabulary accessibility (`0.098 -> 0.004`). Does actual generated VQA/naming accuracy follow *vocabulary accessibility* (drops) or *linear semantic separability* (rises)?

Settled when `research/experiments/behavioral-validation/REPORT.md` reports exact scores with paired McNemar / bootstrap 95% CIs across all three intervention sweeps, correlation plots linking internal VLViz readout deltas ($\Delta R^2_{\text{detail}}, \Delta\text{F1}, \Delta\text{lens}$) to behavioral deltas ($\Delta\text{OCR}, \Delta\text{VQA}$), and scored pre-registered predictions.

## Theory
Linear probe recoverability does not automatically imply computational use. Three concrete questions motivate this causal-behavioral suite:
1. **Are transient early representations used?** In Axis 3, `Qwen3-VL-8B`'s DeepStack lifts `llm.1` $R^2_{\text{detail}}$ $5\times$ (`0.044 -> 0.211`), yet by `llm.18+` it decays toward standard modular models. Either (H1a) early LLM attention layers extract fine visual facts (text characters, thin edges) from `ds.0` before discarding pixel detail, so `mean_ds0` hurts OCRBench/small-object VQA sharply; or (H1b) the LLM ignores `ds.0` pixel detail and `mean_ds0` barely affects OCRBench.
2. **Does thin-object probe loss predict real OCR/small-object failure?** In Axis 4, `force_64` drops thin-class macro-F1 (`-0.182`) and early dense detail while native `router` recovers `87%` of thin-class F1 at 38.7% fewer tokens.
3. **Does generation depend on vocabulary alignment rather than linear semantic separability?** In Axis 2, `Mono` `text_ffn_from_16` raises linear semantic F1 (`+0.123`) while crushing text-lens hit (`-0.094`). If downstream VQA/naming *drops* under `text_ffn_from_16`, it proves late visual experts perform an essential rotation into output-usable coordinates—directly supporting our convergence thesis.

## Hypothesis backlog
1. **e001 — Dataset prefetch, deterministic COCO VQA builder, & 50-item generation smoke + `fp16` parity check.**
   - On the login node, prefetch `echo840/OCRBench` (1,000 items, standard official evaluation matcher) to `/fs/scratch/PAS2836/jacktaylor/vlviz_data/benchmarks/ocrbench/`.
   - Build deterministic `build_coco_vqa.py` over held-out COCO `val2017` test split (`split_seed=0`): 500 coarse/large-object items + 500 small/thin-object items (50/50 positive/negative balanced binary presence + open-ended naming, seed-locked JSON committed to the direction folder).
   - Verify exact greedy generation (`do_sample=False`, `max_new_tokens=32`) with existing intervention hooks active during `model.generate(...)` on 50 OCRBench + 50 COCO VQA items for all 3 models (confirm hooks fire cleanly during prefill + decode without breaking KV cache, confirm zero NaNs in Pitzer `fp16` for 8B models, and measure items/s + peak VRAM). Note: `Mono-InternVL-2B` (`~10 GB`) can be smoked/run directly on desktop `gpu-run` in `bf16`!
   - Prediction: All 3 models generate valid, finite answers with hooks active, zero NaNs in `fp16`, and baseline OCRBench accuracy is `>= 65%` for `Qwen3-VL-8B` and `InternVL3.5-8B-Flash` (**85%**).
2. **e002 — Test 1: `Qwen3-VL-8B-Instruct` DeepStack causal behavioral sweep (Pitzer V100-32GB `fp16`, 5 conditions: `base, mean_ds0, mean_ds1, mean_ds2, mean_all`).**
   - Load train-split `ds_means.pt` saved by `continual-injection` (or recompute in `fp16` if needed so dtype matches exactly!). Evaluate all 5 conditions on full OCRBench (1,000 items) + COCO VQA (1,000 items).
   - Predictions:
     - (a) `mean_ds0` reduces OCRBench accuracy by `>= 5` percentage points (pp) and small-object COCO VQA by `>= 4` pp relative to `base`, while changing coarse-object COCO VQA by `<= 3` pp (proving transient early pixel detail is computationally consumed) (**75%**).
     - (b) `mean_ds0` causes a strictly larger OCRBench drop than `mean_ds2` (`|Δ_ds0| > |Δ_ds2|` by `>= 2` pp), matching VLViz's `ds.0` (pixel) vs. `ds.2` (semantic) division of labor (**70%**).
     - (c) `mean_all` causes a larger OCRBench drop than any single injection alone, while coarse-object VQA stays within `5` pp of `base` (**80%**).
3. **e003 — Test 2: `InternVL3.5-8B-Flash` compression causal behavioral sweep (Pitzer V100-32GB `fp16`, 3 conditions: `force_256, force_64, router`).**
   - Evaluate all 3 routing conditions on the exact same OCRBench (1,000) + COCO VQA (1,000) benchmarks, logging per-item tile compression fractions under `router`.
   - Predictions:
     - (a) Uniform `force_64` drops OCRBench by `>= 6` pp and small-object COCO VQA by `>= 4` pp vs. `force_256`, while coarse-object VQA drops `<= 2` pp (**80%**).
     - (b) Native `router` recovers `>= 75%` of the `force_64` OCRBench and small-object VQA loss while saving `>= 30%` of visual tokens (**75%**).
4. **e004 — Test 3: `Mono-InternVL-2B` expert-swap causal behavioral sweep (Desktop `gpu-run` `bf16` or Pitzer 16/32 GB V100, 4 conditions: `base, text_ffn_from_8, text_ffn_from_12, text_ffn_from_16`).**
   - Evaluate all 4 expert-swap depths on COCO VQA (coarse + small + open object naming) and OCRBench (subset or full 1k).
   - Predictions:
     - (a) `text_ffn_from_8` collapses VQA/naming accuracy (`>= 20` pp drop, matching collapsed semantics) (**90%**).
     - (b) `text_ffn_from_16` **degrades** generated COCO naming/VQA accuracy by `>= 5` pp relative to `base` *despite* raising linear semantic probe F1 (`0.359 -> 0.482`), proving downstream generation tracks vocabulary accessibility rather than raw linear semantic separability (**75%**).
5. **e005 — Cross-intervention correlation analysis, publication figures, and `REPORT.md` (CPU, 0 GPU-h).**
   - Pair every intervention's behavioral deltas ($\Delta\text{OCR}, \Delta\text{small-VQA}, \Delta\text{coarse-VQA}$) against its VLViz internal readout deltas ($\Delta R^2_{\text{detail}}, \Delta\text{F1}, \Delta\text{margin}, \Delta\text{lens}$) with paired bootstrap 95% CIs and McNemar tests; write `research/experiments/behavioral-validation/REPORT.md`.

## Constraints
- **May change:** `research/directions/behavioral-validation.md`, `research/experiments/behavioral-validation/**`.
- **May not change:** `src/vlviz/**`, `models/**`, root `pyproject.toml`, `AGENTS.md`, other direction dirs (keep all evaluation/generation harnesses and hook wrappers self-contained under `research/experiments/behavioral-validation/`).
- **Cluster & hardware (Pitzer V100 + Desktop `gpu-run`):**
  - Target `cluster: pitzer` for 8B models (`Qwen3-VL-8B`, `InternVL3.5-8B-Flash`) — **MUST request 32 GB V100 nodes** and pass `--arg dtype=float16`, verified by e001 smoke (zero NaNs, valid text outputs).
  - For `Mono-InternVL-2B` (`~10 GB` VRAM), prefer local desktop `gpu-run` (RTX 4070 Ti Super 16 GB, native `bf16`, outside 19:00–01:00) or Pitzer 16/32 GB V100.
  - Prefetch OCRBench on the login node to `/fs/scratch/PAS2836/jacktaylor/vlviz_data/benchmarks/`; compute jobs must run offline (`HF_HUB_OFFLINE=1`).
  - SSH remote `git@github.com:jtaylor-eng/VLViz.git`.
- **Per-experiment ceiling:** `<= 3.0 GPU-h`, `<= 3 h` walltime per Pitzer job; total direction hard cap `14.0 GPU-h`.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-12-22  created dormant targeting Pitzer V100-32GB + desktop 2B (ICML P0.3: same-weights causal behavioral validation on OCRBench + area-stratified COCO VQA)
2026-12-22 13:50  e001 submitted 58545182,58545183,58545184 (3x Pitzer gpudebug-exp V100-32GB fp16 50-item OCRBench + COCO VQA smokes)
2026-12-22 14:40  e001 failed (torch 2.15+cu132 lacks sm_70); installed torch 2.7.1+cu126 in 3 Pitzer venvs; e002 submitted 58546295,58546296,58546297
2026-12-22 15:07  e002 done (Qwen3-VL & InternVL3.5 fp16 0 NaNs 0.78/0.82; Mono base fp16 overflow 50/50 NaNs, ffn16 0 NaNs 0.74 COCO); submitted e003 (58546563,58546564), e004 (58546565), e005 fp32 smoke (58546566)
2026-12-22 15:36  e005 done (Mono fp32 smoke 0 NaNs: base 0.76 OCR / 0.82 COCO vs ffn16 0.34 OCR / 0.74 COCO, open_name 0.526->0.316); e006 submitted 58547069 (Mono fp32 full 4-cond 1k+1k)
2026-12-22 16:22  e003 part b (58546564) done (0.96 GPU-h, 0 NaNs: mean_ds2 0.829 OCR / 0.862 COCO, mean_all 0.818 OCR / 0.861 COCO; Digit String 0.72->0.54); awaiting 58546563, 58546565, 58547069
2026-12-22 16:45  e003 done (2.36 GPU-h, 0 NaNs: base 0.831 vs ds0/1/2 0.829/0.827/0.829 vs all 0.818 OCR, TextRec+HMER -5.0pp p=8.2e-4, Digit String -20pp, COCO 0.863->0.861); e004 done (1.44 GPU-h, 0 NaNs: f256 0.821 vs f64 0.759 -6.2pp p=5.8e-11 vs router 0.812 85.5% rec, COCO 0.856/0.844/0.851 -39.4% tok); awaiting 58547069 (e006)
2026-12-22 17:20  e006 done (1.13 GPU-h, 0 NaNs, 5/5 hits: Mono base 0.705 vs L16 0.339 [-36.6pp p=4.8e-89] vs L12 0.029 vs L8 0.009 OCR; COCO 0.808->0.742->0.443->0.338; L16 binary -0.33pp p=0.50 vs open_name -16.0pp p=2.1e-11 despite llm.24 F1 +0.123); submitted e007 (58548522,58548523: Qwen3-VL untruncated Doc-VQA max_new_tokens=256)
2026-12-22 18:05  e007 part b (58548523) done (0.68 GPU-h, 0 NaNs, 100% e003 non-trunc parity: mean_ds2 0.935 Doc-VQA [trunc 10] / 0.883 spliced 1k, mean_all 0.920 Doc-VQA [trunc 20] / 0.865 spliced 1k vs prelim base 0.920 / 0.884, -1.90pp p=0.0145); awaiting 58548522 (e007 part a)
2026-12-22 18:35  e007 done (1.67 GPU-h, 0 NaNs, 149/149 parity: base/ds0/ds1/ds2/all Doc-VQA 0.920/0.920/0.925/0.935/0.920, spliced 1k 0.884/0.884/0.884/0.883/0.865 [-1.90pp p=0.0145]); e008 done (CPU 0.0 GPU-h: cross-intervention correlations lens_tobj r=+0.976/+0.996 vs final_F1 r=-0.204, 4 figures, REPORT.md); paused: backlog complete and direction settled (6.82/14.0 GPU-h)
