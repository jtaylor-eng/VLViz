---
slug: token-compression
title: Does InternVL3.5-Flash 4x token compression preserve semantic and verbalizable
  readouts while sacrificing dense recoverability?
project: vlviz
type: direction
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 15
spent_gpu_hours: 8.3
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- 8811404
- 8811405
- 8811406
- 8811407
- 8812096
- 8812097
- 8812098
- 8812099
- 8813020
- 8813021
- 8813022
- 8813023
- 8814524
- 8815153
- 8815154
- 8815155
- 8815156
- 8815520
last_wake: 2026-11-30 06:55:00
next_id: 7
backend: null
model: null
effort: null
---
# Does InternVL3.5-Flash 4x token compression preserve semantic and verbalizable readouts while sacrificing dense recoverability?

Read first: `AGENTS.md` (Frozen protocol v2, adapter contract, standalone `slurm/textlens.sh` and `slurm/protocol_v2.sh`, OSC rules), `context/writeups/experiment_plan.tex` (§4.4 Token Compression), and `research/experiments/readouts-v2/REPORT.md` (Axis 1 baselines).

## Goal
Evaluate `InternVL3.5-8B-Flash` at fixed input resolution under three routing conditions on the **exact same weights**: (1) every 448px tile forced to **256 tokens**, (2) every tile forced to **64 tokens**, and (3) the **Visual Resolution Router's own per-tile choice** (recording per-tile routing decisions so routed-64 vs forced-64 tiles can be compared directly). Settled when `research/experiments/token-compression/REPORT.md` compares all three v2 readouts across conditions (controlling for token-count/patch-size confounds) with PNGs and scored predictions.

## Theory
From `experiment_plan.tex` §4.4: perceptual tokens dominate VLM prefill compute, and InternVL3.5-8B-Flash distills a 64-token/tile path alongside its 256-token/tile path via a learned Visual Resolution Router.
- **Predictions:** (1) Forcing 64 tokens preserves late-LLM semantic local margin (`within_acc - within_major` drops `< 0.025`) and logit/text-lens token top-5 hit (`< 0.03` drop), while reducing dense recoverability (`r2_mean` drops `>= 0.08` at `llm.0–llm.16` even at matched target patch size). (2) Under the router's own choice, tiles the router sends to 64 lose less semantic/dense recoverability relative to their 256-token counterparts than tiles the router preferred to keep at 256 when forced to 64.
- **Strongest counter-argument & confounds:**
  1. **Patch-size & cell-mean-oracle confound:** 64 tokens/tile have 2× wider cells than 256 tokens/tile, so `cell-mean oracle R²` is *lower* at 64 tokens even for an oracle! Report both raw `r2_mean`/`r2_detail` (with `--patch` pinned consistently) AND `r2` normalized by each condition's cell-mean oracle (computed via a CPU baseline script like `readouts-v2/e001_baselines.py`).
  2. **Token-count confound in `obj_hit`:** `obj_hit` is an OR over an object's tokens ($1-(1-p)^{k}$), so 4× fewer tokens mechanically lower `obj_hit`. Compare **per-token** `topk_hit` and `within_acc - within_major` as primary metrics, and qualify `obj_hit` explicitly.
  3. Because InternVL3.5-Flash's 64-token path was distilled to match 256-token outputs, it measures trained compression rather than untrained pooling.

## Hypothesis backlog
1. **e001 — InternVL3.5-8B-Flash adapter, routing conditions & smoke.** Prefetch `OpenGVLab/InternVL3_5-8B-Flash` on the login node. Build `models/internvl35_flash/` implementing `Adapter` (`encode_text`, `use_cache=False`, dynamic-tile `Stage.boxes` accurately reflecting 16×16 vs 8×8 grids per tile, and `conditions`: `force_256`, `force_64`, `router`). Verify router decision logging on test images. Pass `vlviz check` (`OK`) on all 3 conditions and run `LIMIT=300` `slurm/textlens.sh` + `slurm/protocol_v2.sh` smoke. Prediction: all 3 conditions pass `vlviz check` cleanly and change activations (70%).
2. **e002 — CPU oracle baselines + full v2 protocol across 3 routing conditions (`split_seed=0`).** Compute exact test-split semantic majority oracles and cell-mean dense oracles under 256-token, 64-token, and router geometries (CPU). Train one `captions_train2017` text lens (`slurm/textlens.sh`, shared across all 3 conditions since weights are identical!). Run `slurm/protocol_v2.sh` (`split_seed=0`, explicit `--patch` pinned so target resolution is controlled) for `force_256`, `force_64`, and `router`. Prediction: `force_64` drops `llm.0` `r2_mean` by `>= 0.08` while keeping `llm.final` semantic margin within `0.025` and logit-lens peak within `0.03` of `force_256` (65%).
3. **e003 — Routed-64 vs forced-64 per-image / per-tile stratification (eval-only from saved `probes.pt`).** Stratify test tiles by the router's decision (`routed_64` vs `routed_256`) and compare the `force_256 -> force_64` drop on both subsets. Prediction: `routed_64` tiles suffer a smaller dense and semantic drop under 4× compression than `routed_256` tiles forced to 64 (70%).
4. **e004 — Optional multi-seed check (`split_seed=1,2` on `force_256` vs `force_64` if budget >= 4 GPU-h) & final report.** Generate depth-curve PNGs, router-stratification plots, and write `research/experiments/token-compression/REPORT.md`.

## Constraints
- **May change:** `models/internvl35_flash/**`, `research/directions/token-compression.md`, `research/experiments/token-compression/**`.
- **May not change:** `src/vlviz/**`, root `pyproject.toml`, `AGENTS.md`, other model dirs.
- **Fixed protocol:** Frozen protocol v2 (`AGENTS.md`); one shared `captions_train2017` text lens; test never used for selection; immutable per-SHA OSC checkout when jobs are in flight.
- **Per-job ceiling:** 2 GPU-h, 2 h walltime on `nextgen`; `debug-nextgen` for jobs `< 1 h`.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-11-29  created dormant from finalized v2 main (4271a3b)
2026-11-29 17:27  resumed: by user
2026-11-29 19:12  e001 submitted 8811404,8811405,8811406,8811407 (InternVL3.5-8B-Flash adapter check gate + LIMIT=300 textlens & protocol_v2 smokes)
2026-11-29 21:18  e001 failed (vlviz check 3/3 OK, Coco split_seed typo in e001_check.py) | e002 submitted 8812096,8812097,8812098,8812099
2026-11-29 23:03  e002 done (router llm.0 r2_mean 0.5742->0.4581, llm.36 margin 0.0540->0.0524, 51.8% tile comp) | e003 submitted 8813020,8813021,8813022,8813023
2026-11-30 02:03  e003 done (f256->f64 llm.0 r2_mean 0.5988->0.4716, norm_r2 0.6258->0.4925, llm.14 margin 0.1561->0.1511, tl_top5 0.2109->0.2250, 3.24 GPU-h) | e004 submitted 8814524
2026-11-30 03:57  e004 done (parity 8e-7, llm.0 r2m adv +0.0157, tile_mrg adv +0.017..+0.023 9/9 sites, llm.0 mlp1/mlp2 mismatch -0.062/-0.118 -> -0.004 at llm.14, thin-class F1 -0.182 vs rtr -0.023, 0.48 GPU-h) | e005 submitted 8815153,8815154,8815155,8815156
2026-11-30 05:50  e005 partial (f64_s1 8815154 & f64_s2 8815156 done: llm.0 r2m 0.4498/0.4581, norm_r2 0.4704/0.4794, llm.14 F1 0.6367/0.6225, tl_top5 0.2101/0.2078, 1.22 GPU-h; f256_s1 8815153 & f256_s2 8815155 running) | e006 submitted 8815520
2026-11-30 06:55  e005 done (3-seed paired f64-f256: llm.0 r2m -0.1329±0.0053, norm_r2 -0.1389±0.0054, llm.14 mrg -0.0055±0.0015, F1 -0.0520±0.0100, tl_top5 +0.0124±0.0015, llm.32 ll_top5 +0.0122±0.0005, 4/4 HIT, 3.54 GPU-h) | e006 done (llm.0 W_dense cos +0.0006 -> +0.8930, W_sem +0.0857 -> +0.7421, norm_ratio 4.10 -> 1.26, pure ctx spillover -0.001..-0.003 crop_r256 / +0.0000 crop_r64 acc, 0.32 GPU-h) | paused: direction settled, REPORT.md & figures complete (8.30/15.0 GPU-h, backlog empty)
