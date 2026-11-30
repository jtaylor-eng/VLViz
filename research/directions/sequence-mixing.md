---
slug: sequence-mixing
title: Does causal image attention induce a flip-invariant raster-position gradient
  in recoverability that disappears under bidirectional image attention?
project: vlviz
type: direction
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 15
spent_gpu_hours: 9.56
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- 8811207
- 8811208
- 8811209
- 8812068
- 8812069
- 8812070
- 8812071
- 8812877
- 8812878
- 8812879
- 8812880
- 8814367
- 8814368
- 8814369
- 8814370
- 8815017
- 8815016
- 8815018
- 8815287
- 8815288
last_wake: 2026-11-30 06:30:00
next_id: 8
backend: null
model: null
effort: null
---
# Does causal image attention induce a flip-invariant raster-position gradient in recoverability that disappears under bidirectional image attention?

Read first: `AGENTS.md` (Frozen protocol v2, adapter contract, standalone `slurm/textlens.sh` and `slurm/protocol_v2.sh`, OSC rules), `context/writeups/experiment_plan.tex` (§4.7 Sequence Mixing), `src/vlviz/data/transforms.py` (`VIEWS` / `MASK_VIEWS`: `none`, `hflip`, `rot180`), and `research/experiments/readouts-v2/REPORT.md` (Axis 1 baselines).

## Goal
Test whether attention masking over visual tokens (causal vs bidirectional) creates a **content-independent raster-position gradient** in semantic, dense, and verbalizable recoverability using the flip/rotation control (`--views none,hflip,rot180`). Compare:
1. **Causal image attention:** `Chameleon-7B` (plus our already-built `LLaVA-1.5-7B` or `Prismatic CLIP-224px` as a causal continuous-token control, which costs ~0.5 GPU-h and separates causal attention from Chameleon's discrete VQ tokens!).
2. **Bidirectional image attention:** `NEO-2B` (bidirectional within the image).

Settled when `research/experiments/sequence-mixing/REPORT.md` reports per-raster-row / per-token-index slopes controlled for content via `none` vs `hflip` vs `rot180` (testing whether the same object scores higher when placed at a late raster position than at an early one), with PNG heatmaps & slope curves and every prediction scored.

## Theory
From `experiment_plan.tex` §4.7: in COCO images, objects are not spatially uniform (sky at top, foreground/ground at bottom), so a raw top-to-bottom gradient on `view=none` conflates image prior with attention causality. Evaluating every test image alongside its `180°` rotation (`rot180`) and horizontal flip (`hflip`) places the *same* object instance at early vs late raster token indices.
- **Predictions:** (1) Under causal image attention (`Chameleon-7B` and the `LLaVA-1.5` causal continuous control), semantic accuracy and logit/text-lens hit increase monotonically with raster token index even after averaging `none` + `rot180` (cancelling top-vs-bottom image prior): bottom-half minus top-half raster gain `>= +0.03` in middle/late LLM layers. (2) Under bidirectional image attention (`NEO-2B`), the `none + rot180` average has zero systematic raster-position slope (`|bottom - top| < 0.015` across LLM layers). (3) `hflip` cancels left-right asymmetries without changing row order, serving as a negative control for row slope and a positive test for within-row causal slope (right > left under causal, flat under bidirectional).
- **Strongest counter-argument & confounds:** `Chameleon-7B` and `NEO-2B` differ in discrete vs continuous tokens, training data, and scale; the `rot180`/`hflip` control makes the position gradient a **within-model** measurement, and adding `LLaVA-1.5-7B` (or `Prismatic CLIP-224px`) provides a causal continuous-token reference to disentangle causality from VQ discretization. Verify that `Chameleon-7B` weights are downloadable (note: Meta Chameleon on HF may be gated; check access on the login node first and fall back to an open causal-image checkpoint or pause if gated).

## Hypothesis backlog
1. **e001 — Causal continuous reference (`LLaVA-1.5-7B`, zero adapter work) + HF availability check for `Chameleon-7B` & `NEO-2B`.** Run `slurm/protocol_v2.sh` (`split_seed=0`, `--views none,hflip,rot180`, reusing or training a `captions_train2017` text lens) on `llava15` (~0.7 GPU-h) to immediately test the flip-control pipeline and measure the causal-continuous baseline slope. Simultaneously verify offline HF access to `Chameleon-7B` and `NEO-2B` on the login node. Prediction: `LLaVA-1.5` shows a statistically significant positive raster slope (`bottom - top >= +0.02` in `none + rot180` average) at `llm.16–llm.32` semantic accuracy and lens hit (70%).
2. **e002 — `NEO-2B` & `Chameleon-7B` adapters, checks & smokes.** Build `models/neo2b/` and `models/chameleon/` implementing `Adapter` (`encode_text`, `use_cache=False`, exact spatial `Stage.boxes`). Pass `vlviz check` (`OK`) on both and run `LIMIT=300` `slurm/textlens.sh` + `slurm/protocol_v2.sh --views none,hflip,rot180` smokes. Prediction: both pass `vlviz check` without core edits to `src/vlviz/` (65%).
3. **e003 — Full flip-controlled v2 runs (`Chameleon-7B`, `NEO-2B`, `split_seed=0`, `--views none,hflip,rot180`).** Train `captions_train2017` text lenses (`slurm/textlens.sh`) then run `slurm/protocol_v2.sh` with `--views none,hflip,rot180`. Analyze per-row and per-column slopes (plus per-image paired object-identity regression if needed via `probes.pt`) across `none`, `hflip`, and `rot180`. Prediction: `Chameleon-7B` exhibits positive raster slope (`>= +0.03` bottom minus top in `none + rot180` average) while `NEO-2B` is flat (`|bottom - top| < 0.015`) across LLM depth (75%).
4. **e004 — Multi-seed / bootstrap CIs & final report.** Compute paired bootstrap 95% CIs on raster slopes (or run `split_seed=1,2` if budget allows), generate 2D spatial heatmaps (`none` vs `rot180` vs average) and slope-vs-depth PNGs, and write `research/experiments/sequence-mixing/REPORT.md`.

## Constraints
- **May change:** `models/chameleon/**`, `models/neo2b/**`, `research/directions/sequence-mixing.md`, `research/experiments/sequence-mixing/**`.
- **May not change:** `src/vlviz/**`, root `pyproject.toml`, `AGENTS.md`, `models/{llava15,prismatic}/**`.
- **Fixed protocol:** Frozen protocol v2 (`AGENTS.md`) + `--views none,hflip,rot180` at test time (probes are always trained on `view=none`); test never used for selection; never mutate an OSC checkout with active jobs.
- **Per-job ceiling:** 2 GPU-h, 2 h walltime on `nextgen`; `debug-nextgen` for jobs `< 1 h`.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-11-29  created dormant from finalized v2 main (4271a3b)
2026-11-29 17:27  resumed: by user
2026-11-29 18:47  e001 submitted 8811207,8811208,8811209 (llava15 textlens + smoke + v2 flip-control)
2026-11-29 21:13  e001 done sem_bt_llm100=+0.0359 sem_rl_llm100=+0.0171 (1.36 GPU-h) | e002 submitted 8812068,8812069,8812070,8812071 (neo2b + chameleon check & textlens smoke)
2026-11-29 22:51  e002 failed neo2b transformers 5.24.1 ROPE KeyError (chameleon check OK + textlens smoke KL 8.869->0.959, 0.12 GPU-h) | e003 submitted 8812877,8812878,8812879,8812880 (neo2b transformers<5 fix + check/textlens/pv2 smokes + chameleon pv2 smoke)
2026-11-30 01:50  e003 done neo2b check OK + smoke sem_bt_shift=+0.0021 vs chameleon smoke sem_bt_peak=+0.0858 (0.49 GPU-h) | e004+e005 submitted 8814367,8814368,8814369,8814370 (neo2b + chameleon full textlens & protocol_v2 --views none,hflip,rot180)
2026-11-30 03:23  e004 done neo2b sem_bt_llm100=+0.0063 sem_bt_shift=+0.0065 lens_text_bt_llm100=-0.0240 (1.00 GPU-h) + e005 textlens 8814369 done KL 8.887->0.464 (0.40 GPU-h, 8814370 running) | e006 submitted 8815016,8815017,8815018 (neo2b + llava15 split_seed=1,2)
2026-11-30 04:27  e005 done chameleon sem_bt_peak=+0.1421@llm.8 sem_bt_llm50=+0.0910 dense_bt_llm50=+0.0241 (1.55 GPU-h) + e006 llava_s1 8815017 done sem_bt_llm100=+0.0420 (0.71 GPU-h, 8815016/8815018 running) | e007 submitted 8815287,8815288 (chameleon split_seed=1,2)
2026-11-30 04:50  e006 done 3-seed neo2b sem_bt_llm100=+0.0048±0.0026 Delta=+0.0045±0.0021 vs llava15 sem_bt_llm100=+0.0354±0.0069 Delta=+0.0231±0.0014 (2.51 GPU-h total; waiting on e007 8815287,8815288)
2026-11-30 06:30  e007 done 3-seed chameleon sem_bt_peak=+0.1367±0.0174@llm.8 sem_bt_llm50=+0.0863±0.0108 dense_edg_rl=-0.1239±0.0092 (2.52 GPU-h) | paused: settled (3-model x 3-seed complete, REPORT.md & final PNGs written, 9.56/15.0 GPU-h)
