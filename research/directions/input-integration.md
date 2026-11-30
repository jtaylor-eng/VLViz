---
slug: input-integration
title: Does removing the separate vision encoder move where semantic, dense, and verbalizable
  information emerge along total depth?
project: vlviz
type: direction
cluster: ascend
status: done
wake: on_jobs
budget_gpu_hours: 25
spent_gpu_hours: 9.28
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- '8810056'
- '8810057'
- '8810090'
- '8810222'
- '8810427'
- '8810428'
- '8810429'
- '8810430'
- '8811943'
- '8811944'
- '8811945'
- '8811946'
- '8812452'
- '8812453'
- '8812454'
- '8812455'
- '8814101'
- '8814102'
- '8814117'
- '8814118'
- '8814119'
- '8814120'
- '8814799'
- '8814800'
- '8814801'
- '8814802'
- '8815201'
- '8815202'
- '8815203'
- '8815204'
last_wake: '2026-11-30T06:00:00'
next_id: 7
backend: null
model: null
effort: null
---
# Does removing the separate vision encoder move where semantic, dense, and verbalizable information emerge along total depth?

Read first: `AGENTS.md` (Frozen protocol v2, adapter contract, standalone `slurm/textlens.sh` and `slurm/protocol_v2.sh`, OSC rules), `context/writeups/experiment_plan.tex` (§4.2 Input Integration), and `research/experiments/readouts-v2/REPORT.md` (Axis 1 v2 baseline levels and paired seed spread).

## Goal
Measure the three frozen v2 readouts (semantic `macro_f1` & `within_acc - within_major`, dense `r2_mean` & `r2_detail`, logit & text-trained lens top-5 hit) along normalized total depth on two modular-vs-encoder-free lineages:
1. **Primary pair:** `Mini-InternVL-Chat-2B-V1-5` (modular 24-layer InternViT-300M + InternLM2-Chat-1.8B) vs `Mono-InternVL-2B` (encoder-free patch embedding + visual-expert FFNs inside InternLM2-Chat-1.8B), plus the same-weights **expert-swap sweep** in Mono-InternVL (routing image tokens through text FFNs from layer $L$ onward).
2. **Replication pair:** `Qwen3-VL-2B` (modular) vs `NEO-2B` (encoder-free, shared Qwen3 initialization).

Settled when `research/experiments/input-integration/REPORT.md` has test-split v2 tables and depth-curve PNGs (both LLM-depth and total-depth axes), expert-swap sweep curves, and every prediction scored.

## Theory
From `experiment_plan.tex` §4.2 and Axis 1 (`readouts-v2`): in modular VLMs (Prismatic, LLaVA-1.5), semantic local margin reaches its plateau by 75% ViT depth (`+0.10` to `+0.14`) and `r2_detail` drops from `0.81–0.99` at `vit.0` to `<= 0.04` before `llm.0`. Removing the separate encoder tests whether the perceptual-to-language transition shifts in total depth or simply moves into early LLM layers.
- **Predictions:** (1) Modular models enter `llm.0` with local semantic margin `>= +0.08` and `r2_detail <= 0.05`, whereas encoder-free models start at `llm.0` near chance/negative margin (`< 0.00`) and high `r2_detail` (`>= 0.50`), reaching semantic parity within the first third of LLM depth. (2) Verbalizability onset (logit/text lens top-5 hit `>= 0.05`) lands at a similar normalized total depth in both. (3) Encoder-free models keep `r2_detail > 0.05` deeper into the LLM. (4) In Mono-InternVL's expert-swap sweep, switching image tokens to text FFNs after the perceptual-to-language transition depth causes minimal degradation (`< 0.02` margin loss) while switching before it collapses readouts.
- **Strongest counter-argument & confounds:** Mono-InternVL uses visual-expert FFNs (modality-specific weights), so it varies weight-sharing alongside encoder removal; EViP training schedule/data differ from InternVL-1.5; Mono-InternVL trails on high-res OCR, which may show up as lower dense R². Dynamic tiling changes token count across images — pin `--patch` explicitly if tile grids differ sharply across models, and always compare `r2_mean`/`r2_detail` next to each model's cell-mean oracle.

## Hypothesis backlog
1. **e001 — Primary pair adapters, checks & smokes (`Mini-InternVL-Chat-2B-V1-5`, `Mono-InternVL-2B`).** Prefetch HF weights on the login node (`HF_HOME`). Build isolated `models/mini_internvl/` and `models/mono_internvl/` projects implementing `Adapter` (including `encode_text`, `use_cache=False`, dynamic-tile `Stage.boxes` normalized to the original image, and `conditions` for Mono-InternVL's expert-swap from layer $L$). Pass `vlviz check` (`OK`) on both and run `LIMIT=300` `slurm/textlens.sh` + `slurm/protocol_v2.sh` smokes to measure img/s, peak GPU/host RAM, and walltime. Prediction: both pass `vlviz check` without core edits to `src/vlviz/` and run `>= 10 img/s` on A100 40 GB (65%).
2. **e002 — Full v2 protocol on primary pair (`split_seed=0`).** Run `slurm/textlens.sh` (`captions_train2017.json`, `--site-preset 14`) then `slurm/protocol_v2.sh` (`split_seed=0`, `--site-preset 14`) on `Mini-InternVL-Chat-2B-V1-5` and `Mono-InternVL-2B`. Verify captioning sanity on 4 images. Prediction: at `llm.0`, Mini-InternVL has margin `>= +0.08` and `r2_detail <= 0.05`, while Mono-InternVL has margin `< 0.00` and `r2_detail >= 0.50` (80%); Mono-InternVL closes within `0.03` margin by 35% LLM depth (60%).
3. **e003 — Mono-InternVL expert-swap sweep.** Using the baseline text lens (fixed readout) and `Adapter.conditions`, run v2 protocol (`split_seed=0`) routing image tokens through text FFNs from layer $L \in \{0, 4, 8, 12, 16, 20\}$ onward (skipping layers clearly past plateau if budget tight). Prediction: swapping at $L=0$ collapses `llm.final` semantic margin by `>= 0.08`, whereas swapping at $L \ge 12$ changes margin by `< 0.02` (65%).
4. **e004 — Replication pair (`NEO-2B` vs `Qwen3-VL-2B`).** Only if budget remains (`>= 6 GPU-h`) and HF weights are accessible offline. Build `models/neo2b/` and `models/qwen3vl/` (reusable by Axes 3/6/7), pass `vlviz check` + `LIMIT=300` smoke, then run full v2 (`split_seed=0`). Prediction: the `llm.0` semantic/dense separation and total-depth verbalizability alignment replicate with the same signs as the InternVL pair (70%).
5. **e005 — Multi-seed check & final report.** If budget allows (`>= 5 GPU-h`), run `split_seed=1,2` on the primary pair; generate depth-curve PNGs (total-depth and LLM-depth axes, plus expert-swap plot) and write `research/experiments/input-integration/REPORT.md`.

## Constraints
- **May change:** `models/mini_internvl/**`, `models/mono_internvl/**`, `models/neo2b/**`, `models/qwen3vl/**`, `research/directions/input-integration.md`, `research/experiments/input-integration/**`.
- **May not change:** `src/vlviz/**` (unless strictly needed, small, additive, behind a default, and unit-tested), root `pyproject.toml`, `AGENTS.md`, `models/{llava15,prismatic}/**`, `research/experiments/{encoder-prior,readouts-v2}/**`.
- **Fixed protocol:** Frozen protocol v2 (`AGENTS.md`): COCO val2017 3k/1k/1k, `--site-preset 14`, `--labels mask --background exclude`, `--semantic-solver logistic`, dense ridge with `r2_mean`/`r2_detail`, logit + `captions_train2017` text lens. Never select on test. Never mutate an OSC checkout while jobs referencing it are running (use detached `.sha/<sha>` worktrees if needed).
- **Per-job ceiling:** 2 GPU-h, 2 h walltime on `nextgen`; `debug-nextgen` for all jobs `< 1 h`.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-11-29  created dormant from finalized v2 main (4271a3b)
2026-11-29 17:27  resumed: by user
2026-11-29 18:29  e001 submitted 8810427,8810428,8810429,8810430 (checks 8810056,8810057 OK; sanity 8810090,8810222 4/4 captions OK)
2026-11-29 20:46  e001 done (smokes OK, mini 7.82/mono 2.26 img/s, 8.5/10.1 GB GPU, 0.55 GPU-h); e002 submitted 8811943,8811944,8811945,8811946
2026-11-29 22:29  e002 done (1.80 GPU-h, 4/6 pred HIT: llm.0 margin +0.122/-0.141 r2_d 0.033/0.899, lens_text>=0.05 at 68.8%/62.5% total depth); e003 submitted 8812452,8812453,8812454,8812455
2026-11-30 01:12  e003 done (1.59 GPU-h, 4/6 pred HIT: L=0/8 freeze r2_d 0.86/0.31 & collapse lens; L=12/16 prevent late semantic drop F1 0.450/0.482 vs 0.359 base while cutting lens_text 0.098->0.019/0.067); e004 submitted 8814117,8814118,8814119,8814120 (checks 8814101,8814102 OK)
2026-11-30 02:51  e004 done (0.41 GPU-h, 4/4 pred HIT, q3vl2b/neo2b smokes OK 8.94/4.75 img/s, 6.8/7.9 GB GPU); e005 submitted 8814799,8814800,8814801,8814802
2026-11-30 04:08  e005 done (1.58 GPU-h, 4/6 pred HIT: llm.0 margin +0.128/-0.118 r2_d 0.022/0.964, DeepStack llm.4 0.166, NEO final F1 0.619 vs Q3 0.664 & lens_logit 0.113 vs 0.110); e006 submitted 8815201,8815202,8815203,8815204
2026-11-30 05:25  e006 partial 3/4 done (8815201 mini 1.01h, 8815202 mono 0.68h, 8815203 q3vl2b 0.85h; 0 NaN; InternVL 3-seed paired Δmargin median std 0.0051, q3vl2b llm.4 r2_d 0.167±0.001); awaiting 8815204 (neo2b_s12)
2026-11-30 06:00  e006 done (8815204 neo2b_s12 0.82h, 3.36 GPU-h total, 5/6 pred HIT: Q3−NEO final Δmargin +0.002±0.007, ΔF1 +0.019±0.023, Δl_log -0.002±0.002, paired Δmargin med std 0.0049, max LLM r2_d std 0.0017, 100% seed-locked lens onset; 3-seed PNGs e006_*.png); REPORT.md written (24/32 pred HIT = 75.0%, 9.28/25 GPU-h); status done: backlog empty, settled condition met, 0 jobs in flight
