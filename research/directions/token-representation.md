---
slug: token-representation
title: Do discrete VQ image tokens retain more dense detail and less early semantic/verbalizable
  signal than continuous SigLIP features inside Janus-Pro-7B?
project: vlviz
type: direction
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 15
spent_gpu_hours: 4.39
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- 8811460
- 8811461
- 8811462
- 8811463
- 8812111
- 8812112
- 8812113
- 8812114
- 8813998
- 8813999
- 8814000
- 8814001
- 8814940
- 8814941
last_wake: 2026-11-30 04:17:00
next_id: 6
backend: null
model: null
effort: null
---
# Do discrete VQ image tokens retain more dense detail and less early semantic/verbalizable signal than continuous SigLIP features inside Janus-Pro-7B?

Read first: `AGENTS.md` (Frozen protocol v2, adapter contract, standalone `slurm/textlens.sh` and `slurm/protocol_v2.sh`, OSC rules), `context/writeups/experiment_plan.tex` (§4.5 Token Representation), and `research/experiments/readouts-v2/REPORT.md` (Axis 1 baselines).

## Goal
Probe `Janus-Pro-7B` on the same COCO val2017 images fed into its single LLM backbone along its two native visual input routes:
1. **Continuous understanding route:** SigLIP-L continuous visual features via the understanding projector.
2. **Discrete generation-context route:** LlamaGen VQ discrete codebook tokens via the generation embedding layer (in-distribution as generation context).

Settled when `research/experiments/token-representation/REPORT.md` compares semantic (`macro_f1`, `within_acc - within_major`), dense (`r2_mean`, `r2_detail` — including visual reconstructions via `vlviz recon`!), and verbalizability (`lens_logit`, `lens_text`) across depth for both routes (with 3 split seeds if budget allows) and scores every prediction.

## Theory
From `experiment_plan.tex` §4.5: Janus-Pro-7B cleanly decouples visual encoding into a continuous SigLIP path and a discrete reconstruction-trained VQ path feeding the *same* LLM backbone. In Axis 1, SigLIP-224px entered the LLM with `r2_mean = 0.924` and `r2_detail = 0.012` at `llm.0`. Because LlamaGen VQ tokens are trained for pixel reconstruction, they should preserve substantially more within-cell detail at `llm.0` while starting much lower on local semantics and verbalizability.
- **Predictions:** (1) At `llm.0`, the VQ route has higher `r2_detail` (`>= 0.15` vs `<= 0.04` for SigLIP) and lower semantic local margin (`<= 0.02` vs `>= +0.10` for SigLIP). (2) Across LLM depth, the VQ route loses dense detail while closing part of the semantic gap (`llm.final` margin rises `>= +0.05` over `llm.0`), whereas the SigLIP route starts high on semantics and stays flat. (3) The VQ route verbalizes later and worse under both logit and text-trained lenses (peak top-5 hit at least `0.05` lower than SigLIP).
- **Strongest counter-argument & confounds:** The two routes vary *both* encoder prior (semantic SigLIP vs reconstruction VQ) and discreteness, and the VQ route was trained only as generation context rather than for image-to-text understanding — so poor late-LLM semantic/verbalizability on VQ may reflect task conditioning rather than quantization loss. Check whether VQ codebook index alone (layer 0) already bounds `r2_detail`, and compare grid sizes (24×24 = 576 tokens on both paths? Verify exact grid sizes in Janus-Pro-7B config!).

## Hypothesis backlog
1. **e001 — Janus-Pro-7B dual-route adapter, checks & smoke.** Prefetch `deepseek-ai/Janus-Pro-7B` on the login node. Build `models/janus_pro/` implementing `Adapter` with `--arg route=siglip|vq` (both sharing the same LLM, `encode_text`, `use_cache=False`; SigLIP route exposes `vit.*` + `llm.*`, VQ route exposes `llm.*` — plus optional pre-embed `vq.0` if meaningful). Pass `vlviz check` (`OK`) on both routes and run `LIMIT=300` `slurm/textlens.sh` + `slurm/protocol_v2.sh` smoke. Prediction: both routes pass `vlviz check` without core edits and share the exact same 24×24 (576-token) spatial grid (75%).
2. **e002 — Full v2 protocol on both routes (`split_seed=0`).** Train one shared `captions_train2017` text lens (`slurm/textlens.sh`, since the LLM weights are identical!). Run `slurm/protocol_v2.sh` (`split_seed=0`, `--site-preset 14`) on both `route=siglip` and `route=vq`. Also run `vlviz recon` on 2 sample images for both routes to visually inspect whether VQ preserves fine edges into LLM layers. Prediction: VQ `llm.0` `r2_detail >= 0.15` vs SigLIP `<= 0.04` (75%); VQ `llm.0` semantic margin `< 0.02` vs SigLIP `>= +0.10` (80%); VQ logit-lens peak at least `0.05` below SigLIP (75%).
3. **e003 — Multi-seed confirmation (`split_seed=1,2`) + detail-MLP control on VQ `llm.0`/`llm.16`.** Run seeds 1 & 2 on both routes (`~2.5 GPU-h`), and if VQ `r2_detail` drops sharply inside the LLM, run `research/experiments/readouts-v2/detail_mlp_check.py` on VQ `llm.0`/`llm.16` to check whether VQ detail becomes nonlinearly encoded rather than erased. Prediction: across-seed std of semantic margin `<= 0.012` on both routes (75%).
4. **e004 — Mechanistic controls (`vq_decomp` + symmetric SigLIP `detail_mlp`).** Decompose VQ's `llm.0 -> llm.8` rebound into exact 16,384-code lookup `E[Y | c_i]`, LLM `self_only` attention (zero cross-token image mixing), full causal LLM, and native LlamaGen `vq.decode`; run symmetric `detail_mlp_check` on `route=siglip` (`vit.12, vit.24, llm.0, 8, 30`).
5. **e005 — Figures & final report.** Generate final paired depth curves, mechanistic decomposition plot, `vlviz recon` side-by-side comparisons, and write `research/experiments/token-representation/REPORT.md`.

## Constraints
- **May change:** `models/janus_pro/**`, `research/directions/token-representation.md`, `research/experiments/token-representation/**`.
- **May not change:** `src/vlviz/**`, root `pyproject.toml`, `AGENTS.md`, other model dirs.
- **Fixed protocol:** Frozen protocol v2 (`AGENTS.md`); one shared `captions_train2017` text lens; pin `--patch` if the two routes have different token grids; never mutate an OSC checkout with active jobs.
- **Per-job ceiling:** 2 GPU-h, 2 h walltime on `nextgen`; `debug-nextgen` for jobs `< 1 h`.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-11-29  created dormant from finalized v2 main (4271a3b)
2026-11-29 17:27  resumed: by user
2026-11-29 19:24  e001 submitted 8811460,8811461,8811462,8811463
2026-11-29 21:25  e001 done (3/3 hit, 0.20 GPU-h, vq llm.8 r2_detail=0.420) | e002 submitted 8812111,8812112,8812113,8812114
2026-11-30 00:57  e002 done (6/6 hit, 1.68 GPU-h, vq llm.8 r2_detail=0.424 vs siglip 0.015, vq llm.15 margin=+0.089 vs siglip +0.143) | e003 submitted 8813998,8813999,8814000,8814001
2026-11-30 03:10  e003 done (3/6 hit, 2.15 GPU-h, 3-seed std<=0.0135, vq detail_mlp llm.0=0.175 -> llm.8=0.488 -> llm.30=0.478) | e004 submitted 8814940,8814941
2026-11-30 04:17  e004 done (1/5 hit, 0.36 GPU-h, vq_decode=0.499, lookup=0.165, self_only llm.8=0.176 -> 98.9% causal attn, siglip mlp llm.8=0.015) | e005 done (REPORT.md) | paused: direction settled, backlog complete (4.39/15 GPU-h)
