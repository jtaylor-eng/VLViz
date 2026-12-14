---
slug: output-objective
title: Does pixel-space generation training (HiDream-O1-Image-8B vs Qwen3-VL-8B) preserve
  dense recoverability deeper in the LLM at the expense of verbalizability?
project: vlviz
type: direction
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 15
spent_gpu_hours: 4.97
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- 8811155
- 8811156
- 8811157
- 8811158
- 8811976
- 8811977
- 8811978
- 8811979
- 8812562
- 8812563
- 8812564
- 8812565
last_wake: '2026-11-30T01:25:00'
next_id: 5
backend: null
model: null
effort: null
---
# Does pixel-space generation training (HiDream-O1-Image-8B vs Qwen3-VL-8B) preserve dense recoverability deeper in the LLM at the expense of verbalizability?

Read first: `AGENTS.md` (Frozen protocol v2, adapter contract, standalone `slurm/textlens.sh` and `slurm/protocol_v2.sh`, OSC rules), `context/writeups/experiment_plan.tex` (§4.6 Output), and `research/experiments/readouts-v2/REPORT.md` (Axis 1 baselines).

## Goal
Compare `Qwen3-VL-8B-Instruct` (understanding only) against `HiDream-O1-Image-8B` (initialized from `Qwen3-VL-8B-Instruct` and trained for pixel-space flow-matching image generation) on the same COCO val2017 images passed through the SigLIP2 condition-token path. Read out HiDream with **both** its own text-trained lens and Qwen3-VL-8B's text-trained lens (fixed readout, via `TEXT_LENS=...`), and check HiDream's captioning capability first to quantify LM-head drift. Settled when `research/experiments/output-objective/REPORT.md` compares all three v2 readouts across depth with PNGs and scored predictions.

## Theory
From `experiment_plan.tex` §4.6: HiDream-O1-Image-8B starts directly from Qwen3-VL-8B-Instruct weights and continues training for pixel-space generation. Probing the condition-token residual stream before and after generation training tests whether a generative output objective forces middle and late LLM layers to retain richer spatial/dense information, and whether that comes at the cost of text-space verbalizability.
- **Predictions:** (1) Generation training raises dense recoverability (`r2_mean` by `>= +0.05` and/or `r2_detail` by `>= +0.02`) in middle and late LLM layers (`50–100%` depth) of the condition tokens relative to Qwen3-VL-8B. (2) Verbalizability (logit lens and text-trained lens top-5 hit) is lower in HiDream than in Qwen3-VL-8B (peak drop `>= 0.05`), even when read out through Qwen3-VL-8B's fixed text lens (and/or fixed `unembed`). (3) Local semantic margin (`within_acc - within_major`) is largely preserved (`|delta| <= 0.03`).
- **Strongest counter-argument & confounds:** Generation training also changed the training data and schedule, not solely the loss; HiDream's text head (`lm_head`) may have drifted or been frozen/dropped — verify its captioning ability and `lm_head` weight diff against Qwen3-VL-8B before interpreting lens numbers! (If HiDream's `lm_head` drifted, add a `qwen_unembed` adapter option to test whether internal representations stayed aligned to Qwen's vocabulary space.)

## Hypothesis backlog
1. **e001 — Adapters, weight-diff & captioning sanity (`Qwen3-VL-8B-Instruct`, `HiDream-O1-Image-8B`).** Prefetch both checkpoints on the login node (verify exact HF repo ID for HiDream-O1-Image-8B; if gated or unavailable, pause and report immediately!). Check exact parameter diffs between Qwen3-VL-8B and HiDream (`vision_tower`, `lm_head`, `llm` layers) and run 4-image captioning sanity on both. Build `models/qwen3vl/` and `models/hidream_o1/` (supporting `--arg unembed_from=qwen` if `lm_head` drifted), pass `vlviz check` (`OK`) on both, and run `LIMIT=300` smokes. Prediction: both load cleanly on A100 40 GB (`< 25 GB` peak), pass `vlviz check`, and HiDream's `lm_head` differs from Qwen3-VL's (70%).
2. **e002 — Full v2 protocol on Qwen3-VL-8B and HiDream-O1-Image-8B (`split_seed=0`).** Train `captions_train2017` text lenses (`slurm/textlens.sh`) on both Qwen3-VL-8B and HiDream (if HiDream retains coherent text generation). Run `slurm/protocol_v2.sh` (`split_seed=0`, `--site-preset 14`) on:
   - `Qwen3-VL-8B-Instruct` (own text lens)
   - `HiDream-O1-Image-8B` (own text lens)
   - `HiDream-O1-Image-8B` rescored (`vlviz rescore --lens-mode logit,text --text-lens <qwen lens.pt>`, plus Qwen `unembed` control if `lm_head` drifted).
   Prediction: HiDream increases `50–100%` LLM `r2_mean` by `>= +0.05` (65%), lowers logit-lens peak by `>= 0.05` (70%), and changes semantic margin by `<= 0.03` (60%).
3. **e003 — Multi-seed check (`split_seed=1,2`) & `vlviz recon` visual check.** Run seeds 1 & 2 on both models if budget allows (`>= 5 GPU-h`), plus `vlviz recon` on 2 sample images at `50%/75%/100%` LLM depth to check whether dense gains are visually mean-color or detail.
4. **e004 — Figures & final report.** Generate paired depth-curve PNGs, cross-lens comparison table, and write `research/experiments/output-objective/REPORT.md`.

## Constraints
- **May change:** `models/qwen3vl/**`, `models/hidream_o1/**`, `research/directions/output-objective.md`, `research/experiments/output-objective/**`.
- **May not change:** `src/vlviz/**`, root `pyproject.toml`, `AGENTS.md`, other model dirs.
- **Fixed protocol:** Frozen protocol v2 (`AGENTS.md`); same image preprocessing/grid verified between Qwen3-VL and HiDream (pin `--patch` if grids differ); test never used for selection; never mutate an OSC checkout with active jobs.
- **Per-job ceiling:** 2 GPU-h, 2 h walltime on `nextgen`; `debug-nextgen` for jobs `< 1 h`.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-11-29  created dormant from finalized v2 main (4271a3b)
2026-11-29 17:28  resumed: by user
2026-11-29 18:41  e001 submitted 8811155 8811156 8811157 8811158 (adapters + weight diff + captioning + LIMIT=300 smokes)
2026-11-29 20:54  e001 done (visual frozen 0.0 diff, lm_head rel_l2=1.03, smoke delta_llm32_r2_mean=+0.0607, hd_logit_peak=0.0025); e002 submitted 8811976 8811977 8811978 8811979
2026-11-29 22:41  e002 done (full v2 s0: delta_llm32_r2_mean=+0.0395, delta_llm50_100=-0.0140, qwen/hd text_peak=0.0789/0.0026, max_dmargin_llm5_32=0.0143, llm36_dF1=-0.2681); e003 submitted 8812562 8812563 8812564 8812565
2026-11-30 01:25  e003 done (3-seed delta_llm32_r2_mean=+0.0413±0.0017, cross-lens llm.5-23 preserved / llm.27-36 collapsed, llm.36 99.6% <|boi_token|>); e004 done (figures + REPORT.md); paused: goal settled (backlog complete, REPORT.md ready)
