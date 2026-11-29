---
slug: readouts-v2
title: Do the VLViz readouts measure local perceptual information once label noise,
  context, low-frequency colour and lens self-reference are controlled?
project: vlviz_prismatic_preemptive
type: direction
cluster: ascend
status: done
wake: on_jobs
budget_gpu_hours: 20
spent_gpu_hours: 14.56
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- 8603110
- 8603117
- 8603118
- 8603119
- 8603152
- 8603153
- 8603176
- 8603177
- 8603178
- 8603179
- 8612363
- 8612364
- 8612840
- 8612881
- 8612882
- 8612883
- 8613116
- 8613133
- 8613134
- 8613135
- 8613330
- 8613136
- 8613374
- 8613375
- 8613376
- 8613931
- 8613932
- 8613933
- 8613934
- 8614604
- 8614612
- 8614626
- 8614627
last_wake: '2026-11-16T07:40:01-05:00'
next_id: 10
model: claude-fable-5-2
effort: high
max_turns: 200
timeout_minutes: 90
wakes: 11
---
# Do the VLViz readouts measure local perceptual information once label noise, context, low-frequency colour and lens self-reference are controlled?

Frontmatter fields: `status` active|paused|done. `wake` now|on_jobs (the loop runs this
direction on the next tick when `now`, otherwise only when a listed job finishes).
`jobs` = ids currently in flight; finished ids move to `jobs_archived` (never delete ids,
they feed the GPU-hour accounting). `budget_gpu_hours` is a hard stop. `model`/`effort`/`max_turns`/`timeout_minutes` override the registry defaults for this direction only (null = registry). Optional `max_wakes: N` pauses the direction after N wakes.

Read first: `AGENTS.md` (package, adapter contract, v1 frozen protocol, OSC paths),
`research/experiments/encoder-prior/REPORT.md` (v1 results on six Prismatic checkpoints, the
numbers this direction re-examines), `src/vlviz/run.py`, `src/vlviz/core/*.py`,
`context/writeups/experiment_plan.tex` ("Measurement Framework" and "Schedule": the week-1
validation list includes a text-trained tuned lens check that was never run). This branch
already contains `direction/encoder-prior` merged in (Prismatic adapter, records); `main` does
not yet.

## Goal
Replace the three v1 readouts with versions whose level reflects local information in the token
rather than artefacts of the readout, show the before/after on the six Prismatic checkpoints and
LLaVA-1.5-7B, and leave a v2 protocol script ready for the remaining six axes. Settled when
`research/experiments/readouts-v2/REPORT.md` has, per model and site on the test split: v1 vs
v2 semantic (macro-F1, within-image accuracy, oracle baselines), dense R² split into patch-mean
and detail parts (ridge, plus MLP and prior control at a few sites), and lens top-5 hit under
the logit lens and a text-trained lens; with 3 split seeds for v2 and every prediction scored.

## Theory
Three problems with v1, two measured on CPU from the COCO val2017 annotations (all 5000
images, 16 x 16 grid, `geometry.box_labels` rule; scripts in `research/experiments/readouts-v2/prelim/`):

1. **Semantic labels are box labels, and the score is reachable from image context alone.**
   Only 0.619 of box-labelled tokens have their centre on the assigned instance's mask (0.640 on
   any mask of that class). A position-blind oracle that labels every token with the image's
   majority box label scores token accuracy 0.749 and macro-F1 0.611. The v1 LLM sites score
   accuracy 0.68 to 0.78 and macro-F1 0.55 to 0.67: the same band. v1 cannot tell local object
   identity from "what is the main object in this image".
2. **Dense R² is mostly patch-mean colour.** Predicting each 14 px cell by its true mean colour
   gives R² 0.788 over 1000 images at 224 px (0.839 for 9 px cells). SigLIP `llm.0` (0.724) is
   about 92% of that; CLIP `llm.0` (0.279) is below it. The blurry reconstructions mean
   within-cell detail is not linearly available; v1 does not say whether it is present at all.
3. **The tuned lens is self-referential.** Each site's translator is trained to match the
   model's own final-layer distribution at image positions, so top-5 hit converges to the final
   layer's hit at every depth (CLIP 224: 0.127 at `llm.0`, 0.122 at `llm.32`, where `llm.32`
   has no translator). "Flat in depth" is by construction; DINOv2's ~0 is its final layer
   emitting digits and punctuation at image positions.

Also: the semantic SGD probe had not converged (F1 0.461/0.486/0.505 at 2/4/8 epochs, the lowest
LR picked at most sites), and every v1 number is one seed.

Strongest counter-argument: the v1 levels may be right, and the fixes only re-label them. If
within-image accuracy is near chance, R²_detail near 0 even for an MLP, and both lenses near 0
at every LLM site, then the LLM sites really carry mostly global semantics and mean colour, and
v1's conclusions stand with better-controlled numbers. That outcome is a result, not a failure.

## Hypothesis backlog
Work top to bottom. e003 and e005/e006 may run in parallel once e002 is merged on this branch.

1. **e001, CPU baselines on the frozen test split (no GPU).** Recompute the three prelim numbers
   on the 1k test split (split seed 0) for each model's actual token grid and geometry (read
   each adapter's `Stage.boxes`; Prismatic 224 px 16 x 16 and 14 x 14, 336 px 24 x 24, LLaVA
   24 x 24): fraction of box-labelled tokens on mask, majority-label oracle (accuracy, macro-F1)
   under box labels and under mask labels, within-image chance, patch-mean oracle R². Prediction:
   every number within 0.03 of the val-wide prelim values at the 16 x 16 grid (80%).
2. **e002, core changes (additive, flags default to v1).** In `src/vlviz`:
   - `--labels box|mask`: mask labels rasterize the COCO instance polygons (no new dependency;
     PIL is enough). A token gets the class whose instance mask covers at least 50% of its cell
     (largest coverage wins); `--background exclude|class` (default `exclude`: tokens on no
     mask are unlabelled, as tokens outside every box are in v1; `class` adds an 81st class).
   - Semantic metrics added as new rows: `within_acc` (argmax restricted to the classes present
     in the image, on images with at least two present classes), `within_chance`, and the
     majority-label oracle (`oracle_acc`, `oracle_macro_f1`) computed from labels only.
   - `--semantic-solver sgd|lstsq`: closed-form least squares onto one-hot targets from streamed
     X^T X over labelled tokens, on the same parameter-free LayerNorm inputs as `LinearProbes`,
     reusing `core/dense.Ridge`; lambda chosen on val by macro-F1; one pass, no LR, no epochs.
     Offer inverse-class-frequency sample weights (frequencies from the labels, computed before
     the pass) and pick weighted vs unweighted on val.
   - Dense metrics added as rows: `r2_mean` (per-cell mean colour, 3 values) and `r2_detail`
     (residual after each cell's own mean), both from the existing ridge prediction.
   - `--lens-mode tuned|logit|text`: `logit` = zero translator at every LLM site (the existing
     zero-init, untrained); `text` = translators loaded from a file written by a new
     `vlviz textlens` command (see e006). `tuned` stays the v1 behaviour.
   - An eval-only path that loads a v1 run's `probes.pt` and scores the new metrics on test
     (for e003).
   Verify: unit tests for mask labelling and the lstsq solver on synthetic data (CPU);
   `vlviz check` OK for llava15 and one Prismatic checkpoint; a v1-default smoke whose existing
   metric rows are identical to a smoke at the pre-change SHA (same seed, `--limit 150`).
   Prediction: the identity check passes on the first try (60%).
3. **e003, re-score the v1 probes (step 1 of the plan; debug-nextgen).** All 28 Prismatic runs
   kept `probes.pt` under `/fs/scratch/PAS2836/jacktaylor/vlviz_runs/prismatic_*/baseline/p_*`
   (and `llava15_7b/baseline`). Score test with box labels (v1 labels, so the delta is the
   metric only), keep the v1 per-site selection (same winning run per site as
   `research/experiments/encoder-prior/agg/<model>/selected.csv`), add the logit lens. Compute
   dense SST against the test targets' own mean (the dinov2 `p_hi` run was resumed and its
   ridge `y_mean` is wrong). Cost: about 1k forwards per run at the measured ~9 img/s (e002 of
   encoder-prior: 0.87 GPU-h per 28k-forward run), so about 1.2 GPU-h for all 29 runs.
   Predictions: (a) logit-lens top-5 hit below 0.02 at `llm.0` to `llm.16` for all six
   Prismatic checkpoints (55%); (b) `r2_detail` below 0.10 at every LLM site for all six (70%);
   (c) `within_acc - within_chance` above 0.15 at `llm.32` for all six (60%).
4. **e004, lstsq vs the v1 logistic probe.** One v2 pass with `--labels box --semantic-solver
   lstsq` on clip-224px and dinov2-224px; compare macro-F1 per site with the v1 selected values.
   Prediction: within 0.03 of v1 at 10 or more of 14 sites on both (50%). If lstsq is worse by
   more than 0.05 at more than 4 sites on both models, switch the v2 solver to logistic
   regression fit to convergence (L-BFGS) on cached labelled-token features (labelled tokens are
   about 43% of tokens: roughly 3 GB per LLM site at 224 px), record why, and continue.
5. **e005, dense MLP at a few sites (cached activations).** Models siglip-224px, clip-224px,
   dinov2-224px; sites: projector input (encoder 100%), `llm.0`, `llm.16`, `llm.32`. Cache all
   image tokens, train/val/test, fp16, under `/fs/scratch/PAS2836/jacktaylor/vlviz_runs/cache_readouts_v2`
   (about 34 GB per model; cap 150 GB; delete once e005 numbers are committed). Fit per site:
   ridge (must reproduce v1/e003 R² within 0.01), a one-hidden-layer MLP (width 2048, GELU,
   AdamW, LR in {1e-4, 3e-4, 1e-3} chosen on val, early stopping on val), and a prior control:
   the same MLP fed only the token's position and the multi-hot of classes present in the image.
   Report R² total, mean, detail for all three. Predictions: (a) MLP gains less than 0.05
   `r2_detail` over ridge at every LLM site (55%); (b) prior-control total R² below 0.35 for all
   three models (60%).
6. **e006, text-trained lens.** `vlviz textlens`: run each model's LLM text-only on the COCO
   captions of the train-split images (`captions_val2017.json` is in
   `datasets/COCO2017VAL/annotations_trainval2017.zip` locally; copy to `VLVIZ_DATA` on scratch),
   train full-rank translators per LLM site to the final layer's distribution at text positions
   (Belrose et al. setup), lens LR from {1e-4, 3e-4, 1e-3} on val-split captions. One lens per
   checkpoint (each Prismatic checkpoint fine-tuned its LLM). Prediction: at `llm.16` the
   text-lens top-5 hit exceeds the logit-lens hit for at least 4 of the 6 Prismatic models (55%).
7. **e007, v2 protocol on all seven models x split seeds {0, 1, 2}.** Write
   `slurm/protocol_v2.sh` (one job per model and seed): `--labels mask --background exclude
   --semantic-solver lstsq` (or the e004 fallback), ridge dense with the split metrics,
   `--lens-mode logit` and `text`, oracle rows, the same 14-site subset as v1 (encoder
   0/25/50/75/100%, `llm.0, 4, ..., 32`; LLaVA the same depths). 21 runs; about 5k forwards each,
   so about 0.2 GPU-h per Prismatic run and 0.3 for LLaVA (estimate from the measured rates; probe
   one run first and re-estimate). Predictions: (a) across-seed std of macro-F1 at most 0.015 at
   every LLM site (60%); (b) at `llm.0`, `r2_mean` above 0.6 for SigLIP and below 0.35 for frozen
   CLIP 224 (70%); (c) the 224 px models' ordering by `within_acc` at `llm.0` matches the v1
   macro-F1 ordering dinov2 > siglip > in1k > clip (35%).
8. **e008 (added by the agent, 2026-11-16), solver control.** LLaVA and full-ft-one-stage at
   split seed 0, semantic readout only, 5 LLM sites, the e007 L2 grid plus 1e-5 and an L-BFGS
   cap of 2000 instead of 600: bounds the effect of the grid floor and the cap that e007
   reported (the 1e-4 fit stops at the cap at 37 of 42 fits read). Record: `e008.md`. Done:
   numbers unchanged (max 0.002 macro-F1), the e007 settings stand.
9. **e009 (was e008 in the brief), report and figures.** REPORT.md: v1 vs v2 tables per readout; depth curves with the
   oracle lines and seed bands (PNG); dense split plots; e005 table; every prediction scored; a
   verdict per readout (fixed / unchanged / v1 was right); a proposed v2 frozen-protocol text
   for `AGENTS.md`, written in REPORT.md only (the user decides whether to adopt it). Done:
   `research/experiments/readouts-v2/REPORT.md`, record `e009.md`.

## Constraints
- Files the agent may change: `src/vlviz/**` (additive, every new behaviour behind a flag whose
  default reproduces v1 exactly), `tests/**`, new `slurm/*` scripts, `models/*/adapter.py` only
  if a new readout needs something the adapter does not expose (record why), `research/**`
  under `readouts-v2`.
- May not change: v1 defaults or the v1 `slurm/protocol.sh`, `AGENTS.md`, the root
  `pyproject.toml`, models' pinned dependencies, `context/**`, `research/**/encoder-prior/**`,
  the v1 run directories on scratch (read-only), the `main` branch. The `--resume` ridge
  `y_mean` bug in `run.py` is out of scope (awaiting the user's decision); v2 runs are a single
  pass and must not use `--resume`.
- Fixed protocol: COCO val2017, 3k/1k/1k split; split seed 0 for e001 to e006, seeds {0, 1, 2}
  in e007; test is never used for any selection (lambda, LR, weighting, run); top-5 matching
  with synonym fallback unchanged.
- Per-job ceiling: 2 GPU-h and 4 h walltime; debug-nextgen for anything under 1 h; desktop
  `gpu-run` only for tests that fit 12 GB (a 7B model in fp16 does not; use debug-nextgen).
- Storage: runs under `/fs/scratch/PAS2836/jacktaylor/vlviz_runs/<model>/baseline/v2_*`; the
  activation cache as in e005.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-11-15  created by the user's request (plan steps 1 to 3 of the v1 review); encoder-prior merged into this branch, not into main
2026-11-15 12:40  e001 done (test-split baselines: 4/5 prelim numbers within 0.03, oracle macro-F1 0.557 vs 0.611; mask labels raise the oracle; within_major 0.68-0.74 vs chance 0.34-0.39) | e002 done (v1 identity 23046/23046 rows, checks OK x2, rescore exact; 0.14 GPU-h, jobs 8603110 8603117 8603118 8603119 8603152 8603153) | e003 submitted 8603176 8603177 8603178 8603179 (rescore 25 Prismatic v1 runs + LLaVA base, debug-nextgen) | OSC checkout cloned, envs built
2026-11-16 00:39  e003 done (26 v1 runs rescored, v1 rows reproduced with max abs delta 0; logit lens top-5 0.00 at llm.0, peak 0.20-0.27 at llm.24 vs tuned 0.09-0.13 flat; r2_detail max 0.086 at LLM sites, SigLIP llm.0 r2_mean 0.926; within_acc - within_major 0.096-0.124 at llm.32; predictions a miss, b c d e hit; 1.29 GPU-h, jobs 8603176 8603177 8603178 8603179; figure figures/e003_rescore.png) | e004 submitted 8612363 8612364 (lstsq vs v1 logistic probe, clip-224px and dinov2-224px, debug-nextgen, est. 0.42 GPU-h)
2026-11-16 01:37  e004 done (lstsq vs v1 probe, box labels, clip and dinov2 224: macro-F1 -0.054 to -0.113 at the 4 encoder sites from 25 % depth on both models, -0.035 to +0.005 at LLM sites, within-major margin within 0.011 at LLM sites; lambda at the grid floor at 7 of 14 sites; fallback trigger 4 and 4 sites, needs more than 4: not fired; predictions 2 of 6 hit; 0.25 GPU-h, jobs 8612363 8612364; figure figures/e004_lstsq_vs_v1.png) | e005 smoke 8612840 done (3:03, cache 12.5 img/s, fits 69 s at 300 images, 0.05 GPU-h) | e005 submitted 8612881 8612882 8612883 (clip, dinov2, siglip 224: `vlviz cache` of 5 sites to node disk, then offline dense ridge / MLP / prior control and lstsq vs L-BFGS logistic on box and mask labels, which decides the e007 solver; debug-nextgen, est. 22 to 36 min each, 1.1 to 1.8 GPU-h)
2026-11-16 02:33  e005 done (dense: MLP minus ridge within-cell detail -0.033 to -0.003 at the 9 LLM sites, +0.13 to +0.22 at 50 % encoder depth, prior control R2 0.017; semantic: L-BFGS logistic equals the v1 probe within 0.014 at all 15 sites, beats lstsq by 0.07 to 0.12 at encoder sites and 0.01 to 0.04 at LLM sites under box labels, 0.03 to 0.11 under mask labels: decision rule fired on 3 of 3 models, e007 solver is logistic; L-BFGS stopped on the loss tolerance, gradient tolerance reached at 0 of 15; predictions 6 of 9 hit; 0.87 GPU-h with the smoke, jobs 8612881 8612882 8612883; figure figures/e005_mlp_logistic.png) | e006 smoke 8613116 done (4:33, textlens 4.8 steps/s with 24 translators, rescore 5.49 img/s, 0.08 GPU-h) | e006 submitted 8613133 8613134 8613135 8613136 (`vlviz textlens` on train-split COCO captions then rescore with tuned, logit and text lenses, six Prismatic checkpoints and LLaVA, debug-nextgen, est. 2.6 GPU-h)
2026-11-16 03:31  e006 partial: 8613133 8613134 done (clip-224px, siglip-224px, one-stage, full-ft-one-stage; 1.42 GPU-h; text lens top-5 above the logit lens at every site up to llm.16, +0.010 to +0.050 at llm.16, and below it from llm.20: 0.06-0.15 against 0.13-0.27; text lens at llm.0 0.015-0.018; val KL at text positions 8.3-2.1 down to 1.35-0.065), 8613135 8613136 still running (dinov2, in1k, llava15), predictions scored when all seven are in | e007 implemented (`--semantic-solver logistic`, `slurm/protocol_v2.sh`; tier 1: unit tests 4 of 4, v1 identity 3040/3040 rows) | e007 smoke submitted 8613330 (clip-224px, LIMIT=300, debug-nextgen, est. 4 min, 0.07 GPU-h; full plan: seed 0 on seven models est. 3.8 GPU-h, then seeds 1 and 2 est. 7.5 GPU-h)
2026-11-16 03:45  e006 partial: 8613135 done (dinov2-224px, 0.34 GPU-h: no object word under the tuned, logit or text lens at any depth, all at the shuffled-class control level), 8613136 still running (in1k, llava15) | e007 smoke 8613330 done (3:49, train 9.5 img/s, 14 L-BFGS fits 62 s at 300 images, val and test 6.2-6.7 img/s, peak 16.0 GB GPU, 0.06 GPU-h) | e007 seed 0 submitted 8613374 8613375 8613376 (`slurm/protocol_v2.sh v2_e007 0`: mask labels, L-BFGS logistic probe, ridge with the mean / detail split, logit and text lenses, 14 sites, seven models in three nextgen jobs, the third after 8613136; est. 3.6 GPU-h; seeds 1 and 2, est. 7.2 GPU-h, follow once seed 0 is scored)
2026-11-16 05:31  e006 done (seven models: text lens above the logit lens at `llm.16` on 5 of 6 Prismatic models, +0.010 to +0.063, and on LLaVA; 0.004-0.023 at llm.0; below the logit lens from llm.20, ending at the final layer's rate; dinov2 zero under every lens; predictions 5 of 6 hit; 2.68 GPU-h, jobs 8613116 8613133 8613134 8613135 8613136; figure figures/e006_text_lens.png) | e007 seed 0 done, record stays open (8613374 8613375 8613376, 3.28 GPU-h: within-image margin over the majority oracle +0.114 to +0.170 at Prismatic LLM sites against +0.066 to +0.127 in v1, LLaVA +0.083 to +0.134; detail R2 at most 0.086 at LLM sites; logit lens peak 0.23-0.30 at llm.24; solver equals e005 at 14 of 15 pairs, ridge equals e003 within 8e-5; L2 at the grid floor at 5 of 9 LLM sites on LLaVA; figure figures/e007_v2_protocol.png) | e007 seeds 1 and 2 submitted 8613931 8613932 8613933 8613934 (same command, nextgen, 2 h limit each, est. 6.6 GPU-h, at most 8.0)
2026-11-16 07:02  e007 done (21 runs, seven models x split seeds 0, 1, 2: within-image margin over the majority oracle +0.108 to +0.158 at Prismatic LLM sites and +0.077 to +0.125 on LLaVA, seed means; detail R2 at most 0.088; logit lens peak 0.22-0.28 at llm.24, in1k llm.28; across-seed std of macro-F1 median 0.010, max 0.018, above 0.015 at 4 of 63 pairs, and max 0.014 once each seed's mean over models is removed; r2_mean at llm.0 SigLIP 0.924, CLIP 0.343; predictions 3 of 8 hit; 8.30 GPU-h, seeds 1 and 2 4.96, jobs 8613931 8613932 8613933 8613934; figure figures/e007_v2_protocol.png with seed bands) | e008 added: solver control, since the 1e-4 fit stops at the 600-iteration cap at 37 of 42 seed-0 fits read and is the chosen one at 11 of 27 LLaVA LLM fits (`--lbfgs-iters`, per-L2 val macro-F1 in probes.pt; tier 1: tests 4 of 4, e007 flag set and v1 default byte-identical) | e008 smoke 8614612 done on nextgen (4:10, 0.07 GPU-h, train 11.4 img/s, 10.9 ms per L-BFGS iteration at 300 images; the debug-nextgen submission 8614604 was cancelled while pending behind another direction's two jobs) | e008 submitted 8614626 8614627 (LLaVA and full-ft-one-stage, seed 0, semantic only, 5 LLM sites, L2 grid plus 1e-5, cap 2000; nextgen, 1:15 limit each, est. 1.2 GPU-h, at most 2.5) | the report is now e009
2026-11-16 07:49  e008 done (8614626 8614627, 34:13 and 23:17, 0.96 GPU-h, 1.03 with the smoke: with the L-BFGS cap at 2000 and 1e-5 added to the L2 grid, test macro-F1 moves by at most 0.002 and the within-image margin by at most 0.0004 at the 10 (model, LLM site) pairs of LLaVA and full-ft-one-stage; chosen L2 unchanged at 10 of 10; val macro-F1 at 1e-5 is 0.012 to 0.023 below 1e-4 everywhere; the 1e-4 fit stops on its tolerance after 748 to 1197 iterations with a train loss at most 0.0015 below the 600-cap value; predictions 6 of 7 hit; decision rule not fired, the e007 grid and cap stand) | e009 done (no compute: REPORT.md with a verdict per readout, v1 against v2 per model and site, the dense split, three lenses, seed spread, 44 predictions scored with 29 hit, proposed v2 protocol text, five user decisions; figure figures/e009_semantic_v1_v2.png; e005's prediction count corrected from 6 to 7 of 9, a miscount in its heading) | status done: backlog empty, the brief's settled condition met, 14.56 of 20 GPU-h, nothing in flight | USER DECISIONS (REPORT.md): adopt the v2 protocol text in AGENTS.md or not; retrain the text lenses on captions_train2017 or keep them; the --resume ridge y_mean fault; merging this branch (it carries encoder-prior) into main; what to keep of the 18 GB of v2 runs on scratch (the seven text lenses are needed by any further v2 run)
