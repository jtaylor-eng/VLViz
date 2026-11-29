# readouts-v2: do the VLViz readouts measure local perceptual information once label noise, context, low-frequency colour and lens self-reference are controlled?

Final report, 2026-11-16. Records e001 to e008 (e009 is this report). 14.56 of 20 GPU-h. All
44 predictions scored (29 hit). Seven models: the six Prismatic checkpoints of `encoder-prior`
and LLaVA-1.5-7B. Test split everywhere; nothing below was selected on test.

- v1 = the frozen protocol of `AGENTS.md` as run in `encoder-prior` (box labels, SGD probe,
  ridge R2, tuned lens trained at image positions), split seed 0, one seed. The v1 columns are
  the v1 probes rescored in e003, which reproduced every v1 row exactly (max abs delta 0).
- v2 = `slurm/protocol_v2.sh` (e007): mask labels, logistic probe fit by L-BFGS, the same ridge
  with R2 split into cell-mean and within-cell parts, logit lens and a text-trained lens; split
  seeds 0, 1, 2; cells are mean (std over seeds).

Figures: `figures/e009_semantic_v1_v2.png` (macro-F1 per site, v1 against v2, each with its
oracle line, seed bands), `figures/e007_v2_protocol.png` (v2 margin, dense split, both lenses,
seed bands), `figures/e006_text_lens.png` (tuned, logit and text lens), `figures/e005_mlp_logistic.png`
(MLP against ridge; logistic against lstsq), `figures/e003_rescore.png`, `figures/e004_lstsq_vs_v1.png`.

## Verdict per readout

| readout | what the brief said was wrong with v1 | what was measured | verdict |
|---|---|---|---|
| semantic | box labels are noisy; the score is reachable from image context; the SGD probe had not converged; one seed | 0.616 of box-labelled tokens sit on their instance's mask (e001). A position-blind majority-label oracle scores macro-F1 0.557 to 0.581 (box) and 0.581 to 0.599 (mask, seed mean); v1 LLM sites score 0.554 to 0.673 on Prismatic. The probe was converged enough: logistic regression fit by L-BFGS equals the v1 probe within 0.014 at 15 of 15 (model, site) pairs (e005). | **Fixed as a measurement, and v1's levels were right as probe levels.** What v1 could not show is how much is local: the v2 within-image margin over the context oracle is +0.108 to +0.158 on Prismatic LLM sites and +0.077 to +0.125 on LLaVA, on a majority baseline of 0.72 to 0.75. Most of the score is context; a modest, stable part is not. |
| dense | R2 is mostly patch-mean colour | Yes. Within-cell detail R2 at LLM sites is at most 0.025 on five models, 0.043 on CLIP 336 full-ft, 0.088 on IN1k; an MLP reads no more detail than ridge there (-0.033 to -0.003), and +0.13 to +0.22 more at 50 % encoder depth where detail exists (e005). | **v1's numbers are unchanged (same fit); its reading is corrected.** Dense R2 at an LLM site is cell-mean colour. Report `r2_mean` and `r2_detail`, not `r2` alone. |
| lens | the tuned lens is trained on the model's own output at image positions, so it is flat in depth by construction | Yes. v1 tuned lens 0.08 to 0.15 at every depth; logit lens 0.000 to 0.003 at `llm.0` and a peak of 0.220 to 0.282 at `llm.24` (IN1k: `llm.28`); text-trained lens above the logit lens up to `llm.16`, below it from `llm.20`. | **Fixed: replaced by two lenses with a depth profile.** v1 was right on one point: DINOv2 reads no object word under any lens at any depth. |

The brief's counter-argument ("within-image accuracy near chance, detail near 0 even for an
MLP, both lenses near 0: then v1 stands") holds on one of its three legs (detail) and fails on
the other two.

## Semantic (tables S1, S5; e001, e003, e004, e005, e007, e008)
- Level. v2 macro-F1 at `llm.32`: 0.661 to 0.723 on Prismatic (v1: 0.606 to 0.673), LLaVA 0.710
  (v1 0.537). It is above the mask-label oracle at all 189 (model, LLM site, seed) triples, by
  +0.003 to +0.149.
- What moved it. On the three models checked at seed 0 (e005), changing only the solver under
  box labels moves macro-F1 by -0.006 to +0.014; changing box to mask labels with the same
  solver moves it by +0.005 to +0.057 at LLM sites. The oracle rises too (box 0.557 to 0.581,
  mask 0.581 to 0.599), because the tokens that mask labels drop are the ones where the
  majority label was most often wrong (e001). So a v2 macro-F1 is not "more local" than a v1
  one by itself; the number to read is the margin.
- Margin (within-image accuracy minus the within-image majority oracle, images with two or
  more labelled classes). v1 probes and box labels: +0.066 to +0.127 at Prismatic LLM sites.
  v2: +0.108 to +0.158 (seed means); LLaVA +0.003 to +0.063 under v1 and +0.077 to +0.125
  under v2. Within-image chance is 0.36 to 0.39 and is the wrong reference: the majority label
  alone is right for 72 to 75 % of those tokens.
- Depth. The margin is -0.15 to -0.18 at the encoder input, reaches its LLM level by 75 %
  encoder depth (+0.099 to +0.143) and rises through the LLM by at most 0.05. The LLM adds
  little local identity to what the encoder output already has.
- Models. At `llm.0` under v2: DINOv2 +0.154, CLIP 336 full-ft +0.129, CLIP 224 +0.127, IN1k
  +0.125, SigLIP +0.111, CLIP 336 one-stage +0.108, LLaVA +0.077. v1's order at `llm.0` by
  macro-F1 was dinov2 > siglip > in1k > clip; under v2 SigLIP is below CLIP 224 in
  within-image accuracy at all three seeds (by 0.014 to 0.018). Differences under about 0.015
  are inside the paired seed spread (below).
- LLaVA's v1 column is a single base run without the lo / mid / hi LR selection the Prismatic
  runs had, so LLaVA's v1 to v2 change (+0.16 to +0.24 macro-F1 at LLM sites) mixes an
  under-trained v1 probe with the label change. Its v2 numbers are comparable to the others.
- Solver. Closed-form least squares onto one-hot targets (the brief's first choice) is 0.03 to
  0.11 macro-F1 below logistic regression under mask labels (e004, e005), so v2 uses logistic
  regression. Its two limits were checked in e008 on the two models where they bite (LLaVA,
  CLIP 336 full-ft; 5 LLM sites; seed 0): a 2000-iteration cap and one more decade of L2 change
  test macro-F1 by at most 0.002 and the margin by at most 0.0004; the val optimum is inside
  the grid at 10 of 10. The grid {1e-1, 1e-2, 1e-3, 1e-4} and the cap of 600 stand.
- Known noise source. Where val is tied between two L2 values the test macro-F1 moves by up to
  0.02 (SigLIP `llm.0`: 0.634 at 1e-3, 0.614 at 1e-2; e007). The margin is smoother.

## Dense (tables S2, S4; e003, e005, e007)
- The ridge fit is v1's. v2 only splits its R2: `r2_mean` (the three per-cell mean colours)
  and `r2_detail` (the residual after each cell's own mean). Seed-0 v2 equals the e003 value
  within 8.1e-5 at every site.
- At LLM sites the R2 is cell-mean colour. `r2_mean` at `llm.0`: SigLIP 0.924, IN1k 0.598,
  DINOv2 0.500, CLIP 336 full-ft 0.482, CLIP 224 0.343, CLIP 336 one-stage 0.304, LLaVA
  0.269. `r2_detail` at `llm.0`: 0.012 to 0.017 on five models, 0.038 on full-ft, 0.080 on
  IN1k. A perfect cell-mean readout would score total R2 0.755 to 0.863 depending on the cell
  size (e001); SigLIP `llm.0` (0.720) is 92 % of its 0.779.
- Detail exists early and is gone by the encoder output: `r2_detail` 0.80 to 0.99 at the
  encoder input, 0.12 to 0.42 at 50 % depth, 0.015 to 0.096 at 100 %.
- It is not the linear readout's limit (e005, three 224 px models, seed 0). A 2048-unit MLP
  reads +0.133 to +0.216 more detail than ridge at 50 % encoder depth, and -0.033 to -0.000
  at the encoder output and the LLM sites. It does read more mean colour at LLM sites (+0.006
  to +0.107), so ridge understates mean colour there, not detail. A prior control (the same
  MLP on the token's position and the image's class list) scores R2 0.017.
- Not ruled out: a decoder that reads several tokens at once. The claim is per token.
- The fine-tuned CLIP 336 backbone keeps about twice the detail of the frozen one at LLM
  sites (max 0.043 against 0.020) and more mean colour at `llm.0` (0.482 against 0.304).

## Lens (table S3; e003, e006, e007)
- v1 tuned lens: 0.08 to 0.15 at every depth on the six models that verbalize, because each
  translator was trained to reproduce the final layer's distribution at image positions.
- Logit lens (no training): 0.000 to 0.003 at `llm.0`; on the six models that verbalize,
  0.026 to 0.089 at `llm.16` and a peak of 0.220 to 0.282 at `llm.24` (IN1k 0.272 at `llm.28`), then down to the final layer's own rate
  (0.109 to 0.151). Object words are most readable from the residual three quarters of the way
  up, before the last layers turn it into a next-token prediction.
- Text-trained lens (translators trained on the LLM alone reading COCO captions, never at an
  image position): 0.017 to 0.029 at `llm.0`, above the logit lens at `llm.16` by +0.009 to
  +0.058, below it at `llm.24` (0.081 to 0.138 against 0.220 to 0.282), ending at the final
  layer's rate. The two lenses answer different questions; v2 reports both.
- DINOv2: at most 0.004 under every lens at every depth, at the level of the shuffled-class
  control (at most 0.006 on any model), with text translators that fit text as well as the
  others'. The v1 zero is the model, not the lens.
- Under mask labels the hits are slightly higher than under box labels (logit peak 0.20 to
  0.27 in e003).
- Limit: each model's text lens was trained on the captions of split seed 0's train images.
  At seeds 1 and 2 some of those images are test images. No label and no image enters the
  lens; the across-seed std of the lens rows is at most 0.016. See decision (b).

## Seeds (e007; 21 runs)
| quantity at the 63 (model, LLM site) pairs | raw std over 3 split seeds: median, max | after removing each seed's mean over the 7 models: median, max |
|---|---|---|
| macro-F1 | 0.010, 0.018 (above 0.015 at 4 pairs) | 0.006, 0.014 |
| within-image margin | 0.009, 0.013 | 0.003, 0.008 |

Dense `r2_mean` and `r2_detail`: std at most 0.014. Lens rows: at most 0.016. The split moves
all models together (the within-image majority baseline is 0.723 to 0.741, 0.738 to 0.754 and
0.733 to 0.748 at seeds 0, 1, 2), so models should be compared within a seed.

## Predictions (29 of 44 hit)
Confidence is the one stated first (the brief's where there are two). e007's two batch-cost
predictions (one hit, one miss) are in its record and not counted here.

| stated confidence | predictions | hit | hit rate |
|---|---|---|---|
| 80 % or more | 10 | 7 | 70 % |
| 65 to 79 % | 12 | 8 | 67 % |
| 50 to 64 % | 19 | 13 | 68 % |
| below 50 % | 3 | 1 | 33 % |

Over-confident at the top: the three misses at 80 % or more are e001 (prelim numbers within
0.03: the oracle macro-F1 moved by 0.054 on the smaller split), e007 (f) (lens pattern on all
seven models: DINOv2 is a tie at zero) and e008 (e2) (the capped fits were within 0.0015 nats
of converged, not far from it).

| record | prediction | confidence | outcome |
|---|---|---|---|
| e001 | the five prelim numbers within 0.03 on the test split at 16 x 16 | 80 % | miss, 4 of 5 (oracle macro-F1 0.557 against 0.611) |
| e002 | v1-default smoke row-identical to the pre-change SHA on the first try | 60 % | hit, 23046 of 23046 rows |
| e002 | `vlviz check` OK for llava15 and one Prismatic checkpoint | 90 % | hit |
| e003 (a) | logit-lens top-5 below 0.02 at `llm.0` to `llm.16`, all six Prismatic | 55 % (restated: 90 % it misses) | miss, 0.028 to 0.069 on five |
| e003 (b) | `r2_detail` below 0.10 at every LLM site, all six | 70 % | hit, max 0.086 |
| e003 (c) | `within_acc - within_chance` above 0.15 at `llm.32`, all six | 60 % | hit, 0.417 to 0.453 (chance is the wrong reference, e001) |
| e003 (d) | `within_acc - within_major` above 0.05 at `llm.32`, all six | 70 % | hit, 0.096 to 0.124 |
| e003 (e) | rescored rows reproduce v1 within 0.002 | 85 % | hit, max abs delta 0 |
| e004 (a) | lstsq within 0.03 of v1 macro-F1 at 10 of 14 sites, both models | 50 % | miss, 9 and 8 |
| e004 (b) | lstsq not worse by more than 0.03 at 12 of 14, both | 70 % | miss, 9 and 8 |
| e004 (c) | the fallback trigger does not fire | 90 % | hit, by one site (4 and 4, needs more than 4) |
| e004 (d) | balanced fit chosen at 5 of 9 LLM sites, both | 60 % | miss, 0 and 0 |
| e004 (e) | lambda interior at 12 of 14, both | 65 % | miss, 7 and 7 |
| e004 (f) | lstsq margin at `llm.32` within 0.03 of v1 | 60 % | hit |
| e005 (a) | MLP minus ridge detail below 0.05 at every LLM site | 55 % | hit, -0.033 to -0.003 |
| e005 (b) | prior-control R2 below 0.35 | 60 % | hit, 0.017 |
| e005 (c) | MLP detail gain 0.05 or more at 50 % encoder depth on 2 of 3 | 55 % | hit, 3 of 3 |
| e005 (d) | cached ridge reproduces e003 within 0.01 | 85 % | hit, 2e-7 |
| e005 (e) | cached lstsq reproduces e004 within 0.005 | 80 % | hit, 4e-5 |
| e005 (f) | box labels: logistic minus lstsq 0.05 or more at both encoder sites, clip and dinov2 | 70 % | hit |
| e005 (g) | box labels: logistic minus lstsq below 0.05 at the LLM sites | 55 % | hit, +0.013 to +0.038 |
| e005 (h) | logistic 0.02 above the v1 probe at 3 of 5 sites | 50 % | miss, 0 of 5 (-0.006 to +0.014) |
| e005 (i) | L-BFGS reaches gradient 1e-5 at 12 of 15 | 40 % | miss, 0 of 15 |
| e006 (a) | text lens above logit lens at `llm.16` on 4 of 6 Prismatic | 55 % | hit, 5 of 6 |
| e006 (b) | text-position KL below the logit lens at all sites, all 7 | 90 % | hit |
| e006 (c) | text lens not flat (max minus `llm.0` at least 0.05) on 4 of 6 | 65 % | hit, 5 of 6 |
| e006 (d) | text lens below 0.05 at `llm.0`, all 6 | 50 % | hit |
| e006 (e) | text lens's best site beats the tuned lens's best on 4 of 6 | 65 % | miss, 3 of 6 |
| e006 (f) | val KL best at epoch 8 at 6 of 8 sites on clip | 60 % | hit, 8 of 8 |
| e007 (a) | std of macro-F1 over seeds at most 0.015 at every LLM site, every model | 60 % | miss, 4 of 63 above, max 0.018 |
| e007 (b) | `r2_mean` at `llm.0` above 0.6 for SigLIP, below 0.35 for CLIP 224 | 70 % | hit, 0.924 and 0.343 (CLIP at 2 of 3 seeds) |
| e007 (c) | 224 px order by `within_acc` at `llm.0` dinov2 > siglip > in1k > clip | 35 % | miss; siglip is last at every seed |
| e007 (d) | in-run solver within 0.01 of e005 at 15 pairs | 75 % | miss, 14 of 15 (a val tie) |
| e007 (e) | ridge R2 within 0.001 of e003 | 90 % | hit, 8.1e-5 |
| e007 (f) | text above logit at `llm.16` and logit above text at `llm.24`, all seven | 80 % | miss, six of seven |
| e007 (g) | margin at `llm.32` in [+0.10, +0.20], six Prismatic, every seed | 65 % | hit, 18 of 18 |
| e007 (h) | 224 px run at most 25 min, 576-token run at most 45 min | 55 % | miss, 19 of 21 |
| e008 (a) | macro-F1 within 0.010 of e007 at the 4 floor-and-cap LLaVA sites | 55 % | hit, max 0.002 |
| e008 (b) | margin within 0.010 at all 10 pairs | 65 % | hit, max 0.0004 |
| e008 (c) | 1e-5 chosen at 2 or fewer of 10 | 60 % | hit, 0 |
| e008 (d) | fits at 1e-1 to 1e-3 reproduce e007 | 70 % | hit, 30 of 30 |
| e008 (e1) | the 1e-4 fit ends below the 2000 cap at 5 of 10 | 45 % | hit, 10 of 10 |
| e008 (e2) | its train loss more than 0.005 below the 600-cap value at all 10 | 85 % | miss, 0 of 10 (max 0.0015) |
| e008 (f) | each job at most 50 min | 60 % | hit, 34 and 23 min |

## Proposed v2 frozen protocol (text for `AGENTS.md`; not applied, the user decides)
```
## Frozen protocol v2 (do not change per model; tuned on six Prismatic checkpoints and LLaVA-1.5, 2026-11-16)
COCO val2017, 3k/1k/1k split at split seeds 0, 1, 2 (report mean and std; compare models within
a seed), one pass over train, the 14-site subset (encoder 0/25/50/75/100 %, llm.0, 4, ..., 32),
test reported and never used for selection.
Semantic: mask labels (`--labels mask --background exclude`: a token gets the class whose
instance mask covers at least 50 % of its cell), multinomial logistic regression on the
labelled train tokens by L-BFGS (`--semantic-solver logistic`, L2 in {1e-1, 1e-2, 1e-3, 1e-4}
chosen per site on val macro-F1, 600 iterations per L2, warm start along the grid). Report
`macro_f1` next to `oracle_macro_f1`, and `within_acc - within_major` as the local number.
Dense: ridge, lambda on val; report `r2_mean` and `r2_detail` next to `r2`.
Lens: `--lens-mode logit,text`; the text lens is one `vlviz textlens` run per model (the LLM
alone on the captions of split seed 0's train images, 8 epochs, LR in {1e-4, 3e-4, 1e-3}
chosen per site on val captions, translators at the LLM sites below the last). Top-5 matching
unchanged. The v1 tuned lens is not reported.
`slurm/textlens.sh <tag> <model ...>` then `slurm/protocol_v2.sh <tag> 0,1,2 <model ...>`; no
`--resume`. Measured on an A100 40 GB: 12 to 30 min per run at 196 to 256 image tokens, 24 to 40 min
at 576; peak GPU 17.2 to 24.0 GB; host RSS up to 50 GB (the script asks for 80 GB).
```
State of the scripts for the remaining six axes: both run as written for any Prismatic
checkpoint and for LLaVA-1.5. Both take the site list and, for the lens rescore, the probes
from an existing v1 run (`<model>/baseline/p_mid`); a model without a v1 run, or a new model
family, needs its model directory and site list added to the `if` at the top of each loop, and
an `encode_text` method on its adapter (e006).

## Decisions for the user
- (a) Adopt the v2 protocol text above into `AGENTS.md`: (a1) as written, three seeds, 2.5
  to 3.3 GPU-h per seed for these seven models; (a2) with seed 0 only, quoting the paired spread
  from this report (margin 0.003 median, 0.008 max); (a3) keep v1 as the frozen protocol and
  cite v2 as a control. My recommendation: a1 for the encoder axis, a2 for the other axes.
- (b) Text lens data. Retrain the text lenses on `captions_train2017` (disjoint from val2017,
  not on scratch yet) so that no test image's caption is seen at any split seed, or keep them
  as a fixed instrument. e006 cost 2.68 GPU-h for seven models including a rescore.
- (c) The `--resume` ridge `y_mean` fault in `run.py` (found in `encoder-prior`) is still open
  and still out of scope here; v2 runs are one pass and do not use `--resume`.
- (d) Merge: this branch contains `direction/encoder-prior`; `main` has neither.
- (e) Scratch holds 18 GB of v2 runs under `vlviz_runs/<model>/baseline/v2_*` (60-day purge).
  Every number in this report is committed under `agg/` and the `e00N_summary.json` files. Not
  committed: `probes.pt` of the 21 e007 runs (580 to 723 MB each) and the seven text lenses
  (`v2_e006/lens.pt`, 513 MB each), which every further v2 run of these models needs.

## Core changes (all behind flags; v1 defaults reproduce v1 row for row: 23046 of 23046 rows in e002, 3040 of 3040 in e007 and in e008)
`--labels box|mask`, `--background`, the `within_*` and `oracle_*` rows, `--semantic-solver
sgd|lstsq|logistic`, `--l2s`, `--lbfgs-iters`, the `r2_mean` / `r2_detail` rows, `--lens-mode
tuned|logit|text`, `--text-lens`, `vlviz rescore`, `vlviz cache`, `vlviz textlens`; adapters
gained an optional `encode_text`. Scripts: `slurm/rescore_v1.sh`, `slurm/cache_fit.sh`,
`slurm/textlens.sh`, `slurm/protocol_v2.sh`. Tests: `tests/test_readouts_v2.py` (4 of 4).

## Cost
| record | what | GPU-h |
|---|---|---|
| e001 | CPU baselines on the test split | 0 |
| e002 | core changes, identity and check smokes | 0.14 |
| e003 | rescore of 26 v1 runs | 1.29 |
| e004 | lstsq against the v1 probe | 0.25 |
| e005 | cached MLP, prior control, logistic against lstsq | 0.87 |
| e006 | text-trained lens, seven models | 2.68 |
| e007 | v2 protocol, 21 runs | 8.30 |
| e008 | solver control | 1.03 |
| total | | 14.56 of 20 |

<!-- generated by e009_report.py from the committed summaries; do not edit below this line -->
## Tables
All numbers: test split. v1 = the v1 probes rescored in e003 (box labels, split seed 0, one seed). v2 = the e007 protocol, mean (std) over split seeds 0, 1, 2. Regenerate: `~/.venvs/nanogpt/bin/python e009_report.py`.

### S1. Semantic, per model (v1 -> v2)
"Oracle" = every labelled token of an image gets the image's majority label. "Margin" = within-image accuracy minus the within-image majority oracle (images with two or more labelled classes).

| model | macro-F1 llm.0 | macro-F1 llm.32 | oracle macro-F1, box -> mask | margin llm.0 | margin llm.32 | v2 margin, min to max over the 9 LLM sites | v2 margin, encoder 0 / 50 / 75 / 100 % |
|---|---|---|---|---|---|---|---|
| CLIP 224 | 0.590 -> 0.645 (0.016) | 0.644 -> 0.697 (0.001) | 0.557 -> 0.590 | +0.088 -> +0.127 (0.008) | +0.108 -> +0.143 (0.009) | +0.127 to +0.147 | -0.163 / +0.105 / +0.137 / +0.124 |
| SigLIP 224 | 0.607 -> 0.641 (0.011) | 0.645 -> 0.683 (0.007) | 0.557 -> 0.590 | +0.084 -> +0.111 (0.010) | +0.104 -> +0.133 (0.011) | +0.111 to +0.136 | -0.160 / +0.125 / +0.131 / +0.118 |
| DINOv2 224 | 0.650 -> 0.712 (0.000) | 0.673 -> 0.723 (0.006) | 0.557 -> 0.590 | +0.119 -> +0.154 (0.013) | +0.124 -> +0.152 (0.011) | +0.152 to +0.158 | -0.163 / +0.093 / +0.143 / +0.157 |
| IN1k ViT 224 | 0.602 -> 0.653 (0.010) | 0.606 -> 0.661 (0.013) | 0.571 -> 0.598 | +0.083 -> +0.125 (0.008) | +0.096 -> +0.132 (0.007) | +0.125 to +0.136 | -0.152 / +0.079 / +0.120 / +0.122 |
| CLIP 336 one-stage | 0.577 -> 0.649 (0.007) | 0.640 -> 0.710 (0.009) | 0.563 -> 0.581 | +0.066 -> +0.108 (0.006) | +0.109 -> +0.147 (0.007) | +0.108 to +0.151 | -0.165 / +0.102 / +0.126 / +0.108 |
| CLIP 336 full-ft | 0.554 -> 0.633 (0.003) | 0.644 -> 0.717 (0.009) | 0.563 -> 0.581 | +0.086 -> +0.129 (0.007) | +0.113 -> +0.150 (0.009) | +0.129 to +0.152 | -0.166 / +0.104 / +0.139 / +0.130 |
| LLaVA-1.5 | 0.409 -> 0.620 (0.009) | 0.537 -> 0.710 (0.012) | 0.581 -> 0.599 | +0.003 -> +0.077 (0.005) | +0.063 -> +0.124 (0.006) | +0.077 to +0.125 | -0.177 / +0.085 / +0.099 / +0.079 |

### S2. Dense, per model (ridge; the v2 change is the split of R2, the fit is the v1 fit)
"Mean" = R2 of the per-cell mean colour (3 values per cell); "detail" = R2 of the residual after each cell's own mean. "Cell-mean oracle" = total R2 reached by predicting every pixel with its cell's true mean colour (e001).

| model | v1 R2 llm.0 | v2 R2 llm.0 | mean llm.0 | detail llm.0 | detail, max over LLM sites (any seed) | mean llm.32 | detail, encoder 0 / 50 / 100 % | cell-mean oracle R2 |
|---|---|---|---|---|---|---|---|---|
| CLIP 224 | 0.279 | 0.270 (0.009) | 0.343 (0.011) | 0.017 (0.001) | 0.020 | 0.338 (0.009) | 0.829 / 0.141 / 0.019 | 0.779 |
| SigLIP 224 | 0.724 | 0.720 (0.004) | 0.924 (0.001) | 0.012 (0.000) | 0.025 | 0.657 (0.005) | 0.983 / 0.119 / 0.015 | 0.779 |
| DINOv2 224 | 0.403 | 0.392 (0.010) | 0.500 (0.011) | 0.017 (0.001) | 0.020 | 0.385 (0.012) | 0.988 / 0.342 / 0.034 | 0.779 |
| IN1k ViT 224 | 0.475 | 0.470 (0.005) | 0.598 (0.005) | 0.080 (0.002) | 0.088 | 0.470 (0.010) | 0.979 / 0.415 / 0.096 | 0.755 |
| CLIP 336 one-stage | 0.262 | 0.256 (0.007) | 0.304 (0.008) | 0.017 (0.001) | 0.020 | 0.338 (0.010) | 0.819 / 0.146 / 0.018 | 0.835 |
| CLIP 336 full-ft | 0.415 | 0.408 (0.008) | 0.482 (0.009) | 0.038 (0.001) | 0.043 | 0.397 (0.010) | 0.834 / 0.202 / 0.036 | 0.835 |
| LLaVA-1.5 | 0.241 | 0.234 (0.006) | 0.269 (0.007) | 0.016 (0.001) | 0.017 | 0.290 (0.010) | 0.805 / 0.143 / 0.016 | 0.863 |

### S3. Lens top-5 hit at image positions, per model (llm.0 / llm.16 / llm.24 / llm.32)
v1 tuned lens: box labels, seed 0. Logit and text lens: v2 (mask labels), mean over seeds. At `llm.32` every lens is the model's own output.

| model | v1 tuned lens | logit lens | text-trained lens | logit lens peak | text - logit at llm.16 | shuffled-class control, max over sites |
|---|---|---|---|---|---|---|
| CLIP 224 | 0.127 / 0.120 / 0.121 / 0.122 | 0.001 / 0.054 / 0.282 / 0.141 | 0.023 / 0.078 / 0.121 / 0.141 | 0.282 (0.014) at llm.24 | +0.024 | 0.004 |
| SigLIP 224 | 0.131 / 0.127 / 0.126 / 0.127 | 0.002 / 0.055 / 0.281 / 0.141 | 0.017 / 0.104 / 0.138 / 0.141 | 0.281 (0.016) at llm.24 | +0.050 | 0.004 |
| DINOv2 224 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.004 / 0.001 / 0.000 / 0.000 | 0.001 (0.000) at llm.20 | +0.000 | 0.002 |
| IN1k ViT 224 | 0.146 / 0.137 / 0.131 / 0.134 | 0.003 / 0.089 / 0.266 / 0.151 | 0.024 / 0.146 / 0.124 / 0.151 | 0.272 (0.014) at llm.28 | +0.058 | 0.006 |
| CLIP 336 one-stage | 0.096 / 0.089 / 0.094 / 0.097 | 0.002 / 0.037 / 0.243 / 0.117 | 0.020 / 0.063 / 0.083 / 0.117 | 0.243 (0.011) at llm.24 | +0.026 | 0.005 |
| CLIP 336 full-ft | 0.084 / 0.082 / 0.088 / 0.094 | 0.001 / 0.034 / 0.220 / 0.109 | 0.019 / 0.043 / 0.081 / 0.109 | 0.220 (0.011) at llm.24 | +0.009 | 0.004 |
| LLaVA-1.5 | 0.090 / 0.101 / 0.115 / 0.125 | 0.002 / 0.026 / 0.232 / 0.146 | 0.029 / 0.061 / 0.114 / 0.146 | 0.232 (0.012) at llm.24 | +0.035 | 0.004 |

### S4. Dense readout capacity at cached sites (e005; split seed 0, one seed)
Ridge = the protocol readout; MLP = one hidden layer of 2048, GELU, LR and epoch chosen on val; prior control = the same MLP fed only the token's cell and the image's class list.

| model | site | ridge R2 | ridge mean / detail | MLP R2 | MLP mean / detail | MLP - ridge detail | prior control R2 |
|---|---|---|---|---|---|---|---|
| CLIP 224 | vit.12 (encoder 50 %) | 0.664 | 0.812 / 0.142 | 0.771 | 0.911 / 0.275 | +0.133 | 0.017 |
| CLIP 224 | vit.23 (encoder 100 %) | 0.273 | 0.345 / 0.020 | 0.345 | 0.437 / 0.018 | -0.001 | 0.017 |
| CLIP 224 | llm.0 | 0.279 | 0.352 / 0.018 | 0.340 | 0.436 / 0.004 | -0.014 | 0.017 |
| CLIP 224 | llm.16 | 0.314 | 0.398 / 0.018 | 0.339 | 0.435 / -0.002 | -0.020 | 0.017 |
| CLIP 224 | llm.32 | 0.274 | 0.348 / 0.012 | 0.291 | 0.379 / -0.021 | -0.033 | 0.017 |
| SigLIP 224 | vit.13 (encoder 50 %) | 0.776 | 0.961 / 0.121 | 0.819 | 0.978 / 0.256 | +0.134 | 0.017 |
| SigLIP 224 | vit.26 (encoder 100 %) | 0.728 | 0.929 / 0.016 | 0.732 | 0.938 / 0.005 | -0.011 | 0.017 |
| SigLIP 224 | llm.0 | 0.724 | 0.926 / 0.012 | 0.726 | 0.931 / 0.003 | -0.010 | 0.017 |
| SigLIP 224 | llm.16 | 0.696 | 0.885 / 0.025 | 0.715 | 0.911 / 0.022 | -0.003 | 0.017 |
| SigLIP 224 | llm.32 | 0.519 | 0.663 / 0.009 | 0.598 | 0.770 / -0.010 | -0.019 | 0.017 |
| DINOv2 224 | vit.12 (encoder 50 %) | 0.792 | 0.920 / 0.341 | 0.862 | 0.949 / 0.556 | +0.216 | 0.017 |
| DINOv2 224 | vit.23 (encoder 100 %) | 0.536 | 0.678 / 0.035 | 0.568 | 0.719 / 0.035 | -0.000 | 0.017 |
| DINOv2 224 | llm.0 | 0.403 | 0.512 / 0.018 | 0.459 | 0.590 / -0.002 | -0.020 | 0.017 |
| DINOv2 224 | llm.16 | 0.375 | 0.476 / 0.017 | 0.444 | 0.570 / -0.002 | -0.020 | 0.017 |
| DINOv2 224 | llm.32 | 0.313 | 0.398 / 0.013 | 0.374 | 0.480 / 0.000 | -0.012 | 0.017 |

### S5. Solver control (e008; split seed 0; L2 grid with 1e-5 added, L-BFGS cap 2000 instead of 600)

| model | site | macro-F1 e007 -> e008 | margin e007 -> e008 | chosen L2 e007 / e008 | val macro-F1 at 1e-3 / 1e-4 / 1e-5 | iterations at 1e-4 / 1e-5 |
|---|---|---|---|---|---|---|
| CLIP 336 full-ft | llm.0 | 0.630 -> 0.630 | +0.137 -> +0.137 | 0.001 / 0.001 | 0.627 / 0.617 / 0.594 | 835 / 1656 |
| CLIP 336 full-ft | llm.8 | 0.668 -> 0.668 | +0.146 -> +0.147 | 0.0001 / 0.0001 | 0.667 / 0.669 / 0.656 | 849 / 1627 |
| CLIP 336 full-ft | llm.16 | 0.657 -> 0.657 | +0.160 -> +0.160 | 0.001 / 0.001 | 0.662 / 0.661 / 0.645 | 748 / 1495 |
| CLIP 336 full-ft | llm.24 | 0.695 -> 0.695 | +0.160 -> +0.160 | 0.001 / 0.001 | 0.695 / 0.681 / 0.662 | 834 / 1621 |
| CLIP 336 full-ft | llm.32 | 0.711 -> 0.711 | +0.160 -> +0.160 | 0.001 / 0.001 | 0.702 / 0.696 / 0.679 | 1079 / 2000 |
| LLaVA-1.5 | llm.0 | 0.610 -> 0.609 | +0.083 -> +0.084 | 0.0001 / 0.0001 | 0.612 / 0.618 / 0.603 | 1197 / 2000 |
| LLaVA-1.5 | llm.8 | 0.677 -> 0.677 | +0.118 -> +0.118 | 0.0001 / 0.0001 | 0.678 / 0.685 / 0.672 | 967 / 2000 |
| LLaVA-1.5 | llm.16 | 0.663 -> 0.662 | +0.131 -> +0.131 | 0.0001 / 0.0001 | 0.674 / 0.676 / 0.657 | 839 / 1665 |
| LLaVA-1.5 | llm.24 | 0.683 -> 0.683 | +0.133 -> +0.133 | 0.001 / 0.001 | 0.683 / 0.677 / 0.662 | 832 / 1823 |
| LLaVA-1.5 | llm.32 | 0.703 -> 0.705 | +0.131 -> +0.131 | 0.0001 / 0.0001 | 0.692 / 0.697 / 0.681 | 1123 / 2000 |

## Per model and site

### CLIP 224 (`prismatic_clip_224px`)

Semantic. Box-label oracle macro-F1 0.557, mask-label oracle 0.600 / 0.587 / 0.581 at seeds 0 / 1 / 2; within-image majority, box 0.676, mask 0.723 / 0.738 / 0.733; within-image chance, box 0.349, mask 0.385 / 0.381 / 0.382.

| site | v1 macro-F1 | v2 macro-F1 | v1 accuracy | v2 accuracy | v1 within-image acc | v2 within-image acc | v1 margin | v2 margin |
|---|---|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.016 | 0.022 (0.003) | 0.263 | 0.289 (0.011) | 0.512 | 0.568 (0.004) | -0.165 | -0.163 (0.006) |
| vit.6 (encoder 25 %) | 0.158 | 0.208 (0.016) | 0.376 | 0.468 (0.013) | 0.620 | 0.716 (0.003) | -0.057 | -0.016 (0.006) |
| vit.12 (encoder 50 %) | 0.391 | 0.448 (0.023) | 0.580 | 0.680 (0.011) | 0.738 | 0.837 (0.004) | +0.062 | +0.105 (0.007) |
| vit.17 (encoder 75 %) | 0.582 | 0.638 (0.016) | 0.705 | 0.786 (0.008) | 0.780 | 0.868 (0.007) | +0.103 | +0.137 (0.009) |
| vit.23 (encoder 100 %) | 0.593 | 0.652 (0.011) | 0.706 | 0.786 (0.006) | 0.766 | 0.855 (0.004) | +0.090 | +0.124 (0.009) |
| llm.0 | 0.590 | 0.645 (0.016) | 0.699 | 0.786 (0.006) | 0.764 | 0.858 (0.005) | +0.088 | +0.127 (0.008) |
| llm.4 | 0.598 | 0.666 (0.016) | 0.726 | 0.814 (0.005) | 0.769 | 0.863 (0.007) | +0.092 | +0.131 (0.009) |
| llm.8 | 0.624 | 0.666 (0.007) | 0.742 | 0.820 (0.004) | 0.777 | 0.868 (0.005) | +0.101 | +0.136 (0.009) |
| llm.12 | 0.629 | 0.685 (0.009) | 0.750 | 0.828 (0.005) | 0.791 | 0.878 (0.004) | +0.114 | +0.147 (0.007) |
| llm.16 | 0.615 | 0.674 (0.010) | 0.742 | 0.821 (0.005) | 0.793 | 0.878 (0.003) | +0.117 | +0.146 (0.007) |
| llm.20 | 0.627 | 0.691 (0.012) | 0.750 | 0.827 (0.005) | 0.791 | 0.877 (0.004) | +0.114 | +0.146 (0.009) |
| llm.24 | 0.635 | 0.686 (0.012) | 0.745 | 0.823 (0.004) | 0.788 | 0.877 (0.005) | +0.112 | +0.145 (0.011) |
| llm.28 | 0.634 | 0.694 (0.003) | 0.742 | 0.821 (0.004) | 0.785 | 0.875 (0.004) | +0.108 | +0.143 (0.010) |
| llm.32 | 0.644 | 0.697 (0.001) | 0.742 | 0.824 (0.003) | 0.785 | 0.874 (0.003) | +0.108 | +0.143 (0.009) |

Dense (ridge). Cell-mean oracle R2 0.779 (e001). The v1 columns are the same ridge fit at seed 0, split after the fact in e003.

| site | v1 R2 | v2 R2 | v1 mean | v2 mean | v1 detail | v2 detail |
|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.871 | 0.869 (0.002) | 0.883 | 0.881 (0.002) | 0.831 | 0.829 (0.002) |
| vit.6 (encoder 25 %) | 0.908 | 0.907 (0.001) | 0.981 | 0.980 (0.001) | 0.649 | 0.650 (0.001) |
| vit.12 (encoder 50 %) | 0.664 | 0.660 (0.004) | 0.812 | 0.810 (0.002) | 0.142 | 0.141 (0.001) |
| vit.17 (encoder 75 %) | 0.416 | 0.407 (0.008) | 0.519 | 0.511 (0.009) | 0.049 | 0.048 (0.001) |
| vit.23 (encoder 100 %) | 0.273 | 0.265 (0.009) | 0.345 | 0.335 (0.012) | 0.020 | 0.019 (0.001) |
| llm.0 | 0.279 | 0.270 (0.009) | 0.352 | 0.343 (0.011) | 0.018 | 0.017 (0.001) |
| llm.4 | 0.303 | 0.291 (0.010) | 0.383 | 0.370 (0.012) | 0.019 | 0.018 (0.001) |
| llm.8 | 0.305 | 0.293 (0.011) | 0.386 | 0.372 (0.013) | 0.018 | 0.017 (0.001) |
| llm.12 | 0.315 | 0.302 (0.012) | 0.398 | 0.383 (0.014) | 0.020 | 0.018 (0.001) |
| llm.16 | 0.314 | 0.304 (0.010) | 0.398 | 0.386 (0.011) | 0.018 | 0.017 (0.001) |
| llm.20 | 0.300 | 0.291 (0.008) | 0.381 | 0.371 (0.010) | 0.014 | 0.013 (0.001) |
| llm.24 | 0.287 | 0.278 (0.009) | 0.365 | 0.354 (0.011) | 0.014 | 0.013 (0.001) |
| llm.28 | 0.280 | 0.271 (0.008) | 0.356 | 0.346 (0.010) | 0.013 | 0.011 (0.001) |
| llm.32 | 0.274 | 0.265 (0.008) | 0.348 | 0.338 (0.009) | 0.012 | 0.011 (0.001) |

Lens top-5 hit at image positions (LLM sites). v1 tuned and "logit, box" are seed 0 under box labels (e003); the v2 columns are under mask labels.

| site | v1 tuned lens | logit lens, box labels | v2 logit lens | v2 text-trained lens | v2 shuffled-class control, logit / text |
|---|---|---|---|---|---|
| llm.0 | 0.127 | 0.001 | 0.001 (0.000) | 0.023 (0.002) | 0.000 / 0.002 |
| llm.4 | 0.126 | 0.002 | 0.002 (0.000) | 0.053 (0.002) | 0.000 / 0.003 |
| llm.8 | 0.126 | 0.027 | 0.034 (0.002) | 0.105 (0.004) | 0.001 / 0.003 |
| llm.12 | 0.123 | 0.015 | 0.020 (0.001) | 0.098 (0.003) | 0.001 / 0.003 |
| llm.16 | 0.120 | 0.048 | 0.054 (0.003) | 0.078 (0.004) | 0.002 / 0.002 |
| llm.20 | 0.121 | 0.186 | 0.208 (0.010) | 0.120 (0.006) | 0.004 / 0.002 |
| llm.24 | 0.121 | 0.256 | 0.282 (0.014) | 0.121 (0.006) | 0.004 / 0.002 |
| llm.28 | 0.122 | 0.232 | 0.259 (0.011) | 0.154 (0.006) | 0.004 / 0.002 |
| llm.32 | 0.122 | 0.122 | 0.141 (0.007) | 0.141 (0.007) | 0.002 / 0.002 |

### SigLIP 224 (`prismatic_siglip_224px`)

Semantic. Box-label oracle macro-F1 0.557, mask-label oracle 0.600 / 0.587 / 0.581 at seeds 0 / 1 / 2; within-image majority, box 0.676, mask 0.723 / 0.738 / 0.733; within-image chance, box 0.349, mask 0.385 / 0.381 / 0.382.

| site | v1 macro-F1 | v2 macro-F1 | v1 accuracy | v2 accuracy | v1 within-image acc | v2 within-image acc | v1 margin | v2 margin |
|---|---|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.017 | 0.020 (0.002) | 0.184 | 0.291 (0.010) | 0.503 | 0.572 (0.001) | -0.174 | -0.160 (0.007) |
| vit.7 (encoder 25 %) | 0.279 | 0.327 (0.024) | 0.494 | 0.588 (0.013) | 0.688 | 0.785 (0.004) | +0.012 | +0.054 (0.010) |
| vit.13 (encoder 50 %) | 0.477 | 0.538 (0.010) | 0.647 | 0.728 (0.009) | 0.764 | 0.857 (0.007) | +0.088 | +0.125 (0.012) |
| vit.20 (encoder 75 %) | 0.616 | 0.654 (0.020) | 0.730 | 0.798 (0.010) | 0.776 | 0.863 (0.006) | +0.100 | +0.131 (0.010) |
| vit.26 (encoder 100 %) | 0.628 | 0.659 (0.015) | 0.728 | 0.794 (0.006) | 0.763 | 0.849 (0.004) | +0.087 | +0.118 (0.008) |
| llm.0 | 0.607 | 0.641 (0.011) | 0.714 | 0.777 (0.007) | 0.761 | 0.842 (0.004) | +0.084 | +0.111 (0.010) |
| llm.4 | 0.612 | 0.658 (0.011) | 0.725 | 0.794 (0.007) | 0.760 | 0.849 (0.005) | +0.084 | +0.118 (0.010) |
| llm.8 | 0.632 | 0.663 (0.014) | 0.744 | 0.807 (0.007) | 0.769 | 0.853 (0.006) | +0.092 | +0.122 (0.011) |
| llm.12 | 0.643 | 0.672 (0.009) | 0.755 | 0.816 (0.007) | 0.779 | 0.862 (0.005) | +0.103 | +0.131 (0.009) |
| llm.16 | 0.634 | 0.672 (0.017) | 0.752 | 0.817 (0.006) | 0.785 | 0.868 (0.006) | +0.109 | +0.136 (0.010) |
| llm.20 | 0.641 | 0.681 (0.011) | 0.755 | 0.820 (0.004) | 0.785 | 0.868 (0.005) | +0.108 | +0.136 (0.010) |
| llm.24 | 0.641 | 0.680 (0.008) | 0.748 | 0.814 (0.005) | 0.783 | 0.865 (0.006) | +0.106 | +0.134 (0.012) |
| llm.28 | 0.644 | 0.678 (0.008) | 0.747 | 0.811 (0.005) | 0.781 | 0.863 (0.006) | +0.105 | +0.132 (0.012) |
| llm.32 | 0.645 | 0.683 (0.007) | 0.748 | 0.816 (0.004) | 0.781 | 0.864 (0.005) | +0.104 | +0.133 (0.011) |

Dense (ridge). Cell-mean oracle R2 0.779 (e001). The v1 columns are the same ridge fit at seed 0, split after the fact in e003.

| site | v1 R2 | v2 R2 | v1 mean | v2 mean | v1 detail | v2 detail |
|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.996 | 0.996 (0.000) | 1.000 | 1.000 (0.000) | 0.983 | 0.983 (0.000) |
| vit.7 (encoder 25 %) | 0.857 | 0.855 (0.002) | 0.988 | 0.987 (0.001) | 0.396 | 0.396 (0.001) |
| vit.13 (encoder 50 %) | 0.776 | 0.772 (0.004) | 0.961 | 0.960 (0.001) | 0.121 | 0.119 (0.002) |
| vit.20 (encoder 75 %) | 0.739 | 0.735 (0.004) | 0.938 | 0.937 (0.001) | 0.034 | 0.033 (0.001) |
| vit.26 (encoder 100 %) | 0.728 | 0.724 (0.004) | 0.929 | 0.927 (0.002) | 0.016 | 0.015 (0.000) |
| llm.0 | 0.724 | 0.720 (0.004) | 0.926 | 0.924 (0.001) | 0.012 | 0.012 (0.000) |
| llm.4 | 0.727 | 0.723 (0.004) | 0.928 | 0.926 (0.001) | 0.019 | 0.018 (0.001) |
| llm.8 | 0.725 | 0.721 (0.004) | 0.924 | 0.922 (0.002) | 0.022 | 0.021 (0.000) |
| llm.12 | 0.716 | 0.712 (0.004) | 0.912 | 0.910 (0.002) | 0.025 | 0.024 (0.001) |
| llm.16 | 0.696 | 0.691 (0.004) | 0.885 | 0.883 (0.002) | 0.025 | 0.024 (0.001) |
| llm.20 | 0.652 | 0.646 (0.005) | 0.831 | 0.828 (0.003) | 0.018 | 0.017 (0.001) |
| llm.24 | 0.601 | 0.595 (0.005) | 0.767 | 0.763 (0.004) | 0.013 | 0.012 (0.001) |
| llm.28 | 0.556 | 0.550 (0.006) | 0.711 | 0.706 (0.005) | 0.010 | 0.009 (0.001) |
| llm.32 | 0.519 | 0.512 (0.006) | 0.663 | 0.657 (0.005) | 0.009 | 0.009 (0.001) |

Lens top-5 hit at image positions (LLM sites). v1 tuned and "logit, box" are seed 0 under box labels (e003); the v2 columns are under mask labels.

| site | v1 tuned lens | logit lens, box labels | v2 logit lens | v2 text-trained lens | v2 shuffled-class control, logit / text |
|---|---|---|---|---|---|
| llm.0 | 0.131 | 0.001 | 0.002 (0.000) | 0.017 (0.001) | 0.000 / 0.002 |
| llm.4 | 0.131 | 0.002 | 0.002 (0.000) | 0.013 (0.002) | 0.000 / 0.001 |
| llm.8 | 0.131 | 0.005 | 0.006 (0.001) | 0.020 (0.001) | 0.001 / 0.001 |
| llm.12 | 0.129 | 0.008 | 0.009 (0.000) | 0.090 (0.001) | 0.001 / 0.004 |
| llm.16 | 0.127 | 0.050 | 0.055 (0.002) | 0.104 (0.006) | 0.001 / 0.003 |
| llm.20 | 0.127 | 0.200 | 0.210 (0.012) | 0.142 (0.007) | 0.003 / 0.002 |
| llm.24 | 0.126 | 0.268 | 0.281 (0.016) | 0.138 (0.008) | 0.004 / 0.002 |
| llm.28 | 0.128 | 0.237 | 0.251 (0.011) | 0.164 (0.007) | 0.004 / 0.002 |
| llm.32 | 0.127 | 0.127 | 0.141 (0.006) | 0.141 (0.006) | 0.002 / 0.002 |

### DINOv2 224 (`prismatic_dinov2_224px`)

Semantic. Box-label oracle macro-F1 0.557, mask-label oracle 0.600 / 0.587 / 0.581 at seeds 0 / 1 / 2; within-image majority, box 0.676, mask 0.723 / 0.738 / 0.733; within-image chance, box 0.349, mask 0.385 / 0.381 / 0.382.

| site | v1 macro-F1 | v2 macro-F1 | v1 accuracy | v2 accuracy | v1 within-image acc | v2 within-image acc | v1 margin | v2 margin |
|---|---|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.016 | 0.021 (0.002) | 0.174 | 0.290 (0.011) | 0.498 | 0.569 (0.002) | -0.178 | -0.163 (0.009) |
| vit.6 (encoder 25 %) | 0.151 | 0.205 (0.016) | 0.372 | 0.463 (0.010) | 0.611 | 0.709 (0.002) | -0.065 | -0.022 (0.006) |
| vit.12 (encoder 50 %) | 0.360 | 0.422 (0.017) | 0.572 | 0.662 (0.006) | 0.729 | 0.824 (0.006) | +0.052 | +0.093 (0.012) |
| vit.17 (encoder 75 %) | 0.542 | 0.607 (0.013) | 0.707 | 0.787 (0.011) | 0.786 | 0.874 (0.006) | +0.110 | +0.143 (0.010) |
| vit.23 (encoder 100 %) | 0.656 | 0.733 (0.002) | 0.764 | 0.843 (0.004) | 0.798 | 0.888 (0.006) | +0.121 | +0.157 (0.010) |
| llm.0 | 0.650 | 0.712 (0.000) | 0.753 | 0.834 (0.007) | 0.796 | 0.885 (0.009) | +0.119 | +0.154 (0.013) |
| llm.4 | 0.657 | 0.718 (0.004) | 0.759 | 0.842 (0.005) | 0.797 | 0.888 (0.008) | +0.121 | +0.156 (0.012) |
| llm.8 | 0.661 | 0.721 (0.003) | 0.765 | 0.847 (0.003) | 0.800 | 0.889 (0.008) | +0.124 | +0.158 (0.012) |
| llm.12 | 0.666 | 0.725 (0.003) | 0.771 | 0.848 (0.004) | 0.797 | 0.888 (0.008) | +0.120 | +0.156 (0.011) |
| llm.16 | 0.672 | 0.729 (0.003) | 0.776 | 0.850 (0.004) | 0.798 | 0.887 (0.006) | +0.122 | +0.156 (0.010) |
| llm.20 | 0.671 | 0.727 (0.003) | 0.777 | 0.849 (0.006) | 0.799 | 0.886 (0.008) | +0.123 | +0.155 (0.011) |
| llm.24 | 0.671 | 0.727 (0.002) | 0.776 | 0.848 (0.006) | 0.799 | 0.886 (0.007) | +0.123 | +0.155 (0.010) |
| llm.28 | 0.668 | 0.725 (0.006) | 0.772 | 0.845 (0.006) | 0.803 | 0.884 (0.007) | +0.127 | +0.153 (0.010) |
| llm.32 | 0.673 | 0.723 (0.006) | 0.776 | 0.847 (0.007) | 0.800 | 0.883 (0.007) | +0.124 | +0.152 (0.011) |

Dense (ridge). Cell-mean oracle R2 0.779 (e001). The v1 columns are the same ridge fit at seed 0, split after the fact in e003.

| site | v1 R2 | v2 R2 | v1 mean | v2 mean | v1 detail | v2 detail |
|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.997 | 0.997 (0.000) | 1.000 | 1.000 (0.000) | 0.988 | 0.988 (0.001) |
| vit.6 (encoder 25 %) | 0.942 | 0.941 (0.000) | 0.973 | 0.973 (0.000) | 0.831 | 0.831 (0.000) |
| vit.12 (encoder 50 %) | 0.792 | 0.790 (0.002) | 0.920 | 0.919 (0.001) | 0.341 | 0.342 (0.001) |
| vit.17 (encoder 75 %) | 0.658 | 0.653 (0.005) | 0.804 | 0.799 (0.004) | 0.144 | 0.143 (0.001) |
| vit.23 (encoder 100 %) | 0.536 | 0.528 (0.007) | 0.678 | 0.670 (0.007) | 0.035 | 0.034 (0.001) |
| llm.0 | 0.403 | 0.392 (0.010) | 0.512 | 0.500 (0.011) | 0.018 | 0.017 (0.001) |
| llm.4 | 0.406 | 0.395 (0.010) | 0.516 | 0.504 (0.011) | 0.019 | 0.017 (0.001) |
| llm.8 | 0.397 | 0.386 (0.009) | 0.504 | 0.492 (0.011) | 0.020 | 0.018 (0.001) |
| llm.12 | 0.387 | 0.376 (0.010) | 0.492 | 0.480 (0.011) | 0.019 | 0.017 (0.001) |
| llm.16 | 0.375 | 0.363 (0.011) | 0.476 | 0.462 (0.012) | 0.017 | 0.016 (0.001) |
| llm.20 | 0.355 | 0.342 (0.012) | 0.451 | 0.436 (0.014) | 0.014 | 0.014 (0.001) |
| llm.24 | 0.337 | 0.324 (0.011) | 0.428 | 0.414 (0.013) | 0.013 | 0.012 (0.001) |
| llm.28 | 0.322 | 0.310 (0.010) | 0.410 | 0.396 (0.012) | 0.012 | 0.011 (0.001) |
| llm.32 | 0.313 | 0.301 (0.010) | 0.398 | 0.385 (0.012) | 0.013 | 0.012 (0.001) |

Lens top-5 hit at image positions (LLM sites). v1 tuned and "logit, box" are seed 0 under box labels (e003); the v2 columns are under mask labels.

| site | v1 tuned lens | logit lens, box labels | v2 logit lens | v2 text-trained lens | v2 shuffled-class control, logit / text |
|---|---|---|---|---|---|
| llm.0 | 0.000 | 0.000 | 0.000 (0.000) | 0.004 (0.000) | 0.001 / 0.002 |
| llm.4 | 0.000 | 0.000 | 0.000 (0.000) | 0.004 (0.000) | 0.000 / 0.002 |
| llm.8 | 0.000 | 0.000 | 0.000 (0.000) | 0.002 (0.000) | 0.000 / 0.001 |
| llm.12 | 0.000 | 0.001 | 0.000 (0.000) | 0.002 (0.000) | 0.001 / 0.001 |
| llm.16 | 0.000 | 0.001 | 0.000 (0.000) | 0.001 (0.000) | 0.000 / 0.000 |
| llm.20 | 0.000 | 0.001 | 0.001 (0.000) | 0.000 (0.000) | 0.001 / 0.000 |
| llm.24 | 0.000 | 0.001 | 0.000 (0.000) | 0.000 (0.000) | 0.001 / 0.000 |
| llm.28 | 0.000 | 0.001 | 0.001 (0.000) | 0.000 (0.000) | 0.001 / 0.000 |
| llm.32 | 0.000 | 0.000 | 0.000 (0.000) | 0.000 (0.000) | 0.000 / 0.000 |

### IN1k ViT 224 (`prismatic_in1k_224px`)

Semantic. Box-label oracle macro-F1 0.571, mask-label oracle 0.613 / 0.586 / 0.596 at seeds 0 / 1 / 2; within-image majority, box 0.673, mask 0.724 / 0.738 / 0.736; within-image chance, box 0.352, mask 0.391 / 0.390 / 0.392.

| site | v1 macro-F1 | v2 macro-F1 | v1 accuracy | v2 accuracy | v1 within-image acc | v2 within-image acc | v1 margin | v2 margin |
|---|---|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.018 | 0.020 (0.002) | 0.154 | 0.291 (0.010) | 0.502 | 0.581 (0.002) | -0.171 | -0.152 (0.006) |
| vit.6 (encoder 25 %) | 0.171 | 0.219 (0.013) | 0.385 | 0.473 (0.010) | 0.619 | 0.719 (0.007) | -0.054 | -0.013 (0.002) |
| vit.12 (encoder 50 %) | 0.342 | 0.406 (0.014) | 0.558 | 0.649 (0.009) | 0.710 | 0.811 (0.008) | +0.037 | +0.079 (0.011) |
| vit.17 (encoder 75 %) | 0.491 | 0.545 (0.019) | 0.659 | 0.744 (0.012) | 0.755 | 0.853 (0.009) | +0.082 | +0.120 (0.012) |
| vit.23 (encoder 100 %) | 0.607 | 0.662 (0.018) | 0.725 | 0.804 (0.007) | 0.755 | 0.855 (0.009) | +0.082 | +0.122 (0.011) |
| llm.0 | 0.602 | 0.653 (0.010) | 0.719 | 0.805 (0.008) | 0.756 | 0.858 (0.006) | +0.083 | +0.125 (0.008) |
| llm.4 | 0.612 | 0.663 (0.011) | 0.732 | 0.813 (0.009) | 0.759 | 0.857 (0.010) | +0.086 | +0.125 (0.009) |
| llm.8 | 0.614 | 0.668 (0.009) | 0.737 | 0.821 (0.009) | 0.762 | 0.861 (0.010) | +0.089 | +0.128 (0.012) |
| llm.12 | 0.624 | 0.674 (0.008) | 0.743 | 0.824 (0.010) | 0.766 | 0.861 (0.012) | +0.092 | +0.129 (0.011) |
| llm.16 | 0.613 | 0.676 (0.010) | 0.743 | 0.826 (0.008) | 0.765 | 0.866 (0.009) | +0.092 | +0.134 (0.009) |
| llm.20 | 0.614 | 0.669 (0.010) | 0.741 | 0.822 (0.008) | 0.766 | 0.868 (0.007) | +0.093 | +0.136 (0.008) |
| llm.24 | 0.601 | 0.659 (0.010) | 0.734 | 0.815 (0.006) | 0.767 | 0.865 (0.007) | +0.094 | +0.132 (0.008) |
| llm.28 | 0.598 | 0.657 (0.018) | 0.732 | 0.811 (0.009) | 0.769 | 0.863 (0.007) | +0.095 | +0.130 (0.005) |
| llm.32 | 0.606 | 0.661 (0.013) | 0.738 | 0.816 (0.007) | 0.769 | 0.865 (0.007) | +0.096 | +0.132 (0.007) |

Dense (ridge). Cell-mean oracle R2 0.755 (e001). The v1 columns are the same ridge fit at seed 0, split after the fact in e003.

| site | v1 R2 | v2 R2 | v1 mean | v2 mean | v1 detail | v2 detail |
|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.995 | 0.995 (0.000) | 1.000 | 1.000 (0.000) | 0.978 | 0.979 (0.000) |
| vit.6 (encoder 25 %) | 0.919 | 0.918 (0.001) | 0.984 | 0.984 (0.000) | 0.717 | 0.717 (0.000) |
| vit.12 (encoder 50 %) | 0.779 | 0.777 (0.002) | 0.897 | 0.896 (0.002) | 0.415 | 0.415 (0.000) |
| vit.17 (encoder 75 %) | 0.640 | 0.636 (0.003) | 0.781 | 0.778 (0.004) | 0.205 | 0.206 (0.002) |
| vit.23 (encoder 100 %) | 0.498 | 0.494 (0.004) | 0.629 | 0.625 (0.004) | 0.095 | 0.096 (0.001) |
| llm.0 | 0.475 | 0.470 (0.005) | 0.604 | 0.598 (0.005) | 0.079 | 0.080 (0.002) |
| llm.4 | 0.487 | 0.483 (0.003) | 0.617 | 0.613 (0.003) | 0.086 | 0.087 (0.001) |
| llm.8 | 0.485 | 0.481 (0.003) | 0.615 | 0.612 (0.003) | 0.086 | 0.086 (0.001) |
| llm.12 | 0.480 | 0.474 (0.005) | 0.610 | 0.604 (0.006) | 0.080 | 0.080 (0.001) |
| llm.16 | 0.463 | 0.455 (0.007) | 0.591 | 0.582 (0.008) | 0.070 | 0.070 (0.001) |
| llm.20 | 0.432 | 0.424 (0.007) | 0.555 | 0.547 (0.008) | 0.051 | 0.051 (0.001) |
| llm.24 | 0.399 | 0.390 (0.008) | 0.516 | 0.506 (0.009) | 0.038 | 0.037 (0.001) |
| llm.28 | 0.380 | 0.371 (0.008) | 0.492 | 0.483 (0.010) | 0.033 | 0.032 (0.001) |
| llm.32 | 0.369 | 0.360 (0.008) | 0.480 | 0.470 (0.010) | 0.025 | 0.025 (0.001) |

Lens top-5 hit at image positions (LLM sites). v1 tuned and "logit, box" are seed 0 under box labels (e003); the v2 columns are under mask labels.

| site | v1 tuned lens | logit lens, box labels | v2 logit lens | v2 text-trained lens | v2 shuffled-class control, logit / text |
|---|---|---|---|---|---|
| llm.0 | 0.146 | 0.002 | 0.003 (0.000) | 0.024 (0.001) | 0.001 / 0.002 |
| llm.4 | 0.147 | 0.003 | 0.004 (0.001) | 0.014 (0.002) | 0.001 / 0.002 |
| llm.8 | 0.141 | 0.004 | 0.007 (0.000) | 0.018 (0.001) | 0.001 / 0.002 |
| llm.12 | 0.142 | 0.011 | 0.019 (0.001) | 0.101 (0.007) | 0.001 / 0.005 |
| llm.16 | 0.137 | 0.069 | 0.089 (0.005) | 0.146 (0.008) | 0.002 / 0.006 |
| llm.20 | 0.133 | 0.158 | 0.179 (0.010) | 0.119 (0.009) | 0.004 / 0.002 |
| llm.24 | 0.131 | 0.242 | 0.266 (0.014) | 0.124 (0.006) | 0.005 / 0.002 |
| llm.28 | 0.130 | 0.248 | 0.272 (0.014) | 0.191 (0.009) | 0.005 / 0.003 |
| llm.32 | 0.134 | 0.134 | 0.151 (0.008) | 0.151 (0.008) | 0.003 / 0.003 |

### CLIP 336 one-stage (`prismatic_one_stage`)

Semantic. Box-label oracle macro-F1 0.563, mask-label oracle 0.589 / 0.573 / 0.579 at seeds 0 / 1 / 2; within-image majority, box 0.680, mask 0.727 / 0.742 / 0.737; within-image chance, box 0.341, mask 0.366 / 0.358 / 0.363.

| site | v1 macro-F1 | v2 macro-F1 | v1 accuracy | v2 accuracy | v1 within-image acc | v2 within-image acc | v1 margin | v2 margin |
|---|---|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.014 | 0.021 (0.003) | 0.260 | 0.290 (0.010) | 0.514 | 0.570 (0.001) | -0.166 | -0.165 (0.007) |
| vit.6 (encoder 25 %) | 0.163 | 0.217 (0.014) | 0.384 | 0.472 (0.013) | 0.622 | 0.719 (0.003) | -0.058 | -0.016 (0.004) |
| vit.12 (encoder 50 %) | 0.380 | 0.466 (0.013) | 0.570 | 0.676 (0.010) | 0.734 | 0.838 (0.002) | +0.054 | +0.102 (0.008) |
| vit.17 (encoder 75 %) | 0.567 | 0.643 (0.007) | 0.684 | 0.775 (0.008) | 0.768 | 0.861 (0.006) | +0.088 | +0.126 (0.009) |
| vit.23 (encoder 100 %) | 0.577 | 0.656 (0.003) | 0.677 | 0.769 (0.005) | 0.752 | 0.844 (0.003) | +0.071 | +0.108 (0.008) |
| llm.0 | 0.577 | 0.649 (0.007) | 0.684 | 0.772 (0.003) | 0.746 | 0.843 (0.006) | +0.066 | +0.108 (0.006) |
| llm.4 | 0.612 | 0.688 (0.005) | 0.730 | 0.816 (0.003) | 0.767 | 0.863 (0.004) | +0.086 | +0.128 (0.006) |
| llm.8 | 0.625 | 0.692 (0.011) | 0.743 | 0.825 (0.004) | 0.777 | 0.870 (0.003) | +0.096 | +0.135 (0.005) |
| llm.12 | 0.621 | 0.691 (0.013) | 0.747 | 0.830 (0.005) | 0.792 | 0.885 (0.003) | +0.112 | +0.149 (0.005) |
| llm.16 | 0.615 | 0.687 (0.011) | 0.740 | 0.826 (0.004) | 0.796 | 0.886 (0.003) | +0.116 | +0.151 (0.006) |
| llm.20 | 0.629 | 0.702 (0.015) | 0.748 | 0.831 (0.003) | 0.796 | 0.887 (0.003) | +0.115 | +0.151 (0.006) |
| llm.24 | 0.632 | 0.706 (0.010) | 0.743 | 0.829 (0.004) | 0.792 | 0.884 (0.003) | +0.112 | +0.149 (0.007) |
| llm.28 | 0.635 | 0.708 (0.010) | 0.741 | 0.828 (0.003) | 0.790 | 0.883 (0.003) | +0.110 | +0.147 (0.007) |
| llm.32 | 0.640 | 0.710 (0.009) | 0.741 | 0.829 (0.004) | 0.790 | 0.882 (0.001) | +0.109 | +0.147 (0.007) |

Dense (ridge). Cell-mean oracle R2 0.835 (e001). The v1 columns are the same ridge fit at seed 0, split after the fact in e003.

| site | v1 R2 | v2 R2 | v1 mean | v2 mean | v1 detail | v2 detail |
|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.879 | 0.877 (0.002) | 0.891 | 0.888 (0.002) | 0.821 | 0.819 (0.002) |
| vit.6 (encoder 25 %) | 0.932 | 0.932 (0.001) | 0.982 | 0.981 (0.001) | 0.684 | 0.684 (0.000) |
| vit.12 (encoder 50 %) | 0.664 | 0.661 (0.002) | 0.766 | 0.764 (0.002) | 0.148 | 0.146 (0.002) |
| vit.17 (encoder 75 %) | 0.379 | 0.373 (0.007) | 0.445 | 0.438 (0.007) | 0.047 | 0.046 (0.001) |
| vit.23 (encoder 100 %) | 0.245 | 0.241 (0.006) | 0.289 | 0.285 (0.007) | 0.018 | 0.018 (0.001) |
| llm.0 | 0.262 | 0.256 (0.007) | 0.310 | 0.304 (0.008) | 0.018 | 0.017 (0.001) |
| llm.4 | 0.294 | 0.286 (0.007) | 0.348 | 0.339 (0.009) | 0.020 | 0.019 (0.001) |
| llm.8 | 0.301 | 0.293 (0.008) | 0.356 | 0.347 (0.009) | 0.020 | 0.019 (0.001) |
| llm.12 | 0.312 | 0.302 (0.009) | 0.370 | 0.358 (0.011) | 0.020 | 0.019 (0.001) |
| llm.16 | 0.327 | 0.318 (0.008) | 0.388 | 0.378 (0.009) | 0.018 | 0.017 (0.001) |
| llm.20 | 0.317 | 0.308 (0.008) | 0.376 | 0.366 (0.010) | 0.015 | 0.014 (0.001) |
| llm.24 | 0.302 | 0.292 (0.009) | 0.359 | 0.348 (0.011) | 0.013 | 0.012 (0.001) |
| llm.28 | 0.294 | 0.286 (0.008) | 0.350 | 0.340 (0.009) | 0.013 | 0.012 (0.002) |
| llm.32 | 0.293 | 0.283 (0.009) | 0.349 | 0.338 (0.010) | 0.011 | 0.010 (0.001) |

Lens top-5 hit at image positions (LLM sites). v1 tuned and "logit, box" are seed 0 under box labels (e003); the v2 columns are under mask labels.

| site | v1 tuned lens | logit lens, box labels | v2 logit lens | v2 text-trained lens | v2 shuffled-class control, logit / text |
|---|---|---|---|---|---|
| llm.0 | 0.096 | 0.002 | 0.002 (0.000) | 0.020 (0.002) | 0.001 / 0.002 |
| llm.4 | 0.097 | 0.002 | 0.003 (0.000) | 0.015 (0.001) | 0.002 / 0.001 |
| llm.8 | 0.095 | 0.018 | 0.025 (0.000) | 0.059 (0.002) | 0.002 / 0.003 |
| llm.12 | 0.092 | 0.010 | 0.013 (0.000) | 0.080 (0.004) | 0.001 / 0.005 |
| llm.16 | 0.089 | 0.032 | 0.037 (0.001) | 0.063 (0.003) | 0.001 / 0.003 |
| llm.20 | 0.091 | 0.150 | 0.171 (0.009) | 0.077 (0.005) | 0.003 / 0.001 |
| llm.24 | 0.094 | 0.214 | 0.243 (0.011) | 0.083 (0.005) | 0.004 / 0.001 |
| llm.28 | 0.096 | 0.199 | 0.226 (0.011) | 0.110 (0.005) | 0.004 / 0.002 |
| llm.32 | 0.097 | 0.097 | 0.117 (0.006) | 0.117 (0.006) | 0.002 / 0.002 |

### CLIP 336 full-ft (`prismatic_full_ft_one_stage`)

Semantic. Box-label oracle macro-F1 0.563, mask-label oracle 0.589 / 0.573 / 0.579 at seeds 0 / 1 / 2; within-image majority, box 0.680, mask 0.727 / 0.742 / 0.737; within-image chance, box 0.341, mask 0.366 / 0.358 / 0.363.

| site | v1 macro-F1 | v2 macro-F1 | v1 accuracy | v2 accuracy | v1 within-image acc | v2 within-image acc | v1 margin | v2 margin |
|---|---|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.013 | 0.021 (0.003) | 0.248 | 0.290 (0.010) | 0.513 | 0.570 (0.001) | -0.167 | -0.166 (0.007) |
| vit.6 (encoder 25 %) | 0.172 | 0.225 (0.010) | 0.394 | 0.481 (0.011) | 0.628 | 0.726 (0.004) | -0.052 | -0.010 (0.005) |
| vit.12 (encoder 50 %) | 0.401 | 0.465 (0.011) | 0.593 | 0.679 (0.016) | 0.743 | 0.839 (0.007) | +0.063 | +0.104 (0.007) |
| vit.17 (encoder 75 %) | 0.562 | 0.638 (0.004) | 0.693 | 0.778 (0.010) | 0.782 | 0.874 (0.006) | +0.102 | +0.139 (0.010) |
| vit.23 (encoder 100 %) | 0.564 | 0.641 (0.005) | 0.687 | 0.772 (0.008) | 0.769 | 0.866 (0.003) | +0.089 | +0.130 (0.007) |
| llm.0 | 0.554 | 0.633 (0.003) | 0.681 | 0.770 (0.007) | 0.767 | 0.864 (0.003) | +0.086 | +0.129 (0.007) |
| llm.4 | 0.590 | 0.670 (0.010) | 0.725 | 0.810 (0.008) | 0.779 | 0.876 (0.005) | +0.098 | +0.141 (0.004) |
| llm.8 | 0.611 | 0.679 (0.010) | 0.738 | 0.817 (0.005) | 0.783 | 0.876 (0.003) | +0.103 | +0.140 (0.005) |
| llm.12 | 0.600 | 0.674 (0.011) | 0.733 | 0.816 (0.007) | 0.792 | 0.883 (0.006) | +0.112 | +0.148 (0.010) |
| llm.16 | 0.595 | 0.666 (0.008) | 0.725 | 0.811 (0.005) | 0.793 | 0.887 (0.004) | +0.113 | +0.152 (0.007) |
| llm.20 | 0.620 | 0.696 (0.013) | 0.740 | 0.824 (0.005) | 0.798 | 0.888 (0.002) | +0.117 | +0.152 (0.008) |
| llm.24 | 0.629 | 0.707 (0.010) | 0.740 | 0.824 (0.004) | 0.795 | 0.886 (0.002) | +0.115 | +0.150 (0.008) |
| llm.28 | 0.636 | 0.711 (0.012) | 0.742 | 0.826 (0.003) | 0.794 | 0.885 (0.001) | +0.114 | +0.149 (0.008) |
| llm.32 | 0.644 | 0.717 (0.009) | 0.744 | 0.830 (0.002) | 0.793 | 0.885 (0.002) | +0.113 | +0.150 (0.009) |

Dense (ridge). Cell-mean oracle R2 0.835 (e001). The v1 columns are the same ridge fit at seed 0, split after the fact in e003.

| site | v1 R2 | v2 R2 | v1 mean | v2 mean | v1 detail | v2 detail |
|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.889 | 0.887 (0.002) | 0.900 | 0.898 (0.002) | 0.836 | 0.834 (0.002) |
| vit.6 (encoder 25 %) | 0.936 | 0.935 (0.001) | 0.981 | 0.980 (0.001) | 0.708 | 0.708 (0.000) |
| vit.12 (encoder 50 %) | 0.732 | 0.729 (0.003) | 0.836 | 0.834 (0.002) | 0.203 | 0.202 (0.001) |
| vit.17 (encoder 75 %) | 0.503 | 0.496 (0.007) | 0.588 | 0.582 (0.008) | 0.068 | 0.067 (0.001) |
| vit.23 (encoder 100 %) | 0.396 | 0.389 (0.008) | 0.467 | 0.459 (0.010) | 0.037 | 0.036 (0.001) |
| llm.0 | 0.415 | 0.408 (0.008) | 0.489 | 0.482 (0.009) | 0.039 | 0.038 (0.001) |
| llm.4 | 0.453 | 0.445 (0.007) | 0.534 | 0.525 (0.008) | 0.043 | 0.042 (0.001) |
| llm.8 | 0.433 | 0.424 (0.009) | 0.511 | 0.501 (0.010) | 0.039 | 0.038 (0.001) |
| llm.12 | 0.417 | 0.407 (0.009) | 0.493 | 0.482 (0.010) | 0.032 | 0.032 (0.000) |
| llm.16 | 0.402 | 0.392 (0.009) | 0.477 | 0.465 (0.011) | 0.027 | 0.027 (0.000) |
| llm.20 | 0.372 | 0.363 (0.009) | 0.441 | 0.431 (0.010) | 0.021 | 0.021 (0.001) |
| llm.24 | 0.350 | 0.341 (0.009) | 0.416 | 0.406 (0.011) | 0.018 | 0.017 (0.001) |
| llm.28 | 0.342 | 0.333 (0.009) | 0.406 | 0.397 (0.010) | 0.016 | 0.015 (0.001) |
| llm.32 | 0.342 | 0.333 (0.008) | 0.406 | 0.397 (0.010) | 0.015 | 0.014 (0.001) |

Lens top-5 hit at image positions (LLM sites). v1 tuned and "logit, box" are seed 0 under box labels (e003); the v2 columns are under mask labels.

| site | v1 tuned lens | logit lens, box labels | v2 logit lens | v2 text-trained lens | v2 shuffled-class control, logit / text |
|---|---|---|---|---|---|
| llm.0 | 0.084 | 0.001 | 0.001 (0.000) | 0.019 (0.000) | 0.000 / 0.002 |
| llm.4 | 0.086 | 0.003 | 0.004 (0.000) | 0.022 (0.001) | 0.000 / 0.001 |
| llm.8 | 0.086 | 0.017 | 0.024 (0.001) | 0.071 (0.003) | 0.001 / 0.004 |
| llm.12 | 0.084 | 0.010 | 0.014 (0.000) | 0.083 (0.004) | 0.001 / 0.004 |
| llm.16 | 0.082 | 0.028 | 0.034 (0.001) | 0.043 (0.002) | 0.001 / 0.002 |
| llm.20 | 0.085 | 0.125 | 0.142 (0.008) | 0.064 (0.005) | 0.002 / 0.001 |
| llm.24 | 0.088 | 0.197 | 0.220 (0.011) | 0.081 (0.004) | 0.003 / 0.001 |
| llm.28 | 0.092 | 0.187 | 0.211 (0.009) | 0.102 (0.006) | 0.003 / 0.002 |
| llm.32 | 0.094 | 0.094 | 0.109 (0.007) | 0.109 (0.007) | 0.002 / 0.002 |

### LLaVA-1.5 (`llava15_7b`)

Semantic. Box-label oracle macro-F1 0.581, mask-label oracle 0.607 / 0.591 / 0.599 at seeds 0 / 1 / 2; within-image majority, box 0.691, mask 0.741 / 0.754 / 0.748; within-image chance, box 0.357, mask 0.378 / 0.367 / 0.369.

| site | v1 macro-F1 | v2 macro-F1 | v1 accuracy | v2 accuracy | v1 within-image acc | v2 within-image acc | v1 margin | v2 margin |
|---|---|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.010 | 0.020 (0.002) | 0.271 | 0.289 (0.013) | 0.522 | 0.571 (0.006) | -0.169 | -0.177 (0.004) |
| vit.6 (encoder 25 %) | 0.111 | 0.228 (0.015) | 0.365 | 0.480 (0.011) | 0.609 | 0.724 (0.004) | -0.082 | -0.023 (0.003) |
| vit.12 (encoder 50 %) | 0.336 | 0.458 (0.016) | 0.528 | 0.666 (0.011) | 0.714 | 0.833 (0.001) | +0.023 | +0.085 (0.006) |
| vit.17 (encoder 75 %) | 0.526 | 0.633 (0.007) | 0.634 | 0.760 (0.008) | 0.742 | 0.846 (0.004) | +0.051 | +0.099 (0.007) |
| vit.23 (encoder 100 %) | 0.520 | 0.640 (0.007) | 0.618 | 0.749 (0.004) | 0.720 | 0.827 (0.003) | +0.029 | +0.079 (0.007) |
| llm.0 | 0.409 | 0.620 (0.009) | 0.508 | 0.745 (0.013) | 0.694 | 0.824 (0.003) | +0.003 | +0.077 (0.005) |
| llm.4 | 0.427 | 0.668 (0.011) | 0.547 | 0.804 (0.005) | 0.707 | 0.849 (0.006) | +0.016 | +0.101 (0.008) |
| llm.8 | 0.472 | 0.686 (0.010) | 0.607 | 0.817 (0.004) | 0.734 | 0.856 (0.004) | +0.043 | +0.109 (0.008) |
| llm.12 | 0.479 | 0.684 (0.010) | 0.616 | 0.821 (0.004) | 0.749 | 0.868 (0.005) | +0.058 | +0.121 (0.010) |
| llm.16 | 0.477 | 0.678 (0.014) | 0.619 | 0.816 (0.004) | 0.753 | 0.871 (0.001) | +0.062 | +0.123 (0.007) |
| llm.20 | 0.508 | 0.689 (0.013) | 0.639 | 0.819 (0.004) | 0.754 | 0.872 (0.004) | +0.062 | +0.125 (0.008) |
| llm.24 | 0.518 | 0.692 (0.008) | 0.644 | 0.816 (0.004) | 0.752 | 0.870 (0.004) | +0.061 | +0.123 (0.009) |
| llm.28 | 0.536 | 0.698 (0.010) | 0.650 | 0.818 (0.003) | 0.754 | 0.870 (0.004) | +0.062 | +0.122 (0.009) |
| llm.32 | 0.537 | 0.710 (0.012) | 0.647 | 0.828 (0.004) | 0.754 | 0.872 (0.001) | +0.063 | +0.124 (0.006) |

Dense (ridge). Cell-mean oracle R2 0.863 (e001). The v1 columns are the same ridge fit at seed 0, split after the fact in e003.

| site | v1 R2 | v2 R2 | v1 mean | v2 mean | v1 detail | v2 detail |
|---|---|---|---|---|---|---|
| vit.0 (encoder 0 %) | 0.880 | 0.878 (0.002) | 0.892 | 0.890 (0.002) | 0.806 | 0.805 (0.001) |
| vit.6 (encoder 25 %) | 0.942 | 0.941 (0.001) | 0.980 | 0.979 (0.000) | 0.704 | 0.703 (0.002) |
| vit.12 (encoder 50 %) | 0.647 | 0.644 (0.003) | 0.726 | 0.724 (0.003) | 0.145 | 0.143 (0.002) |
| vit.17 (encoder 75 %) | 0.346 | 0.341 (0.006) | 0.394 | 0.389 (0.007) | 0.045 | 0.043 (0.001) |
| vit.23 (encoder 100 %) | 0.225 | 0.221 (0.005) | 0.258 | 0.254 (0.006) | 0.017 | 0.016 (0.001) |
| llm.0 | 0.241 | 0.234 (0.006) | 0.276 | 0.269 (0.007) | 0.016 | 0.016 (0.001) |
| llm.4 | 0.284 | 0.277 (0.006) | 0.326 | 0.319 (0.007) | 0.017 | 0.017 (0.001) |
| llm.8 | 0.290 | 0.281 (0.008) | 0.333 | 0.323 (0.009) | 0.017 | 0.017 (0.001) |
| llm.12 | 0.287 | 0.278 (0.009) | 0.331 | 0.320 (0.010) | 0.016 | 0.015 (0.001) |
| llm.16 | 0.286 | 0.277 (0.008) | 0.329 | 0.319 (0.008) | 0.015 | 0.014 (0.001) |
| llm.20 | 0.271 | 0.262 (0.008) | 0.312 | 0.302 (0.009) | 0.012 | 0.012 (0.001) |
| llm.24 | 0.258 | 0.248 (0.009) | 0.298 | 0.286 (0.010) | 0.010 | 0.010 (0.001) |
| llm.28 | 0.253 | 0.243 (0.009) | 0.292 | 0.281 (0.010) | 0.009 | 0.008 (0.001) |
| llm.32 | 0.261 | 0.251 (0.009) | 0.301 | 0.290 (0.010) | 0.009 | 0.008 (0.001) |

Lens top-5 hit at image positions (LLM sites). v1 tuned and "logit, box" are seed 0 under box labels (e003); the v2 columns are under mask labels.

| site | v1 tuned lens | logit lens, box labels | v2 logit lens | v2 text-trained lens | v2 shuffled-class control, logit / text |
|---|---|---|---|---|---|
| llm.0 | 0.090 | 0.001 | 0.002 (0.000) | 0.029 (0.000) | 0.000 / 0.001 |
| llm.4 | 0.092 | 0.002 | 0.002 (0.000) | 0.021 (0.002) | 0.000 / 0.002 |
| llm.8 | 0.096 | 0.010 | 0.012 (0.002) | 0.037 (0.002) | 0.001 / 0.001 |
| llm.12 | 0.105 | 0.009 | 0.011 (0.001) | 0.082 (0.005) | 0.001 / 0.004 |
| llm.16 | 0.101 | 0.022 | 0.026 (0.001) | 0.061 (0.003) | 0.001 / 0.003 |
| llm.20 | 0.108 | 0.132 | 0.151 (0.009) | 0.082 (0.005) | 0.003 / 0.002 |
| llm.24 | 0.115 | 0.202 | 0.232 (0.012) | 0.114 (0.006) | 0.004 / 0.002 |
| llm.28 | 0.105 | 0.191 | 0.220 (0.010) | 0.149 (0.007) | 0.003 / 0.002 |
| llm.32 | 0.125 | 0.125 | 0.146 (0.007) | 0.146 (0.007) | 0.002 / 0.002 |

