# encoder-prior: does the vision encoder's training objective set where the LLM holds semantic, dense and verbalizable image information?

Preliminary results, 2026-11-12 01:50 EST. All 30 planned runs finished; no cell is "not finished".
Records: e001 (adapter), e002 (four 224px checkpoints), e003 (CLIP 336px frozen vs fine-tuned),
e004 (LR grid edge extension), e005 (figures), e006 (dinov2 dense rerun). 23.38 GPU-h of 45.

## Setup
Six Prismatic VLMs (`TRI-ML/prismatic-vlms`), same LLM (Vicuna-v1.5-7B), data and recipe, differing
in the vision backbone: `clip-224px+7b`, `siglip-224px+7b`, `dinov2-224px+7b`, `in1k-224px+7b`, and
the CLIP ViT-L/336 pair `one-stage+7b` (backbone frozen) vs `full-ft-one-stage+7b` (backbone
trained; `config.json` differs only in the stage, e001). Adapter `models/prismatic/` (e001; `vlviz
check` OK on 6/6). Frozen VLViz protocol, unchanged: COCO val2017 3k/1k/1k split seed 0, 8 epochs,
cosine, accumulation 8, val at epochs 4 and 8, lo/mid/hi LR runs selected per site on val,
shuffled-label control, ridge dense readout, full-rank linear tuned lens, top-5 matching.
Sites: encoder layers nearest 0/25/50/75/100% of the layers read (100% = projector input) and
`llm.0, 4, ..., 32`. All numbers below are the test split of `vlviz select` over p_lo, p_mid, p_hi,
p_ext (e004) and, for dinov2 dense, p_dense (e006). One seed throughout.

Core changes to `src/vlviz`: **none**. New files: `models/prismatic/**`, `slurm/prismatic_figs.sh`,
`research/**`.

## Summary table (test; `python3 summary.py`)
Encoder columns are vit.0/6/12/17/23 (SigLIP so400m: vit.0/7/13/20/26); LLM columns llm.0/8/16/24/32.

**Semantic macro-F1**

| checkpoint | vit 0% | vit 25% | vit 50% | vit 75% | vit 100% | llm 0% | llm 25% | llm 50% | llm 75% | llm 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| CLIP ViT-L 224 | 0.016 | 0.158 | 0.391 | 0.582 | 0.593 | 0.590 | 0.624 | 0.615 | 0.635 | 0.644 |
| SigLIP so400m 224 | 0.017 | 0.279 | 0.477 | 0.616 | 0.628 | 0.607 | 0.632 | 0.634 | 0.641 | 0.645 |
| DINOv2 ViT-L 224 | 0.016 | 0.151 | 0.360 | 0.542 | 0.656 | 0.650 | 0.661 | 0.672 | 0.671 | 0.673 |
| IN1K ViT-L 224 | 0.018 | 0.171 | 0.342 | 0.491 | 0.607 | 0.602 | 0.614 | 0.613 | 0.601 | 0.606 |
| CLIP ViT-L 336, frozen | 0.014 | 0.163 | 0.380 | 0.567 | 0.577 | 0.577 | 0.625 | 0.615 | 0.632 | 0.640 |
| CLIP ViT-L 336, fine-tuned | 0.013 | 0.172 | 0.401 | 0.562 | 0.564 | 0.554 | 0.611 | 0.595 | 0.629 | 0.644 |

Shuffled-label control macro-F1: 0.010 to 0.013 at every cell of every checkpoint (chance level).

**Dense R2** (dinov2 from the unresumed `p_dense` run, e006)

| checkpoint | vit 0% | vit 25% | vit 50% | vit 75% | vit 100% | llm 0% | llm 25% | llm 50% | llm 75% | llm 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| CLIP ViT-L 224 | 0.871 | 0.908 | 0.664 | 0.416 | 0.273 | 0.279 | 0.305 | 0.314 | 0.288 | 0.274 |
| SigLIP so400m 224 | 0.996 | 0.857 | 0.776 | 0.739 | 0.728 | 0.724 | 0.725 | 0.696 | 0.601 | 0.519 |
| DINOv2 ViT-L 224 | 0.997 | 0.942 | 0.793 | 0.658 | 0.536 | 0.403 | 0.397 | 0.375 | 0.337 | 0.313 |
| IN1K ViT-L 224 | 0.995 | 0.919 | 0.779 | 0.640 | 0.498 | 0.475 | 0.485 | 0.463 | 0.399 | 0.369 |
| CLIP ViT-L 336, frozen | 0.879 | 0.932 | 0.664 | 0.379 | 0.245 | 0.262 | 0.301 | 0.327 | 0.302 | 0.293 |
| CLIP ViT-L 336, fine-tuned | 0.889 | 0.936 | 0.732 | 0.503 | 0.396 | 0.415 | 0.433 | 0.402 | 0.350 | 0.342 |

**Lens (LLM sites only; llm 100% is the model's own output, KL = 0 by construction)**

| checkpoint | top-5 hit 0% | 25% | 50% | 75% | 100% | object hit 0% | 100% | KL 0% | 50% | 75% |
|---|---|---|---|---|---|---|---|---|---|---|
| CLIP ViT-L 224 | 0.127 | 0.126 | 0.120 | 0.121 | 0.122 | 0.393 | 0.379 | 1.028 | 0.545 | 0.287 |
| SigLIP so400m 224 | 0.131 | 0.131 | 0.127 | 0.126 | 0.127 | 0.396 | 0.399 | 1.079 | 0.755 | 0.386 |
| DINOv2 ViT-L 224 | 1e-05 | 1e-05 | 3e-05 | 6e-05 | 1e-04 | 2e-04 | 0.001 | 0.333 | 0.264 | 0.150 |
| IN1K ViT-L 224 | 0.146 | 0.141 | 0.137 | 0.131 | 0.134 | 0.287 | 0.297 | 0.877 | 0.599 | 0.277 |
| CLIP ViT-L 336, frozen | 0.096 | 0.095 | 0.089 | 0.094 | 0.097 | 0.364 | 0.378 | 0.965 | 0.434 | 0.223 |
| CLIP ViT-L 336, fine-tuned | 0.084 | 0.086 | 0.082 | 0.088 | 0.094 | 0.391 | 0.412 | 0.731 | 0.341 | 0.165 |

Full tables (all 14 sites, all metrics): `agg/<model>/selected.csv`; `python3 table.py`.

## Findings
1. **The backbone sets all three readouts at the LLM input; "language-aligned or not" does not
   sort them.** At `llm.0` the six differ by 0.10 in semantic F1 (0.554 to 0.650), 0.46 in dense
   R2 (0.262 to 0.724) and four orders of magnitude in lens hit. The order is different for each
   readout: semantic dinov2 > siglip > in1k > clip; dense siglip > in1k > dinov2 > clip; lens
   in1k > siglip > clip > dinov2.
2. **The LLM moves semantic by a few hundredths and does not equalize it.** From `llm.0` to
   `llm.32`: +0.02 to +0.09 for five checkpoints, +0.004 for in1k (which peaks at llm.12, 0.624,
   then falls). Spread across the four 224px models: 0.060 at `llm.0`, 0.067 at `llm.32`.
3. **Dense recoverability falls inside the encoder for every backbone, and inside the LLM for
   every backbone except frozen CLIP.** `llm.0` to `llm.32`: siglip -0.205, in1k -0.106, fine-tuned
   CLIP -0.073, dinov2 -0.090; frozen CLIP -0.005 (224px) and +0.031 (336px). The LLaVA-1.5
   observation "dense is flat across the LLM" is a property of frozen CLIP ViT-L, not of the LLM.
   dinov2 also loses the most at the projector (0.536 -> 0.403).
4. **Verbalizability is flat in depth for every checkpoint** (top-5 hit range over 9 LLM sites at
   most 0.017) and set at the input. The ImageNet-supervised backbone, trained without text, has
   the highest token hit (0.146) and the lowest object hit of the five non-degenerate models
   (0.287). The 336px CLIP pair is lower on token hit than CLIP 224px (0.08-0.10 vs 0.12-0.13)
   while semantic and dense agree within 0.03: untested (token size, or a recipe difference).
5. **DINOv2 image tokens are not verbalized.** Lens top-5 hit 1e-5 to 1e-4 and object hit under
   0.001 at every LLM site, with the highest semantic F1 of all six. The `llm.32` tokenmap (the
   model's own next-token ranking at image positions; `figures/per_image/tokens_10977_llm32_dinov2_224px.png`)
   shows digits, punctuation, newlines and word pieces and no scene word on one image read by eye;
   CLIP and IN1K at the same image show `sink`, `tub`, `counter`, `mirror`. A linear probe reads
   the class best from the vectors whose output distribution names it least.
6. **Fine-tuning the CLIP backbone raised dense recoverability** (0.245 -> 0.396 at the projector
   input, higher at 13 of 13 sites past the patch embedding) and lowered semantic F1 by about 0.02
   up to llm.16, with the two meeting at llm.32 (e003).

## Predictions scored
| record | prediction | conf. | outcome |
|---|---|---|---|
| e001 | `vlviz check` OK without core edits | 60% | hit |
| e001 | 224px train at >= 6.8 img/s | 70% | hit |
| e001 | 336px within 25% of 6.8 img/s | 60% | hit |
| e001 | peak memory under 20 GB | 75% | hit |
| e002 (a) | at `llm.0` semantic F1 and lens hit both higher for CLIP, SigLIP than DINOv2, IN1K | 65% | miss (3 of 8 comparisons) |
| e002 (b) | at `llm.0` dense R2 higher for DINOv2, IN1K than CLIP, SigLIP | 60% | miss (2 of 4; SigLIP above both) |
| e002 (c) | semantic group gap at `llm.32` under half of `llm.0`, dense gap not | 50% | hit as written; semantic gap had the opposite sign (-0.028 -> +0.005), dense +0.063 -> +0.056, and within-group spread exceeds both |
| e002 | each run inside 1:30 | 80% | hit |
| e003 | dense R2 at vit.23 lower for the fine-tuned backbone | 60% | miss (0.396 vs 0.245, higher) |
| e003 | each run inside 2:15 | 75% | hit |
| e004 | `p_ext` wins N or more sites (11 site-count predictions over six checkpoints, 10% to 55%) | | none happened (semantic wins 0, 0, 1, 1, 4, 4 of 14; lens 0 of 8 everywhere) |
| e004 | dinov2 lens `p_ext` wins none | 90% | hit |
| e004 | selected table barely moves (six checkpoints) | 75% to 90% | 6 of 6 hit (max semantic change 0.019, lens 0) |
| e004 | cost (six runs) | 70% to 85% | 4 hit, 2 miss (clip 57 min on a slow node; dinov2 46 min, under its band) |
| e004 | queue: nextgen jobs start long before `--test-only` estimates (two predictions) | 60%, 65% | 2 of 2 hit |
| e005 | recon/tokenmap without core edits; under 5 min; all five without resubmission; cost | 55% to 75% | 4 of 4 hit |
| e006 | rerun R2 = corrected values within 0.003; variance; MSE; cost | 75% to 95% | 4 of 4 hit |

Plan-level verdict (experiment_plan.tex, Encoder Prior): "aligned backbones start higher on
semantic and verbalizability" fails (DINOv2 highest on semantic, IN1K on token hit); "DINOv2 and IN1K
start higher on dense" fails (SigLIP highest); "the LLM closes the semantic gap but not the dense
gap" holds only on the wording, because the groups' semantic gap starts with the other sign;
"fine-tuning lowers dense at the encoder output" fails for the one pair tested. The direction
doc's counter-argument ("the encoder alone may set the readouts") fits semantic and lens; for
dense it fits frozen CLIP only.

## Measurement issues found (for the user)
1. **Resume-path fault in `src/vlviz/run.py` (not fixed; core code).** On `--resume` the ridge
   is restored without `xty`/`n`, so `y_mean = 0` and dense R2 is computed against E[pix^2]
   instead of the variance. It inflated dinov2 dense R2 from 0.40 to 0.84 at `llm.0` before e006
   caught it. Fix suggestion: save `y_mean` with `W` in the checkpoint. Any dense run whose log
   says `resumed from` is affected, in any checkout. Decision for the user: (a) apply the two-line
   fix on main; (b) leave it and grep logs for `resumed from` before trusting dense R2.
2. **Heatmap aliasing at 224px.** `vlviz heatmap` bins tokens on a 24 x 24 grid; 16 x 16 (and
   14 x 14) token models leave holes and stripes. Heatmaps are drawn as is (option (a) in e005).
3. **LR grid edge.** The semantic probe picked the lowest rate at 11-12 of 14 sites on most
   checkpoints; one step further (3e-4) won 10 of 36 LLM cells on the 224px models by at most
   0.018 on val and changed reported cells by at most 0.019. Included in the tables above.

## Figures (`figures/`)
- `curves_llm.png`, `curves_vit.png`: three readouts vs normalized depth, six checkpoints.
- `heatmap_dense_r2.png`, `heatmap_lens_top5.png`: per-token maps on the image grid, LLM sites
  (224px models aliased, see above).
- `per_image/recon_10977_<model>.png`: ridge reconstructions of COCO image 10977 per site (60%
  scale); `per_image/tokens_10977_llm32_<model>.png`: semantic labels and top-1 lens tokens per
  image token at `llm.32` (50% scale). Originals for images 10977 and 248314, llm.16 and llm.32,
  on scratch: `/fs/scratch/PAS2836/jacktaylor/vlviz_runs/encoder_prior_figs/`.

## Limits
One seed; one checkpoint per backbone; 3k training images per probe; the backbones differ in
width, depth, patch size and token count (196, 256, 576 tokens), not only in the objective; no
noise estimate exists for differences of about 0.02 under this protocol.

## Cost
| record | GPU-h |
|---|---|
| e001 adapter, checks, smokes | 0.33 |
| e002 four 224px checkpoints, 12 runs | 10.41 |
| e003 336px pair, 6 runs | 6.89 |
| e004 six `p_ext` runs | 5.49 |
| e005 two figure jobs | 0.14 |
| e006 dinov2 dense rerun + smoke | 0.12 |
| total | 23.38 of 45 |
