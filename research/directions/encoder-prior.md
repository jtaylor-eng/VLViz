---
slug: encoder-prior
title: Does the vision encoder's training objective set where the LLM holds semantic,
  dense and verbalizable image information?
project: vlviz_prismatic_preemptive
type: direction
cluster: ascend
status: done
wake: on_jobs
budget_gpu_hours: 45
spent_gpu_hours: 23.38
max_jobs_in_flight: 20
jobs: []
jobs_archived:
- 8528618
- 8528619
- 8528620
- 8528621
- 8528647
- 8528648
- 8528660
- 8528661
- 8528662
- 8528663
- 8528664
- 8528665
- 8528666
- 8528668
- 8528669
- 8528670
- 8528671
- 8528696
- 8528697
- 8528698
- 8528705
- 8528706
- 8528707
- 8528717
- 8528718
- 8528719
- 8528740
- 8528741
- 8528742
- 8528760
- 8528761
- 8528762
- 8528763
- 8528743
- 8528744
- 8528764
- 8528765
- 8528766
- 8528745
- 8528767
- 8528746
- 8528747
- 8528748
- 8528768
- 8528769
- 8533579
- 8528770
- 8528771
- 8533808
- 8533809
- 8534574
- 8530797
- 8531294
- 8532161
- 8532162
- 8536193
- 8536194
- 8536782
- 8536783
last_wake: '2026-11-12T01:40:13-05:00'
next_id: 7
model: claude-fable-5-2
effort: high
fallback_model: claude-opus-5-5
max_turns: 200
timeout_minutes: 90
wakes: 8
---
# Does the vision encoder's training objective set where the LLM holds semantic, dense and verbalizable image information?

**Hard deadline: 2026-11-12 14:30 EST.** These are preliminary results; a complete table from a
subset of layers by the deadline beats a fuller study after it. See "Schedule" below.

Read first: `AGENTS.md` (package, adapter contract, frozen protocol, OSC paths),
`context/writeups/experiment_plan.tex` section "Encoder Prior", `models/llava15/adapter.py`
(reference adapter). LLaVA reference numbers under the same protocol family:
`~/Desktop/research/VLViz/runs/sweep_llava15/RESULTS.md` (read-only, outside this worktree).

## Goal
Run the frozen VLViz probe protocol on six Prismatic VLM checkpoints that share the LLM
(Vicuna-v1.5-7B), data and recipe and differ only in the vision backbone, and report, per
checkpoint and normalized depth, the three readouts on the COCO test split:
semantic macro-F1 (and its shuffled-label control), dense R², and lens top-5 token hit,
object hit and KL. The direction is settled when the table, the figures and the scored
predictions below exist in `research/experiments/encoder-prior/REPORT.md`.

Checkpoints (hub repo `TRI-ML/prismatic-vlms`, public and ungated, folder names verified in
the hub listing on 2026-11-11):
- 224px set: `clip-224px+7b`, `siglip-224px+7b`, `dinov2-224px+7b`, `in1k-224px+7b`.
- CLIP 336px frozen vs fine-tuned pair: NOT verified. Candidates are `one-stage+7b` (frozen
  backbone) and `full-ft-one-stage+7b` (fine-tuned). Confirm from each folder's `config.json`
  and the repo README that the two differ only in whether the vision backbone was trained.
  If no clean pair exists, take the closest one and state the extra difference in the record.
How these load is also unverified: probably the `prismatic` package
(github.com/TRI-ML/prismatic-vlms), which may pin an old torch/transformers. Do not
characterize anything about Prismatic you have not read in its code or configs.

## Theory
Plan prediction (experiment_plan.tex, "Encoder Prior"): language-aligned backbones (CLIP,
SigLIP) enter the LLM already high on semantic recoverability and verbalizability; DINOv2 and
the ImageNet-supervised ViT start lower on verbalizability and higher on dense recoverability;
the LLM closes the semantic gap over depth but not the dense gap; fine-tuning the encoder
lowers dense recoverability at the encoder output.
Strongest counter-argument, from LLaVA-1.5 under this harness: verbalizability was flat
across LLM depth (top-5 token hit 0.105 to 0.115) and insensitive to every probe setting,
and dense R² was flat across the LLM (0.24 to 0.29) after falling inside the ViT (0.94 at 25%
depth to 0.23 at the last layer). If the LLM barely moves these readouts, the encoder alone
may set them and "the LLM closes the gap" would be false for semantic too.

## Hypothesis backlog
Work top to bottom, but submit 2 and 3 in the same wake once 1 has passed: do not wait for
one model's results before submitting the next model.
1. **e001, adapter + probe (debug-nextgen).** Write `models/prismatic/` (own uv project,
   `adapter.py`, `make(model_id=..., ...)`, `name` unique per checkpoint, e.g.
   `prismatic_clip224`). `vlviz check` prints OK on one checkpoint, then a 150-image smoke
   (`vlviz run --limit 150 --epochs 1 --sites <subset> --tag smoke --no-probes`) measures
   img/s and peak GPU memory. Prediction: check passes without core edits (60%); the 224px
   models run at or above LLaVA's 6.8 img/s on the 14-site subset because they have fewer
   image tokens (70%). Run check + smoke for the other checkpoints in the same or next wake
   (two debug jobs at a time); they share one adapter.
2. **e002, protocol on the four 224px checkpoints** (12 jobs, `slurm/protocol.sh`).
   Predictions, all on the test split after `vlviz select`:
   (a) at `llm.0`, semantic macro-F1 and lens top-5 token hit are both higher for CLIP and
   SigLIP than for DINOv2 and IN1K (65%);
   (b) at `llm.0`, dense R² is higher for DINOv2 and IN1K than for CLIP and SigLIP (60%);
   (c) the semantic gap between the two groups at the last LLM layer is less than half its
   size at `llm.0`, while the dense gap is not (50%).
3. **e003, protocol on the CLIP 336px frozen vs fine-tuned pair** (6 jobs). Prediction: dense
   R² at the last encoder layer is lower for the fine-tuned backbone (60%).
4. **e004, edge extension, only if triggered and only if it can finish before the deadline.**
   If more than one third of a readout's sites select the `lo` or the `hi` run for some
   checkpoint, submit one more run for that checkpoint one grid step further out (semantic
   3e-4 or 3e-2; lens 3e-5 or 3e-3; same other flags) and re-select. Otherwise record the
   counts and move on.
5. **e005, figures and report (desktop for CSV figures, debug-nextgen for the two GPU
   figure commands).** Per checkpoint: `vlviz select`. Across checkpoints: depth curves for
   the LLM stage (`--stages llm`, at most 8 lines per figure) and for the encoder stage,
   `vlviz heatmap --scale-stage llm` for dense R² and for lens top-5 hit, and
   `vlviz recon` + `vlviz tokenmap` on test images 0 and 1 for each checkpoint from the
   `mid` run's `probes.pt`. One summary table: checkpoint × depth {0, 25, 50, 75, 100%} per
   stage × readout. Score every prediction above. Then set `status: done`.

## Constraints
- **Frozen protocol. Do not change it per model.** `slurm/protocol.sh <model dir> <tag prefix>
  [vlviz run args]` encodes it: 8 epochs, cosine decay, no weight decay, accumulation 8, val
  scored after epochs 4 and 8 with the best checkpoint kept per site, semantic LR
  {1e-3, 3e-3, 1e-2} and lens LR {1e-4, 3e-4, 1e-3}, shuffled-label control on, dense ridge
  in the `mid` run. `vlviz select` picks, per site and readout, the best of the three runs on
  val. COCO val2017, fixed 3k/1k/1k split, seed 0 only, top-5 matching, full-rank linear
  lens, ridge only for dense (no MLP). Test is reported, never selected on.
- **Layer subset, the same normalized depths for every checkpoint**: encoder sites nearest
  {0, 25, 50, 75, 100%} of the layers the model actually reads (100% = the layer whose
  output feeds the projector), and LLM sites `llm.0, 4, 8, ..., 32`. Pass them with `--sites`.
- Files you may change: `models/prismatic/**`, `research/**`, new files under `slurm/`.
  Do not change `models/llava15/**`, the values in `slurm/protocol.sh`, or the root
  `pyproject.toml` dependencies. Change `src/vlviz/**` only if the adapter cannot be
  expressed otherwise; keep it additive with defaults that leave existing behaviour
  unchanged, and list every such change in the report. The Prismatic dependencies go in
  `models/prismatic/pyproject.toml` only; the env must still import `vlviz` (torch >= 2.15).
  If the upstream package's pins conflict, install it without its dependency pins or load
  the weights with your own minimal module code, and prove equivalence with `vlviz check`
  (it compares `unembed(final site)` with the model's own logits; implement `logits`).
- Token geometry must be right: `Stage.boxes` are in ORIGINAL image coordinates, so read
  each checkpoint's image transform (naive resize, letterbox or crop) from its config and
  encode it. Check where image tokens sit in the LLM sequence and that the prompt text
  comes after them.
- OSC: this direction's checkout only. Never touch `/fs/scratch/PAS2836/jacktaylor/VLViz`
  (the user has queued jobs that read it) or existing folders under `vlviz_runs/llava15_7b`.
  Build the env once on the login node (`cd models/prismatic && ~/.local/bin/uv sync`).
  Prefetch every weight a load needs on the login node (checkpoint folders, the base LLM
  tokenizer/config, timm backbones) with download commands, not by loading the model there;
  jobs run with `HF_HUB_OFFLINE=1`. No API keys and no agents on the cluster.
- Per job: at most 2.5 GPU-h and a 2:30 walltime request. All runs carry `--resume`, so a
  job killed at walltime is resubmitted with the identical command.
- Commit aggregate results only: for each run copy the header plus the `token_idx = -1`
  rows of `metrics.csv` and the `manifest.json` into `research/experiments/encoder-prior/`,
  plus figures (PNG). Per-token CSVs and `probes.pt` stay on scratch; fetch per-token CSVs
  to a gitignored folder when drawing heatmaps.

## Schedule (how to make the deadline)
- Measured cost model: one protocol run is about 28,000 forward passes (8 × 3000 train,
  2 × 1000 val-at, 1000 val, 1000 test). On LLaVA-1.5-7B with 576 image tokens and 14 sites
  that is about 70 min on an A100 40 GB. Re-estimate from the e001 smoke for each
  resolution before submitting. Expected total: 18 runs, 15 to 25 GPU-h.
- Partitions: `debug-nextgen` starts in seconds but the QOS runs only 2 jobs per user at
  once with a 1 h limit: use it for `check`, smokes and figure jobs. Put the 18 protocol runs
  on `nextgen` as independent 1-GPU jobs submitted all at once (`max_jobs_in_flight: 20`);
  short jobs usually leave the nextgen queue quickly by backfill, so request a tight
  walltime (about 1.5 × the measured estimate, never the 2:30 ceiling by default). Never
  serialize runs that could be pending in parallel.
- After submitting, look at `squeue --me --start`. If nextgen start estimates would push
  completion past 2026-11-12 10:00 EST, also route runs whose measured time is under 55 min
  through `debug-nextgen`, two at a time, and consider `quad` for the rest.
- Wakes fire when a listed job finishes (the loop ticks every 20 min). Keep every submitted
  job id in `jobs` so the next wake happens. A wake lasts at most 90 min: commit and push
  before long waits, and never sleep on the queue inside a wake.
- Triage if time is short, in this order: drop e004; drop `recon`/`tokenmap` figures; drop
  the 336px pair; never drop one of the four 224px checkpoints or the control.
- At 2026-11-12 11:30 EST at the latest, start e005 with whatever has finished, mark
  missing cells as "not finished", and write the report. Do not wait for stragglers.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-11-11 19:20  e001 done (adapter models/prismatic at 8c34045, no core edits; `vlviz check` OK on 6/6 checkpoints; caption sanity 6/6; smoke 8.3-9.4 img/s train at 224px, 5.5-6.3 at 336px, peak 17.5 GB; 0.33 GPU-h; predictions 4/4 hit; two adapter bugs fixed on the way: empty `downsampler` checkpoint entry, timm 0.9.10 hub import under huggingface_hub 2.4) | pair confirmed from config.json: one-stage+7b (stage finetune) vs full-ft-one-stage+7b (stage full-finetune), otherwise identical | e002 submitted 8528760-8528771 on debug-nextgen (12 runs, 1:00:00, two at a time, est. done ~01:00); first submitted on nextgen as 8528696-98, 8528705-07, 8528717-19, 8528740-42, cancelled unstarted when squeue --start showed 11:30-12:00 on 11-12 (fresh job: 16:04; quad: 11-13 19:31; debug-quad shares the 2-job debug QOS) | e003 submitted 8528743-8528748 on nextgen (6 runs, 2:15:00, est. start 05:00 for one, 11:30-11:48 for five) | est. cost 12 x 1.0 + 6 x 1.4 = 20 GPU-h of 44.7 left | next wake: TIMEOUT on a debug job = resubmit that run's identical protocol line (resumes); when a checkpoint has lo/mid/hi, run `vlviz select` and count lo/hi picks for the e004 trigger | USER DECISION (336px pair): (a) leave on nextgen, likely 'not finished' at the 11:30 cut; (b) after the 224px runs drain (~01:00), run each 336px run as two debug-nextgen segments (1 h + ~35 min resume, 12 debug jobs, done ~06:30) and cancel the nextgen twins. Recommend (b); it chops >1 h runs onto debug, which the OSC skill forbids in general, so the loop stays on (a) until told otherwise.
2026-11-11 20:32  e002 partial 2/12: clip-224px lo (8528760) and mid (8528761) COMPLETED, 48.6 min and 0.81 GPU-h each, 10.1 img/s train (smoke said 8.5, so a 224px run is ~49 min); clip-224px test, select over lo+mid only: semantic F1 0.575 llm.0 -> 0.644 llm.32 (control 0.011), dense R2 0.91 vit 25% -> 0.27 vit.23, 0.27-0.31 in the LLM, lens top-5 hit flat 0.119-0.128: same shape as LLaVA-1.5; predictions not scorable yet | e004 trigger pending clip hi (finishes ~20:52): so far semantic picks lo at 12/14 sites, lens picks mid at 8/9 | e003 running: 8528743/44 started 19:44, 6.8 img/s, ~65 min per run; squeue --start now 23:00, 06:00, 07:00, 08:30 for the other four, so the pair finishes ~10:00 and the earlier (a)/(b) decision is moot unless estimates slip past 09:30 | e005 opened early, submitted 8530797 (debug, recon+tokenmap for clip-224px, runs ~00:10 behind the e002 queue): refresh.sh (fetch, select, curves, heatmaps; CPU) works; found and fixed matplotlib missing from the Prismatic env (dev group, additive lock, `uv sync --frozen` on OSC while jobs ran, nothing replaced); OSC checkout moved 09b64c0 -> c7b3990 (no executed-code diff) | next_id stays 4: e004 is reserved for the edge extension and e005 exists, so after e004 set next_id 6 | est. total still ~18 GPU-h of 45 without e004 | USER DECISION (224px heatmaps): the 24-bin token grid aliases 16x16-token models (64 of 576 bins empty, stripes); (a) draw as is with a caption, (b) also a 2x2-pooled 12x12 version from a script under research/ (approximate), (c) additive `--pool` in vlviz heatmap (core edit). Default: (a), and (b) if time allows.
2026-11-11 21:06  e002 partial 4/12: clip-224px hi (8528762, 46.3 min, 0.77 GPU-h) and siglip-224px lo (8528763, 47.8 min, 0.80 GPU-h) COMPLETED; clip-224px selected over lo/mid/hi on test: semantic F1 0.575 llm.0 -> 0.644 llm.32 (control 0.011), dense R2 0.279 llm.0, 0.273 vit.23, lens top-5 hit 0.120-0.127; siglip lo-only is above clip lo on semantic F1 at every site past the patch embedding (0.599 vs 0.575 at llm.0) | e003 partial 2/6: one-stage lo (8528743, 66.3 min, 1.11 GPU-h) and mid (8528744, 69.4 min, 1.16 GPU-h) COMPLETED at 6.8-7.1 img/s; one-stage lo+mid on test: dense R2 0.245 at vit.23, semantic F1 0.577 llm.0 -> 0.640 llm.32, lens top-5 hit 0.089-0.097 (lower than clip-224px at every LLM site; noted in e003, untested); other four still pending on nextgen, squeue --start 03:30 for all, so the pair ends ~04:45 | e004 triggered for clip-224px (semantic lo 12/14, lens hi 6/9 incl. the llm.32 KL=0 tie, 5/8 without) and submitted 8531294 on debug-nextgen (p_ext: semantic 3e-4, lens 3e-3, 1:00:00, est. start ~00:10 behind six e002 runs and ep_figs, 0.8 GPU-h; nextgen --test-only said 11-12 15:20); OSC checkout c7b3990 -> 2862b7f (no executed-code diff) | finished-job total 5.79 GPU-h; est. remaining: e002 8 x 0.8 + e003 4 x 1.15 + e004 up to 6 runs (4 x 0.8 on debug, 2 x 1.15 on nextgen) = ~17 GPU-h, ~23 of 45 in total | next wake (siglip mid/hi, ~21:40): refresh.sh, siglip trigger check, add its p_ext line to e004 if fired; 336px p_ext runs exceed the debug limit and must go to nextgen, where a fresh job is estimated past the deadline: if one-stage or full-ft fires, record the counts and mark their extension 'not finished' unless nextgen estimates improve | next_id 6 (e004 and e005 exist)
2026-11-11 21:50  e002 partial 6/12: siglip-224px mid (8528764, 48.8 min, 0.81 GPU-h) and hi (8528765, 54.2 min, 0.90 GPU-h, slow epochs 4-7, 5.8 min inside the debug limit) COMPLETED; siglip-224px selected over lo/mid/hi on test: semantic F1 0.599 llm.0 -> 0.645 llm.32 (control 0.012; clip 0.575 -> 0.644), lens top-5 hit 0.126-0.131 (clip 0.120-0.127), dense R2 0.728 at vit.26 and 0.724 at llm.0, falling to 0.519 at llm.32 (clip 0.273 / 0.279 / 0.274) | finding: dense recoverability differs by 0.45 inside the language-aligned group, and the LLM does lower it for SigLIP (-0.21, mostly after llm.16), so prediction (b) now needs DINOv2 and IN1K above 0.72 at llm.0 (my estimate ~35%, recorded 60% is what gets scored) | e004: siglip trigger fired with the same counts as clip (semantic lo 12/14, lens hi 6/9), p_ext submitted 8532161 on debug-nextgen (semantic 3e-4, lens 3e-3, 1:00:00, start ~00:15) | e005: second figure job 8532162 (ep_figs, 0:40:00, the other five checkpoints, skips an id without p_mid/probes.pt) queued behind everything, start ~01:00; new research/experiments/encoder-prior/table.py prints the per-site markdown tables | e003: nothing finished; one-stage hi running since 21:14, all three full-ft runs started 21:45 on nextgen (estimate was 22:24), pair complete ~22:55 | OSC checkout 2862b7f -> e828350 (no executed-code diff) | 14 jobs in flight of 20; finished-job total 7.50 GPU-h; est. remaining: e002 6 x 0.85 + e003 4 x 1.15 + e004 2 queued x 0.85 + up to 2 more 224px x 0.85 and 2 336px x 1.15 + figures 0.3 = ~16 GPU-h, ~24 of 45 in total | next wake (dinov2 lo ~22:27, mid ~22:35; one-stage hi ~22:22): refresh.sh, one-stage trigger check (336px p_ext is 66-69 min, over the debug limit: `sbatch --test-only -p nextgen -t 1:30:00` first, submit there only if it would end before 2026-11-12 10:00), first cross-group look at dinov2 dense/semantic
2026-11-11 23:02  e003 done, 6/6 (full-ft lo/mid/hi 8528746-48 and one-stage hi 8528745 COMPLETED, 67-71 min each, 6.89 GPU-h for the record): dense R2 at vit.23 is HIGHER for the fine-tuned backbone, 0.396 vs 0.245 frozen (+0.15; higher at every site, +0.15 at llm.0, +0.05 at llm.32), so the prediction (lower, 60%) missed; semantic F1 0.013-0.023 lower from vit.23 to llm.16 and equal at llm.32 (0.644 vs 0.640); cost prediction hit | e002 partial 7/12: dinov2-224px lo (8528766, 53.0 min, 0.88 GPU-h) COMPLETED: lo-only semantic F1 0.656 at vit.23, 0.643 llm.0, 0.673 llm.32, above clip and siglip at every LLM site, and lens top-5 hit 1e-5 to 1e-4 at every LLM site (clip/siglip 0.12-0.13; control exactly 0; KL 0.37 at llm.0 vs 1.1): not a pipeline fault as far as check, caption sanity and the semantic probe at the same positions can tell, what the model ranks at image positions instead is unread until the dinov2 tokenmap (8532162); prediction (a) heading for a miss on its semantic half | dinov2 mid (8528767) TIMEOUT at 60.4 min in the final test pass (shared debug node a0126 at 5.9-9.8 img/s, mean 7.7 vs 9.6 for lo), first occurrence, epoch-8 checkpoint present: resubmitted identical line as 8533579 (-t 0:20:00, evaluation only) and moved ahead of the six older pending debug jobs with nice=7000 on those (own jobs only), so it runs at ~23:27 instead of ~01:30 and before figure job 8532162, which needs its probes.pt | e004: one-stage fired (semantic lo 12/14, lens hi 7/9) and full-ft fired (semantic lo 6/14, lens hi 6/9); p_ext submitted for both on nextgen, 8533808 and 8533809 (1:30:00, semantic 3e-4, lens 3e-3); test-only estimate is 2026-11-12 16:14, submitted anyway because the six e003 jobs started within 2.6 h against next-day estimates; unfinished at the 11:30 cut = 'not finished', unstarted = cancel | OSC checkout e828350 -> 3d97eae (no executed-code diff) | 11 jobs in flight of 20; finished-job total 14.01 GPU-h (e001 0.33, e002 6.79, e003 6.89); est. remaining: e002 4.2 (dinov2 hi + resume, in1k x3, mid resume) + e004 4.0 queued (2 x 0.85, 2 x 1.15) + up to 1.7 (dinov2, in1k p_ext) + figures 0.3 = ~10, ~24 of 45 in total | next wake (in1k lo ~23:27, dinov2 hi limit 23:31): refresh.sh; dinov2 hi is at 5.4-8.7 img/s and likely TIMEOUT in epoch 7 or the final evaluation: resubmit its identical line (-t 0:30:00 if only epoch 7 + evaluation are left); dinov2 dense R2 arrives with 8533579 (prediction (b) needs it above 0.724 at llm.0); when dinov2 has lo/mid/hi, its e004 trigger check (the lens readout is degenerate there, hit ~0: decide on val KL only and say so)
2026-11-11 23:45  e002 partial 9/12: dinov2-224px p_mid resume (8533579, COMPLETED, 4.8 min, 0.08 GPU-h) and in1k-224px lo (8528769, COMPLETED, 42.4 min, 0.71 GPU-h, 11.2 img/s) done; dinov2 dense R2 0.874 at vit.23, 0.838 at llm.0, 0.813 at llm.32 (siglip 0.728 / 0.724 / 0.519, clip 0.273 / 0.279 / 0.274): highest of the three and nearly flat through the LLM, so the 21:50 reading 'the LLM discards pixel detail where it gets a lot' holds for siglip only; dinov2 lens top-5 hit is ~0 in the mid run too (under 1e-4, KL 0.33); in1k lo-only: semantic F1 0.583 llm.0, peak 0.618 at llm.12, 0.606 at llm.32 (lowest of four at the end), lens top-5 hit 0.146 at llm.0 (highest of four), object hit 0.279 | predictions, unscored until in1k mid/hi: (a) heading for a miss (5 of 8 comparisons reversed: dinov2 semantic above both aligned models, in1k lens hit above both), (b) dinov2 clears siglip's 0.724, now rests on in1k dense, (c) semantic group gap is -0.026 at llm.0 (reversed sign) and +0.005 at llm.32 | dinov2 p_hi (8528768) TIMEOUT at 60.1 min in epoch 7 of 8 (1.00 GPU-h; slow shared node a0131, 5.4-8.3 img/s; in1k runs at 11.2 on the same node now), 7 epochs checkpointed: resubmitted identical line as 8534574 (-t 0:30:00, debug-nextgen, at 3d97eae, nice 0 so it runs ahead of the four nice-7000 jobs, ~00:15-00:35); second timeout in e002 but a different run, first one completed on resume | e004: 336px p_ext 8533808/8533809 started 25 s after submission against a test-only estimate of 16:14 next day (queue prediction hit), in epoch 5 of 8 at 23:41, end ~00:10; clip/siglip p_ext still pending | in1k mid (8528770) and hi (8528771) running since 23:31/23:33, end ~00:15 | no new experiment record this wake (e001-e005 cover the backlog; next_id stays 6); OSC checkout stays at 3d97eae (records-only commits since, nothing on the cluster needs them) | 9 jobs in flight of 20; finished-job total 15.80 GPU-h (e001 0.33, e002 8.58, e003 6.89); est. remaining: in1k mid/hi 1.45 + dinov2 hi resume 0.25 + 336px p_ext 2.35 + clip/siglip p_ext 1.7 + dinov2/in1k p_ext up to 1.6 + figures 0.3 = ~7.7, ~23.5 of 45 in total | next wake (336px p_ext ~00:10, in1k mid/hi ~00:15, dinov2 hi ~00:35): refresh.sh; score e002 (a)-(c) once in1k and dinov2 have lo/mid/hi and set it done; e004 trigger checks + p_ext for dinov2 and in1k; score the 336px p_ext predictions
2026-11-12 00:35  e002 done, 12/12 (in1k hi 8528771 42.5 min, in1k mid 8528770 56.2 min, dinov2 hi resume 8534574 10.9 min, all COMPLETED; the last two finished at 00:26-00:28, inside this wake; 10.41 GPU-h for the record): on test at llm.0 semantic F1 dinov2 0.643, siglip 0.599, in1k 0.583, clip 0.575; dense R2 dinov2 0.838, siglip 0.724, in1k 0.475, clip 0.279; lens top-5 hit in1k 0.146, siglip 0.131, clip 0.127, dinov2 1e-5 | predictions: (a) miss (3 of 8 comparisons hold), (b) miss (in1k dense is 0.249 below siglip), (c) hit as written but the semantic gap has the opposite sign at llm.0 (-0.026 -> +0.006; dense gap -0.155 -> -0.194) and the within-group spread (0.06) exceeds it, cost hit | the aligned / non-aligned grouping predicts none of the three readouts; dense falls through the LLM for siglip (-0.205) and in1k (-0.106), not for dinov2 (-0.025) or clip (-0.005); in1k semantic peaks at llm.12 (0.618) and ends lowest (0.606) | e004 partial 2/6: 336px p_ext 8533808 (66.95 min) and 8533809 (69.35 min) COMPLETED, 2.27 GPU-h: p_ext wins 0 of 14 semantic and 0 of 8 lens sites on both, selected test table identical to four decimals, so e003 stands; four 'wins N or more' predictions (45/45/20/40%) did not happen, table-stable and cost predictions hit | e004 triggers: dinov2 semantic lo 11/14 fired, lens not (mid 8/8); in1k semantic lo 12/14 and lens hi 4/8 fired; p_ext submitted 8536193 (dinov2, semantic 3e-4, lens 1e-3) and 8536194 (in1k, 3e-4 / 3e-3) on nextgen, 1:15:00, at c13a27d; --test-only said 11-14 11:18, squeue --start says 02:30; if still pending at the next wake with a debug slot free, cancel and resubmit the same line on debug (never both: shared output folder) | e005 partial: clip figure job 8530797 COMPLETED in 86 s, recon + tokenmap PNGs written with no core edit (both predictions hit), token geometry checked by eye on image 10977; per-image PNGs are 10 MB per checkpoint and stay on scratch for now (report: commit downscaled copies) | clip and siglip p_ext (8531294, 8532161) started 00:27 on debug, end ~01:17; figure job 8532162 (five checkpoints, with the dinov2 tokenmap) runs after them | OSC checkout 3d97eae -> c13a27d (no executed-code diff) | 5 jobs in flight of 20; finished-job total 19.92 GPU-h (e001 0.33, e002 10.41, e003 6.89, e004 2.27, e005 0.02); est. remaining: 4 p_ext 3.4 + figures 0.15 = ~3.6, ~23.5 of 45 in total | no new record (the dinov2 and in1k p_ext lines belong to e004; next_id stays 6) | next wake (~01:20): refresh.sh; clip and siglip p_ext sites-won and before/after tables, score their predictions; read the dinov2 tokenmap from 8532162 (what the model ranks at image positions) and write it into e002/e005; then e005's REPORT.md can be drafted from the final lo/mid/hi tables without waiting for the last two p_ext runs
2026-11-12 01:55  done. Finished: e004 clip/siglip/in1k/dinov2 p_ext (8531294 0.96, 8532161 0.81, 8536194 0.69, 8536193 0.76 GPU-h; semantic p_ext wins 1/1/4/4 of 14, lens 0/8 everywhere, largest selected change +0.019, e004 done 6/6); e005 ep_figs 8532162 (0.12 GPU-h, recon+tokenmap for the other five, dinov2 tokenmap shows digits/punctuation at image positions); e006 smoke_dense 8536782 + p_dense 8536783 (0.12 GPU-h): dinov2 dense R2 = corrected values within 5e-5 (vit.23 0.536, llm.0 0.403, llm.32 0.313; e002's 0.874/0.838/0.813 were the resume-path artifact), 4/4 predictions hit, e002 carries a correction note (b still miss, 2/4; c still hit as written) | REPORT.md written (summary table, 6 findings, all predictions scored, no cell 'not finished'), RESULTS.md regenerated, figures refreshed | status done: backlog empty, all 30 runs finished, 23.38 of 45 GPU-h | USER DECISION: resume-path fault in src/vlviz/run.py (dense R2 vs E[pix^2] after --resume): (a) apply the two-line fix (save y_mean with W) on main; (b) leave it and check logs for 'resumed from' before trusting dense R2
