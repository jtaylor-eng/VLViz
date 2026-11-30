---
slug: continual-injection
title: Do Qwen3-VL DeepStack injections add low-level dense detail to early LLM layers
  without moving semantic or verbalizable readouts?
project: vlviz
type: direction
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 20
spent_gpu_hours: 7.24
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- '8809803'
- '8809804'
- '8809805'
- '8811893'
- '8811894'
- '8811895'
- '8812294'
- '8812295'
- '8812296'
- '8812297'
- '8813775'
- '8813776'
- '8813777'
- '8813778'
last_wake: '2026-11-30T02:17:00'
next_id: 6
backend: null
model: null
effort: null
---
# Do Qwen3-VL DeepStack injections add low-level dense detail to early LLM layers without moving semantic or verbalizable readouts?

Read first: `AGENTS.md` (Frozen protocol v2, adapter contract, standalone `slurm/textlens.sh` and `slurm/protocol_v2.sh`, OSC rules), `context/writeups/experiment_plan.tex` (§4.3 Continual Injection), and `research/experiments/readouts-v2/REPORT.md` (Axis 1 baselines).

## Goal
Dissect Qwen3-VL-8B's three DeepStack visual injections (ViT layers 8, 16, 24 merged into visual token positions after LLM layers 0, 1, 2) using the frozen v2 readouts across baseline, per-injection zero-ablation, mean-ablation, all-three ablation, probes on the injected vectors themselves (and residual stream immediately before/after each addition), and cross-image resample-patching. Settled when `research/experiments/continual-injection/REPORT.md` quantifies dense (`r2_mean`, `r2_detail`), semantic (`within_acc - within_major`, `macro_f1`), and lens (`lens_logit`, `lens_text`) effects across all conditions with PNGs and every prediction scored.

## Theory
From `experiment_plan.tex` §4.3: Axis 1 (`readouts-v2`) showed that by ViT 100% depth, `r2_detail` has already fallen to `0.015–0.04` (while at 25–50% ViT depth it is still `0.12–0.83`). Qwen3-VL-8B's DeepStack re-injects shallower ViT layers (8, 16, 24) directly into LLM layers 0, 1, 2.
- **Predictions:** (1) The shallowest injection (ViT layer 8 → after `llm.0`) carries high `r2_detail` (`>= 0.15`) and low semantic margin (`< +0.05`), causing a visible step-up in `r2_detail` across `llm.1–llm.3` that then decays with depth. (2) Zero- and mean-ablating all three injections drops `llm.1–llm.8` `r2_detail` by `>= 0.05` (and shortens the depth where dense signal survives) while changing late-LLM semantic margin and logit-lens peak by `< 0.03`. (3) Under cross-image resample-patching of the shallow injection, dense probes shift toward the donor image (`donor r2_mean/detail > host`) while semantic probes stay anchored on the host image.
- **Strongest counter-argument & confounds:** Ablation measures reliance of a DeepStack-trained model, not what a model trained without DeepStack encodes; zero-ablation can push activations off-distribution (mean-ablation controls for norm/bias shift); downstream LLM layers may exhibit compensatory self-repair, so check `llm.0,1,2,3,4` individually rather than only the coarse 14-site grid.

## Hypothesis backlog
1. **e001 — Qwen3-VL-8B adapter, DeepStack hooks & smoke.** Prefetch `Qwen/Qwen3-VL-8B-Instruct` on the login node. Build `models/qwen3vl/` implementing `Adapter` (including `encode_text`, `use_cache=False`, native dynamic-res/grid `Stage.boxes`, sites covering ViT + `llm.0,1,2,3,4,8,12,16,20,24,28,32,36` + injected vectors `ds.0,ds.1,ds.2`, and `conditions` for `zero_ds0/1/2/all` and `mean_ds0/1/2/all`). Inspect exact DeepStack layer indices in the HF model code (do not assume 8/16/24 without verifying in config!). Pass `vlviz check` (`OK`) and `LIMIT=300` `slurm/textlens.sh` + `slurm/protocol_v2.sh` smoke. Prediction: passes `vlviz check` without core edits to `src/vlviz/` and runs `>= 5 img/s` on A100 40 GB (65%).
2. **e002 — Baseline v2 run + injected-vector readout (`split_seed=0`).** Train one `captions_train2017` text lens (`slurm/textlens.sh`) on `llm.0,1,2,3,4,8,12,16,20,24,28,32` (all sites below final). Run full v2 (`split_seed=0`) on baseline with dense early-LLM sampling (`llm.0,1,2,3,4` included) plus the 3 merged injection vectors (`ds.0,1,2`). Also compute per-injection mean vectors on the train split for e003. Prediction: `r2_detail` steps up from `llm.0` to `llm.1–3` by `>= +0.05`, and `ds.0` has higher `r2_detail` and lower semantic margin than `ds.2` (70%).
3. **e003 — Zero-ablation & mean-ablation sweep (`split_seed=0`).** Reuse the baseline text lens (`LENS_TAG`). Run v2 on `mean_ds_all`, `zero_ds_all`, and individual `mean_ds0`, `mean_ds1`, `mean_ds2` (6 conditions; drop `zero_ds0/1/2` if `mean_ds_all` and `zero_ds_all` agree within `0.01`, or run `zero` only where they diverge). Prediction: `mean_ds_all` eliminates the `llm.1–3` `r2_detail` step-up (`delta <= -0.04`), while `llm.final` semantic margin drops `< 0.03` (65%).
4. **e004 — Cross-image resample-patching eval (`split_seed=0`, test split).** Axis-local eval script (`research/experiments/continual-injection/resample_patch.py`) loading baseline `probes.pt`: for each test image $i$, inject DeepStack feature $k \in \{0,1,2\}$ from donor image $(i+1)\bmod N$ and score baseline dense (`r2_mean`, `r2_detail`) and semantic (`within_acc`, `macro_f1`) probes against both host and donor targets at `llm.1,2,3,4,8,16,final`. Prediction: patching `ds.0` shifts `llm.1` dense predictions toward donor (`r2_detail` / `r2_mean` positive on donor) while semantic accuracy stays `> 0.60` on host (70%).
5. **e005 — Figures & final report.** Generate before/after step-up curves, ablation comparison PNGs, and resample-patching plots; write `research/experiments/continual-injection/REPORT.md`.

## Constraints
- **May change:** `models/qwen3vl/**`, `research/directions/continual-injection.md`, `research/experiments/continual-injection/**`.
- **May not change:** `src/vlviz/**` (unless strictly additive and unit-tested), root `pyproject.toml`, `AGENTS.md`, other model dirs.
- **Fixed protocol:** Frozen protocol v2 (`AGENTS.md`); early LLM layers (`llm.1,2,3`) added to `--sites` on top of the 14-site grid so DeepStack additions are resolved. Fixed baseline text lens reused across ablation conditions. Never mutate an OSC checkout with active jobs.
- **Per-job ceiling:** 2 GPU-h, 2 h walltime on `nextgen`; `debug-nextgen` for jobs `< 1 h`.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-11-29  created dormant from finalized v2 main (4271a3b)
2026-11-29 17:28  resumed: by user
2026-11-29 18:10  e001 submitted 8809803,8809804,8809805 (qwen3vl check + LIMIT=300 textlens + protocol_v2 smoke on debug-nextgen)
2026-11-29 20:28  e001 done (3/4 hit, ds.0 r2_detail=0.272 vs ds.2=0.056, pre.0->pre.1 +0.158, 0.32 GPU-h) | e002 submitted 8811893,8811894,8811895 (full 3k/1k/1k ds_means + 12-site textlens + 27-site baseline)
2026-11-29 22:15  e002 done (3/4 hit 1 partial, pre.0->llm.1 r2_detail +0.167 to 0.211, ds.0 0.309 vs ds.2 0.085, ds.2 macro_f1 0.686, 1.60 GPU-h) | e003 submitted 8812294,8812295,8812296,8812297 (mean_ds_all, zero_ds_all, mean_ds0, mean_ds1+mean_ds2 on nextgen)
2026-11-30 00:30  e003 done (2/4 hit 1 partial 1 miss, mean_ds_all llm.1 r2_detail 0.211->0.044 & llm.36 within_margin -0.0002, mean_ds0 bounces at llm.2 via ds.1 to 0.089, zero_ds_all bias shift +0.031 F1 / +0.083 logit_obj at llm.36, 2.98 GPU-h) | e004 submitted 8813775,8813776,8813777,8813778 (resample_patch smoke+full + zero_ds0 + zero_ds1+2)
2026-11-30 02:17  e004 done (3/4 hit, patch_ds0 llm.1 donor r2_detail +0.188 vs host -0.173 & p_donor 0.146, patch_ds_all llm.3 p_donor 0.679->llm.36 0.091 & llm.32 logit host 0.366 vs donor 0.031, zero_ds0-2 confirms shared mean bias cos +0.22..+0.25, 2.34 GPU-h) | e005 done (figures + REPORT.md) | paused: backlog complete and goal settled (7.24/20 GPU-h)
