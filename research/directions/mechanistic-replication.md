---
slug: mechanistic-replication
title: Do discrete-code perceptual contextualization and DeepStack representational
  recovery replicate on independent checkpoints?
project: vlviz
type: direction
cluster: pitzer
status: paused
wake: on_jobs
budget_gpu_hours: 10
spent_gpu_hours: 8.84
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- '58545417'
- '58545418'
- '58546508'
- '58546509'
- '58546915'
- '58546916'
- '58546917'
- '58546918'
- '58549588'
last_wake: '2026-12-22T20:28:00'
next_id: 8
backend: null
model: null
effort: null
---
# Do discrete-code perceptual contextualization and DeepStack representational recovery replicate on independent checkpoints?

Read first: `AGENTS.md`, `research/experiments/token-representation/REPORT.md` & `vq_decomp.py` (Axis 5 Janus VQ decomposition), `research/experiments/continual-injection/REPORT.md` & `resample_patch.py` (Axis 3 Qwen3-VL-8B DeepStack patching), and `research/experiments/sequence-mixing/REPORT.md` (Axis 7 Chameleon-7B setup).

## Goal
Provide independent cross-model replication and mechanistic dissection for our two flagship mechanistic case studies (directly addressing ICML PI feedback that single-model mechanistic claims need independent replication and causal disambiguation):
- **Track A — Independent Replication of Discrete-Code Perceptual Contextualization (`Chameleon-7B`):** Port `vq_decomp.py`'s exact four-way causal decomposition (exact 8,192-code empirical-Bayes lookup $\mathbb{E}[Y \mid c_i]$, 32-layer self-only LLM attention mask with zero image-to-image mixing, full causal LLM ridge, and 2048-GELU MLP control) to `nopperl/chameleon-7b-hf` (`32×32=1,024` discrete VQ tokens) across `vq.0, llm.0, 4, 8, 16, 32`. Does cross-token causal self-attention likewise drive local pixel-detail recovery in an independently trained discrete-VQ model?
- **Track B — Independent Replication & Mechanism Dissection of DeepStack Representational Recovery (`Qwen3-VL-2B` + `Qwen3-VL-8B`):**
  1. Replicate `resample_patch.py` (`patch_ds0`, `patch_ds1`, `patch_ds2`, `patch_all`, `mean_all`) on **`Qwen/Qwen3-VL-2B-Instruct`** (28-layer LLM, DeepStack at ViT blocks `5, 11, 17` $\to$ `llm.1..3`) to test whether transient early donor takeover (`llm.3`) followed by late host recovery replicates on a second checkpoint.
  2. Dissect **how** `Qwen3-VL-8B` (and `2B`) recovers host identity after `patch_all` (distinguishing the PI's competing hypotheses: **passive host-residual survival** vs. **attention-mediated contextual recovery**):
     - *Host-survival probe test:* Train a fresh linear probe on `patch_all` `llm.3` activations to predict **host** class vs. **donor** class — if host F1 remains high (`> 0.50`) even while the frozen baseline probe picks donor (`P_donor = 0.679`), then host identity survived in a distinct subspace of `llm.3`!
     - *Reverse-patching test:* Patch `llm.0` from the **donor** while keeping `ds.0..2` from the **host** (`patch_llm0_only`) — tests whether the model privileges the original `llm.0` input or whichever source provides 3/4 pathways!
     - *Post-injection attention-mask test:* Under `patch_all`, mask cross-token image-to-image attention from `llm.3` onward (`self_only_after_3`) — tests whether late recovery is driven by per-token FFNs/residual survival or cross-token scene consistency!

Settled when `research/experiments/mechanistic-replication/REPORT.md` completes both Track A and Track B with figures and scored pre-registered predictions.

## Theory
1. **Track A (`Chameleon-7B`):** In `Janus-Pro-7B`, causal cross-token self-attention accounted for `98.9%` of the `llm.0 -> llm.8` pixel-detail rebound (`R²_detail: 0.174 -> 0.428`). `Chameleon-7B` uses a completely different VQ-VAE (8,192 codes, `32×32` grid) and early-fusion next-token pretraining over mixed text+image documents.
   - *Strongest counter-argument:* Chameleon-7B is a base pretrained model whose late layers (`llm.16–32`) pivot sharply toward predicting the *next* VQ token (`t+1`, causing the right-edge scanline cliff in Axis 7), so its pixel rebound may peak earlier (`llm.4–8`) and decay faster than Janus-Pro's, or its 8k codebook might already encode more single-code detail.
2. **Track B (`Qwen3-VL-2B` & `8B` recovery mechanism):** In `Qwen3-VL-8B`, `patch_all` flipped `llm.3` semantics to the donor (`P_donor = 0.679`) before recovering back to the host at `llm.36` (`P_donor = 0.091`). Calling this "active self-correction" is premature until we separate (i) *passive residual survival* (host signal stayed intact in `llm.0`'s subspace while donor injections transiently dominated the frozen probe's top directions before decaying) from (ii) *active attention-driven recovery*.

## Hypothesis backlog
1. **e001 — Parity smokes & environment checks (`Chameleon-7B` on Pitzer V100-32GB `fp16`; `Qwen3-VL-2B` on desktop `gpu-run` `bf16` or Pitzer).**
   - Inspect Pitzer 32 GB V100 availability (`sinfo`).
   - Verify `Chameleon-7B` (`--arg dtype=float16` on Pitzer 32 GB V100) on 50 test images: zero NaNs, `vq.0`/`llm.0`/`llm.8` dense `R²_detail` matches saved Ascend `bf16` (`sequence-mixing`) within `<= 0.01`, and verify self-only attention mask leaves token 0 identical (`max_abs_diff <= 1e-3`).
   - Verify `Qwen3-VL-2B-Instruct` DeepStack extraction + resample-patching parity (`none` vs. saved `input-integration` `llm.1` `r2_detail`) on 50 test images (can run locally via `gpu-run` in `bf16`, `< 10 GB` VRAM!).
   - Prediction: Both smokes pass cleanly (`<= 0.4 GPU-h` Pitzer + local desktop smoke): **85%**.
2. **e002 — Track A full `Chameleon-7B` causal VQ decomposition (1k test images, `split_seed=0`).**
   - Run exact 8,192-code lookup $\mathbb{E}[Y \mid c_i]$ (fit on 3k train, scored on 1k test), `llm.0`, 32-layer self-only attention mask (`llm.4, 8, 16`), full causal LLM ridge (`llm.4, 8, 16, 32`), and 2048-GELU MLP control (`vq.0, llm.0, 8, 32`).
   - Predictions:
     - (a) Full causal `Chameleon-7B` rebounds sharply in `R²_detail` from `llm.0` to `llm.4–8` by `>= +0.10` (**80%**).
     - (b) Cross-token causal self-attention accounts for `>= 85%` of the `llm.0 -> peak` `R²_detail` jump (self-only LLM mask stays within `+0.02` of single-code lookup ceiling) (**85%**).
     - (c) Unlike Janus-Pro (which retains detail through `llm.30`), Chameleon's `llm.32` detail drops noticeably below its `llm.8` peak as late layers shift to next-token `t+1` prediction (**70%**).
3. **e003 — Track B1: `Qwen3-VL-2B` DeepStack resample-patching replication (~987 exact-grid test pairs, `split_seed=0`).**
   - Run baseline probes (or reuse saved `input-integration` `probes.pt` if on scratch!) + `resample_patch.py` on `Qwen3-VL-2B` across `none, patch_ds0, patch_ds1, patch_ds2, patch_all, mean_all` (fits on desktop `gpu-run` in `bf16` or Pitzer 16/32 GB V100!).
   - Predictions:
     - (a) `patch_ds0` flips `llm.1` dense detail to donor (`donor R²_detail > +0.10`, `host < 0`) while keeping `llm.1` semantics host-anchored (`P_donor < 0.25`) (**80%**).
     - (b) `patch_all` causes transient donor semantic shift at `llm.3` (`P_donor >= 0.40`) followed by strong host recovery by `llm.28` (`P_donor <= 0.15`, `llm.25` logit hit stays host-locked) (**75%**).
4. **e004 — Track B2: Causal mechanism dissection of DeepStack recovery on `Qwen3-VL-8B` (Pitzer V100-32GB `fp16`, 50-img parity check first) & `Qwen3-VL-2B`.**
   - Run three diagnostic interventions on the exact same 987 grid-matched pairs:
     1. *Retrained host-vs-donor probe at `patch_all` `llm.3`* (tests passive host-residual survival inside `llm.3`).
     2. *Reverse patching (`patch_llm0_only`: donor `llm.0` + host `ds.0..2`)* (tests whether late layers always converge to `llm.0` vs. majority of pathways).
     3. *Post-injection self-only attention (`patch_all` + zero image-to-image attention for layers `3..L-1`)* (tests whether recovery requires cross-token attention or occurs per-token from the residual stream).
   - Predictions:
     - (a) A retrained probe on `patch_all` `llm.3` still recovers host macro-F1 `>= 0.50` (proving passive host survival in a distinct subspace even when the frozen probe reads donor) (**75%**).
     - (b) Under `patch_llm0_only`, late `llm.36` semantics follow `llm.0` (the donor!), showing the LLM privileges the main `llm.0` stream rather than detecting anomalous `ds.*` injections (**70%**).
     - (c) Masking cross-token image attention after `llm.3` preserves `>= 60%` of the host recovery (indicating primarily per-token residual dominance rather than global scene-consistency error correction) (**60%**).
5. **e005 — Synthesis figures & `REPORT.md` (CPU, 0 GPU-h).**

## Constraints
- **May change:** `research/directions/mechanistic-replication.md`, `research/experiments/mechanistic-replication/**`.
- **May not change:** `src/vlviz/**`, `models/**`, root `pyproject.toml`, `AGENTS.md`, other direction dirs (keep all custom hooks/scripts self-contained under `research/experiments/mechanistic-replication/`).
- **Cluster & hardware (Pitzer V100 + Desktop `gpu-run`):**
  - Target `cluster: pitzer` for 7B–8B models (`Chameleon-7B`, `Qwen3-VL-8B`) — **MUST request 32 GB V100 nodes** and pass `--arg dtype=float16`, gated by a 50-image `fp16` vs. saved Ascend `bf16` parity check!
  - For `Qwen3-VL-2B` (`~8 GB` VRAM), prefer local desktop `gpu-run` (RTX 4070 Ti Super 16 GB, native `bf16`, outside 19:00–01:00, 20-min job cap) for fast checks/evals, or Pitzer 16/32 GB V100 for longer runs.
  - Reuse existing `/fs/scratch/PAS2836/jacktaylor/hf` cache (`HF_HUB_OFFLINE=1`) and `/fs/scratch/PAS2836/jacktaylor/vlviz_data`; SSH remote `git@github.com:jtaylor-eng/VLViz.git`.
- **Per-experiment ceiling:** `<= 2.5 GPU-h`, `<= 3 h` walltime per Pitzer job; total direction hard cap `10.0 GPU-h`.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-12-22  created dormant targeting Pitzer V100-32GB + desktop 2B (ICML P0.2: Chameleon VQ + Qwen3-2B/8B DeepStack replication & recovery dissection)
2026-12-22 14:07  e001 submitted 58545417,58545418 (Pitzer gpudebug-exp V100-32GB fp16 parity smokes: Chameleon-7B + Qwen3-VL-2B/8B)
2026-12-22 15:02  e001 failed (cham llm.32 fp16 overflow; qwen3 transformers-4.57 in-place _deepstack_process) | e002 submitted 58546508,58546509 (cham fp32_from=12; qwen3 out-of-place deepstack fix)
2026-12-22 15:36  e002 done (0 NaN, cham llm.32 parity +0.0002, 2B/8B hooks+parity pass, 2B preview pD 0.67->0.07) | e003-e006 submitted 58546915,58546916,58546917,58546918 (full Track A cham vq_decomp+MLP & Track B 2B+8B dissection)
2026-12-22 17:08  e003,e005,e006 done (cham attn_share 100.2-103.2%; 2B/8B B1+B2 all 14/14 preds HIT: orthogonal host survival F1=0.564/0.596 cos=+0.027/+0.029, mirror patch_llm0 pD->0.944/0.924, self_after_3 74.3/81.9% raw & 87.5/88.7% adj recovery) | waiting on e004 (58546916) before Track A fig & REPORT.md
2026-12-22 18:27  e004 failed (TIMEOUT 2.75h after 5/6 sites: vq.0/vq_quant/llm.0/8/16 MLP = 0.140/0.065/0.064/0.427/0.475, llm.32 cut off) | e007 submitted 58549588 (single-site llm.32 MLP + GPU-resident X_train + t+1 shift ridge, est 1.62 GPU-h)
2026-12-22 20:28  e007 done (1.74 GPU-h, 0 NaN; cham llm.32 detail_ridge=0.1244, detail_mlp=0.1053 [-77.8% genuine erasure vs Janus 98.1% retention], t+1 same_row=0.1562 > t, right_edge t=-0.024 -> t+1=+0.128) | paused: direction settled (Track A + Track B complete, 8/8 brief preds HIT, REPORT.md & 3 figures written, 8.84/10.0 GPU-h)
