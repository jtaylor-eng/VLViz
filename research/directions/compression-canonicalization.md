---
slug: compression-canonicalization
title: Do InternVL3.5-8B-Flash LLM layers geometrically canonicalize distinct 256-token
  and 64-token activation subspaces?
project: vlviz
type: direction
cluster: pitzer
status: paused
wake: on_jobs
budget_gpu_hours: 4
spent_gpu_hours: 0.75
max_jobs_in_flight: 4
jobs: []
jobs_archived:
- '58545246'
- '58546441'
last_wake: '2026-12-22T15:52:00'
next_id: 4
backend: null
model: null
effort: null
---
# Do InternVL3.5-8B-Flash LLM layers geometrically canonicalize distinct 256-token and 64-token activation subspaces?

Read first: `AGENTS.md`, `research/experiments/token-compression/REPORT.md`, and `research/experiments/token-compression/e006_subspace.py` (which established `W_dense` cosine `+0.0006 -> +0.8930`, `W_sem` cosine `+0.0857 -> +0.7421`, post-LN activation cosine `+0.4153 -> +0.7735`, and L2 norm ratio `4.098x -> 1.345x` on `OpenGVLab/InternVL3_5-8B-Flash`).

## Goal
Establish rigorously in **activation space**—not merely in ridge/logistic probe-weight space—whether `InternVL3.5-8B-Flash`'s LLM layers geometrically canonicalize the 256-token (`mlp1`) and distilled 64-token (`mlp2`) projector branches from `llm.0` to `llm.36`. Specifically, measure across all 9 LLM preset sites (`llm.0, 5, 9, 14, 18, 23, 27, 32, 36`) on paired 64-token (`force_64`) vs. $2\times 2$-pooled 256-token (`force_256`) activations on COCO `val2017` test (1,000 images, `split_seed=0`):
1. **Principal angles** ($\cos\theta_1, \dots, \cos\theta_k$, Grassmannian overlap $\frac{1}{k}\sum \cos^2\theta_i$) between top-$k$ PCA activation subspaces ($k \in \{16, 64, 256\}$) of `force_64` vs. pooled `force_256`.
2. **Regularized CCA / SVCCA / PWCCA** and **linear + whitened CKA** between paired token activations.
3. **Centered and variance-/L2-normalized cross-branch probe transfer** ($W_{256}$ applied to `force_64` after per-branch mean-centering and per-branch L2/std normalization, plus affine/orthogonal Procrustes alignment) to separate pure norm/offset scaling (`4.1x` ratio at `llm.0`) from genuine rotational/subspace misalignment.
4. **Task-variable alignment**: canonical correlation and Procrustes residual restricted to the top semantic (80-class) and dense (RGB) subspaces, plus paired bootstrap 95% CIs over images.

Settled when `research/experiments/compression-canonicalization/REPORT.md` reports all four activation-geometry metrics across depth with publication-quality PNGs and scored pre-registered predictions.

## Theory
In Axis 4 (`token-compression e006`), linear probe weights fit on `force_256` vs. `force_64` had near-zero cosine at `llm.0` (`+0.0006` dense, `+0.0857` semantic) and converged to `+0.8930` / `+0.7421` by `llm.36`. However, **near-zero cosine between fitted linear probe weights does not imply orthogonality of the underlying activation subspaces**: ridge/logistic weights depend on inverse feature covariance $\Sigma^{-1}$, so collinearity, anisotropy, or the `4.1x` norm ratio at `llm.0` can produce orthogonal weight vectors even on overlapping activation subspaces.
- **Hypothesis:** `mlp1` and `mlp2` truly inject into distinct, poorly aligned activation subspaces at `llm.0` (beyond pure mean/norm scaling), and Qwen3-8B's LLM layers progressively canonicalize them into a shared low-angle representational geometry by mid-to-late depth (`llm.14`–`llm.36`).
- **Strongest counter-argument:** Most of the `llm.0` zero-shot transfer catastrophe (`R² = -2403`) could be a trivial mean-offset + `4.1x` scale mismatch (since post-LN activation cosine is already `+0.4153` at `llm.0`!), meaning once centered and L2-normalized, `llm.0` activations might already share moderate principal-angle overlap and transfer cleanly. Measuring centered+normalized transfer and whitened CCA/CKA directly falsifies or confirms genuine geometric canonicalization.

## Hypothesis backlog
1. **e001 — Pitzer V100-32GB `fp16` parity smoke & throughput probe (50 test images).**
   - Inspect Pitzer GPU partitions/constraints (`sinfo`) and confirm 32 GB V100 node availability (`InternVL3.5-8B-Flash` needs `~20 GB` VRAM and will OOM on 16 GB V100s).
   - Run a 50-image forward pass of `InternVL3.5-8B-Flash` in `--arg dtype=float16` (`force_256` and `force_64` at `llm.0, 5, 14, 36`), verifying: zero `NaN`/`Inf`, exact parity against Ascend `bf16` reference (`e006_subspace.json`: `llm.0` norm ratio within `5%` of `4.10x`, post-LN act cos within `0.02` of `0.415`), and measured img/s + peak VRAM to size e002.
   - Prediction: Pitzer 32 GB V100 `fp16` runs cleanly with zero NaNs, matches Ascend `bf16` activation cosine within `<= 0.02`, peaks `<= 23 GB` VRAM, and runs `>= 0.8 img/s` (~`0.15 GPU-h` smoke): **80%**.
2. **e002 — Full 1k-image activation canonicalization audit across all 9 LLM sites (`split_seed=0`).**
   - Write self-contained `research/experiments/compression-canonicalization/canonicalize_audit.py` reusing `models/internvl35_flash/adapter.py` and saved `force_256`/`force_64` probes (or refitting lightweight ridge/logistic probes on standardized activations if saved Ascend `probes.pt` is on `/fs/scratch/PAS2836/jacktaylor/vlviz_runs`).
   - Compute across all 9 LLM sites (`llm.0, 5, 9, 14, 18, 23, 27, 32, 36`): (a) principal angles & Grassmannian similarity for $k \in \{16, 64, 256\}$; (b) linear CKA, whitened CKA, and regularized CCA (mean top-64 canonical correlation, SVCCA, PWCCA); (c) zero-shot $W_{256}\!\to\!\text{f64}$ transfer **raw vs. centered+L2-normalized vs. orthogonal Procrustes-aligned**; (d) semantic- and dense-subspace CCA; (e) 1,000-resample image-cluster bootstrap 95% CIs.
   - Predictions:
     - (i) Even after per-branch centering and L2-normalization, `llm.0` zero-shot $W_{256}\!\to\!\text{f64}$ dense $R^2_{\text{mean}}$ remains `>= 0.15` below native $W_{64}$ and semantic acc drops `>= 0.10`, proving mismatch is not merely norm/offset scaling (**70%**).
     - (ii) Mean top-64 Grassmannian overlap ($\frac{1}{64}\sum\cos^2\theta_i$) rises monotonically by `>= +0.25` from `llm.0` to `llm.32` (**75%**).
     - (iii) Regularized CCA / whitened CKA rises by `>= +0.20` from `llm.0` to `llm.18–36` (**75%**).
     - (iv) Orthogonal Procrustes alignment at `llm.0` recovers `>= 80%` of the centered+normalized transfer gap (testing whether `mlp1` and `mlp2` differ mainly by rotation vs. nonlinear distortion) (**65%**).
3. **e003 — Analysis, publication figures, and `REPORT.md` (CPU, 0 GPU-h).**
   - Generate multi-panel publication figure (principal-angle spectra, CCA/CKA depth curves, raw vs. centered-norm vs. Procrustes transfer curves) and write `research/experiments/compression-canonicalization/REPORT.md` with exact ICML-ready framing (whether to claim "geometric canonicalization" or qualify it).

## Constraints
- **May change:** `research/directions/compression-canonicalization.md`, `research/experiments/compression-canonicalization/**`.
- **May not change:** `src/vlviz/**`, `models/**`, root `pyproject.toml`, `AGENTS.md`, other direction dirs.
- **Cluster & hardware (Pitzer V100):**
  - Target `cluster: pitzer` (`ssh pitzer-agent`). First inspect available 32 GB V100 partitions/constraints via `sinfo`. **Never submit `InternVL3.5-8B-Flash` to 16 GB V100 nodes (will OOM).**
  - V100 (`sm_70`) lacks hardware `bfloat16`: always pass `--arg dtype=float16` on Pitzer and verify zero NaNs + numerical parity against Ascend `bf16` reference in e001 before full runs.
  - Use SSH remote (`git@github.com:jtaylor-eng/VLViz.git`) for OSC checkouts under `/fs/scratch/PAS2836/jacktaylor/wt/vlviz/compression-canonicalization`; reuse existing `/fs/scratch/PAS2836/jacktaylor/hf` cache (`HF_HUB_OFFLINE=1`) and `/fs/scratch/PAS2836/jacktaylor/vlviz_data`.
- **Per-experiment ceiling:** `<= 2.0 GPU-h`, `<= 2 h` walltime per job; total direction hard cap `4.0 GPU-h`.

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-12-22  created dormant targeting Pitzer V100-32GB (ICML P0.1: Axis 4 activation canonicalization audit)
2026-12-22 13:57  e001 submitted 58545246 (gpudebug-exp V100-32GB fp16 50-img parity smoke, torch 2.7.1+cu126 sm_70)
2026-12-22 14:57  e001 done 0_nan/max_dcos_ln=0.0066/1.165_img_s (3/3 hits, 0.02 GPU-h); e002 submitted 58546441 (gpu-exp 1k-img full activation canonicalization audit)
2026-12-22 15:52  e002 done G64_LN=0.374->0.869/llm0_cn_r2m=-223.4/aff_r2m=+0.442/llm0_cn_acc=0.244/proc=0.544/aff=0.647/max_dcos_ln=0.00066 (0.73 GPU-h); e003 done 2 PNGs + REPORT.md (0.0 GPU-h); paused: settled (all 4 goal metrics + figures + REPORT.md complete at 0.75/4.0 GPU-h)
