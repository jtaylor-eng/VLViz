# VLViz

Measurement framework for where multimodal models encode perceptual information: three
readouts (semantic probe, dense ridge reconstruction, tuned-lens verbalizability) per
readout point ("site" = one layer of one stage, named `<stage>.<i>`, e.g. `llm.12`) and per
image token. Plan and predictions: `context/writeups/experiment_plan.tex`.

## Layout
- `src/vlviz/`: the package (core). Never imports a model class. `adapter.py` is the contract.
- `models/<name>/`: one uv project per model family (`pyproject.toml` with `vlviz` as an
  editable path dependency, `adapter.py` with `make(**kwargs) -> Adapter`). Model-specific
  code lives only here. `models/llava15` is the reference implementation.
- `slurm/run.sh`: one job = one `vlviz` command. `slurm/protocol.sh`: the frozen protocol.
- `datasets/`, `runs/`, `worktrees/`: gitignored.

## Adding a model
1. Copy the shape of `models/llava15` (pyproject, `adapter.py`). Pin whatever the model needs
   in that project only; do not add dependencies to the root `pyproject.toml`.
2. Implement the `Adapter` protocol (`src/vlviz/adapter.py`): `sites`, `lens_sites`,
   `encode`, `forward`, `tap`, `unembed`, `vocab`, optional `logits`, `encode_text` (needed
   by `vlviz textlens` — text-only forward with `stages["llm"].pos` listing non-BOS text
   positions), `conditions`.
   - `Stage.pos` indexes the activation flattened to `[-1, d]`; `Stage.boxes` are each
     token's xyxy cell normalized to the ORIGINAL image (account for crop, pad, resize).
   - `tap` may return a third element, a function mapping the hooked output to `[..., d]`.
   - Batch size is 1 for images; one `forward` per image; a module hooked twice keeps its last call.
   - Always pass `use_cache=False` to the LLM inside `forward` (avoids KV-cache VRAM waste).
3. `vlviz check --adapter models/<name>/adapter.py:make [--arg k=v]` must print `OK`
   (needs the weights and a GPU; no dataset; validates `encode_text` too when present).
   Then a smoke: `LIMIT=300 sbatch slurm/textlens.sh <name> smoke_tl` followed by
   `LIMIT=300 LENS_TAG=smoke_tl sbatch slurm/protocol_v2.sh <name> smoke 0`.
An adapter should not require edits to `src/vlviz`. If it does, keep the core change
small, additive and behind a default that leaves existing runs unchanged.

## Commands (run with the model project's env: `models/<name>/.venv/bin/vlviz`)
- `vlviz textlens --adapter path.py:make --out-dir <runs> --tag <T> --site-preset 14`: train
  text-only tuned-lens translators on `captions_train2017.json` (disjoint from COCO val2017).
- `vlviz run --adapter path.py:make [--arg k=v] [--site-preset 14 | --sites a,b] [--tag T] ...`:
  train and evaluate. Output: `<out>/<model name>/<condition>/<tag>/{metrics.csv, manifest.json, probes.pt}`.
- `vlviz rescore --adapter ... --runs <dir> --out <root>`: re-evaluate test split from saved `probes.pt`.
- `vlviz select a.csv b.csv c.csv -o selected.csv`: best run per site on val (v1 LR sweeps).
- `vlviz curves`, `vlviz heatmap [--scale-stage llm]`: figures from CSVs (no GPU; v2-aware).
- `vlviz recon`, `vlviz tokenmap`: per-image figures from a run's `probes.pt` (GPU; v2-aware).

## Frozen protocol v2 (do not change per model; finalized 2026-11-29 after `readouts-v2` + audits)
COCO val2017, fixed 3k/1k/1k split (`--split-seed 0`, or seeds `0,1,2` for final multi-seed tables;
compare models within a seed — paired seed std on Axis 1 is `0.003` median / `0.008` max for
within-image margin), one pass over train, `--site-preset 14` (0/25/50/75/100% per non-lens stage
+ 9 evenly spaced lens sites), test split reported and never used for selection.
- **Semantic:** COCO instance mask labels (`--labels mask --background exclude`, >=50% cell coverage),
  multinomial logistic regression by L-BFGS (`--semantic-solver logistic`, L2 in `{1e-1, 1e-2, 1e-3, 1e-4}`
  chosen per site on val macro-F1, 600 iterations per L2, warm start). Report `macro_f1` next to
  `oracle_macro_f1`, and `within_acc - within_major` as the local semantic metric.
- **Dense:** closed-form ridge (`--lambdas 1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1.0` chosen on val),
  deterministic nominal target patch size from a square image (`--patch` to override explicitly across
  compression ratios). Report `r2_mean` and `r2_detail` next to `r2` (and cell-mean oracle).
- **Lens:** `--lens-mode logit,text`. Train one text lens per model with `slurm/textlens.sh <model> <tag>`
  on `captions_train2017.json` (3k train / 1k val images, 8 epochs, LR in `{1e-4, 3e-4, 1e-3, 3e-3}`,
  weight decay `1e-2`, best per site on val captions). Aggregate `kl` excludes off-image padding bins.
  Top-5 matching with synonym fallback unchanged. The v1 image-position tuned lens is not reported.
- **Submission:** `slurm/textlens.sh <model> <lens_tag> [--arg ...]` then
  `LENS_TAG=<lens_tag> slurm/protocol_v2.sh <model> <tag> <seeds> [--arg ...]` (no `--resume` needed
  for single-pass v2; `--resume` is safe for multi-epoch v1 runs).
  Measured on A100 40 GB: 12–30 min/run at 196–256 tokens, 24–40 min at 576 tokens; peak GPU 17–24 GB;
  host RAM up to 50 GB (`protocol_v2.sh` requests 80 GB).

## OSC
Account PAS2836, cluster ascend. Data: `/fs/scratch/PAS2836/jacktaylor/vlviz_data`
(`VLVIZ_DATA`, set by `slurm/*.sh`; contains `COCO2017VAL/annotations/captions_train2017.json`).
Runs: `/fs/scratch/PAS2836/jacktaylor/vlviz_runs`. HF cache: `/fs/scratch/PAS2836/jacktaylor/hf`
(prefetch on the login node; jobs are offline). Each checkout needs its model env built once on the
login node: `cd models/<name> && ~/.local/bin/uv sync`. Submit from the checkout root; `slurm/*.sh`
refuses a dirty tree and logs the sha. **Never mutate a checkout with active Slurm jobs** — if jobs
are in flight, create a detached SHA worktree (`git worktree add --detach .sha/<sha> <sha>`) and pass
`REPO=...`. Other subcommands: `sbatch --export=ALL,CMD=recon slurm/run.sh <model> ...`.
