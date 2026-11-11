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
   `encode`, `forward`, `tap`, `unembed`, `vocab`, optional `logits`, `conditions`.
   - `Stage.pos` indexes the activation flattened to `[-1, d]`; `Stage.boxes` are each
     token's xyxy cell normalized to the ORIGINAL image (account for crop, pad, resize).
   - `tap` may return a third element, a function mapping the hooked output to `[..., d]`.
   - Batch size is 1; one `forward` per image; a module hooked twice keeps its last call.
3. `vlviz check --adapter models/<name>/adapter.py:make [--arg k=v]` must print `OK`
   (needs the weights and a GPU; no dataset). Then a smoke: `vlviz run ... --limit 150`.
An adapter should not require edits to `src/vlviz`. If it does, keep the core change
small, additive and behind a default that leaves existing runs unchanged.

## Commands (run with the model project's env: `models/<name>/.venv/bin/vlviz`)
- `vlviz run --adapter path.py:make [--arg k=v] [--sites a,b] [--tag T] ...`: train and evaluate.
  Output: `<out>/<model name>/<condition>/<tag>/{metrics.csv, manifest.json, probes.pt}`.
- `vlviz select a.csv b.csv c.csv -o selected.csv`: best run per site on val.
- `vlviz curves`, `vlviz heatmap [--scale-stage llm]`: figures from CSVs (no GPU).
- `vlviz recon`, `vlviz tokenmap`: per-image figures from a run's `probes.pt` (GPU).

## Frozen protocol (do not change per model; tuned on LLaVA-1.5, 2026-11-11)
COCO val2017, fixed 3k/1k/1k split (`--split-seed 0`), 8 epochs, cosine decay, no weight
decay, accumulation 8, val scored after epochs 4 and 8 with the best checkpoint kept per
site, semantic LR in {1e-3, 3e-3, 1e-2} and lens LR in {1e-4, 3e-4, 1e-3} selected per site
on val, full-rank linear tuned lens trained at image positions, top-5 matching, test split
reported and never used for selection. `slurm/protocol.sh <model dir> <tag prefix> [args]`
submits the three runs; `vlviz select` merges them.

## OSC
Account PAS2836, cluster ascend. Data: `/fs/scratch/PAS2836/jacktaylor/vlviz_data`
(`VLVIZ_DATA`, set by `slurm/run.sh`). Runs: `/fs/scratch/PAS2836/jacktaylor/vlviz_runs`.
HF cache: `/fs/scratch/PAS2836/jacktaylor/hf` (prefetch on the login node; jobs are offline).
Each checkout needs its model env built once on the login node:
`cd models/<name> && ~/.local/bin/uv sync`. Submit from the checkout root; `slurm/run.sh`
refuses a dirty tree and logs the sha. Other subcommands: `sbatch --export=ALL,CMD=recon ...`.
Measured on an A100 40 GB with LLaVA-1.5-7B (576 image tokens): 14 sites, semantic + lens,
6.8 img/s train, 7.1 img/s eval, peak 15.8 GB; all 57 sites with dense, 3.0 img/s, 28.4 GB.
