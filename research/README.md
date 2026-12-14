# VLViz Research Archive

Consolidated index of all autonomous research directions (`research/directions/*.md`) and experiment logs (`research/experiments/<slug>/`) merged into `main`. Each direction folder preserves its full experiment records (`e001.md..eNNN.md`), generated `RESULTS.md`, closing `REPORT.md`, analysis scripts, and figures.

## Layout
- `directions/<slug>.md` — Direction briefs, hypotheses, constraints, and job logs.
- `experiments/<slug>/` — Per-experiment records, `RESULTS.md`, `REPORT.md`, `figures/`, and scripts.
- `../models/<name>/` — Isolated model-family `uv` projects and VLViz adapters merged from each direction.

## Directions Index (8 Directions · 48 Experiments · 91.7 GPU-h)

| Axis | Direction | Models / Adapters | Records | GPU-h | Links |
|---|---|---|---:|---:|---|
| Protocol | `readouts-v2` | `llava15`, `prismatic` (6 encoders) | 9 | 14.56 | [brief](directions/readouts-v2.md) · [report](experiments/readouts-v2/REPORT.md) · [results](experiments/readouts-v2/RESULTS.md) |
| Axis 1 · Encoder Prior | `encoder-prior` | `prismatic` (CLIP/SigLIP/DINOv2/IN1k 224, CLIP 336 frozen/full-ft) | 6 | 23.38 | [brief](directions/encoder-prior.md) · [report](experiments/encoder-prior/REPORT.md) · [results](experiments/encoder-prior/RESULTS.md) |
| Axis 2 · Input Integration | `input-integration` | `mini_internvl`, `mono_internvl`, `qwen3vl` (2B), `neo2b` | 6 | 9.28 | [brief](directions/input-integration.md) · [report](experiments/input-integration/REPORT.md) · [results](experiments/input-integration/RESULTS.md) |
| Axis 3 · Continual Injection | `continual-injection` | `qwen3vl` (8B DeepStack ablations & resample patching) | 5 | 7.24 | [brief](directions/continual-injection.md) · [report](experiments/continual-injection/REPORT.md) · [results](experiments/continual-injection/RESULTS.md) |
| Axis 4 · Token Compression | `token-compression` | `internvl35_flash` (`force_256`, `force_64`, `router`) | 6 | 8.30 | [brief](directions/token-compression.md) · [report](experiments/token-compression/REPORT.md) · [results](experiments/token-compression/RESULTS.md) |
| Axis 5 · Token Representation | `token-representation` | `janus_pro` (SigLIP vs. discrete VQ route) | 5 | 4.39 | [brief](directions/token-representation.md) · [report](experiments/token-representation/REPORT.md) · [results](experiments/token-representation/RESULTS.md) |
| Axis 6 · Output Objective | `output-objective` | `qwen3vl` (8B) vs. `hidream_o1` (8B generation-tuned) | 4 | 4.97 | [brief](directions/output-objective.md) · [report](experiments/output-objective/REPORT.md) · [results](experiments/output-objective/RESULTS.md) |
| Axis 7 · Sequence Mixing | `sequence-mixing` | `chameleon`, `neo2b`, `llava15` (flip & rotation controls) | 7 | 9.56 | [brief](directions/sequence-mixing.md) · [report](experiments/sequence-mixing/REPORT.md) · [results](experiments/sequence-mixing/RESULTS.md) |
