# Prismatic VLMs (encoder-prior axis)

Adapter project for the Prismatic checkpoints (`TRI-ML/prismatic-vlms` on the Hugging Face hub).
Same layout as `models/llava15`: its own `pyproject.toml` depending on `vlviz` by path, and an
`adapter.py` whose `make(...)` returns an object satisfying `vlviz.adapter.Adapter`.
