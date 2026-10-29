# Structure
jack-taylor@jack-taylor-B650-EAGLE-AX:~/Desktop/projects/VLViz$ tree -I '*.pyc|*.gz|*.whl|__pycache__'
.
├── context
│   ├── model_refs
│   ├── readme.md
│   └── writeups
│       ├── experiment_plan.tex
│       └── proposal.tex
├── dist
├── envs
├── pyproject.toml
├── README.md
├── slurm
├── src
│   └── vlviz
│       ├── adapters
│       │   └── llava_15_7b.py
│       ├── core
│       ├── data
│       └── __init__.py
└── uv.lock

12 directories, 8 files

# Description of Structure
* context/writeups - description of project and goals
* scr/vlviz/ - python package of framework
    * adapters - per model loading to apply harness to. One adapter per model, should at least: load the model, process images, expose perceptual encodings, tuned lens unembedding.
    * core - harness code for training probes, causal and attribution mechanisms.
    * data - loaders for dataset
