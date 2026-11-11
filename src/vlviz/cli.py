"""vlviz run | check | curves | heatmap. Run inside the model's env:
uv run --project models/llava15 vlviz run --adapter models/llava15/adapter.py:make"""

import argparse
import importlib.util
from dataclasses import fields
from pathlib import Path


def _load_factory(spec: str):
    path, _, name = spec.partition(":")
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, name or "make")


def _csv(cast):
    return lambda s: tuple(cast(x) for x in s.split(","))


def main() -> None:
    from vlviz.run import Config

    ap = argparse.ArgumentParser(prog="vlviz")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="train and evaluate all probes for one (model, condition)")
    r.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    r.add_argument("--arg", action="append", default=[], metavar="K=V", help="factory kwarg (repeatable)")
    kinds = {
        "readouts": _csv(str), "sites": _csv(str), "views": _csv(str), "lambdas": _csv(float),
        "limit": int, "train_limit": int, "patch": int, "lens_rank": int, "data_root": str,
    }  # fmt: skip
    for f in fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            r.add_argument(flag, action="store_true")
        else:
            r.add_argument(flag, type=kinds.get(f.name, type(f.default)), default=f.default)

    k = sub.add_parser("check", help="acceptance test for an adapter (no dataset needed)")
    k.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    k.add_argument("--arg", action="append", default=[], metavar="K=V", help="factory kwarg (repeatable)")

    c = sub.add_parser("curves", help="readouts vs normalized depth across runs")
    c.add_argument("csv", nargs="+")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--view", default="none")

    h = sub.add_parser("heatmap", help="per-token metric on the token grid, one panel per site")
    h.add_argument("csv")
    h.add_argument("-o", "--out", required=True)
    h.add_argument("--readout", default="dense")
    h.add_argument("--metric", default="r2")
    h.add_argument("--grid", type=_csv(int), help="h,w")
    h.add_argument("--sites", type=_csv(str))
    h.add_argument("--view", default="none")

    a = ap.parse_args()
    if a.cmd == "run":
        from vlviz.run import run

        cfg = Config(**{f.name: getattr(a, f.name) for f in fields(Config)})
        run(_load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg)), cfg)
    elif a.cmd == "check":
        from vlviz.check import check

        raise SystemExit(0 if check(_load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg))) else 1)
    elif a.cmd == "curves":
        from vlviz import plots

        plots.depth_curves(a.csv, a.out, view=a.view)
    else:
        from vlviz import plots

        plots.token_heatmaps(a.csv, a.out, a.readout, a.metric, a.grid, a.sites and list(a.sites), a.view)
