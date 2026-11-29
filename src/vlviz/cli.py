"""vlviz run | rescore | cache | textlens | check | select | recon | tokenmap | curves | heatmap. Run inside the model's env:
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
        "readouts": _csv(str), "sites": _csv(str), "site_preset": str, "views": _csv(str), "lambdas": _csv(float), "val_at": _csv(int),
        "lens_mode": _csv(str), "l2s": _csv(float),
        "limit": int, "train_limit": int, "patch": int, "lens_rank": int, "data_root": str,
    }  # fmt: skip
    for f in fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            r.add_argument(flag, action="store_true")
        else:
            r.add_argument(flag, type=kinds.get(f.name, type(f.default)), default=f.default)

    rs = sub.add_parser("rescore", help="score the test split again with the probes of finished runs (new metrics, no training)")
    rs.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    rs.add_argument("--arg", action="append", default=[], metavar="K=V", help="factory kwarg (repeatable)")
    rs.add_argument("--runs", required=True, type=_csv(str), help="run directories (probes.pt + manifest.json), comma separated; the model is loaded once")
    rs.add_argument("--out", required=True, help="output root; each run is written to <out>/<model>/<condition>/<prefix><tag>")
    rs.add_argument("--prefix", default="rs_", help="prepended to each run's tag")
    rs.add_argument("--lens-mode", type=_csv(str), default=("tuned", "logit"))
    rs.add_argument("--text-lens", default="", help="translators written by `vlviz textlens`, for lens mode text")
    rs.add_argument("--limit", type=int, help="cap the test images (smoke)")
    rs.add_argument("--data-root")

    ca = sub.add_parser("cache", help="store a few sites' activations at every image token (train/val/test) for offline probes")
    ca.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    ca.add_argument("--arg", action="append", default=[], metavar="K=V", help="factory kwarg (repeatable)")
    ca.add_argument("--sites", required=True, type=_csv(str))
    ca.add_argument("--out", required=True, help="output root; files go to <out>/<model name>/")
    ca.add_argument("--split-seed", type=int, default=0)
    ca.add_argument("--limit", type=int, help="cap images per split (smoke)")
    ca.add_argument("--res", type=int, default=224)
    ca.add_argument("--patch", type=int, help="target pixels per token side; default: nominal from square image")
    ca.add_argument("--data-root")

    tl = sub.add_parser("textlens", help="train tuned-lens translators on text (COCO train2017 captions by default), for --lens-mode text")
    tl.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    tl.add_argument("--arg", action="append", default=[], metavar="K=V", help="factory kwarg (repeatable)")
    tl.add_argument("--out", help="output file (state dict); a .json with the val KL goes next to it")
    tl.add_argument("--out-dir", help="runs root (writes <out-dir>/<adapter.name>/baseline/<tag>/lens.pt when --out is omitted)")
    tl.add_argument("--tag", default="", help="run tag paired with --out-dir")
    tl.add_argument("--sites", type=_csv(str), help="lens sites to train a translator for; default: all (or --site-preset)")
    tl.add_argument("--site-preset", help="named site subset ('14' or 'all') when --sites is omitted")
    tl.add_argument("--lrs", type=_csv(float), default=(1e-4, 3e-4, 1e-3, 3e-3), help="one translator set per rate, best per site on val captions")
    tl.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay on translators")
    tl.add_argument("--epochs", type=int, default=8)
    tl.add_argument("--batch", type=int, default=32, help="captions per step")
    tl.add_argument("--split-seed", type=int, default=0)
    tl.add_argument("--limit", type=int, help="cap images per split (smoke)")
    tl.add_argument("--data-root")
    tl.add_argument("--captions", help="captions json; default captions_train2017.json if present, else captions_val2017.json")

    k = sub.add_parser("check", help="acceptance test for an adapter (no dataset needed)")
    k.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    k.add_argument("--arg", action="append", default=[], metavar="K=V", help="factory kwarg (repeatable)")

    c = sub.add_parser("curves", help="readouts vs normalized depth across runs")
    c.add_argument("csv", nargs="+")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--view", default="none")
    c.add_argument("--stages", type=_csv(str), help="only these stages, e.g. llm (a figure holds at most 8 lines)")

    s = sub.add_parser("select", help="merge the learning-rate runs of the protocol: best run per site on val")
    s.add_argument("csv", nargs="+")
    s.add_argument("-o", "--out", required=True)

    h = sub.add_parser("heatmap", help="per-token metric on the image grid: rows = model stages, columns = depth")
    h.add_argument("csv", nargs="+")
    h.add_argument("-o", "--out", required=True)
    h.add_argument("--readout", default="dense")
    h.add_argument("--metric", default="r2")
    h.add_argument("--depths", type=_csv(float), default=(0, 0.25, 0.5, 0.75, 1))
    h.add_argument("--view", default="none")
    h.add_argument("--scale-stage", help="take the color bounds from this stage's rows only, e.g. llm")

    tm = sub.add_parser("tokenmap", help="sample images with each token's top-1 class and top-1 lens word, tinted by p(true)")
    tm.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    tm.add_argument("--arg", action="append", default=[], metavar="K=V", help="factory kwarg (repeatable)")
    tm.add_argument("--run", required=True, help="run directory holding probes.pt and manifest.json")
    tm.add_argument("-o", "--out", required=True, help="output directory, one PNG per (image, site)")
    tm.add_argument("--images", type=_csv(int), default=(0, 1), help="indices into the test split")
    tm.add_argument("--depths", type=_csv(float), default=(0.5, 1.0))
    tm.add_argument("--stage", help="stage to draw; default: the lens stage")
    tm.add_argument("--data-root")

    rc = sub.add_parser("recon", help="dense reconstructions of sample images across depth, from a run's ridge probes")
    rc.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    rc.add_argument("--arg", action="append", default=[], metavar="K=V", help="factory kwarg (repeatable)")
    rc.add_argument("--run", required=True, help="run directory holding probes.pt and manifest.json")
    rc.add_argument("-o", "--out", required=True, help="output directory, one PNG per image")
    rc.add_argument("--images", type=_csv(int), default=(0, 1), help="indices into the test split")
    rc.add_argument("--depths", type=_csv(float), default=(0, 0.25, 0.5, 0.75, 1))
    rc.add_argument("--data-root")

    a = ap.parse_args()
    if a.cmd == "run":
        from vlviz.run import run

        cfg = Config(**{f.name: getattr(a, f.name) for f in fields(Config)})
        run(_load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg)), cfg)
    elif a.cmd == "rescore":
        import json
        from dataclasses import replace

        from vlviz.run import run

        adapter = _load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg))
        known = {f.name for f in fields(Config)}
        for d in a.runs:
            old = json.loads((Path(d) / "manifest.json").read_text())["config"]
            cfg = Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in old.items() if k in known})
            run(adapter, replace(cfg, out=a.out, tag=a.prefix + cfg.tag, eval_from=d, resume=False, limit=a.limit, train_limit=None, data_root=a.data_root, lens_mode=a.lens_mode, text_lens=a.text_lens))
    elif a.cmd == "cache":
        from vlviz.cache import cache

        cache(_load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg)), a.out, a.sites, a.split_seed, a.limit, a.res, a.data_root, a.patch)
    elif a.cmd == "textlens":
        from vlviz.textlens import textlens

        textlens(
            _load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg)),
            a.out, a.sites, a.lrs, a.epochs, a.batch, a.split_seed, a.limit, a.data_root, a.captions,
            wd=a.wd, preset=a.site_preset, out_dir=a.out_dir, tag=a.tag,
        )
    elif a.cmd == "check":
        from vlviz.check import check

        raise SystemExit(0 if check(_load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg))) else 1)
    elif a.cmd == "recon":
        from vlviz.recon import reconstruct

        adapter = _load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg))
        reconstruct(adapter, a.run, a.out, a.images, a.depths, a.data_root)
    elif a.cmd == "tokenmap":
        from vlviz.tokenmap import tokenmaps

        adapter = _load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg))
        tokenmaps(adapter, a.run, a.out, a.images, a.depths, a.stage, a.data_root)
    elif a.cmd == "curves":
        from vlviz import plots

        plots.depth_curves(a.csv, a.out, view=a.view, stages=a.stages)
    elif a.cmd == "select":
        import json

        from vlviz import results

        print(json.dumps(results.select(a.csv, a.out), indent=1))
    else:
        from vlviz import plots

        plots.token_heatmaps(a.csv, a.out, a.readout, a.metric, a.depths, a.view, a.scale_stage)
