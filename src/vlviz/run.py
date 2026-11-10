"""One run = one (model, condition): stream forward passes, train all probes at all
sites online, evaluate, write a long-format metrics table."""

import json
import random
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from vlviz import results
from vlviz.adapter import Adapter, stage_of
from vlviz.core import geometry, tuned_lens
from vlviz.core.controls import control_labels
from vlviz.core.dense import Ridge
from vlviz.core.semantic import LinearProbes, confusion, macro_f1
from vlviz.data.coco import Coco
from vlviz.data.transforms import VIEWS, canonical
from vlviz.hooks import capture


@dataclass
class Config:
    out: str = "runs"
    condition: str = "baseline"
    readouts: tuple[str, ...] = ("semantic", "dense", "lens")
    sites: tuple[str, ...] | None = None  # subset of adapter.sites; None = all
    views: tuple[str, ...] = ("none",)  # test-time views; training always uses "none"
    control: bool = False  # also train the shuffled-label control probe
    seed: int = 0
    limit: int | None = None  # cap images per split (smoke tests)
    data_root: str | None = None
    epochs: int = 2  # passes over train for the SGD probes (ridge needs one)
    accum: int = 8  # images per optimizer step
    lr_probe: float = 1e-3
    lr_lens: float = 1e-3
    lens_rank: int | None = None  # None = full-rank translators
    topk: int = 5
    res: int = 224  # dense target resolution (224 or 56)
    patch: int | None = None  # target pixels per token side; None = from cell size
    lambdas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    resume: bool = False  # continue from <out>/ckpt.pt (written after every train epoch)


class Meter:
    """Running sum and count per token index, per key."""

    def __init__(self):
        self.sum: dict = {}
        self.cnt: dict = {}

    def add(self, key, idx, val) -> None:
        if idx.numel() == 0:
            return
        size = int(idx.max()) + 1
        if key not in self.sum or self.sum[key].numel() < size:
            for d in (self.sum, self.cnt):
                new = torch.zeros(size, dtype=torch.float64, device=idx.device)
                if key in d:
                    new[: d[key].numel()] = d[key]
                d[key] = new
        val = val.double()
        self.sum[key].index_add_(0, idx, val)
        self.cnt[key].index_add_(0, idx, torch.ones_like(val))


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return ""


def run(adapter: Adapter, cfg: Config) -> Path:
    t_start = time.time()
    torch.manual_seed(cfg.seed)
    dev = adapter.device
    adapter.model.requires_grad_(False)
    out = Path(cfg.out) / adapter.name / cfg.condition
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "ckpt.pt"

    sites = [s for s in adapter.sites if cfg.sites is None or s in cfg.sites]
    if unknown := set(cfg.sites or ()) - set(adapter.sites):
        raise ValueError(f"unknown sites: {sorted(unknown)}")
    taps = {s: adapter.tap(s) for s in sites}
    do_sem, do_dense = "semantic" in cfg.readouts, "dense" in cfg.readouts
    lens_sites = [s for s in adapter.lens_sites if s in sites] if "lens" in cfg.readouts else []
    final = adapter.lens_sites[-1] if lens_sites else None
    if final and final not in sites:
        raise ValueError(f"lens needs the final site {final!r} among the selected sites")

    data = {s: Coco(s, cfg.seed, cfg.data_root, cfg.limit) for s in ("train", "val", "test")}
    n_classes = len(data["train"].names)
    patches: dict[str, int] = {}

    def prepare(sample, view):
        """Encode one image and build per-stage targets."""
        img, boxes = VIEWS[view](sample.image, sample.boxes)
        enc = adapter.encode(img)
        target = canonical(img, cfg.res).to(dev)
        boxes, classes = boxes.to(dev), sample.classes.to(dev)
        out = {}
        for name, st in enc.stages.items():
            t = {"pos": st.pos.to(dev), "labels": None, "pix": None}
            if st.boxes is not None:
                cells = st.boxes.to(dev).float()
                t["labels"], inst = geometry.box_labels(cells, boxes, classes)
                t["inst"], t["n_inst"], t["image_id"] = inst, len(classes), sample.image_id
                if cfg.control:
                    t["ctrl"] = control_labels(inst, len(classes), n_classes, sample.image_id, cfg.seed)
                if do_dense:
                    p = patches.setdefault(name, cfg.patch or geometry.patch_size(cells, cfg.res))
                    t["pix"], t["valid"] = geometry.pixel_targets(target, cells, p)
            out[name] = t
        return enc, out

    def forward(enc):
        with torch.no_grad(), capture(taps) as acts:
            adapter.forward(enc)
        return acts

    def tokens(acts, tg, site):
        t = tg[stage_of(site)]
        return acts[site][0, t["pos"]], t

    def lens_target(acts, tg):
        with torch.no_grad():
            h, _ = tokens(acts, tg, final)
            return torch.log_softmax(adapter.unembed(h).float(), -1)

    with adapter.conditions.get(cfg.condition, nullcontext)():
        if cfg.condition != "baseline" and cfg.condition not in adapter.conditions:
            raise ValueError(f"{adapter.name} has no condition {cfg.condition!r}")

        # Peek: one forward to learn site widths, patch sizes and vocab size.
        enc, tg = prepare(data["train"][0], "none")
        acts = forward(enc)
        dims = {s: acts[s].shape[-1] for s in sites}

        groups = []
        sem = ctrl = lens = verbal = None
        train_kl = []
        if do_sem:
            sem = LinearProbes(dims, n_classes).to(dev)
            groups.append({"params": sem.parameters(), "lr": cfg.lr_probe})
            if cfg.control:
                ctrl = LinearProbes(dims, n_classes).to(dev)
                groups.append({"params": ctrl.parameters(), "lr": cfg.lr_probe})
        if lens_sites:
            lens = tuned_lens.TunedLens({s: dims[s] for s in lens_sites if s != final}, cfg.lens_rank).to(dev)
            if len(lens.t):
                groups.append({"params": lens.parameters(), "lr": cfg.lr_lens})
            vocab = lens_target(acts, tg).shape[-1]
            name_mask, syn_mask = tuned_lens.class_vocab_masks(
                adapter.vocab(), data["train"].names, data["train"].synonyms, vocab, dev
            )
            verbal = (name_mask | syn_mask).any(1)  # classes with at least one matching vocab id
            verbal_ids, verbal_rank = verbal.nonzero().squeeze(1), torch.cumsum(verbal, 0) - 1
        ridge = {}
        if do_dense:
            for s in sites:
                pix = tg[stage_of(s)]["pix"]
                if pix is not None:
                    ridge[s] = Ridge(dims[s], pix.shape[1], cfg.lambdas, dev)
        opt = torch.optim.Adam(groups) if groups else None
        modules = {"semantic": sem, "control": ctrl, "lens": lens, "opt": opt}

        start_ep = 0
        if cfg.resume and ckpt.exists():
            state = torch.load(ckpt, map_location=dev)
            for name, m in modules.items():
                if m is not None:
                    m.load_state_dict(state[name])
            for s, r in ridge.items():
                r.W, r.xtx = state["ridge"][s], None
            start_ep = state["epoch"]
            print(f"resumed from {ckpt} at epoch {start_ep}", flush=True)

        def progress(tag, i, n, t0):
            if (i + 1) % 100 == 0 or i + 1 == n:
                rate = (i + 1) / (time.time() - t0)
                print(f"[{tag}] {i + 1}/{n}  {rate:.2f} img/s  eta {(n - i - 1) / rate / 60:.1f} min", flush=True)

        # ---- train -------------------------------------------------------------
        for ep in range(start_ep, cfg.epochs if opt else 1):
            order = list(range(len(data["train"])))
            random.Random(cfg.seed + ep).shuffle(order)
            t0 = time.time()
            kl_sum, kl_n = 0.0, 0
            for i, j in enumerate(order):
                enc, tg = prepare(data["train"][j], "none")
                acts = forward(enc)
                target = lens_target(acts, tg) if lens_sites else None
                for s in sites:
                    h, t = tokens(acts, tg, s)
                    if sem and t["labels"] is not None:
                        sem.backward(s, h, t["labels"])
                        if ctrl:
                            ctrl.backward(s, h, t["ctrl"])
                    if ep == 0 and s in ridge and t["valid"].any():
                        ridge[s].update(h[t["valid"]], t["pix"][t["valid"]])
                    if s in lens_sites and s != final:
                        kl_sum, kl_n = kl_sum + lens.backward(s, h, target, adapter.unembed), kl_n + 1
                if opt and ((i + 1) % cfg.accum == 0 or i + 1 == len(order)):
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                progress(f"train {ep}", i, len(order), t0)
            if kl_n:
                train_kl.append(round(float(kl_sum) / kl_n, 4))
                print(f"[train {ep}] mean lens KL over sites and images: {train_kl[-1]}", flush=True)
            if ep == 0:
                for r in ridge.values():
                    r.solve()
            state = {name: m.state_dict() for name, m in modules.items() if m is not None}
            torch.save({**state, "ridge": {s: r.W for s, r in ridge.items()}, "epoch": ep + 1}, ckpt)

        # ---- eval --------------------------------------------------------------
        meter, conf, scal = Meter(), {}, {}
        cls_hit, cls_cnt = {}, {}

        @torch.no_grad()
        def evaluate(split, view):
            t0 = time.time()
            for i in range(len(data[split])):
                enc, tg = prepare(data[split][i], view)
                acts = forward(enc)
                target = lens_target(acts, tg) if lens_sites else None
                for s in sites:
                    h, t = tokens(acts, tg, s)
                    k = (split, view, s)
                    labelled = t["labels"] is not None and bool((t["labels"] >= 0).any())
                    if labelled:
                        m = t["labels"] >= 0
                        idx, y = m.nonzero().squeeze(1), t["labels"][m]
                    if sem and labelled:
                        for name, probe, yy in (("semantic", sem, y), ("control", ctrl, t.get("ctrl"))):
                            if probe is None:
                                continue
                            yy = yy if name == "semantic" else yy[m]
                            pred = probe.logits(s, h[m]).argmax(-1)
                            meter.add((*k, name, "acc"), idx, pred == yy)
                            conf[(*k, name)] = conf.get((*k, name), 0) + confusion(pred, yy, n_classes)
                    if s in ridge and t["valid"].any():
                        v = t["valid"]
                        if split == "val":
                            ridge[s].val_update(h[v], t["pix"][v])
                        else:
                            vi, pix = v.nonzero().squeeze(1), t["pix"][v]
                            meter.add((*k, "dense", "mse"), vi, ((ridge[s].predict(h[v]) - pix) ** 2).mean(-1))
                            meter.add((*k, "dense", "var"), vi, ((pix - ridge[s].y_mean) ** 2).mean(-1))
                    if s in lens_sites:
                        logp = lens.logp(s, h, adapter.unembed)
                        every = torch.arange(h.shape[0], device=dev)
                        meter.add((*k, "lens", "kl"), every, tuned_lens.kl_per_token(logp, target))
                        mv = m & verbal[t["labels"].clamp(min=0)] if labelled else None
                        if mv is not None and mv.any():
                            # Hits are scored on tokens of verbalizable classes only. The control
                            # asks for a different (verbalizable) class at the same tokens.
                            top = logp.topk(cfg.topk, -1).indices
                            eff = tuned_lens.effective_mask(top, name_mask, syn_mask)
                            vi, yv, inst = mv.nonzero().squeeze(1), t["labels"][mv], t["inst"][mv]
                            off = 1 + (t["image_id"] * 2654435761 + cfg.seed) % (len(verbal_ids) - 1)
                            yc = verbal_ids[(verbal_rank[yv] + off) % len(verbal_ids)]
                            seen = torch.bincount(inst, minlength=t["n_inst"]) > 0
                            for name, cls in (("topk_hit", yv), ("topk_hit_ctrl", yc)):
                                hit = eff[cls[:, None], top[mv]].any(-1).double()
                                meter.add((*k, "lens", name), vi, hit)
                                # object level: is the class decoded in any of the object's tokens
                                obj = torch.zeros(t["n_inst"], device=dev, dtype=torch.float64).index_add_(0, inst, hit) > 0
                                ok = (*k, "lens", name.replace("topk", "obj"))
                                scal[ok] = scal.get(ok, 0) + torch.stack([obj[seen].sum(), seen.sum()])
                            hit = eff[yv[:, None], top[mv]].any(-1).double()
                            cls_hit[k] = cls_hit.get(k, 0) + torch.zeros(n_classes, device=dev, dtype=torch.float64).index_add_(0, yv, hit)
                            cls_cnt[k] = cls_cnt.get(k, 0) + torch.bincount(yv, minlength=n_classes)
                progress(f"{split} {view}", i, len(data[split]), t0)

        evaluate("val", "none")
        for r in ridge.values():
            r.select()
        for view in cfg.views:
            evaluate("test", view)

    # ---- rows ------------------------------------------------------------------
    by_stage: dict[str, list[str]] = {}
    for s in adapter.sites:
        by_stage.setdefault(stage_of(s), []).append(s)
    rows = []

    def emit(split, view, site, readout, metric, value, token_idx=-1):
        peers = by_stage[stage_of(site)]
        rows.append(
            dict(
                model=adapter.name, condition=cfg.condition, split=split, view=view, site=site,
                stage=stage_of(site), depth_norm=round(peers.index(site) / max(len(peers) - 1, 1), 6),
                readout=readout, metric=metric, token_idx=token_idx, value=float(value),
            )
        )  # fmt: skip

    for (split, view, site, readout, metric), total in meter.sum.items():
        key = (split, view, site, readout, metric)
        cnt = meter.cnt[key]
        if metric == "var":
            continue
        emit(split, view, site, readout, metric, total.sum() / cnt.sum())
        per_token = [(metric, total / cnt)]
        if metric == "mse":
            var = meter.sum[(split, view, site, readout, "var")]
            emit(split, view, site, readout, "r2", 1 - total.sum() / var.sum())
            per_token.append(("r2", 1 - total / var))
        if split == "test":
            for name, vals in per_token:
                for i in cnt.nonzero().squeeze(1).tolist():
                    emit(split, view, site, readout, name, vals[i], i)
    for (split, view, site, readout), c in conf.items():
        emit(split, view, site, readout, "macro_f1", macro_f1(c))
    for (split, view, site), h in cls_hit.items():
        present = cls_cnt[(split, view, site)] > 0
        emit(split, view, site, "lens", "topk_hit_macro", (h[present] / cls_cnt[(split, view, site)][present]).mean())
    for (split, view, site, readout, metric), (hits, n) in scal.items():
        emit(split, view, site, readout, metric, hits / n)
    for site, r in ridge.items():
        emit("val", "none", site, "dense", "lambda", r.lambdas[r.best])

    results.write(out / "metrics.csv", rows)
    torch.save(
        {
            "semantic": sem.state_dict() if sem else None,
            "control": ctrl.state_dict() if ctrl else None,
            "lens": lens.state_dict() if lens else None,
            "ridge": {s: r.W[r.best].cpu() for s, r in ridge.items()},
        },
        out / "probes.pt",
    )
    manifest = {
        "model": adapter.name,
        "config": asdict(cfg),
        "git_sha": _git_sha(),
        "sites": sites,
        "site_dims": dims,
        "patch": patches,
        "n_images": {k: len(v) for k, v in data.items()},
        "lens_unverbalizable_classes": (
            [n for n, v in zip(data["train"].names, verbal.tolist()) if not v] if lens_sites else []
        ),
        "lens_train_kl_per_epoch": train_kl,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
        "walltime_s": round(time.time() - t_start, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    ckpt.unlink(missing_ok=True)
    print(f"wrote {out}/metrics.csv ({len(rows)} rows) in {manifest['walltime_s']} s")
    return out
