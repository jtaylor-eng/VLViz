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
import torch.nn.functional as F

from vlviz import results
from vlviz.adapter import Adapter, stage_of
from vlviz.core import geometry, tuned_lens
from vlviz.core.controls import control_labels
from vlviz.core.dense import Ridge
from vlviz.core.semantic import LinearProbes, confusion, macro_f1
from vlviz.core.semantic import key as site_key
from vlviz.data.coco import Coco
from vlviz.data.transforms import VIEWS, canonical
from vlviz.hooks import capture


@dataclass
class Config:
    out: str = "runs"
    condition: str = "baseline"
    tag: str = ""  # run name: output goes to <out>/<model>/<condition>/<tag> and into the CSV
    readouts: tuple[str, ...] = ("semantic", "dense", "lens")
    sites: tuple[str, ...] | None = None  # subset of adapter.sites; None = all
    views: tuple[str, ...] = ("none",)  # test-time views; training always uses "none"
    control: bool = False  # also train the shuffled-label control probe
    seed: int = 0  # train order and control labels
    split_seed: int = 0  # the 3k/1k/1k split, shared by every experiment
    limit: int | None = None  # cap images per split (smoke tests)
    train_limit: int | None = None  # cap train images only (data-efficiency runs)
    data_root: str | None = None
    epochs: int = 2  # passes over train for the SGD probes (ridge needs one)
    accum: int = 8  # images per optimizer step
    lr_probe: float = 1e-3
    lr_lens: float = 1e-3
    wd_probe: float = 0.0  # decoupled weight decay (AdamW) on the semantic probes
    decay: bool = False  # cosine learning-rate decay to zero over the whole run
    val_at: tuple[int, ...] = ()  # after these epochs (and the last) score val, keep each site's best probe
    lens_rank: int | None = None  # None = full-rank translators
    topk: int = 5
    grid: int = 24  # per-token rows of spatial stages are binned on a grid x grid map of the image
    res: int = 224  # dense target resolution (224 or 56)
    patch: int | None = None  # target pixels per token side; None = from cell size
    lambdas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    resume: bool = False  # continue from <out>/ckpt.pt (written after every train epoch)
    no_probes: bool = False  # do not save probes.pt (sweeps)


class Meter:
    """Running sum and count per token bin, per key."""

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
    out = Path(cfg.out) / adapter.name / cfg.condition / cfg.tag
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

    limits = {"train": cfg.train_limit or cfg.limit, "val": cfg.limit, "test": cfg.limit}
    data = {s: Coco(s, cfg.split_seed, cfg.data_root, limits[s]) for s in limits}
    n_classes = len(data["train"].names)
    patches: dict[str, int] = {}
    spatial: set[str] = set()

    def prepare(sample, view):
        """Encode one image and build per-stage targets."""
        img, boxes = VIEWS[view](sample.image, sample.boxes)
        enc = adapter.encode(img)
        target = canonical(img, cfg.res).to(dev)
        boxes, classes = boxes.to(dev), sample.classes.to(dev)
        out = {}
        for name, st in enc.stages.items():
            # "bin": where a token's metrics go in the per-token rows. Spatial stages use the
            # grid cell of the image holding the token's centre, so models with different or
            # varying token counts share one map; other stages use the token's index.
            t = {"pos": st.pos.to(dev), "labels": None, "pix": None, "bin": torch.arange(len(st.pos), device=dev)}
            if st.boxes is not None:
                cells = st.boxes.to(dev).float()
                t["bin"] = geometry.grid_bins(cells, cfg.grid)
                spatial.add(name)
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
        return acts[site].flatten(0, -2)[t["pos"]], t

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
        train_loss: dict[str, dict[str, list]] = {}  # readout -> site -> mean loss per epoch
        if do_sem:
            sem = LinearProbes(dims, n_classes).to(dev)
            groups.append({"params": sem.parameters(), "lr": cfg.lr_probe, "weight_decay": cfg.wd_probe})
            if cfg.control:
                ctrl = LinearProbes(dims, n_classes).to(dev)
                groups.append({"params": ctrl.parameters(), "lr": cfg.lr_probe, "weight_decay": cfg.wd_probe})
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
        opt = torch.optim.AdamW(groups, weight_decay=0.0) if groups else None
        steps = -(-len(data["train"]) // cfg.accum) * cfg.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if opt and cfg.decay else None
        modules = {"semantic": sem, "control": ctrl, "lens": lens, "opt": opt, "sched": sched}

        # Checkpoint selection (val_at): per (readout, site), the best val score so far, its
        # epoch and a CPU copy of that site's probe. Semantic: macro-F1. Lens: negative KL.
        best: dict = {}
        val_hist: dict[str, dict[str, list]] = {}  # readout -> site -> [[epoch, score], ...]

        @torch.no_grad()
        def val_scores():
            cf, kl, n = {}, {}, {}
            for i in range(len(data["val"])):
                enc, tg = prepare(data["val"][i], "none")
                acts = forward(enc)
                target = lens_target(acts, tg) if lens_sites else None
                for s in sites:
                    h, t = tokens(acts, tg, s)
                    if sem and t["labels"] is not None and (m := t["labels"] >= 0).any():
                        pred = sem.logits(s, h[m]).argmax(-1)
                        cf[s] = cf.get(s, 0) + confusion(pred, t["labels"][m], n_classes)
                    if s in lens_sites and s != final:
                        kl[s] = kl.get(s, 0) + tuned_lens.kl_per_token(lens.logp(s, h, adapter.unembed), target).sum()
                        n[s] = n.get(s, 0) + h.shape[0]
            scores = {("semantic", s): macro_f1(c) for s, c in cf.items()}
            scores.update({("lens", s): -float(v) / n[s] for s, v in kl.items()})
            return scores

        def probe_of(readout, s):
            return (sem.heads if readout == "semantic" else lens.t)[site_key(s)]

        start_ep = 0
        if cfg.resume and ckpt.exists():
            state = torch.load(ckpt, map_location=dev)
            for name, m in modules.items():
                if m is not None:
                    m.load_state_dict(state[name])
            for s, r in ridge.items():
                r.W, r.xtx = state["ridge"][s], None
            start_ep, train_loss = state["epoch"], state["train_loss"]
            best, val_hist = state["best"], state["val_hist"]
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
            loss_sum, loss_n = {}, {}

            def track(key, loss):
                if loss is not None:
                    loss_sum[key], loss_n[key] = loss_sum.get(key, 0) + loss, loss_n.get(key, 0) + 1

            for i, j in enumerate(order):
                enc, tg = prepare(data["train"][j], "none")
                acts = forward(enc)
                target = lens_target(acts, tg) if lens_sites else None
                for s in sites:
                    h, t = tokens(acts, tg, s)
                    if sem and t["labels"] is not None:
                        track(("semantic", s), sem.backward(s, h, t["labels"]))
                        if ctrl:
                            track(("control", s), ctrl.backward(s, h, t["ctrl"]))
                    if ep == 0 and s in ridge and t["valid"].any():
                        ridge[s].update(h[t["valid"]], t["pix"][t["valid"]])
                    if s in lens_sites and s != final:
                        track(("lens", s), lens.backward(s, h, target, adapter.unembed))
                if opt and ((i + 1) % cfg.accum == 0 or i + 1 == len(order)):
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if sched:
                        sched.step()
                progress(f"train {ep}", i, len(order), t0)
            # Running mean of the loss each image had just before its update (epoch 0 = unseen).
            for (readout, s), v in loss_sum.items():
                train_loss.setdefault(readout, {}).setdefault(s, []).append(round(float(v) / loss_n[(readout, s)], 4))
            for readout, per_site in train_loss.items():
                last = [v[-1] for v in per_site.values()]
                print(f"[train {ep}] {readout} mean train loss over sites: {sum(last) / len(last):.4f}", flush=True)
            if ep == 0:
                for r in ridge.values():
                    r.solve()
            if opt and cfg.val_at and (ep + 1 in cfg.val_at or ep + 1 == cfg.epochs):
                t0 = time.time()
                for (readout, s), score in val_scores().items():
                    val_hist.setdefault(readout, {}).setdefault(s, []).append([ep + 1, round(score, 4)])
                    if (readout, s) not in best or score > best[(readout, s)]["score"]:
                        weights = {k: v.detach().cpu().clone() for k, v in probe_of(readout, s).state_dict().items()}
                        best[(readout, s)] = {"score": score, "epoch": ep + 1, "state": weights}
                print(f"[val_at {ep + 1}] scored val in {(time.time() - t0) / 60:.1f} min", flush=True)
            state = {name: m.state_dict() for name, m in modules.items() if m is not None}
            extra = {"epoch": ep + 1, "train_loss": train_loss, "best": best, "val_hist": val_hist}
            torch.save({**state, "ridge": {s: r.W for s, r in ridge.items()}, **extra}, ckpt)
        for (readout, s), b in best.items():
            probe_of(readout, s).load_state_dict(b["state"])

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
                        idx, y = t["bin"][m], t["labels"][m]
                    if sem and labelled:
                        for name, probe, yy in (("semantic", sem, y), ("control", ctrl, t.get("ctrl"))):
                            if probe is None:
                                continue
                            yy = yy if name == "semantic" else yy[m]
                            logits = probe.logits(s, h[m])
                            pred = logits.argmax(-1)
                            meter.add((*k, name, "acc"), idx, pred == yy)
                            meter.add((*k, name, "ce"), idx, F.cross_entropy(logits, yy, reduction="none"))
                            conf[(*k, name)] = conf.get((*k, name), 0) + confusion(pred, yy, n_classes)
                    if s in ridge and t["valid"].any():
                        v = t["valid"]
                        if split == "val":
                            ridge[s].val_update(h[v], t["pix"][v])
                        else:
                            vi, pix = t["bin"][v], t["pix"][v]
                            meter.add((*k, "dense", "mse"), vi, ((ridge[s].predict(h[v]) - pix) ** 2).mean(-1))
                            meter.add((*k, "dense", "var"), vi, ((pix - ridge[s].y_mean) ** 2).mean(-1))
                    if s in lens_sites:
                        logp = lens.logp(s, h, adapter.unembed)
                        meter.add((*k, "lens", "kl"), t["bin"], tuned_lens.kl_per_token(logp, target))
                        mv = m & verbal[t["labels"].clamp(min=0)] if labelled else None
                        if mv is not None and mv.any():
                            # Hits are scored on tokens of verbalizable classes only. The control
                            # asks for a different (verbalizable) class at the same tokens.
                            top = logp.topk(cfg.topk, -1).indices
                            eff = tuned_lens.effective_mask(top, name_mask, syn_mask)
                            vi, yv, inst = t["bin"][mv], t["labels"][mv], t["inst"][mv]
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
                model=adapter.name, condition=cfg.condition, tag=cfg.tag, split=split, view=view, site=site,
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
            outside = cfg.grid**2 if stage_of(site) in spatial else -1  # bin of off-image tokens
            for name, vals in per_token:
                for i in cnt.nonzero().squeeze(1).tolist():
                    if i != outside:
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
    if not cfg.no_probes:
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
        "train_loss_per_epoch": train_loss,
        "val_at": val_hist,  # semantic: macro-F1; lens: negative KL
        "best_epoch": {r: {s: b["epoch"] for (rr, s), b in best.items() if rr == r} for r in val_hist},
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
        "walltime_s": round(time.time() - t_start, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    ckpt.unlink(missing_ok=True)
    print(f"wrote {out}/metrics.csv ({len(rows)} rows) in {manifest['walltime_s']} s")
    return out
