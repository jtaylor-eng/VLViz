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
from vlviz.adapter import Adapter, site_preset, stage_of
from vlviz.core import geometry, tuned_lens
from vlviz.core.controls import control_labels
from vlviz.core.dense import Ridge
from vlviz.core.semantic import LinearProbes, LogisticProbes, LstsqProbes, confusion, load_semantic, macro_f1
from vlviz.core.semantic import key as site_key
from vlviz.data.coco import Coco
from vlviz.data.transforms import MASK_VIEWS, VIEWS, canonical
from vlviz.hooks import capture


@dataclass
class Config:
    out: str = "runs"
    condition: str = "baseline"
    tag: str = ""  # run name: output goes to <out>/<model>/<condition>/<tag> and into the CSV
    readouts: tuple[str, ...] = ("semantic", "dense", "lens")
    sites: tuple[str, ...] | None = None  # subset of adapter.sites; None = all (or site_preset)
    site_preset: str | None = None  # named site subset ("14" or "all") when sites is None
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
    patch: int | None = None  # target pixels per token side; None = nominal from square image
    lambdas: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    resume: bool = False  # continue from <out>/ckpt.pt (written after every train epoch)
    no_probes: bool = False  # do not save probes.pt (sweeps)
    # ---- readouts v2 (every default reproduces v1) ----
    labels: str = "box"  # box: smallest box holding the cell centre; mask: instance mask covering >= 50% of the cell
    background: str = "exclude"  # mask labels only. exclude: tokens on no mask are unlabelled; class: they form an extra class
    semantic_solver: str = "sgd"  # sgd: logistic probe; lstsq: closed-form least squares onto one-hot targets (one pass); logistic: L-BFGS logistic regression on the labelled train tokens of one pass
    l2s: tuple[float, ...] = (1e-1, 1e-2, 1e-3, 1e-4)  # logistic solver: L2 grid, warm started in this order, chosen on val
    lbfgs_iters: int = 600  # logistic solver: L-BFGS iteration cap per L2 value
    lens_mode: tuple[str, ...] = ("tuned",)  # tuned (readout "lens") | logit ("lens_logit") | text ("lens_text", needs text_lens)
    text_lens: str = ""  # translators written by `vlviz textlens`, for lens mode "text"
    text_lens_tag: str = ""  # shorthand: <out>/<model>/baseline/<tag>/lens.pt when text_lens is empty
    eval_from: str = ""  # run directory: load its probes.pt and only score the test split (no training, no val)


# New semantic metrics that are written as aggregates only (no per-token rows).
AGG_ONLY = {"oracle_acc", "within_acc", "within_chance", "within_major"}
LENS_READOUT = {"tuned": "lens", "logit": "lens_logit", "text": "lens_text"}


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

    if cfg.sites is None and cfg.site_preset is not None:
        sites = site_preset(adapter, cfg.site_preset)
    else:
        sites = [s for s in adapter.sites if cfg.sites is None or s in cfg.sites]
    if unknown := set(cfg.sites or ()) - set(adapter.sites):
        raise ValueError(f"unknown sites: {sorted(unknown)}")
    taps = {s: adapter.tap(s) for s in sites}
    do_sem, do_dense = "semantic" in cfg.readouts, "dense" in cfg.readouts
    # lsq: the semantic probe is fit after one pass and its regularizer chosen on val (lstsq and logistic)
    lsq, lbfgs, evo = cfg.semantic_solver in ("lstsq", "logistic"), cfg.semantic_solver == "logistic", bool(cfg.eval_from)
    text_lens_path = cfg.text_lens or (str(Path(cfg.out) / adapter.name / "baseline" / cfg.text_lens_tag / "lens.pt") if cfg.text_lens_tag else "")
    if cfg.labels not in ("box", "mask") or cfg.background not in ("exclude", "class") or cfg.semantic_solver not in ("sgd", "lstsq", "logistic"):
        raise ValueError("labels: box|mask, background: exclude|class, semantic_solver: sgd|lstsq|logistic")
    if unknown := set(cfg.lens_mode) - set(LENS_READOUT):
        raise ValueError(f"unknown lens modes: {sorted(unknown)}")
    if "text" in cfg.lens_mode and not text_lens_path and not evo:
        raise ValueError("lens mode 'text' needs --text-lens or --text-lens-tag (written by `vlviz textlens`)")
    if "text" in cfg.lens_mode and text_lens_path and not Path(text_lens_path).is_file():
        raise FileNotFoundError(f"text lens not found: {text_lens_path}")
    if lsq and (cfg.control or cfg.resume):
        raise ValueError("the lstsq and logistic solvers are a single pass: no control probe, no resume")
    if evo and cfg.resume:
        raise ValueError("eval_from does not train; drop resume")
    lens_sites = [s for s in adapter.lens_sites if s in sites] if "lens" in cfg.readouts else []
    final = adapter.lens_sites[-1] if lens_sites else None
    if final and final not in sites:
        raise ValueError(f"lens needs the final site {final!r} among the selected sites")

    limits = {"train": cfg.train_limit or cfg.limit, "val": cfg.limit, "test": cfg.limit}
    by_mask = cfg.labels == "mask"
    data = {s: Coco(s, cfg.split_seed, cfg.data_root, limits[s], masks=by_mask) for s in limits}
    n_classes = len(data["train"].names)
    background = None
    if by_mask and cfg.background == "class":
        background, n_classes = n_classes, n_classes + 1
    patches: dict[str, int] = {}
    spatial: set[str] = set()

    def prepare(sample, view, targets=True):
        """Encode one image and build per-stage targets (targets=False: labels only)."""
        img, boxes = VIEWS[view](sample.image, sample.boxes)
        enc = adapter.encode(img)
        target = canonical(img, cfg.res).to(dev) if targets and do_dense else None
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
                if by_mask:
                    crowd = None if sample.crowd is None else MASK_VIEWS[view](sample.crowd).to(dev)
                    t["labels"], inst = geometry.mask_labels(cells, MASK_VIEWS[view](sample.masks).to(dev), classes, background, crowd)
                else:
                    t["labels"], inst = geometry.box_labels(cells, boxes, classes)
                t["inst"], t["n_inst"], t["image_id"] = inst, len(classes), sample.image_id
                if cfg.control:
                    t["ctrl"] = control_labels(inst, len(classes), n_classes, sample.image_id, cfg.seed)
                if target is not None:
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

        if evo:
            old_manifest = json.loads((Path(cfg.eval_from) / "manifest.json").read_text())
            patches.update(old_manifest.get("patch", {}))
        elif do_dense and cfg.patch is None:
            patches.update(geometry.nominal_patch_size(adapter, cfg.res))

        # Peek: one forward to learn site widths, patch sizes and vocab size.
        enc, tg = prepare(data["train"][0], "none")
        acts = forward(enc)
        dims = {s: acts[s].shape[-1] for s in sites}

        groups = []
        sem = ctrl = lens = verbal = None
        train_loss: dict[str, dict[str, list]] = {}  # readout -> site -> mean loss per epoch
        if do_sem and not evo and lbfgs:
            sem = LogisticProbes({s: d for s, d in dims.items() if stage_of(s) in spatial}, n_classes, cfg.l2s, dev, cfg.lbfgs_iters)
        elif do_sem and not evo and lsq:
            # Inverse class frequency weights need the label counts before the pass: one
            # sweep over train that only encodes (no forward).
            t0 = time.time()
            counts = {st: torch.zeros(n_classes, dtype=torch.float64, device=dev) for st in spatial}
            for i in range(len(data["train"])):
                for st, t in prepare(data["train"][i], "none", targets=False)[1].items():
                    if t["labels"] is not None:
                        counts[st] += torch.bincount(t["labels"][t["labels"] >= 0], minlength=n_classes)
            cw = {st: torch.where(c > 0, c.sum() / ((c > 0).sum() * c.clamp(min=1)), 0.0) for st, c in counts.items()}
            print(f"[labels] counted train labels in {time.time() - t0:.0f} s", flush=True)
            sem = LstsqProbes({s: d for s, d in dims.items() if stage_of(s) in spatial}, n_classes, cfg.lambdas, {s: cw[stage_of(s)] for s in sites if stage_of(s) in spatial}, dev)
        elif do_sem and not evo:
            sem = LinearProbes(dims, n_classes).to(dev)
            groups.append({"params": sem.parameters(), "lr": cfg.lr_probe, "weight_decay": cfg.wd_probe})
            if cfg.control:
                ctrl = LinearProbes(dims, n_classes).to(dev)
                groups.append({"params": ctrl.parameters(), "lr": cfg.lr_probe, "weight_decay": cfg.wd_probe})
        lenses: dict[str, tuned_lens.TunedLens] = {}  # readout name -> lens, in lens_mode order
        if lens_sites:
            lens_dims = {s: dims[s] for s in lens_sites if s != final}
            if "tuned" in cfg.lens_mode:
                lens = tuned_lens.TunedLens(lens_dims, cfg.lens_rank).to(dev)
                if len(lens.t):
                    groups.append({"params": lens.parameters(), "lr": cfg.lr_lens})
            for mode in cfg.lens_mode:
                if mode == "tuned":
                    lenses["lens"] = lens
                elif mode == "logit":  # no translator anywhere: the plain logit lens
                    lenses["lens_logit"] = tuned_lens.TunedLens({}).to(dev)
                elif text_lens_path:  # translators trained on text by `vlviz textlens`; sites without one fall back to the logit lens
                    state = torch.load(text_lens_path, map_location=dev)
                    want = {site_key(s) for s in lens_dims}
                    filtered = {k: v for k, v in state.items() if k.split(".")[1] in want}
                    have = {k.split(".")[1] for k in filtered}
                    lenses["lens_text"] = tuned_lens.TunedLens({s: d for s, d in lens_dims.items() if site_key(s) in have}, cfg.lens_rank).to(dev)
                    lenses["lens_text"].load_state_dict(filtered)
            vocab = lens_target(acts, tg).shape[-1]
            name_mask, syn_mask = tuned_lens.class_vocab_masks(
                adapter.vocab(), data["train"].names, data["train"].synonyms, vocab, dev
            )
            if background is not None:  # the background class has no name to decode
                name_mask, syn_mask = (torch.cat([m, torch.zeros_like(m[:1])]) for m in (name_mask, syn_mask))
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
        modules = {"semantic": None if lsq else sem, "control": ctrl, "lens": lens, "opt": opt, "sched": sched}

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
                    if sem and not lsq and t["labels"] is not None and (m := t["labels"] >= 0).any():
                        pred = sem.logits(s, h[m]).argmax(-1)
                        cf[s] = cf.get(s, 0) + confusion(pred, t["labels"][m], n_classes)
                    if lens is not None and s in lens_sites and s != final:
                        kl[s] = kl.get(s, 0) + tuned_lens.kl_per_token(lens.logp(s, h, adapter.unembed), target).sum()
                        n[s] = n.get(s, 0) + h.shape[0]
            scores = {("semantic", s): macro_f1(c) for s, c in cf.items()}
            scores.update({("lens", s): -float(v) / n[s] for s, v in kl.items()})
            return scores

        def probe_of(readout, s):
            return (sem.heads if readout == "semantic" else lens.t)[site_key(s)]

        start_ep = 0
        elapsed_prev = 0.0
        if cfg.resume and ckpt.exists():
            state = torch.load(ckpt, map_location=dev, weights_only=False)
            for name, m in modules.items():
                if m is not None:
                    m.load_state_dict(state[name])
            if ridge and "ridge_y_mean" not in state:
                raise ValueError(f"{ckpt} was written before ridge y_mean was saved; cannot safely --resume dense")
            for s, r in ridge.items():
                r.restore(state["ridge"][s].to(dev), state["ridge_y_mean"][s].to(dev))
            if "rng_py" in state:
                random.setstate(state["rng_py"])
            if "rng_torch" in state:
                torch.set_rng_state(state["rng_torch"].cpu())
            if dev.type == "cuda" and state.get("rng_cuda") is not None:
                torch.cuda.set_rng_state(state["rng_cuda"].cpu(), dev)
            elapsed_prev = float(state.get("elapsed_s", 0.0))
            start_ep, train_loss = state["epoch"], state["train_loss"]
            best, val_hist = state["best"], state["val_hist"]
            print(f"resumed from {ckpt} at epoch {start_ep} (restored RNG state and ridge y_mean)", flush=True)

        if evo:
            state = torch.load(Path(cfg.eval_from) / "probes.pt", map_location=dev, weights_only=False)
            if do_sem and state.get("semantic"):
                sem = load_semantic(state["semantic"], dims, n_classes, dev)
            if cfg.control and state.get("control"):
                ctrl = load_semantic(state["control"], dims, n_classes, dev)
            if lens is not None and state.get("lens") is not None:
                lens.load_state_dict(state["lens"])
            if "text" in cfg.lens_mode and "lens_text" not in lenses:
                if state.get("lens_text") is None:
                    raise ValueError("lens mode 'text' needs --text-lens or a saved lens_text in probes.pt")
                want = {site_key(s) for s in lens_dims}
                filtered = {k: v for k, v in state["lens_text"].items() if k.split(".")[1] in want}
                have = {k.split(".")[1] for k in filtered}
                lenses["lens_text"] = tuned_lens.TunedLens({s: d for s, d in lens_dims.items() if site_key(s) in have}, cfg.lens_rank).to(dev)
                lenses["lens_text"].load_state_dict(filtered)
            for s, r in ridge.items():
                r.W, r.xtx = state["ridge"][s][None].to(dev), None  # the selected lambda's weights only
            print(f"eval only: probes from {cfg.eval_from}", flush=True)

        def progress(tag, i, n, t0):
            if (i + 1) % 100 == 0 or i + 1 == n:
                rate = (i + 1) / (time.time() - t0)
                print(f"[{tag}] {i + 1}/{n}  {rate:.2f} img/s  eta {(n - i - 1) / rate / 60:.1f} min", flush=True)

        # ---- train -------------------------------------------------------------
        for ep in range(start_ep, 0 if evo else cfg.epochs if opt else 1):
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
                    if lsq and sem and t["labels"] is not None:
                        if ep == 0:  # later epochs exist only for a tuned lens
                            sem.update(s, h, t["labels"])
                    elif sem and t["labels"] is not None:
                        track(("semantic", s), sem.backward(s, h, t["labels"]))
                        if ctrl:
                            track(("control", s), ctrl.backward(s, h, t["ctrl"]))
                    if ep == 0 and s in ridge and t["valid"].any():
                        ridge[s].update(h[t["valid"]], t["pix"][t["valid"]])
                    if lens is not None and s in lens_sites and s != final:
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
                if lsq and sem:
                    t0 = time.time()
                    sem.solve()
                    print(f"[semantic] {cfg.semantic_solver} fits at {len(sem.fits if not lbfgs else sem.dims)} sites in {time.time() - t0:.0f} s", flush=True)
            if opt and cfg.val_at and (ep + 1 in cfg.val_at or ep + 1 == cfg.epochs):
                t0 = time.time()
                for (readout, s), score in val_scores().items():
                    val_hist.setdefault(readout, {}).setdefault(s, []).append([ep + 1, round(score, 4)])
                    if (readout, s) not in best or score > best[(readout, s)]["score"]:
                        weights = {k: v.detach().cpu().clone() for k, v in probe_of(readout, s).state_dict().items()}
                        best[(readout, s)] = {"score": score, "epoch": ep + 1, "state": weights}
                print(f"[val_at {ep + 1}] scored val in {(time.time() - t0) / 60:.1f} min", flush=True)
            if opt is not None and not lsq:
                state = {name: m.state_dict() for name, m in modules.items() if m is not None}
                extra = {
                    "epoch": ep + 1, "train_loss": train_loss, "best": best, "val_hist": val_hist,
                    "ridge_y_mean": {s: r.y_mean.cpu() for s, r in ridge.items()},
                    "rng_py": random.getstate(), "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                    "elapsed_s": elapsed_prev + (time.time() - t_start),
                }  # fmt: skip
                torch.save({**state, "ridge": {s: r.W for s, r in ridge.items()}, **extra}, ckpt)
        for (readout, s), b in best.items():
            probe_of(readout, s).load_state_dict(b["state"])

        # ---- eval --------------------------------------------------------------
        meter, conf, scal = Meter(), {}, {}
        cls_hit, cls_cnt = {}, {}
        oconf, dstat = {}, {}  # majority-label oracle confusion; dense sums for the mean / detail split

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
                    if lsq and sem and labelled and split == "val":
                        sem.val_update(s, h, t["labels"])  # scored after select(), like the dense ridge
                    elif sem and labelled:
                        for name, probe, yy in (("semantic", sem, y), ("control", ctrl, t.get("ctrl"))):
                            if probe is None:
                                continue
                            yy = yy if name == "semantic" else yy[m]
                            logits = probe.logits(s, h[m])
                            pred = logits.argmax(-1)
                            meter.add((*k, name, "acc"), idx, pred == yy)
                            if not lsq or lbfgs:  # least-squares scores are not log-probabilities
                                meter.add((*k, name, "ce"), idx, F.cross_entropy(logits, yy, reduction="none"))
                            conf[(*k, name)] = conf.get((*k, name), 0) + confusion(pred, yy, n_classes)
                            if name != "semantic":
                                continue
                            # Label-only baselines and the within-image score. The oracle is
                            # position blind: every token gets the image's majority label.
                            present, n_tok = torch.unique(y, return_counts=True)
                            major = present[n_tok.argmax()]
                            meter.add((*k, name, "oracle_acc"), idx, y == major)
                            oconf[k] = oconf.get(k, 0) + confusion(major.expand_as(y), y, n_classes)
                            if len(present) >= 2:  # argmax restricted to the classes labelled in this image
                                within = present[logits[:, present].argmax(-1)]
                                meter.add((*k, name, "within_acc"), idx, within == y)
                                meter.add((*k, name, "within_chance"), idx, torch.full_like(y, 1.0 / len(present), dtype=torch.float64))
                                meter.add((*k, name, "within_major"), idx, y == major)
                    if s in ridge and t["valid"].any():
                        v = t["valid"]
                        if split == "val":
                            ridge[s].val_update(h[v], t["pix"][v])
                        else:
                            vi, pix = t["bin"][v], t["pix"][v]
                            err = ridge[s].predict(h[v]) - pix
                            meter.add((*k, "dense", "mse"), vi, (err**2).mean(-1))
                            if not evo:  # probes.pt does not carry the train target mean
                                meter.add((*k, "dense", "var"), vi, ((pix - ridge[s].y_mean) ** 2).mean(-1))
                            # Split into each cell's mean colour (3 values) and the detail around it;
                            # the two parts are orthogonal, so squared errors and variances add up.
                            n, d64 = pix.shape[0], torch.float64
                            cell = lambda x: x.view(n, 3, -1).mean(-1).to(d64)  # noqa: E731
                            pp = pix.shape[1] // 3
                            st = dstat.setdefault(k, {"n": 0, "sum": torch.zeros(pix.shape[1], dtype=d64, device=dev), "sq": 0.0, "sq_mean": 0.0, "sse": 0.0, "sse_mean": 0.0})
                            st["n"] += n
                            st["sum"] += pix.to(d64).sum(0)
                            st["sq"] += float((pix.to(d64) ** 2).sum())
                            st["sq_mean"] += pp * float((cell(pix) ** 2).sum())
                            st["sse"] += float((err.to(d64) ** 2).sum())
                            st["sse_mean"] += pp * float((cell(err) ** 2).sum())
                    for lname, lmod in lenses.items() if s in lens_sites else ():
                        logp = lmod.logp(s, h, adapter.unembed)
                        on_img = (t["bin"] != cfg.grid**2) if stage_of(s) in spatial else torch.ones(h.shape[0], dtype=torch.bool, device=dev)
                        if on_img.any():
                            meter.add((*k, lname, "kl"), t["bin"][on_img], tuned_lens.kl_per_token(logp[on_img], target[on_img]))
                        mv = m & verbal[t["labels"].clamp(min=0)] if labelled else None
                        if mv is not None and mv.any():
                            # Hits are scored on tokens of verbalizable classes only. The control
                            # asks for a different (verbalizable) class at the same tokens.
                            top = logp.topk(cfg.topk, -1).indices
                            eff = tuned_lens.effective_mask(top[on_img] if on_img.any() else top, name_mask, syn_mask)
                            vi, yv, inst = t["bin"][mv], t["labels"][mv], t["inst"][mv]
                            off = 1 + (t["image_id"] * 2654435761 + cfg.seed) % (len(verbal_ids) - 1)
                            yc = verbal_ids[(verbal_rank[yv] + off) % len(verbal_ids)]
                            seen = torch.bincount(inst, minlength=t["n_inst"]) > 0
                            for name, cls in (("topk_hit", yv), ("topk_hit_ctrl", yc)):
                                hit = eff[cls[:, None], top[mv]].any(-1).double()
                                meter.add((*k, lname, name), vi, hit)
                                # object level: is the class decoded in any of the object's tokens
                                obj = torch.zeros(t["n_inst"], device=dev, dtype=torch.float64).index_add_(0, inst, hit) > 0
                                ok = (*k, lname, name.replace("topk", "obj"))
                                scal[ok] = scal.get(ok, 0) + torch.stack([obj[seen].sum(), seen.sum()])
                            hit = eff[yv[:, None], top[mv]].any(-1).double()
                            cls_hit[(*k, lname)] = cls_hit.get((*k, lname), 0) + torch.zeros(n_classes, device=dev, dtype=torch.float64).index_add_(0, yv, hit)
                            cls_cnt[(*k, lname)] = cls_cnt.get((*k, lname), 0) + torch.bincount(yv, minlength=n_classes)
                progress(f"{split} {view}", i, len(data[split]), t0)

        if not evo:
            evaluate("val", "none")
            for r in ridge.values():
                r.select()
            if lsq and sem:
                sem.select()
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
        if metric in AGG_ONLY:
            continue
        per_token = [(metric, total / cnt)]
        if metric == "mse" and not evo:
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
    for (split, view, site, lname), h in cls_hit.items():
        present = cls_cnt[(split, view, site, lname)] > 0
        emit(split, view, site, lname, "topk_hit_macro", (h[present] / cls_cnt[(split, view, site, lname)][present]).mean())
    for (split, view, site), c in oconf.items():
        emit(split, view, site, "semantic", "oracle_macro_f1", macro_f1(c))
    for (split, view, site), st in dstat.items():
        # Variances around the split's own mean target (the v1 "r2" row uses the train mean).
        pp = st["sum"].numel() // 3
        sst = st["sq"] - float((st["sum"] ** 2).sum()) / st["n"]
        sst_mean = st["sq_mean"] - pp * float((st["sum"].view(3, pp).mean(1) ** 2).sum()) / st["n"]
        if evo:
            emit(split, view, site, "dense", "r2", 1 - st["sse"] / sst)
        emit(split, view, site, "dense", "var_mean_frac", sst_mean / sst)
        emit(split, view, site, "dense", "r2_mean", 1 - st["sse_mean"] / sst_mean)
        if sst - sst_mean > 1e-9 * sst:  # one-pixel cells have no detail
            emit(split, view, site, "dense", "r2_detail", 1 - (st["sse"] - st["sse_mean"]) / (sst - sst_mean))
    if not evo and lsq and sem:
        for site in sem.best:
            fit, lam = sem.chosen(site)
            emit("val", "none", site, "semantic", "macro_f1", sem.val_f1[site])
            emit("val", "none", site, "semantic", "l2" if lbfgs else "lambda", lam)
            if lbfgs and sem.fit[site]:
                emit("train", "none", site, "semantic", "grad_max", sem.fit[site][sem.best[site]]["grad_max"])
                emit("train", "none", site, "semantic", "lbfgs_iters", sem.fit[site][sem.best[site]]["iters"])
            else:
                emit("val", "none", site, "semantic", "balanced", fit == "balanced")
    for (split, view, site, readout, metric), (hits, n) in scal.items():
        emit(split, view, site, readout, metric, hits / n)
    for site, r in ridge.items() if not evo else ():
        emit("val", "none", site, "dense", "lambda", r.lambdas[r.best])

    results.write(out / "metrics.csv", rows)
    if not cfg.no_probes and not evo:
        torch.save(
            {
                "semantic": sem.state_dict() if sem else None,
                "control": ctrl.state_dict() if ctrl else None,
                "lens": lens.state_dict() if lens else None,
                "ridge": {s: r.W[r.best].cpu() for s, r in ridge.items()},
                **({"lens_text": lenses["lens_text"].state_dict()} if "lens_text" in lenses else {}),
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
        "walltime_s": round(elapsed_prev + (time.time() - t_start), 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    ckpt.unlink(missing_ok=True)
    print(f"wrote {out}/metrics.csv ({len(rows)} rows) in {manifest['walltime_s']} s")
    return out
