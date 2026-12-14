"""Cross-image DeepStack resample-patching evaluation using frozen baseline probes.

For each exact-(grid_h, grid_w)-matched test pair (host i, donor j):
  - Replaces selected DeepStack injection vector(s) ds.k during host's forward pass
    with donor j's ds.k (computed via vision-only forward, verified identical to full
    forward on image 0).
  - Also supports frozen-probe evaluation of mean_ds_all and zero_ds_all alongside
    unpatched `none`, `patch_ds0`, `patch_ds1`, `patch_ds2`, `patch_ds_all`.
  - Scores saved baseline dense ridge probes, semantic logistic probes, logit lens,
    and text-trained tuned lens against BOTH host and donor targets, plus host-vs-donor
    conflict forced-choice accuracy.

Writes:
  <out>/metrics.csv    columns: condition,site,role,readout,metric,value
  <out>/summary.json   provenance, pairing stats, runtime invariants, peak GPU
"""

import argparse
from contextlib import ExitStack, nullcontext
import csv
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from vlviz.adapter import stage_of
from vlviz.core import geometry, tuned_lens
from vlviz.core.dense import Ridge
from vlviz.core.semantic import confusion, key as site_key, load_semantic, macro_f1
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture, patch


def _load_factory(spec: str):
    path, _, name = spec.partition(":")
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, name or "make")


def _git_sha(repo_hint: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_hint, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


def _forward_visual_only(adapter, enc) -> bool:
    inner = getattr(adapter.model, "model", None)
    if (
        inner is not None
        and hasattr(inner, "get_image_features")
        and "pixel_values" in enc.inputs
        and "image_grid_thw" in enc.inputs
    ):
        inner.get_image_features(
            pixel_values=enc.inputs["pixel_values"],
            image_grid_thw=enc.inputs["image_grid_thw"],
        )
        return True
    if hasattr(adapter, "visual") and "pixel_values" in enc.inputs and "image_grid_thw" in enc.inputs:
        pv = enc.inputs["pixel_values"].to(dtype=adapter.visual.dtype)
        adapter.visual(pv, grid_thw=enc.inputs["image_grid_thw"])
        return True
    adapter.forward(enc)
    return False


def _patch_ds_context(adapter, cond: str, donor_ds: list[torch.Tensor]):
    if cond == "none":
        return nullcontext()
    if cond in ("mean_ds_all", "zero_ds_all"):
        if cond not in adapter.conditions:
            raise ValueError(f"condition {cond!r} not registered on {adapter.name} (pass --arg mean_path=... for mean_ds_all)")
        return adapter.conditions[cond]()
    n_ds = len(adapter.deepstack_mergers)
    if cond == "patch_ds_all":
        ks = list(range(n_ds))
    elif cond.startswith("patch_ds") and cond[8:].isdigit():
        k = int(cond[8:])
        if not (0 <= k < n_ds):
            raise ValueError(f"invalid patch index {k} for n_ds={n_ds}")
        ks = [k]
    else:
        raise ValueError(f"unknown condition {cond!r}")

    def _make_fn(vec: torch.Tensor):
        def _fn(x: torch.Tensor) -> torch.Tensor:
            if tuple(vec.shape) != tuple(x.shape):
                raise RuntimeError(f"donor ds shape {tuple(vec.shape)} != host {tuple(x.shape)}")
            return vec.to(device=x.device, dtype=x.dtype)

        return _fn

    stack = ExitStack()
    for k in ks:
        stack.enter_context(patch(adapter.deepstack_mergers[k], _make_fn(donor_ds[k])))
    return stack


class DenseAccum:
    """Float64 orthogonal mean/detail R^2, Pearson r, and projection slope accumulator."""

    def __init__(self, d_out: int, device: torch.device):
        self.d_out = d_out
        self.pp = d_out // 3
        self.n = 0
        self.sum_y = torch.zeros(d_out, dtype=torch.float64, device=device)
        self.sum_p = torch.zeros(d_out, dtype=torch.float64, device=device)
        self.sq_y = 0.0
        self.sq_y_mean = 0.0
        self.sq_p = 0.0
        self.sq_p_mean = 0.0
        self.dot_py = 0.0
        self.dot_py_mean = 0.0
        self.sse = 0.0
        self.sse_mean = 0.0

    def update(self, pred: torch.Tensor, y: torch.Tensor) -> None:
        n = pred.shape[0]
        if n == 0:
            return
        p64 = pred.to(torch.float64)
        y64 = y.to(torch.float64)
        err = p64 - y64
        cp = p64.view(n, 3, self.pp).mean(-1)
        cy = y64.view(n, 3, self.pp).mean(-1)
        ce = cp - cy

        self.n += n
        self.sum_y += y64.sum(0)
        self.sum_p += p64.sum(0)
        self.sq_y += float((y64 * y64).sum())
        self.sq_y_mean += self.pp * float((cy * cy).sum())
        self.sq_p += float((p64 * p64).sum())
        self.sq_p_mean += self.pp * float((cp * cp).sum())
        self.dot_py += float((p64 * y64).sum())
        self.dot_py_mean += self.pp * float((cp * cy).sum())
        self.sse += float((err * err).sum())
        self.sse_mean += self.pp * float((ce * ce).sum())

    def metrics(self) -> dict[str, float]:
        if self.n == 0:
            return {}
        n, pp = self.n, self.pp
        cy_sum = self.sum_y.view(3, pp).mean(1)
        cp_sum = self.sum_p.view(3, pp).mean(1)

        sst = self.sq_y - float((self.sum_y * self.sum_y).sum()) / n
        sst_mean = self.sq_y_mean - pp * float((cy_sum * cy_sum).sum()) / n
        sst_detail = sst - sst_mean

        ssp = self.sq_p - float((self.sum_p * self.sum_p).sum()) / n
        ssp_mean = self.sq_p_mean - pp * float((cp_sum * cp_sum).sum()) / n
        ssp_detail = ssp - ssp_mean

        cov = self.dot_py - float((self.sum_p * self.sum_y).sum()) / n
        cov_mean = self.dot_py_mean - pp * float((cp_sum * cy_sum).sum()) / n
        cov_detail = cov - cov_mean

        out = {
            "mse": self.sse / (n * self.d_out),
            "r2": 1.0 - self.sse / max(sst, 1e-12),
            "r2_mean": 1.0 - self.sse_mean / max(sst_mean, 1e-12),
            "corr_mean": cov_mean / max((ssp_mean * sst_mean) ** 0.5, 1e-12) if ssp_mean > 0 and sst_mean > 0 else float("nan"),
            "slope_mean": cov_mean / max(sst_mean, 1e-12),
        }
        if sst_detail > 1e-9 * max(sst, 1e-12):
            out["r2_detail"] = 1.0 - (self.sse - self.sse_mean) / sst_detail
            out["corr_detail"] = (
                cov_detail / max((ssp_detail * sst_detail) ** 0.5, 1e-12) if ssp_detail > 0 else float("nan")
            )
            out["slope_detail"] = cov_detail / sst_detail
        return out


@torch.no_grad()
def resample_patch(
    adapter,
    probes_path: str | Path,
    out_dir: str | Path,
    split: str = "test",
    split_seed: int = 0,
    limit: int | None = None,
    data_root: str | None = None,
    conditions: tuple[str, ...] = (
        "none",
        "patch_ds0",
        "patch_ds1",
        "patch_ds2",
        "patch_ds_all",
        "mean_ds_all",
        "zero_ds_all",
    ),
    sites: tuple[str, ...] | None = None,
    dataset=None,
    dataset_fast=None,
    res: int = 224,
    grid: int = 24,
    topk: int = 5,
    seed: int = 0,
) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = adapter.device
    adapter.model.requires_grad_(False)

    probes_path = Path(probes_path)
    manifest_path = probes_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    state = torch.load(probes_path, map_location=dev, weights_only=False)

    saved_sites = sorted(set(state.get("ridge", {})) | set(state.get("semantic", {})))
    if sites is None:
        sites = tuple(s for s in adapter.sites if s in saved_sites and (s.startswith("pre.") or s.startswith("llm.")))
    else:
        missing = [s for s in sites if s not in adapter.sites]
        if missing:
            raise ValueError(f"unknown adapter sites: {missing}")
    ds_sites = [f"ds.{k}" for k in range(len(adapter.deepstack_mergers))]

    if dataset is not None:
        data_full = dataset
        data_fast = dataset_fast if dataset_fast is not None else dataset
        class_names = getattr(dataset, "names", [f"cls{i}" for i in range(80)])
        class_synonyms = getattr(dataset, "synonyms", [[] for _ in class_names])
    else:
        data_fast = Coco(split, split_seed, data_root, limit, masks=False)
        data_full = Coco(split, split_seed, data_root, limit, masks=True)
        assert data_fast.ids == data_full.ids, "fast and full Coco datasets have mismatched IDs"
        class_names = data_full.names
        class_synonyms = data_full.synonyms
    n_classes = len(class_names)

    # ---- Step 1: fast pre-pass to cache donor DeepStack vectors & exact grid shapes ----
    t_pre = time.time()
    ds_taps = {s: adapter.tap(s) for s in ds_sites}
    full_check_taps = {**ds_taps, **{s: adapter.tap(s) for s in sites}}
    cached_ds: list[list[torch.Tensor]] = []
    grid_of: list[tuple[int, ...]] = []
    visual_vs_forward_diff = 0.0
    used_visual_only = False

    n_total = len(data_fast)
    for i in range(n_total):
        enc = adapter.encode(data_fast[i].image)
        gkey = tuple(int(x) for x in enc.inputs["image_grid_thw"][0].tolist())
        grid_of.append(gkey)
        ds_pos = enc.stages["ds"].pos.to(dev)
        if i == 0:
            with capture(full_check_taps) as full_acts:
                adapter.forward(enc)
            with capture(ds_taps) as vis_acts:
                used_visual_only = _forward_visual_only(adapter, enc)
            for s in ds_sites:
                a = full_acts[s].flatten(0, -2)[ds_pos].float()
                b = vis_acts[s].flatten(0, -2)[ds_pos].float()
                visual_vs_forward_diff = max(visual_vs_forward_diff, float((a - b).abs().max()))
            if visual_vs_forward_diff > 1e-4:
                raise RuntimeError(f"visual-only vs full forward mismatch: {visual_vs_forward_diff}")
            dims = {s: int(full_acts[s].shape[-1]) for s in sites}
            acts = vis_acts
        else:
            with capture(ds_taps) as acts:
                _forward_visual_only(adapter, enc)
        cached_ds.append([acts[s].detach().cpu() for s in ds_sites])
        if (i + 1) % 250 == 0 or i + 1 == n_total:
            rate = (i + 1) / max(time.time() - t_pre, 1e-6)
            print(f"[prepass ds] {i + 1}/{n_total}  {rate:.2f} img/s", flush=True)

    # ---- Step 2: deterministic cyclic pairing inside exact grid buckets (len >= 2) ----
    buckets: dict[tuple[int, ...], list[int]] = {}
    for i, gkey in enumerate(grid_of):
        buckets.setdefault(gkey, []).append(i)
    donor_of: dict[int, int] = {}
    singletons = []
    for gkey, idxs in buckets.items():
        if len(idxs) < 2:
            singletons.extend(idxs)
            continue
        for p, host_idx in enumerate(idxs):
            donor_of[host_idx] = idxs[(p + 1) % len(idxs)]
    paired_hosts = sorted(donor_of)
    if not paired_hosts:
        raise ValueError(f"no exact-grid pairs found among {n_total} images (buckets={len(buckets)})")
    assert sorted(donor_of.values()) == paired_hosts, "donor pairing is not a bijection"
    assert all(donor_of[i] != i and grid_of[donor_of[i]] == grid_of[i] for i in paired_hosts)
    print(
        f"[pairing] {len(paired_hosts)}/{n_total} images paired across "
        f"{sum(1 for v in buckets.values() if len(v) >= 2)} grid buckets "
        f"({len(singletons)} singletons excluded)",
        flush=True,
    )

    # ---- Step 3: load frozen baseline probes & lenses ----
    patches = dict(manifest.get("patch", {}))
    if not patches:
        patches = geometry.nominal_patch_size(adapter, res)
    patch_llm = int(patches.get("llm", patches.get("pre", 14)))

    sem = load_semantic(state["semantic"], dims, n_classes, dev) if state.get("semantic") else None
    ridge_W = {s: state["ridge"][s].to(dev).float() for s in sites if s in state.get("ridge", {})}

    lens_sites = [s for s in adapter.lens_sites if s in sites]
    final = adapter.lens_sites[-1] if lens_sites else None
    lenses: dict[str, tuned_lens.TunedLens] = {}
    name_mask = syn_mask = verbal = verbal_ids = verbal_rank = None
    if lens_sites and final in sites:
        lenses["lens_logit"] = tuned_lens.TunedLens({}).to(dev)
        if state.get("lens_text"):
            lens_dims = {s: dims[s] for s in lens_sites if s != final}
            want = {site_key(s) for s in lens_dims}
            filtered = {k: v for k, v in state["lens_text"].items() if k.split(".")[1] in want}
            have = {k.split(".")[1] for k in filtered}
            lt = tuned_lens.TunedLens({s: d for s, d in lens_dims.items() if site_key(s) in have}, None).to(dev)
            lt.load_state_dict(filtered)
            lenses["lens_text"] = lt
        vocab = adapter.unembed(torch.zeros(1, dims[final], device=dev, dtype=adapter.model.dtype)).shape[-1]
        name_mask, syn_mask = tuned_lens.class_vocab_masks(adapter.vocab(), class_names, class_synonyms, vocab, dev)
        verbal = (name_mask | syn_mask).any(1)
        verbal_ids, verbal_rank = verbal.nonzero().squeeze(1), torch.cumsum(verbal, 0) - 1

    # ---- Step 4: precompute per-image merged-grid targets once (mask rasterization + canonical pixels) ----
    t_tg = time.time()
    targets_cpu: dict[int, dict] = {}
    for idx_i, i in enumerate(paired_hosts):
        sample = data_full[i]
        enc = adapter.encode(sample.image)
        cells = enc.stages["llm"].boxes.to(dev).float()
        target_img = canonical(sample.image, res).to(dev)
        pix, valid = geometry.pixel_targets(target_img, cells, patch_llm)
        bins = geometry.grid_bins(cells, grid)
        classes = sample.classes.to(dev)
        crowd = None if sample.crowd is None else sample.crowd.to(dev)
        labels, inst = geometry.mask_labels(cells, sample.masks.to(dev), classes, None, crowd)
        targets_cpu[i] = {
            "boxes": enc.stages["llm"].boxes.cpu(),
            "pix": pix.cpu(),
            "valid": valid.cpu(),
            "bin": bins.cpu(),
            "labels": labels.cpu(),
            "inst": inst.cpu(),
            "n_inst": len(classes),
            "image_id": sample.image_id,
        }
        if (idx_i + 1) % 250 == 0 or idx_i + 1 == len(paired_hosts):
            print(f"[targets] {idx_i + 1}/{len(paired_hosts)} in {time.time() - t_tg:.1f} s", flush=True)

    # ---- Step 5: accumulators across (condition, site, role) ----
    d_out = 3 * patch_llm * patch_llm
    dense_acc: dict[tuple[str, str, str], DenseAccum] = {
        (c, s, r): DenseAccum(d_out, dev) for c in conditions for s in ridge_W for r in ("host", "donor")
    }
    sem_conf: dict[tuple[str, str, str], torch.Tensor] = {}
    sem_scal: dict[tuple[str, str, str, str], list[float]] = {}  # [sum, count]
    conflict_scal: dict[tuple[str, str, str], list[float]] = {}  # [sum, count]
    lens_scal: dict[tuple[str, str, str, str, str], list[float]] = {}  # (cond, site, role, lname, met) -> [sum, count]

    def add_scal(store: dict, key: tuple, val_sum: float, val_cnt: float) -> None:
        if val_cnt == 0:
            return
        cur = store.get(key)
        if cur is None:
            store[key] = [float(val_sum), float(val_cnt)]
        else:
            cur[0] += float(val_sum)
            cur[1] += float(val_cnt)

    taps = {s: adapter.tap(s) for s in sites}
    patch_verify: dict[str, float] = {}
    upstream_verify: dict[str, float] = {}
    t_eval = time.time()

    for idx_i, host_i in enumerate(paired_hosts):
        donor_j = donor_of[host_i]
        th_cpu = targets_cpu[host_i]
        td_cpu = targets_cpu[donor_j]
        if not torch.equal(th_cpu["boxes"], td_cpu["boxes"]):
            raise RuntimeError(f"host {host_i} and donor {donor_j} merged boxes differ despite matching grid")

        host_img = data_fast[host_i].image
        enc = adapter.encode(host_img)
        pos_by_stage = {st: enc.stages[st].pos.to(dev) for st in enc.stages}

        role_tg = {}
        for role, t_cpu in (("host", th_cpu), ("donor", td_cpu)):
            role_tg[role] = {
                "pix": t_cpu["pix"].to(dev),
                "valid": t_cpu["valid"].to(dev),
                "bin": t_cpu["bin"].to(dev),
                "labels": t_cpu["labels"].to(dev),
                "inst": t_cpu["inst"].to(dev),
                "n_inst": t_cpu["n_inst"],
                "image_id": t_cpu["image_id"],
            }

        none_acts_first = None
        for cond in conditions:
            with _patch_ds_context(adapter, cond, cached_ds[donor_j]), capture(taps) as acts:
                adapter.forward(enc)

            # Runtime causal verification on the first paired image
            if idx_i == 0:
                if cond == "none":
                    none_acts_first = {s: acts[s].detach().clone() for s in sites if s in ("llm.0", "pre.0")}
                else:
                    if none_acts_first is not None:
                        max_up = max(
                            float((acts[s].float() - none_acts_first[s].float()).abs().max())
                            for s in none_acts_first
                        )
                        upstream_verify[cond] = max_up
                        if max_up > 1e-6:
                            raise RuntimeError(f"condition {cond} mutated upstream site (max_diff={max_up})")
                    if cond.startswith("patch_ds"):
                        ks = list(range(len(ds_sites))) if cond == "patch_ds_all" else [int(cond[8:])]
                        for k in ks:
                            pre_s, post_s = f"pre.{k}", f"llm.{k + 1}"
                            if pre_s in acts and post_s in acts:
                                h_pre = acts[pre_s].flatten(0, -2)[pos_by_stage["pre"]].float()
                                h_post = acts[post_s].flatten(0, -2)[pos_by_stage["llm"]].float()
                                expected = cached_ds[donor_j][k].to(dev).float()
                                err = float(((h_post - h_pre) - expected).abs().max())
                                patch_verify[f"{cond}:ds.{k}"] = err
                                if err > 5e-2:  # bfloat16 residual addition tolerance (~50 * 2^-7 ≈ 0.39 worst case, typically <0.05)
                                    # Check relative error for large bfloat16 residual norms
                                    rel = err / max(float(h_post.abs().max()), 1.0)
                                    if rel > 2e-2:
                                        raise RuntimeError(f"patch verification failed for {cond} ds.{k}: err={err}, rel={rel}")

            target_logp = None
            if lenses and final is not None:
                h_fin = acts[final].flatten(0, -2)[pos_by_stage[stage_of(final)]]
                target_logp = torch.log_softmax(adapter.unembed(h_fin).float(), -1)

            for s in sites:
                h = acts[s].flatten(0, -2)[pos_by_stage[stage_of(s)]]

                # Dense readout (host and donor)
                if s in ridge_W:
                    pred = Ridge._bias(h, torch.float32) @ ridge_W[s]
                    for role in ("host", "donor"):
                        tg = role_tg[role]
                        v = tg["valid"]
                        if v.any():
                            dense_acc[(cond, s, role)].update(pred[v], tg["pix"][v])

                # Semantic readout (host, donor, and conflict forced-choice)
                if sem is not None:
                    logits_all = sem.logits(s, h)
                    for role in ("host", "donor"):
                        tg = role_tg[role]
                        m = tg["labels"] >= 0
                        if not m.any():
                            continue
                        logits = logits_all[m]
                        y = tg["labels"][m]
                        pred_cls = logits.argmax(-1)
                        ck = (cond, s, role)
                        sem_conf[ck] = sem_conf.get(ck, 0) + confusion(pred_cls, y, n_classes)
                        add_scal(sem_scal, (*ck, "acc"), float((pred_cls == y).sum()), int(y.numel()))
                        add_scal(sem_scal, (*ck, "ce"), float(F.cross_entropy(logits, y, reduction="sum")), int(y.numel()))
                        present, n_tok = torch.unique(y, return_counts=True)
                        major = present[n_tok.argmax()]
                        if len(present) >= 2:
                            within = present[logits[:, present].argmax(-1)]
                            add_scal(sem_scal, (*ck, "within_acc"), float((within == y).sum()), int(y.numel()))
                            add_scal(sem_scal, (*ck, "within_major"), float((y == major).sum()), int(y.numel()))

                    yh = role_tg["host"]["labels"]
                    yd = role_tg["donor"]["labels"]
                    conf_m = (yh >= 0) & (yd >= 0) & (yh != yd)
                    if conf_m.any():
                        lc = logits_all[conf_m]
                        yhc = yh[conf_m]
                        ydc = yd[conf_m]
                        row_idx = torch.arange(lc.shape[0], device=dev)
                        lh = lc[row_idx, yhc]
                        ld = lc[row_idx, ydc]
                        add_scal(conflict_scal, (cond, s, "p_choose_donor"), float((ld > lh).sum()), int(lc.shape[0]))
                        add_scal(conflict_scal, (cond, s, "logit_gap_donor_minus_host"), float((ld - lh).sum()), int(lc.shape[0]))

                # Lens readout (logit & text, host and donor)
                if lenses and s in lens_sites:
                    for lname, lmod in lenses.items():
                        logp = lmod.logp(s, h, adapter.unembed)
                        top = logp.topk(topk, -1).indices
                        for role in ("host", "donor"):
                            tg = role_tg[role]
                            on_img = tg["bin"] != grid**2
                            if role == "host" and on_img.any():
                                kl = tuned_lens.kl_per_token(logp[on_img], target_logp[on_img])
                                add_scal(lens_scal, (cond, s, role, lname, "kl"), float(kl.sum()), int(kl.numel()))
                            m = tg["labels"] >= 0
                            mv = m & verbal[tg["labels"].clamp(min=0)] if m.any() else None
                            if mv is not None and mv.any():
                                eff = tuned_lens.effective_mask(top[on_img] if on_img.any() else top, name_mask, syn_mask)
                                yv, inst = tg["labels"][mv], tg["inst"][mv]
                                off = 1 + (tg["image_id"] * 2654435761 + seed) % (len(verbal_ids) - 1)
                                yc = verbal_ids[(verbal_rank[yv] + off) % len(verbal_ids)]
                                seen = torch.bincount(inst, minlength=tg["n_inst"]) > 0
                                for mname, cls in (("topk_hit", yv), ("topk_hit_ctrl", yc)):
                                    hit = eff[cls[:, None], top[mv]].any(-1).double()
                                    add_scal(lens_scal, (cond, s, role, lname, mname), float(hit.sum()), int(hit.numel()))
                                    obj = torch.zeros(tg["n_inst"], device=dev, dtype=torch.float64).index_add_(0, inst, hit) > 0
                                    add_scal(
                                        lens_scal,
                                        (cond, s, role, lname, mname.replace("topk", "obj")),
                                        float(obj[seen].sum()),
                                        float(seen.sum()),
                                    )

        if (idx_i + 1) % 50 == 0 or idx_i + 1 == len(paired_hosts):
            rate = (idx_i + 1) / max(time.time() - t_eval, 1e-6)
            eta = (len(paired_hosts) - idx_i - 1) / max(rate, 1e-6) / 60.0
            print(f"[resample] {idx_i + 1}/{len(paired_hosts)} pairs  {rate:.2f} pair/s  eta {eta:.1f} min", flush=True)

    # ---- Step 6: write CSV + summary.json ----
    rows: list[dict] = []

    def emit(cond: str, site: str, role: str, readout: str, metric: str, value: float) -> None:
        rows.append(dict(condition=cond, site=site, role=role, readout=readout, metric=metric, value=float(value)))

    for (cond, s, role), acc in dense_acc.items():
        for met, val in acc.metrics().items():
            emit(cond, s, role, "dense", met, val)

    for (cond, s, role), cf in sem_conf.items():
        emit(cond, s, role, "semantic", "macro_f1", macro_f1(cf))
    for (cond, s, role, met), (tot, cnt) in sem_scal.items():
        emit(cond, s, role, "semantic", met, tot / cnt)
    for cond in conditions:
        for s in sites:
            for role in ("host", "donor"):
                wa = sem_scal.get((cond, s, role, "within_acc"))
                wm = sem_scal.get((cond, s, role, "within_major"))
                if wa and wm:
                    emit(cond, s, role, "semantic", "within_margin", wa[0] / wa[1] - wm[0] / wm[1])
    for (cond, s, met), (tot, cnt) in conflict_scal.items():
        emit(cond, s, "conflict", "semantic", met, tot / cnt)
        if met == "p_choose_donor":
            emit(cond, s, "conflict", "semantic", "n_conflict_tokens", cnt)

    for (cond, s, role, lname, met), (tot, cnt) in lens_scal.items():
        emit(cond, s, role, lname, met, tot / cnt)

    csv_path = out / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "site", "role", "readout", "metric", "value"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "model": adapter.name,
        "git_sha": _git_sha(Path(__file__).parent),
        "probes_path": str(probes_path),
        "split": split,
        "split_seed": split_seed,
        "limit": limit,
        "n_total": n_total,
        "n_paired": len(paired_hosts),
        "n_singletons_excluded": len(singletons),
        "n_paired_buckets": sum(1 for v in buckets.values() if len(v) >= 2),
        "conditions": list(conditions),
        "sites": list(sites),
        "patch_llm": patch_llm,
        "used_visual_only": used_visual_only,
        "visual_vs_forward_max_abs_diff": visual_vs_forward_diff,
        "upstream_verify_max_abs_diff": upstream_verify,
        "patch_verify_max_abs_diff": patch_verify,
        "n_csv_rows": len(rows),
        "walltime_s": round(time.time() - t0, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
    }
    json_path = out / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {csv_path} ({len(rows)} rows) and {json_path} in {summary['walltime_s']} s", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-image DeepStack resample-patching eval")
    ap.add_argument("--adapter", required=True, help="path/to/adapter.py:factory")
    ap.add_argument("--arg", action="append", default=[], metavar="K=V")
    ap.add_argument("--probes", required=True, help="path to baseline probes.pt")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--split", default="test")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument(
        "--conditions",
        default="none,patch_ds0,patch_ds1,patch_ds2,patch_ds_all,mean_ds_all,zero_ds_all",
    )
    ap.add_argument("--sites", default="")
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--grid", type=int, default=24)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    adapter = _load_factory(a.adapter)(**dict(kv.split("=", 1) for kv in a.arg))
    conds = tuple(c.strip() for c in a.conditions.split(",") if c.strip())
    sites = tuple(s.strip() for s in a.sites.split(",") if s.strip()) or None
    resample_patch(
        adapter,
        probes_path=a.probes,
        out_dir=a.out,
        split=a.split,
        split_seed=a.split_seed,
        limit=a.limit,
        data_root=a.data_root,
        conditions=conds,
        sites=sites,
        res=a.res,
        grid=a.grid,
        topk=a.topk,
        seed=a.seed,
    )


if __name__ == "__main__":
    main()
