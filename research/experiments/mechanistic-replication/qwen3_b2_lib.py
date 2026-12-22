"""Shared Track B1 + B2 library for Qwen3-VL-2B & Qwen3-VL-8B mechanistic replication & recovery dissection.

Self-contained under `research/experiments/mechanistic-replication/` (zero edits to `src/vlviz/` or `models/`).
"""

from contextlib import ExitStack, contextmanager, nullcontext
import csv
import gc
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
from vlviz.core.semantic import (
    LogisticProbes,
    LstsqProbes,
    confusion,
    key as site_key,
    load_semantic,
    macro_f1,
)
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture, patch

LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
L2S = (1e-1, 1e-2, 1e-3, 1e-4)


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_sha(repo_hint: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_hint, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


def fix_inplace_deepstack(adapter) -> None:
    """Make Qwen3VLTextModel._deepstack_process out-of-place (fixes transformers 4.57.6 aliasing of pre.k)."""
    orig = adapter.lm._deepstack_process

    def _safe_deepstack(hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor, visual_embeds: torch.Tensor):
        return orig(hidden_states.clone(), visual_pos_masks, visual_embeds)

    adapter.lm._deepstack_process = _safe_deepstack


def register_ds_means(adapter, ds_means: list[torch.Tensor]) -> None:
    """Dynamically attach mean_ds{0,1,2} and mean_ds_all conditions onto an existing Qwen3VL adapter."""
    n_ds = len(adapter.deepstack_mergers)
    if len(ds_means) != n_ds:
        raise ValueError(f"expected {n_ds} ds_means, got {len(ds_means)}")
    adapter.ds_means = [mu.to(adapter.device, adapter.model.dtype).reshape(1, -1) for mu in ds_means]

    @contextmanager
    def _patch_many(modules, fns):
        with ExitStack() as stack:
            for mod, fn in zip(modules, fns):
                stack.enter_context(patch(mod, fn))
            yield

    for k, mu in enumerate(adapter.ds_means):
        mod = adapter.deepstack_mergers[k]
        fn = lambda x, m=mu: m.to(x.device, x.dtype).expand_as(x)  # noqa: E731
        adapter.conditions[f"mean_ds{k}"] = lambda mod=mod, fn=fn: patch(mod, fn)
    fns = [lambda x, m=mu: m.to(x.device, x.dtype).expand_as(x) for mu in adapter.ds_means]  # noqa: E731
    adapter.conditions["mean_ds_all"] = lambda ms=list(adapter.deepstack_mergers), fns=fns: _patch_many(ms, fns)


def forward_visual_only(adapter, enc) -> bool:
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


def build_self_only_mask(seq_len: int, p_start: int, p_end: int, device, dtype) -> torch.Tensor:
    """4D additive mask [1, 1, S, S]: prefix causal, image token -> prefix + self only, suffix causal."""
    neg = torch.finfo(dtype).min
    mask = torch.full((1, 1, seq_len, seq_len), neg, device=device, dtype=dtype)
    for q in range(seq_len):
        if q < p_start:
            mask[0, 0, q, : q + 1] = 0.0
        elif q < p_end:
            mask[0, 0, q, :p_start] = 0.0
            mask[0, 0, q, q] = 0.0
        else:
            mask[0, 0, q, : q + 1] = 0.0
    return mask


@contextmanager
def patch_llm0_ctx(adapter, pos: torch.Tensor, replacement: torch.Tensor):
    """Replace visual positions of llm.0 (input to llm_layers[0]) with replacement [n_vis, d] or [1, d]."""

    def pre_hook(module, args):
        h = args[0].clone()
        rep = replacement.to(device=h.device, dtype=h.dtype)
        if rep.shape[0] == 1 and int(pos.numel()) > 1:
            rep = rep.expand(int(pos.numel()), -1)
        h[0, pos] = rep
        return (h, *args[1:])

    handle = adapter.llm_layers[0].register_forward_pre_hook(pre_hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def mask_after_ctx(adapter, start_layer: int, attn_mask: torch.Tensor):
    """Override attention_mask for llm_layers[start_layer:]."""

    def pre_hook(module, args, kwargs):
        nk = dict(kwargs)
        nk["attention_mask"] = attn_mask
        return args, nk

    handles = [
        adapter.llm_layers[i].register_forward_pre_hook(pre_hook, with_kwargs=True)
        for i in range(start_layer, len(adapter.llm_layers))
    ]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def patch_ds_ctx(adapter, cond: str, donor_ds: list[torch.Tensor]):
    if cond == "none":
        return nullcontext()
    if cond in ("mean_ds_all", "zero_ds_all"):
        if cond not in adapter.conditions:
            raise ValueError(f"condition {cond!r} not registered on {adapter.name}")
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
        raise ValueError(f"unknown ds condition {cond!r}")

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


def condition_ctx(
    adapter,
    cond: str,
    pos: torch.Tensor,
    donor_ds: list[torch.Tensor],
    donor_llm0: torch.Tensor | None,
    llm0_mean: torch.Tensor | None,
    self_mask: torch.Tensor | None,
):
    if cond in ("none", "patch_ds0", "patch_ds1", "patch_ds2", "patch_ds_all", "mean_ds_all", "zero_ds_all"):
        return patch_ds_ctx(adapter, cond, donor_ds)
    if cond == "patch_llm0_only":
        if donor_llm0 is None:
            raise ValueError("patch_llm0_only requires donor_llm0")
        return patch_llm0_ctx(adapter, pos, donor_llm0)
    if cond == "mean_llm0":
        if llm0_mean is None:
            raise ValueError("mean_llm0 requires llm0_mean")
        return patch_llm0_ctx(adapter, pos, llm0_mean.reshape(1, -1))
    if cond == "patch_ds_all_self_after_3":
        if self_mask is None:
            raise ValueError("patch_ds_all_self_after_3 requires self_mask")
        stack = ExitStack()
        stack.enter_context(patch_ds_ctx(adapter, "patch_ds_all", donor_ds))
        stack.enter_context(mask_after_ctx(adapter, 3, self_mask))
        return stack
    if cond == "none_self_after_3":
        if self_mask is None:
            raise ValueError("none_self_after_3 requires self_mask")
        return mask_after_ctx(adapter, 3, self_mask)
    raise ValueError(f"unsupported condition {cond!r}")


def pair_exact_grid(grid_of: list[tuple[int, ...]]) -> tuple[dict[int, int], list[int], list[int], int]:
    """Deterministic cyclic pairing inside exact (t, grid_h, grid_w) buckets (matches resample_patch.py)."""
    buckets: dict[tuple[int, ...], list[int]] = {}
    for i, gkey in enumerate(grid_of):
        buckets.setdefault(gkey, []).append(i)
    donor_of: dict[int, int] = {}
    singletons: list[int] = []
    for gkey, idxs in buckets.items():
        if len(idxs) < 2:
            singletons.extend(idxs)
            continue
        for p, host_idx in enumerate(idxs):
            donor_of[host_idx] = idxs[(p + 1) % len(idxs)]
    paired_hosts = sorted(donor_of)
    assert sorted(donor_of.values()) == paired_hosts, "donor pairing is not a bijection"
    assert all(donor_of[i] != i and grid_of[donor_of[i]] == grid_of[i] for i in paired_hosts)
    n_buckets = sum(1 for v in buckets.values() if len(v) >= 2)
    return donor_of, paired_hosts, singletons, n_buckets


class DenseAccum:
    """Float64 orthogonal mean/detail R^2, Pearson r, and projection slope accumulator (exact resample_patch.py)."""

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
def augment_probes_and_means(
    adapter,
    base_probes_path: Path,
    extra_sites: tuple[str, ...],
    out_probes_path: Path,
    out_means_path: Path,
    out_llm0_mean_path: Path,
    split_seed: int = 0,
    data_root: str | None = None,
    limit: int | None = None,
    res: int = 224,
) -> dict:
    """Compute train ds_means + llm0_mean and fit protocol-v2 Ridge+Logistic probes for `extra_sites`.

    Merges newly fitted `extra_sites` into a copy of `base_probes_path` without modifying original sites.
    """
    t0 = time.time()
    dev = adapter.device
    n_ds = len(adapter.deepstack_mergers)
    ds_sites = [f"ds.{k}" for k in range(n_ds)]

    base_state = torch.load(base_probes_path, map_location="cpu", weights_only=False)
    manifest_path = base_probes_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    patch_llm = int(manifest.get("patch", {}).get("llm", geometry.nominal_patch_size(adapter, res)["llm"]))
    d_out = 3 * patch_llm * patch_llm

    data = {sp: Coco(sp, split_seed, data_root, limit, masks=True) for sp in ("train", "val", "test")}
    n_classes = len(data["train"].names)

    # Probe dims on train[0]
    tap_sites = list(dict.fromkeys(list(extra_sites) + ["llm.0"] + ds_sites))
    taps = {s: adapter.tap(s) for s in tap_sites}
    enc0 = adapter.encode(data["train"][0].image)
    with capture(taps) as acts0:
        adapter.forward(enc0)
    dims = {s: int(acts0[s].shape[-1]) for s in extra_sites}
    d_llm = int(acts0["llm.0"].shape[-1])

    # Accumulators
    ds_sum = [torch.zeros(d_llm, dtype=torch.float64, device=dev) for _ in range(n_ds)]
    ds_cnt = 0
    llm0_sum = torch.zeros(d_llm, dtype=torch.float64, device=dev)
    llm0_cnt = 0

    ridge = {s: Ridge(dims[s], d_out, LAMBDAS, dev) for s in extra_sites}
    sem = LogisticProbes(dims, n_classes, L2S, dev, max_iter=600)

    # Train pass
    t_tr = time.time()
    for i in range(len(data["train"])):
        sample = data["train"][i]
        enc = adapter.encode(sample.image)
        pos_llm = enc.stages["llm"].pos.to(dev)
        pos_ds = enc.stages["ds"].pos.to(dev)
        cells = enc.stages["llm"].boxes.to(dev).float()
        target = canonical(sample.image, res).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch_llm)
        classes = sample.classes.to(dev)
        crowd = None if sample.crowd is None else sample.crowd.to(dev)
        labels, _ = geometry.mask_labels(cells, sample.masks.to(dev), classes, None, crowd)

        with capture(taps) as acts:
            adapter.forward(enc)

        for k in range(n_ds):
            h_ds = acts[f"ds.{k}"].flatten(0, -2)[pos_ds].double()
            ds_sum[k] += h_ds.sum(0)
        ds_cnt += int(pos_ds.numel())

        h_llm0 = acts["llm.0"].flatten(0, -2)[pos_llm].double()
        llm0_sum += h_llm0.sum(0)
        llm0_cnt += int(pos_llm.numel())

        for s in extra_sites:
            h = acts[s].flatten(0, -2)[pos_llm]
            if valid.any():
                ridge[s].update(h[valid], pix[valid])
            sem.update(s, h, labels)

        if (i + 1) % 300 == 0 or i + 1 == len(data["train"]):
            rate = (i + 1) / max(time.time() - t_tr, 1e-6)
            print(f"[augment train] {i + 1}/{len(data['train'])}  {rate:.2f} img/s", flush=True)

    ds_means = [(s_vec / max(ds_cnt, 1)).float().cpu() for s_vec in ds_sum]
    llm0_mean = (llm0_sum / max(llm0_cnt, 1)).float().cpu()
    out_means_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({f"ds.{k}": ds_means[k] for k in range(n_ds)}, out_means_path)
    torch.save({"llm.0": llm0_mean, "n_tokens": llm0_cnt}, out_llm0_mean_path)

    for r in ridge.values():
        r.solve()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    sem.solve()

    # Val pass: select lambda & L2
    t_va = time.time()
    val_taps = {s: adapter.tap(s) for s in extra_sites}
    for i in range(len(data["val"])):
        sample = data["val"][i]
        enc = adapter.encode(sample.image)
        pos_llm = enc.stages["llm"].pos.to(dev)
        cells = enc.stages["llm"].boxes.to(dev).float()
        target = canonical(sample.image, res).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch_llm)
        classes = sample.classes.to(dev)
        crowd = None if sample.crowd is None else sample.crowd.to(dev)
        labels, _ = geometry.mask_labels(cells, sample.masks.to(dev), classes, None, crowd)

        with capture(val_taps) as acts:
            adapter.forward(enc)
        for s in extra_sites:
            h = acts[s].flatten(0, -2)[pos_llm]
            if valid.any():
                ridge[s].val_update(h[valid], pix[valid])
            sem.val_update(s, h, labels)
        if (i + 1) % 250 == 0 or i + 1 == len(data["val"]):
            rate = (i + 1) / max(time.time() - t_va, 1e-6)
            print(f"[augment val] {i + 1}/{len(data['val'])}  {rate:.2f} img/s", flush=True)

    for r in ridge.values():
        r.select()
    sem.select()

    # Test evaluation of newly added baseline sites
    dense_te = {s: DenseAccum(d_out, dev) for s in extra_sites}
    sem_conf = {s: torch.zeros(n_classes, n_classes, dtype=torch.long, device=dev) for s in extra_sites}
    wm_num = {s: 0.0 for s in extra_sites}
    wm_maj = {s: 0.0 for s in extra_sites}
    wm_den = {s: 0 for s in extra_sites}

    t_te = time.time()
    for i in range(len(data["test"])):
        sample = data["test"][i]
        enc = adapter.encode(sample.image)
        pos_llm = enc.stages["llm"].pos.to(dev)
        cells = enc.stages["llm"].boxes.to(dev).float()
        target = canonical(sample.image, res).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch_llm)
        classes = sample.classes.to(dev)
        crowd = None if sample.crowd is None else sample.crowd.to(dev)
        labels, _ = geometry.mask_labels(cells, sample.masks.to(dev), classes, None, crowd)

        with capture(val_taps) as acts:
            adapter.forward(enc)
        for s in extra_sites:
            h = acts[s].flatten(0, -2)[pos_llm]
            if valid.any():
                dense_te[s].update(ridge[s].predict(h[valid]), pix[valid])
            m = labels >= 0
            if m.any():
                logits = sem.logits(s, h[m])
                y = labels[m]
                sem_conf[s] += confusion(logits.argmax(-1), y, n_classes)
                present, n_tok = torch.unique(y, return_counts=True)
                if len(present) >= 2:
                    major = present[n_tok.argmax()]
                    within = present[logits[:, present].argmax(-1)]
                    wm_num[s] += float((within == y).sum())
                    wm_maj[s] += float((y == major).sum())
                    wm_den[s] += int(y.numel())
        if (i + 1) % 250 == 0 or i + 1 == len(data["test"]):
            rate = (i + 1) / max(time.time() - t_te, 1e-6)
            print(f"[augment test] {i + 1}/{len(data['test'])}  {rate:.2f} img/s", flush=True)

    # Merge into copy of base_state (never overwrite pre-existing sites!)
    merged = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base_state.items()}
    sem_sd = sem.state_dict()
    added_metrics = {}
    for s in extra_sites:
        if s not in merged["ridge"]:
            merged["ridge"][s] = ridge[s].W[ridge[s].best].cpu()
        if s not in merged["semantic"]:
            merged["semantic"][s] = sem_sd[s]
        dm = dense_te[s].metrics()
        added_metrics[s] = {
            "r2": dm.get("r2"),
            "r2_mean": dm.get("r2_mean"),
            "r2_detail": dm.get("r2_detail"),
            "ridge_lambda": LAMBDAS[ridge[s].best],
            "macro_f1": macro_f1(sem_conf[s]),
            "within_margin": (wm_num[s] - wm_maj[s]) / max(wm_den[s], 1),
            "sem_l2": sem.chosen(s)[1],
            "sem_val_f1": sem.val_f1[s],
        }
        print(
            f"[augment site {s}] r2_detail={dm.get('r2_detail', float('nan')):.4f} "
            f"r2_mean={dm.get('r2_mean', float('nan')):.4f} "
            f"macro_f1={added_metrics[s]['macro_f1']:.4f} "
            f"within_margin={added_metrics[s]['within_margin']:+.4f}",
            flush=True,
        )

    out_probes_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, out_probes_path)
    # Copy manifest alongside so downstream tools see patch sizes
    if manifest_path.is_file():
        (out_probes_path.parent / "manifest.json").write_text(manifest_path.read_text())

    # Compute ds_means geometry
    ds_norms = [float(mu.norm()) for mu in ds_means]
    ds_cos = {}
    for a_i in range(n_ds):
        for b_i in range(a_i + 1, n_ds):
            ds_cos[f"ds.{a_i}_ds.{b_i}"] = float(F.cosine_similarity(ds_means[a_i], ds_means[b_i], dim=0))
    return {
        "probes_path": str(out_probes_path),
        "means_path": str(out_means_path),
        "llm0_mean_path": str(out_llm0_mean_path),
        "n_train_tokens": ds_cnt,
        "ds_mean_norms": ds_norms,
        "ds_mean_cosines": ds_cos,
        "llm0_mean_norm": float(llm0_mean.norm()),
        "added_sites": added_metrics,
        "walltime_s": round(time.time() - t0, 1),
    }


@torch.no_grad()
def run_interventions_test(
    adapter,
    probes_path: Path,
    out_dir: Path,
    conditions: tuple[str, ...],
    sites: tuple[str, ...],
    llm0_mean: torch.Tensor | None = None,
    split: str = "test",
    split_seed: int = 0,
    limit: int | None = None,
    data_root: str | None = None,
    res: int = 224,
    grid: int = 24,
    topk: int = 5,
    seed: int = 0,
) -> dict:
    """Run cross-image resample-patching & Track B2 causal interventions on exact-grid test pairs."""
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = adapter.device
    dt = adapter.model.dtype
    adapter.model.requires_grad_(False)

    manifest_path = probes_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    state = torch.load(probes_path, map_location=dev, weights_only=False)
    ds_sites = [f"ds.{k}" for k in range(len(adapter.deepstack_mergers))]

    data_fast = Coco(split, split_seed, data_root, limit, masks=False)
    data_full = Coco(split, split_seed, data_root, limit, masks=True)
    assert data_fast.ids == data_full.ids
    class_names = data_full.names
    class_synonyms = data_full.synonyms
    n_classes = len(class_names)

    # ---- Step 1: visual-only prepass to cache donor ds.0..2 AND donor visual.merger (llm.0) ----
    t_pre = time.time()
    vis_taps = {s: adapter.tap(s) for s in ds_sites}
    vis_taps["_llm0_vis"] = (adapter.visual.merger, "out")
    full_check_taps = {**vis_taps, **{s: adapter.tap(s) for s in sites}}

    cached_ds: list[list[torch.Tensor]] = []
    cached_llm0: list[torch.Tensor] = []
    grid_of: list[tuple[int, ...]] = []
    visual_vs_forward_diff = 0.0
    merger_vs_llm0_diff = 0.0
    used_visual_only = False

    n_total = len(data_fast)
    for i in range(n_total):
        enc = adapter.encode(data_fast[i].image)
        gkey = tuple(int(x) for x in enc.inputs["image_grid_thw"][0].tolist())
        grid_of.append(gkey)
        ds_pos = enc.stages["ds"].pos.to(dev)
        llm_pos = enc.stages["llm"].pos.to(dev)
        if i == 0:
            with capture(full_check_taps) as full_acts:
                adapter.forward(enc)
            with capture(vis_taps) as vis_acts:
                used_visual_only = forward_visual_only(adapter, enc)
            for s in ds_sites:
                a = full_acts[s].flatten(0, -2)[ds_pos].float()
                b = vis_acts[s].flatten(0, -2)[ds_pos].float()
                visual_vs_forward_diff = max(visual_vs_forward_diff, float((a - b).abs().max()))
            m_vis = vis_acts["_llm0_vis"].flatten(0, -2)[ds_pos].float()
            m_full = full_acts["llm.0"].flatten(0, -2)[llm_pos].float()
            merger_vs_llm0_diff = float((m_vis - m_full).abs().max())
            if visual_vs_forward_diff > 1e-4 or merger_vs_llm0_diff > 1e-4:
                raise RuntimeError(
                    f"visual-only mismatch: ds={visual_vs_forward_diff} merger={merger_vs_llm0_diff}"
                )
            dims = {s: int(full_acts[s].shape[-1]) for s in sites}
            acts = vis_acts
        else:
            with capture(vis_taps) as acts:
                forward_visual_only(adapter, enc)
        cached_ds.append([acts[s].detach().cpu() for s in ds_sites])
        cached_llm0.append(acts["_llm0_vis"].flatten(0, -2)[ds_pos].detach().cpu())
        if (i + 1) % 250 == 0 or i + 1 == n_total:
            rate = (i + 1) / max(time.time() - t_pre, 1e-6)
            print(f"[prepass {split}] {i + 1}/{n_total}  {rate:.2f} img/s", flush=True)

    donor_of, paired_hosts, singletons, n_buckets = pair_exact_grid(grid_of)
    print(
        f"[pairing {split}] {len(paired_hosts)}/{n_total} paired across {n_buckets} buckets ({len(singletons)} singletons)",
        flush=True,
    )

    # ---- Step 2: load frozen baseline probes & lenses ----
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
        vocab = adapter.unembed(torch.zeros(1, dims[final], device=dev, dtype=dt)).shape[-1]
        name_mask, syn_mask = tuned_lens.class_vocab_masks(adapter.vocab(), class_names, class_synonyms, vocab, dev)
        verbal = (name_mask | syn_mask).any(1)
        verbal_ids, verbal_rank = verbal.nonzero().squeeze(1), torch.cumsum(verbal, 0) - 1

    # ---- Step 3: precompute targets ----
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

    # ---- Step 4: evaluate all conditions ----
    d_out = 3 * patch_llm * patch_llm
    dense_acc: dict[tuple[str, str, str], DenseAccum] = {
        (c, s, r): DenseAccum(d_out, dev) for c in conditions for s in ridge_W for r in ("host", "donor")
    }
    sem_conf: dict[tuple[str, str, str], torch.Tensor] = {}
    sem_scal: dict[tuple[str, str, str, str], list[float]] = {}
    conflict_scal: dict[tuple[str, str, str], list[float]] = {}
    lens_scal: dict[tuple[str, str, str, str, str], list[float]] = {}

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
    self_mask_cache: dict[tuple[int, int, int], torch.Tensor] = {}
    verify_log: dict[str, float] = {}
    nan_inf_count = 0
    t_eval = time.time()

    need_self_mask = any("self_after_3" in c for c in conditions)

    for idx_i, host_i in enumerate(paired_hosts):
        donor_j = donor_of[host_i]
        th_cpu = targets_cpu[host_i]
        td_cpu = targets_cpu[donor_j]
        if not torch.equal(th_cpu["boxes"], td_cpu["boxes"]):
            raise RuntimeError(f"host {host_i} and donor {donor_j} merged boxes differ")

        enc = adapter.encode(data_fast[host_i].image)
        pos_by_stage = {st: enc.stages[st].pos.to(dev) for st in enc.stages}
        pos_llm = pos_by_stage["llm"]

        self_mask = None
        if need_self_mask:
            sl = int(enc.inputs["input_ids"].shape[1])
            ps, pe = int(pos_llm[0]), int(pos_llm[-1]) + 1
            mkey = (sl, ps, pe)
            if mkey not in self_mask_cache:
                self_mask_cache[mkey] = build_self_only_mask(sl, ps, pe, dev, dt)
            self_mask = self_mask_cache[mkey]

        role_tg = {
            role: {
                "pix": tc["pix"].to(dev),
                "valid": tc["valid"].to(dev),
                "bin": tc["bin"].to(dev),
                "labels": tc["labels"].to(dev),
                "inst": tc["inst"].to(dev),
                "n_inst": tc["n_inst"],
                "image_id": tc["image_id"],
            }
            for role, tc in (("host", th_cpu), ("donor", td_cpu))
        }

        first_acts_by_cond: dict[str, dict[str, torch.Tensor]] = {}
        for cond in conditions:
            with (
                condition_ctx(adapter, cond, pos_llm, cached_ds[donor_j], cached_llm0[donor_j], llm0_mean, self_mask),
                capture(taps) as acts,
            ):
                adapter.forward(enc)

            if idx_i == 0:
                if cond in ("none", "patch_ds_all"):
                    first_acts_by_cond[cond] = {
                        s: acts[s].detach().clone() for s in sites if s in ("llm.0", "pre.0", "llm.1", "llm.3")
                    }
                if cond in ("patch_ds0", "patch_ds1", "patch_ds2", "patch_ds_all", "mean_ds_all", "zero_ds_all"):
                    if "none" in first_acts_by_cond:
                        up = max(
                            float((acts[s].float() - first_acts_by_cond["none"][s].float()).abs().max())
                            for s in ("llm.0", "pre.0")
                            if s in first_acts_by_cond["none"]
                        )
                        verify_log[f"upstream_{cond}"] = up
                        if up > 1e-6:
                            raise RuntimeError(f"condition {cond} mutated upstream site: {up}")
                if cond == "patch_llm0_only" and "llm.0" in acts:
                    err = float(
                        (acts["llm.0"].flatten(0, -2)[pos_llm].float() - cached_llm0[donor_j].to(dev).float())
                        .abs()
                        .max()
                    )
                    verify_log["patch_llm0_only_vs_donor"] = err
                    if err > 1e-4:
                        raise RuntimeError(f"patch_llm0_only mismatch: {err}")
                if cond == "patch_ds_all_self_after_3" and "patch_ds_all" in first_acts_by_cond:
                    pre3 = max(
                        float((acts[s].float() - first_acts_by_cond["patch_ds_all"][s].float()).abs().max())
                        for s in ("llm.0", "llm.1", "llm.3")
                        if s in first_acts_by_cond["patch_ds_all"]
                    )
                    verify_log["self_after_3_pre3_diff"] = pre3
                    if pre3 > 1e-6:
                        raise RuntimeError(f"self_after_3 mutated pre-layer-3 site: {pre3}")

            target_logp = None
            if lenses and final is not None:
                h_fin = acts[final].flatten(0, -2)[pos_by_stage[stage_of(final)]]
                target_logp = torch.log_softmax(adapter.unembed(h_fin).float(), -1)

            for s in sites:
                h = acts[s].flatten(0, -2)[pos_by_stage[stage_of(s)]]
                if not torch.isfinite(h).all():
                    nan_inf_count += int((~torch.isfinite(h)).sum())

                if s in ridge_W:
                    pred = Ridge._bias(h, torch.float32) @ ridge_W[s]
                    for role in ("host", "donor"):
                        tg = role_tg[role]
                        v = tg["valid"]
                        if v.any():
                            dense_acc[(cond, s, role)].update(pred[v], tg["pix"][v])

                if sem is not None and s in sem.W:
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
                        yhc, ydc = yh[conf_m], yd[conf_m]
                        row_idx = torch.arange(lc.shape[0], device=dev)
                        lh = lc[row_idx, yhc]
                        ld = lc[row_idx, ydc]
                        add_scal(conflict_scal, (cond, s, "p_choose_donor"), float((ld > lh).sum()), int(lc.shape[0]))
                        add_scal(conflict_scal, (cond, s, "logit_gap_donor_minus_host"), float((ld - lh).sum()), int(lc.shape[0]))

                if lenses and s in lens_sites:
                    for lname, lmod in lenses.items():
                        if lname == "lens_text" and s != final and site_key(s) not in lmod.t:
                            continue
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

        if (idx_i + 1) % 100 == 0 or idx_i + 1 == len(paired_hosts):
            rate = (idx_i + 1) / max(time.time() - t_eval, 1e-6)
            eta = (len(paired_hosts) - idx_i - 1) / max(rate, 1e-6) / 60.0
            print(f"[interventions] {idx_i + 1}/{len(paired_hosts)} pairs  {rate:.2f} pair/s  eta {eta:.1f} min", flush=True)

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
        "git_sha": git_sha(Path(__file__).parent),
        "probes_path": str(probes_path),
        "split": split,
        "split_seed": split_seed,
        "limit": limit,
        "n_total": n_total,
        "n_paired": len(paired_hosts),
        "n_singletons_excluded": len(singletons),
        "n_paired_buckets": n_buckets,
        "conditions": list(conditions),
        "sites": list(sites),
        "patch_llm": patch_llm,
        "used_visual_only": used_visual_only,
        "visual_vs_forward_max_abs_diff": visual_vs_forward_diff,
        "merger_vs_llm0_max_abs_diff": merger_vs_llm0_diff,
        "verify": verify_log,
        "nan_inf_count": nan_inf_count,
        "n_csv_rows": len(rows),
        "walltime_s": round(time.time() - t0, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[interventions done] wrote {csv_path} ({len(rows)} rows) in {summary['walltime_s']} s "
        f"(nan={nan_inf_count} peak_gpu={summary['peak_gpu_gb']} GB)",
        flush=True,
    )
    if nan_inf_count > 0:
        raise RuntimeError(f"detected {nan_inf_count} non-finite activations in interventions!")
    return summary


@torch.no_grad()
def collect_patch_ds_all_splits(
    adapter,
    probe_sites: tuple[str, ...],
    split_seed: int = 0,
    data_root: str | None = None,
    limit: int | None = None,
    res: int = 224,
    compute_llm0_mean: bool = False,
) -> dict:
    """Run one `patch_ds_all` pass over paired train/val/test splits, caching labeled CPU activations
    and streaming dense host/donor Ridge probes.

    Returns a CPU-heavy bundle so the caller can unload `adapter` before running L-BFGS solving on empty GPU.
    """
    t0 = time.time()
    dev = adapter.device
    n_ds = len(adapter.deepstack_mergers)
    ds_sites = [f"ds.{k}" for k in range(n_ds)]
    patch_llm = int(geometry.nominal_patch_size(adapter, res)["llm"])
    d_out = 3 * patch_llm * patch_llm

    taps = {s: adapter.tap(s) for s in probe_sites}
    vis_taps = {s: adapter.tap(s) for s in ds_sites}
    if compute_llm0_mean:
        vis_taps["_llm0_vis"] = (adapter.visual.merger, "out")

    data_fast = {sp: Coco(sp, split_seed, data_root, limit, masks=False) for sp in ("train", "val", "test")}
    data_full = {sp: Coco(sp, split_seed, data_root, limit, masks=True) for sp in ("train", "val", "test")}
    n_classes = len(data_full["train"].names)

    # Probe dims
    enc0 = adapter.encode(data_fast["train"][0].image)
    with capture(taps) as acts0:
        adapter.forward(enc0)
    dims = {s: int(acts0[s].shape[-1]) for s in probe_sites}
    d_llm = dims[probe_sites[0]]

    # Dense Ridge streaming probes (host & donor)
    ridge_host = {s: Ridge(dims[s], d_out, LAMBDAS, dev) for s in probe_sites}
    ridge_donor = {s: Ridge(dims[s], d_out, LAMBDAS, dev) for s in probe_sites}
    dense_test = {(s, r): DenseAccum(d_out, dev) for s in probe_sites for r in ("host", "donor")}

    # Stored CPU labeled activations per split & site (only union of host/donor foreground tokens!)
    buf_x: dict[str, dict[str, list[torch.Tensor]]] = {sp: {s: [] for s in probe_sites} for sp in ("train", "val", "test")}
    buf_yh: dict[str, list[torch.Tensor]] = {sp: [] for sp in ("train", "val", "test")}
    buf_yd: dict[str, list[torch.Tensor]] = {sp: [] for sp in ("train", "val", "test")}
    buf_img: dict[str, list[torch.Tensor]] = {sp: [] for sp in ("train", "val", "test")}

    llm0_sum = torch.zeros(d_llm, dtype=torch.float64, device=dev) if compute_llm0_mean else None
    llm0_cnt = 0
    pairing_stats = {}
    nan_inf_count = 0

    for sp in ("train", "val", "test"):
        t_sp = time.time()
        n_total = len(data_fast[sp])
        cached_ds: list[list[torch.Tensor]] = []
        grid_of: list[tuple[int, ...]] = []
        for i in range(n_total):
            enc = adapter.encode(data_fast[sp][i].image)
            gkey = tuple(int(x) for x in enc.inputs["image_grid_thw"][0].tolist())
            grid_of.append(gkey)
            ds_pos = enc.stages["ds"].pos.to(dev)
            with capture(vis_taps) as vacts:
                forward_visual_only(adapter, enc)
            cached_ds.append([vacts[s].detach().cpu() for s in ds_sites])
            if compute_llm0_mean and sp == "train":
                h0 = vacts["_llm0_vis"].flatten(0, -2)[ds_pos].double()
                llm0_sum += h0.sum(0)
                llm0_cnt += int(ds_pos.numel())
            if (i + 1) % 500 == 0 or i + 1 == n_total:
                rate = (i + 1) / max(time.time() - t_sp, 1e-6)
                print(f"[retrain prepass {sp}] {i + 1}/{n_total}  {rate:.2f} img/s", flush=True)

        donor_of, paired_hosts, singletons, n_buckets = pair_exact_grid(grid_of)
        pairing_stats[sp] = {"n_total": n_total, "n_paired": len(paired_hosts), "n_singletons": len(singletons), "n_buckets": n_buckets}

        # Precompute targets (masks + pixels) for paired images in this split
        targets_sp: dict[int, dict] = {}
        for i in paired_hosts:
            sample = data_full[sp][i]
            enc = adapter.encode(sample.image)
            cells = enc.stages["llm"].boxes.to(dev).float()
            target_img = canonical(sample.image, res).to(dev)
            pix, valid = geometry.pixel_targets(target_img, cells, patch_llm)
            classes = sample.classes.to(dev)
            crowd = None if sample.crowd is None else sample.crowd.to(dev)
            labels, _ = geometry.mask_labels(cells, sample.masks.to(dev), classes, None, crowd)
            targets_sp[i] = {"pix": pix.cpu(), "valid": valid.cpu(), "labels": labels.cpu()}

        t_fw = time.time()
        for idx_i, host_i in enumerate(paired_hosts):
            donor_j = donor_of[host_i]
            th = targets_sp[host_i]
            td = targets_sp[donor_j]

            enc = adapter.encode(data_fast[sp][host_i].image)
            pos_llm = enc.stages["llm"].pos.to(dev)
            with patch_ds_ctx(adapter, "patch_ds_all", cached_ds[donor_j]), capture(taps) as acts:
                adapter.forward(enc)

            pix_h, val_h = th["pix"].to(dev), th["valid"].to(dev)
            pix_d, val_d = td["pix"].to(dev), td["valid"].to(dev)
            yh_cpu, yd_cpu = th["labels"], td["labels"]
            union_m = (yh_cpu >= 0) | (yd_cpu >= 0)
            union_dev = union_m.to(dev)
            if union_m.any():
                buf_yh[sp].append(yh_cpu[union_m].to(torch.int16))
                buf_yd[sp].append(yd_cpu[union_m].to(torch.int16))
                buf_img[sp].append(torch.full((int(union_m.sum()),), idx_i, dtype=torch.int32))

            for s in probe_sites:
                h = acts[s].flatten(0, -2)[pos_llm]
                if not torch.isfinite(h).all():
                    nan_inf_count += int((~torch.isfinite(h)).sum())
                if sp == "train":
                    if val_h.any():
                        ridge_host[s].update(h[val_h], pix_h[val_h])
                    if val_d.any():
                        ridge_donor[s].update(h[val_d], pix_d[val_d])
                elif sp == "val":
                    if val_h.any():
                        ridge_host[s].val_update(h[val_h], pix_h[val_h])
                    if val_d.any():
                        ridge_donor[s].val_update(h[val_d], pix_d[val_d])
                else:
                    if val_h.any():
                        dense_test[(s, "host")].update(ridge_host[s].predict(h[val_h]), pix_h[val_h])
                    if val_d.any():
                        dense_test[(s, "donor")].update(ridge_donor[s].predict(h[val_d]), pix_d[val_d])
                if union_m.any():
                    buf_x[sp][s].append(h[union_dev].detach().cpu())

            if (idx_i + 1) % 300 == 0 or idx_i + 1 == len(paired_hosts):
                rate = (idx_i + 1) / max(time.time() - t_fw, 1e-6)
                eta = (len(paired_hosts) - idx_i - 1) / max(rate, 1e-6) / 60.0
                print(f"[retrain patch_ds_all {sp}] {idx_i + 1}/{len(paired_hosts)}  {rate:.2f} img/s  eta {eta:.1f} min", flush=True)

        if sp == "train":
            for s in probe_sites:
                ridge_host[s].solve()
                ridge_donor[s].solve()
        elif sp == "val":
            for s in probe_sites:
                ridge_host[s].select()
                ridge_donor[s].select()
        del cached_ds, targets_sp
        gc.collect()

    dense_results = {}
    for s in probe_sites:
        dense_results[s] = {
            "host": {**dense_test[(s, "host")].metrics(), "lambda": LAMBDAS[ridge_host[s].best]},
            "donor": {**dense_test[(s, "donor")].metrics(), "lambda": LAMBDAS[ridge_donor[s].best]},
        }

    llm0_mean_out = (llm0_sum / max(llm0_cnt, 1)).float().cpu() if compute_llm0_mean else None
    print(f"[retrain collect done] {round(time.time() - t0, 1)} s  nan={nan_inf_count}", flush=True)
    if nan_inf_count > 0:
        raise RuntimeError(f"detected {nan_inf_count} non-finite values during patch_ds_all collection!")
    return {
        "model": adapter.name,
        "probe_sites": list(probe_sites),
        "dims": dims,
        "n_classes": n_classes,
        "patch_llm": patch_llm,
        "pairing": pairing_stats,
        "buf_x": buf_x,
        "buf_yh": buf_yh,
        "buf_yd": buf_yd,
        "buf_img": buf_img,
        "dense_retrained": dense_results,
        "llm0_mean": llm0_mean_out,
        "collect_walltime_s": round(time.time() - t0, 1),
    }


def _subspace_metrics(Wa: torch.Tensor, Wb: torch.Tensor) -> dict[str, float]:
    """Per-class weight cosine similarity & Grassmann subspace overlap between [d, C] matrices."""
    a = Wa.float()
    b = Wb.float()
    na = a.norm(dim=0).clamp(min=1e-12)
    nb = b.norm(dim=0).clamp(min=1e-12)
    cos = ((a * b).sum(0) / (na * nb)).cpu()
    Qa, _ = torch.linalg.qr(a, mode="reduced")
    Qb, _ = torch.linalg.qr(b, mode="reduced")
    sv = torch.linalg.svdvals(Qa.T @ Qb).clamp(0.0, 1.0)
    return {
        "mean_class_cos": float(cos.mean()),
        "median_class_cos": float(cos.median()),
        "mean_principal_cos": float(sv.mean()),
        "grassmann_rms_cos": float((sv * sv).mean().sqrt()),
        "top5_principal_cos": [round(float(v), 4) for v in sv[:5].tolist()],
    }


def _eval_semantic_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    img_ids: torch.Tensor,
    n_classes: int,
) -> dict[str, float]:
    m = labels >= 0
    if not m.any():
        return {}
    lg = logits[m]
    y = labels[m].long()
    im = img_ids[m]
    pred = lg.argmax(-1)
    cf = confusion(pred, y, n_classes)
    acc = float((pred == y).float().mean())
    ce = float(F.cross_entropy(lg, y))

    # Within-image margin over images with >= 2 classes
    w_num = 0.0
    w_maj = 0.0
    w_den = 0
    # img_ids are monotonically non-decreasing per split
    uniq, counts = torch.unique_consecutive(im, return_counts=True)
    off = 0
    for c_i in counts.tolist():
        y_im = y[off : off + c_i]
        lg_im = lg[off : off + c_i]
        off += c_i
        present, n_tok = torch.unique(y_im, return_counts=True)
        if len(present) >= 2:
            major = present[n_tok.argmax()]
            within = present[lg_im[:, present].argmax(-1)]
            w_num += float((within == y_im).sum())
            w_maj += float((y_im == major).sum())
            w_den += int(y_im.numel())
    return {
        "macro_f1": macro_f1(cf),
        "acc": acc,
        "ce": ce,
        "within_acc": w_num / max(w_den, 1),
        "within_major": w_maj / max(w_den, 1),
        "within_margin": (w_num - w_maj) / max(w_den, 1),
        "n_tokens": int(y.numel()),
    }


def solve_retrained_host_donor_probes(
    bundle: dict,
    base_probes_path: Path,
    out_json_path: Path,
    dev: torch.device,
) -> dict:
    """Solve fresh protocol-v2 L-BFGS host & donor semantic probes on `patch_ds_all` activations
    (designed to run after unloading the VLM so all 32 GB GPU VRAM is free)."""
    t0 = time.time()
    probe_sites = bundle["probe_sites"]
    dims = bundle["dims"]
    n_classes = bundle["n_classes"]

    base_state = torch.load(base_probes_path, map_location="cpu", weights_only=False)
    base_sem_W = {
        s: base_state["semantic"][s]["W"].float()
        for s in probe_sites
        if s in base_state.get("semantic", {})
    }

    yh = {sp: torch.cat(bundle["buf_yh"][sp]).long() for sp in ("train", "val", "test")}
    yd = {sp: torch.cat(bundle["buf_yd"][sp]).long() for sp in ("train", "val", "test")}
    img_id = {sp: torch.cat(bundle["buf_img"][sp]) for sp in ("train", "val", "test")}

    results = {
        "model": bundle["model"],
        "base_probes_path": str(base_probes_path),
        "pairing": bundle["pairing"],
        "dense_retrained": bundle["dense_retrained"],
        "collect_walltime_s": bundle["collect_walltime_s"],
        "sites": {},
    }

    for s in probe_sites:
        ts = time.time()
        d = dims[s]
        # Concatenate and free chunk lists immediately
        X_tr_cpu = torch.cat(bundle["buf_x"]["train"].pop(s), dim=0)
        X_va_cpu = torch.cat(bundle["buf_x"]["val"].pop(s), dim=0)
        X_te_cpu = torch.cat(bundle["buf_x"]["test"].pop(s), dim=0)

        def fit_one_role(y_tr_cpu: torch.Tensor, y_va_cpu: torch.Tensor):
            mh_tr = y_tr_cpu >= 0
            mh_va = y_va_cpu >= 0
            # LayerNorm on GPU in float32
            x_tr = LstsqProbes._x(X_tr_cpu[mh_tr].to(dev))
            y_tr = y_tr_cpu[mh_tr].to(dev)
            x_va = Ridge._bias(LstsqProbes._x(X_va_cpu[mh_va].to(dev)), torch.float32)
            y_va = y_va_cpu[mh_va].to(dev)

            W = torch.zeros(d + 1, n_classes, device=dev, requires_grad=True)
            ws, val_f1s, fit_info = [], [], []
            with torch.enable_grad():
                for l2 in L2S:
                    opt = torch.optim.LBFGS(
                        [W],
                        lr=1.0,
                        max_iter=600,
                        max_eval=1200,
                        history_size=20,
                        tolerance_grad=1e-5,
                        tolerance_change=1e-10,
                        line_search_fn="strong_wolfe",
                    )

                    def closure():
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(x_tr @ W[:-1] + W[-1], y_tr) + 0.5 * l2 * (W[:-1] ** 2).sum()
                        loss.backward()
                        return loss

                    opt.step(closure)
                    loss = float(closure().detach())
                    grad_max = float(W.grad.abs().max())
                    iters = opt.state[opt._params[0]]["n_iter"]
                    w_snap = W.detach().clone()
                    with torch.no_grad():
                        pred_va = (x_va @ w_snap).argmax(-1)
                        vf1 = macro_f1(confusion(pred_va, y_va, n_classes))
                    ws.append(w_snap)
                    val_f1s.append(vf1)
                    fit_info.append({"l2": l2, "train_loss": loss, "grad_max": grad_max, "iters": iters, "val_f1": vf1})

            best_i = max(range(len(val_f1s)), key=val_f1s.__getitem__)
            W_best = ws[best_i]
            del x_tr, y_tr, x_va, y_va, W, ws
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            return W_best, L2S[best_i], val_f1s[best_i], fit_info

        W_host, l2_host, vf1_host, fit_host = fit_one_role(yh["train"], yh["val"])
        W_donor, l2_donor, vf1_donor, fit_donor = fit_one_role(yd["train"], yd["val"])

        # Evaluate on held-out test split (host probe, donor probe, AND frozen baseline probe!)
        with torch.no_grad():
            x_te = Ridge._bias(LstsqProbes._x(X_te_cpu.to(dev)), torch.float32)
            lg_host = x_te @ W_host
            lg_donor = x_te @ W_donor
            yh_te = yh["test"].to(dev)
            yd_te = yd["test"].to(dev)
            im_te = img_id["test"].to(dev)

            eval_host_on_host = _eval_semantic_from_logits(lg_host, yh_te, im_te, n_classes)
            eval_host_on_donor = _eval_semantic_from_logits(lg_host, yd_te, im_te, n_classes)
            eval_donor_on_donor = _eval_semantic_from_logits(lg_donor, yd_te, im_te, n_classes)
            eval_donor_on_host = _eval_semantic_from_logits(lg_donor, yh_te, im_te, n_classes)

            # Conflict forced-choice for retrained probes
            conf_m = (yh_te >= 0) & (yd_te >= 0) & (yh_te != yd_te)
            conf_stats = {}
            if conf_m.any():
                yhc, ydc = yh_te[conf_m], yd_te[conf_m]
                ridx = torch.arange(int(conf_m.sum()), device=dev)
                lh_h = lg_host[conf_m][ridx, yhc]
                ld_h = lg_host[conf_m][ridx, ydc]
                lh_d = lg_donor[conf_m][ridx, yhc]
                ld_d = lg_donor[conf_m][ridx, ydc]
                conf_stats = {
                    "n_conflict_tokens": int(conf_m.sum()),
                    "retrained_host_probe_p_choose_host": float((lh_h > ld_h).float().mean()),
                    "retrained_donor_probe_p_choose_donor": float((ld_d > lh_d).float().mean()),
                }

            frozen_eval = {}
            geom = {"host_vs_donor": _subspace_metrics(W_host[:-1], W_donor[:-1])}
            if s in base_sem_W:
                Wb = base_sem_W[s].to(dev)
                lg_base = x_te @ Wb
                frozen_eval = {
                    "frozen_on_host": _eval_semantic_from_logits(lg_base, yh_te, im_te, n_classes),
                    "frozen_on_donor": _eval_semantic_from_logits(lg_base, yd_te, im_te, n_classes),
                }
                if conf_m.any():
                    lh_b = lg_base[conf_m][ridx, yhc]
                    ld_b = lg_base[conf_m][ridx, ydc]
                    frozen_eval["frozen_p_choose_donor"] = float((ld_b > lh_b).float().mean())
                geom["host_vs_base"] = _subspace_metrics(W_host[:-1], Wb[:-1])
                geom["donor_vs_base"] = _subspace_metrics(W_donor[:-1], Wb[:-1])

        del X_tr_cpu, X_va_cpu, X_te_cpu, x_te, lg_host, lg_donor, W_host, W_donor
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        results["sites"][s] = {
            "retrained_host": {
                "l2": l2_host,
                "val_f1": vf1_host,
                "test_on_host": eval_host_on_host,
                "test_on_donor": eval_host_on_donor,
                "fit": fit_host,
            },
            "retrained_donor": {
                "l2": l2_donor,
                "val_f1": vf1_donor,
                "test_on_donor": eval_donor_on_donor,
                "test_on_host": eval_donor_on_host,
                "fit": fit_donor,
            },
            "conflict": conf_stats,
            "frozen_baseline_on_patch_ds_all": frozen_eval,
            "weight_geometry": geom,
            "site_walltime_s": round(time.time() - ts, 1),
        }
        print(
            f"[retrained {s:6s}] host_F1={eval_host_on_host.get('macro_f1', float('nan')):.4f} "
            f"(margin={eval_host_on_host.get('within_margin', float('nan')):+.4f})  "
            f"donor_F1={eval_donor_on_donor.get('macro_f1', float('nan')):.4f} "
            f"(margin={eval_donor_on_donor.get('within_margin', float('nan')):+.4f})  "
            f"frozen_hF1={frozen_eval.get('frozen_on_host', {}).get('macro_f1', float('nan')):.4f} "
            f"frozen_pD={frozen_eval.get('frozen_p_choose_donor', float('nan')):.4f}  "
            f"cos(h,d)={geom['host_vs_donor']['mean_class_cos']:+.3f} "
            f"cos(h,b)={geom.get('host_vs_base', {}).get('mean_class_cos', float('nan')):+.3f} "
            f"cos(d,b)={geom.get('donor_vs_base', {}).get('mean_class_cos', float('nan')):+.3f}",
            flush=True,
        )

    results["solve_walltime_s"] = round(time.time() - t0, 1)
    results["peak_solve_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(results, indent=2))
    print(f"[retrained probes done] wrote {out_json_path} in {results['solve_walltime_s']} s", flush=True)
    return results
