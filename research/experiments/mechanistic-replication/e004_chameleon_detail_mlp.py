"""e004 Track A2: Full Chameleon-7B 2048-GELU MLP nonlinear detail control (3k/1k/1k, split_seed=0).

Tests whether Chameleon-7B's within-cell pixel detail:
  (1) is nonlinearly locked inside single VQ codes (`vq_quant`, `llm.0`) vs pre-quant (`vq.0`), and
  (2) at late layer `llm.32` (where linear `r2_detail` drops from `0.344` at `llm.16` to `0.116`)
      is genuinely erased (like SigLIP) or nonlinearly re-encoded (like Janus-Pro VQ `llm.30`)!

Memory-safe & overflow-safe design for Pitzer V100-32GB (`1,024` tokens/img = `3.07M` train tokens):
  - Uses hybrid fp16 + fp32_from=12 (verified in e002; zero NaN/Inf up to max_abs=267,077).
  - Caches site activations to disk as `bfloat16` (stored as `uint16` raw memmaps: 2 bytes/elem
    with 10^38 exponent range -> zero fp16 overflow at `llm.32`!).
  - Unloads Chameleon-7B after caching so the full 32 GB V100 is free for MLP training.
  - Streams exact float64 `detail_ridge` and block-shuffled super-batch GPU `detail_mlp`
    (exact `detail_mlp_check.py` hyperparams: 2048-GELU, AdamW `wd=1e-2`, cosine LR decay,
    LR sweep `{1e-4, 3e-4, 1e-3, 3e-3}`, `epochs=40`, `patience=6`, `bs=4096`).
"""

import argparse
import csv
import gc
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vlviz.core import geometry
from vlviz.core.dense import Ridge
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture

LRS = (1e-4, 3e-4, 1e-3, 3e-3)
LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
RIDGE_CHUNK = 16384


def load_adapter_fn(spec: str):
    path, fn = spec.split(":")
    mod_spec = importlib.util.spec_from_file_location("_chameleon_adapter", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn)


def promote_chameleon_late_layers_fp32(adapter, fp32_from: int) -> list:
    if fp32_from < 0 or fp32_from >= len(adapter.llm_layers):
        return []
    handles = []
    for i in range(fp32_from, len(adapter.llm_layers)):
        layer = adapter.llm_layers[i]
        layer.to(torch.float32)

        def _pre_hook(module, args, kwargs):
            new_args = list(args)
            if new_args and torch.is_tensor(new_args[0]) and new_args[0].dtype != torch.float32:
                new_args[0] = new_args[0].to(torch.float32)
            new_kwargs = dict(kwargs)
            if "hidden_states" in new_kwargs and torch.is_tensor(new_kwargs["hidden_states"]):
                if new_kwargs["hidden_states"].dtype != torch.float32:
                    new_kwargs["hidden_states"] = new_kwargs["hidden_states"].to(torch.float32)
            am = new_kwargs.get("attention_mask")
            if torch.is_tensor(am) and am.is_floating_point() and am.dtype != torch.float32:
                new_kwargs["attention_mask"] = am.to(torch.float32)
            return tuple(new_args), new_kwargs

        handles.append(layer.register_forward_pre_hook(_pre_hook, with_kwargs=True))

    adapter.norm.to(torch.float32)
    adapter.head.to(torch.float32)
    return handles


def detail_of(y: torch.Tensor) -> torch.Tensor:
    n = y.shape[0]
    c = y.view(n, 3, -1)
    return (c - c.mean(-1, keepdim=True)).reshape(n, -1)


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    t = target.double()
    sse = float(((pred.double() - t) ** 2).sum())
    sst = float(((t - t.mean(0, keepdim=True)) ** 2).sum())
    return 1.0 - sse / max(sst, 1e-12)


def bf16_to_u16_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.bfloat16).cpu().view(torch.uint16).numpy()


def u16_np_to_bf16_tensor(arr: np.ndarray) -> torch.Tensor:
    # Zero-copy view of contiguous uint16 CPU array as torch.bfloat16
    return torch.from_numpy(arr).view(torch.bfloat16)


def load_ref_detail(csv_path: Path, sites: list[str]) -> dict[str, float]:
    ref = {}
    if not csv_path.is_file():
        return ref
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if (
                row["split"] == "test"
                and row["view"] == "none"
                and row["token_idx"] == "-1"
                and row["readout"] == "dense"
                and row["metric"] == "r2_detail"
                and row["site"] in sites
            ):
                ref[row["site"]] = float(row["value"])
    return ref


def fit_detail_ridge_streamed(
    X_cpu: dict[str, torch.Tensor],
    Yd_dev: dict[str, torch.Tensor],
    valid_idx: dict[str, torch.Tensor],
    dev: torch.device,
) -> dict:
    """Exact float64 normal-equation Ridge on detail residuals, streaming bfloat16 CPU -> float32 GPU."""
    d = X_cpu["train"].shape[1]
    d_out = Yd_dev["train"].shape[1]
    r = Ridge(d, d_out, LAMBDAS, dev)

    for sp in ("train", "val"):
        idx_cpu = valid_idx[sp].cpu()
        idx_dev = valid_idx[sp].to(dev)
        n = int(idx_cpu.numel())
        for i in range(0, n, RIDGE_CHUNK):
            jc = idx_cpu[i : i + RIDGE_CHUNK]
            jd = idx_dev[i : i + RIDGE_CHUNK]
            xb = X_cpu[sp][jc].to(dev, non_blocking=True).float()
            yb = Yd_dev[sp][jd].float()
            if sp == "train":
                r.update(xb, yb)
            else:
                r.val_update(xb, yb)
        if sp == "train":
            r.solve()
    r.select()

    idx_cpu = valid_idx["test"].cpu()
    idx_dev = valid_idx["test"].to(dev)
    preds, trues = [], []
    for i in range(0, int(idx_cpu.numel()), RIDGE_CHUNK):
        jc = idx_cpu[i : i + RIDGE_CHUNK]
        jd = idx_dev[i : i + RIDGE_CHUNK]
        xb = X_cpu["test"][jc].to(dev, non_blocking=True).float()
        preds.append(r.predict(xb).cpu())
        trues.append(Yd_dev["test"][jd].float().cpu())
    return {
        "r2_detail": r2_score(torch.cat(preds), torch.cat(trues)),
        "lambda": LAMBDAS[r.best],
    }


def fit_detail_mlp_streamed(
    X_cpu: dict[str, torch.Tensor],
    Yd_dev: dict[str, torch.Tensor],
    valid_idx: dict[str, torch.Tensor],
    n_tok_per_img: int,
    dev: torch.device,
    width: int = 2048,
    epochs: int = 40,
    patience: int = 6,
    bs: int = 4096,
    wd: float = 1e-2,
    seed: int = 0,
    super_imgs: int = 256,
) -> dict:
    """2048-GELU MLP trained on detail residuals with block-shuffled GPU super-batches.

    If `X_cpu["train"]` is small (<= 6 GB in float16/bfloat16, e.g., 256-d VQ sites), moves all splits
    directly onto GPU; otherwise keeps `X_cpu` in host RAM (bfloat16) and streams shuffled blocks of
    `super_imgs` images (~2.15 GB at d=4096) to GPU, shuffling tokens inside each super-batch for
    i.i.d. `bs=4096` minibatches with near-peak PCIe bandwidth.
    """
    d = X_cpu["train"].shape[1]
    p_out = Yd_dev["train"].shape[1]

    # Check if all tokens are valid (standard for Chameleon center-crop)
    n_tr_total = int(X_cpu["train"].shape[0])
    n_tr_img = n_tr_total // n_tok_per_img
    all_tr_valid = (
        int(valid_idx["train"].numel()) == n_tr_total
        and n_tr_img * n_tok_per_img == n_tr_total
    )

    # Compute exact float64 feature mean & std over valid train tokens
    s1 = torch.zeros(d, dtype=torch.float64, device=dev)
    s2 = torch.zeros(d, dtype=torch.float64, device=dev)
    tr_idx_cpu = valid_idx["train"].cpu()
    n_valid_tr = int(tr_idx_cpu.numel())
    for i in range(0, n_valid_tr, RIDGE_CHUNK):
        xb = X_cpu["train"][tr_idx_cpu[i : i + RIDGE_CHUNK]].to(dev).double()
        s1 += xb.sum(0)
        s2 += (xb * xb).sum(0)
    mu = (s1 / n_valid_tr).float()
    sd = (s2 / n_valid_tr - (s1 / n_valid_tr) ** 2).clamp(min=0).sqrt().float()
    sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)

    # If small enough (< 6 GB total across splits), keep directly on GPU
    total_bytes = sum(t.numel() * t.element_size() for t in X_cpu.values())
    on_gpu = total_bytes < 6 * 2**30
    X_gpu = {sp: X_cpu[sp].to(dev) for sp in X_cpu} if on_gpu else None

    if all_tr_valid and not on_gpu:
        X_tr_img = X_cpu["train"].view(n_tr_img, n_tok_per_img, d)
        Yd_tr_img = Yd_dev["train"].view(n_tr_img, n_tok_per_img, p_out)
    else:
        X_tr_img = None
        Yd_tr_img = None

    @torch.no_grad()
    def eval_split(net, sp: str):
        idx_c = valid_idx[sp].cpu()
        idx_d = valid_idx[sp].to(dev)
        n = int(idx_c.numel())
        sse = 0.0
        preds = [] if sp == "test" else None
        trues = [] if sp == "test" else None
        for i in range(0, n, RIDGE_CHUNK):
            jc = idx_c[i : i + RIDGE_CHUNK]
            jd = idx_d[i : i + RIDGE_CHUNK]
            xb = (X_gpu[sp][jd] if on_gpu else X_cpu[sp][jc].to(dev, non_blocking=True)).float()
            xb = (xb - mu) / sd
            pr = net(xb)
            yb = Yd_dev[sp][jd].float()
            sse += float(((pr - yb) ** 2).sum())
            if sp == "test":
                preds.append(pr.cpu())
                trues.append(yb.cpu())
        mse = sse / (n * p_out)
        if sp == "test":
            return mse, r2_score(torch.cat(preds), torch.cat(trues))
        return mse, None

    best, per_lr = None, {}
    for lr in LRS:
        torch.manual_seed(seed)
        gen_cpu = torch.Generator().manual_seed(seed + int(round(lr * 1e6)))
        net = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, p_out)).to(dev)
        nn.init.zeros_(net[2].bias)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        steps_per_ep = -(-n_valid_tr // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps_per_ep * epochs, 1))
        top, bad, state, hist = float("inf"), 0, None, []

        for ep in range(epochs):
            net.train()
            if on_gpu:
                tr_d = valid_idx["train"].to(dev)
                perm = tr_d[torch.randperm(n_valid_tr, device=dev)]
                for i in range(0, n_valid_tr, bs):
                    j = perm[i : i + bs]
                    xb = (X_gpu["train"][j].float() - mu) / sd
                    yb = Yd_dev["train"][j].float()
                    loss = F.mse_loss(net(xb), yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
            elif X_tr_img is not None:
                img_perm = torch.randperm(n_tr_img, generator=gen_cpu)
                for b0 in range(0, n_tr_img, super_imgs):
                    bi = img_perm[b0 : b0 + super_imgs]
                    # Gather contiguous image blocks on CPU then transfer once to GPU
                    xs = X_tr_img[bi].reshape(-1, d).to(dev, non_blocking=True)
                    ys = Yd_tr_img[bi.to(dev)].reshape(-1, p_out)
                    ns = xs.shape[0]
                    tperm = torch.randperm(ns, device=dev)
                    for i in range(0, ns, bs):
                        j = tperm[i : i + bs]
                        xb = (xs[j].float() - mu) / sd
                        yb = ys[j].float()
                        loss = F.mse_loss(net(xb), yb)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        sched.step()
                    del xs, ys
            else:
                # Fallback if partial valid mask: super-batches of valid token indices
                sb_size = super_imgs * n_tok_per_img
                perm_c = tr_idx_cpu[torch.randperm(n_valid_tr, generator=gen_cpu)]
                for b0 in range(0, n_valid_tr, sb_size):
                    jc = perm_c[b0 : b0 + sb_size]
                    xs = X_cpu["train"][jc].to(dev, non_blocking=True)
                    ys = Yd_dev["train"][jc.to(dev)]
                    ns = xs.shape[0]
                    tperm = torch.randperm(ns, device=dev)
                    for i in range(0, ns, bs):
                        j = tperm[i : i + bs]
                        xb = (xs[j].float() - mu) / sd
                        yb = ys[j].float()
                        loss = F.mse_loss(net(xb), yb)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        sched.step()
                    del xs, ys

            net.eval()
            m, _ = eval_split(net, "val")
            hist.append(m)
            if m < top:
                top, bad, state = m, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        per_lr[str(lr)] = {"val_mse": top, "best_epoch": hist.index(top) + 1, "epochs_run": len(hist)}
        if best is None or top < best[0]:
            best = (top, lr, state)

    net.load_state_dict(best[2])
    net.eval()
    _, test_r2 = eval_split(net, "test")
    if X_gpu is not None:
        del X_gpu
    return {"r2_detail": test_r2, "lr": best[1], "per_lr": per_lr}


def run_mock(out_path: Path, cache_dir: Path) -> None:
    torch.manual_seed(0)
    dev = torch.device("cpu")
    n_tok = 16
    d, d_out = 32, 3 * 7 * 7
    w_true = torch.randn(d, d_out) * 0.2
    X_cpu, Yd_dev, valid_idx = {}, {}, {}
    for sp, n_img in (("train", 12), ("val", 4), ("test", 4)):
        x = torch.randn(n_img * n_tok, d)
        # Include an extreme-magnitude value to test bfloat16 roundtrip (like llm.32=267,077)
        x[0, 0] = 267077.4
        y_raw = torch.tanh(x / 10.0) @ w_true + 0.05 * torch.randn(n_img * n_tok, d_out)
        yd = detail_of(y_raw).half()
        # Roundtrip through uint16 bfloat16 numpy memmap
        cache_dir.mkdir(parents=True, exist_ok=True)
        p = cache_dir / f"mock_{sp}.npy"
        np.save(p, bf16_to_u16_np(x))
        arr = np.load(p)
        X_cpu[sp] = u16_np_to_bf16_tensor(arr)
        assert torch.isfinite(X_cpu[sp].float()).all()
        Yd_dev[sp] = yd.to(dev)
        valid_idx[sp] = torch.arange(n_img * n_tok, dtype=torch.long)

    r_res = fit_detail_ridge_streamed(X_cpu, Yd_dev, valid_idx, dev)
    m_res = fit_detail_mlp_streamed(
        X_cpu, Yd_dev, valid_idx, n_tok, dev, width=64, epochs=3, patience=2, bs=64, super_imgs=4
    )
    assert np.isfinite(r_res["r2_detail"]) and np.isfinite(m_res["r2_detail"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"mock": True, "pass": True, "ridge": r_res, "mlp": m_res}, indent=2))
    print(f"[MOCK OK] wrote {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-csv", default="")
    ap.add_argument("--sites", default="vq.0,vq_quant,llm.0,llm.8,llm.16,llm.32")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--fp32-from", type=int, default=12)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    out_path = Path(a.out)
    cache_dir = Path(a.cache_dir)
    if a.mock:
        run_mock(out_path, cache_dir)
        return

    t0 = time.time()
    sites = [s.strip() for s in a.sites.split(",") if s.strip()]
    llm_sites = [s for s in sites if s.startswith("llm.")]
    cache_dir.mkdir(parents=True, exist_ok=True)

    make = load_adapter_fn(a.adapter)
    adapter = make(dtype=a.dtype, device=a.device)
    adapter.model.requires_grad_(False)
    promo_handles = promote_chameleon_late_layers_fp32(adapter, a.fp32_from)
    dev = adapter.device
    model_name = adapter.name

    patch = geometry.nominal_patch_size(adapter, 224)["llm"]
    d_out = 3 * patch * patch
    n_tok = adapter.grid * adapter.grid

    taps = {s: adapter.tap(s) for s in sites if s != "vq_quant"}
    if "vq_quant" in sites:
        taps["vq_quant"] = (
            adapter.model.model.vqmodel.quantize,
            "out",
            lambda o: o[0].flatten(2).transpose(1, 2),
        )

    data = {sp: Coco(sp, a.split_seed, a.data_root, a.limit, masks=False) for sp in ("train", "val", "test")}

    # Probe dims on train[0]
    enc0 = adapter.encode(data["train"][0].image)
    with torch.no_grad(), capture(taps) as acts0:
        adapter.forward(enc0)
    dims = {s: int(acts0[s].shape[-1]) for s in sites}
    print(f"[setup] model={model_name} fp32_from={a.fp32_from} patch={patch} n_tok={n_tok} dims={dims}", flush=True)

    # ---- Stage 1: Causal forward pass -> write bfloat16 (uint16) memmaps to cache_dir ----
    Yd_cpu: dict[str, torch.Tensor] = {}
    valid_cpu: dict[str, torch.Tensor] = {}
    nan_inf_total = 0

    for sp in ("train", "val", "test"):
        n_img = len(data[sp])
        mmaps = {
            s: np.lib.format.open_memmap(
                cache_dir / f"{sp}_{s}.npy", mode="w+", dtype=np.uint16, shape=(n_img, n_tok, dims[s])
            )
            for s in sites
        }
        yd_arr = torch.empty(n_img, n_tok, d_out, dtype=torch.float16)
        val_arr = torch.empty(n_img, n_tok, dtype=torch.bool)
        t_sp = time.time()
        with torch.no_grad():
            for i in range(n_img):
                sample = data[sp][i]
                enc = adapter.encode(sample.image)
                cells = enc.stages["llm"].boxes.to(dev).float()
                target = canonical(sample.image, 224).to(dev)
                pix, valid = geometry.pixel_targets(target, cells, patch)
                with capture(taps) as acts:
                    adapter.forward(enc)
                yd_arr[i] = detail_of(pix.float()).half().cpu()
                val_arr[i] = valid.cpu()
                for s in sites:
                    st_name = "vq" if s in ("vq.0", "vq_quant") else "llm"
                    pos = enc.stages[st_name].pos.to(dev)
                    h = acts[s].flatten(0, -2)[pos]
                    if not torch.isfinite(h).all():
                        nan_inf_total += int((~torch.isfinite(h)).sum())
                    mmaps[s][i] = bf16_to_u16_np(h)
                if (i + 1) % 200 == 0 or i + 1 == n_img:
                    rate = (i + 1) / max(time.time() - t_sp, 1e-6)
                    eta = (n_img - i - 1) / max(rate, 1e-6) / 60.0
                    print(f"[cache {sp}] {i + 1}/{n_img}  {rate:.2f} img/s  eta {eta:.1f} min", flush=True)
        for mm in mmaps.values():
            mm.flush()
            del mm
        Yd_cpu[sp] = yd_arr.reshape(-1, d_out)
        valid_cpu[sp] = val_arr.reshape(-1).nonzero().squeeze(1)

    t_cache = time.time() - t0
    peak_cache_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None

    # Unload Chameleon-7B so all 32 GB VRAM is free for MLP training
    for h in promo_handles:
        h.remove()
    del adapter, taps, acts0
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    if nan_inf_total > 0:
        raise RuntimeError(f"detected {nan_inf_total} non-finite values during caching!")

    # ---- Stage 2: Fit detail_ridge + 2048-GELU detail_mlp per site ----
    Yd_dev = {sp: Yd_cpu[sp].to(dev) for sp in ("train", "val", "test")}
    ref_det = load_ref_detail(Path(a.ref_csv), sites) if a.ref_csv else {}
    res = {
        "model": model_name,
        "fp32_from": a.fp32_from,
        "split_seed": a.split_seed,
        "n_images": {k: len(v) for k, v in data.items()},
        "patch": patch,
        "n_tok": n_tok,
        "nan_inf_total": nan_inf_total,
        "cache_walltime_s": round(t_cache, 1),
        "peak_cache_gpu_gb": peak_cache_gb,
        "sites": {},
    }

    for s in sites:
        ts = time.time()
        X_cpu = {}
        for sp in ("train", "val", "test"):
            arr = np.load(cache_dir / f"{sp}_{s}.npy")  # read fully into host RAM (~42 GB max for 4096-d)
            X_cpu[sp] = u16_np_to_bf16_tensor(arr).reshape(-1, dims[s])

        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        r_res = fit_detail_ridge_streamed(X_cpu, Yd_dev, valid_cpu, dev)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        m_res = fit_detail_mlp_streamed(X_cpu, Yd_dev, valid_cpu, n_tok, dev)
        diff = m_res["r2_detail"] - r_res["r2_detail"]
        site_rec = {
            "detail_ridge": r_res,
            "detail_mlp": m_res,
            "mlp_minus_ridge": diff,
            "ref_ascend_bf16_r2_detail": ref_det.get(s),
            "site_walltime_s": round(time.time() - ts, 1),
        }
        res["sites"][s] = site_rec
        ref_str = f"  ref_bf16={ref_det[s]:.4f}" if s in ref_det else ""
        print(
            f"[{s:8s}] detail_ridge={r_res['r2_detail']:.4f} (lam={r_res['lambda']})  "
            f"detail_mlp={m_res['r2_detail']:.4f} (lr={m_res['lr']})  diff={diff:+.4f}{ref_str}  "
            f"({site_rec['site_walltime_s']}s)",
            flush=True,
        )
        del X_cpu
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    res["peak_mlp_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None
    res["walltime_s"] = round(time.time() - t0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"wrote {out_path} in {res['walltime_s']} s (peak_mlp_gpu_gb={res['peak_mlp_gpu_gb']})", flush=True)


if __name__ == "__main__":
    main()
