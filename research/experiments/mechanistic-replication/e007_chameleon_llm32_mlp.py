"""e007 Track A2 retry: Chameleon-7B `llm.32` 2048-GELU MLP nonlinear detail control (3k/1k/1k, split_seed=0).

Completes the single site (`llm.32`) that timed out in `e004` (`58546916`, which finished `vq.0`,
`vq_quant`, `llm.0`, `llm.8`, `llm.16` with 0 NaN/Inf and `<= 0.0005` Ascend bf16 ridge parity).
Directly tests whether `Chameleon-7B`'s sharp `llm.16 -> llm.32` linear drop (`0.344 -> 0.116`) is:
  - genuine within-cell detail erasure as late layers pivot to next-token `t+1` prediction, OR
  - nonlinear re-encoding (like `Janus-Pro-7B` VQ, where `llm.30` MLP retains `0.478` = `98%` of `llm.8`).

Optimizations over `e004` (with 100% identical MLP hyperparameters & fp32 math):
  - Single site (`llm.32`): keeps all 5,000 images in host RAM (`39.06 GiB` bfloat16 << `128 GiB`),
    eliminating disk memmap I/O completely.
  - Unloads Chameleon-7B before Stage 2, runs exact float64 `detail_ridge` (current patch `t` + zero-cost
    spatial breakdown + next-patch `t+1` shift ridge diagnostic), writes intermediate JSON immediately,
    then moves `X_train` (`23.44 GiB` bfloat16) onto the 32 GB V100 GPU (with automatic OOM fallback to
    CPU streaming) and pins `X_val` in host RAM so 2048-GELU MLP training has zero training-step PCIe copy.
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


def spatial_region_masks_cpu(grid: int) -> dict[str, torch.Tensor]:
    idx = torch.arange(grid * grid)
    r = idx // grid
    c = idx % grid
    return {
        "tok0": idx == 0,
        "top_row": r == 0,
        "left_col": c == 0,
        "right_edge": c == (grid - 1),
        "interior": (r > 0) & (c > 0) & (c < (grid - 1)),
    }


def spatial_r2_breakdown(
    preds_flat: torch.Tensor,
    trues_flat: torch.Tensor,
    valid_mask_2d: torch.Tensor,
    grid: int,
) -> dict[str, float]:
    """Compute r2_detail per spatial raster region when all tokens are valid (exact for Chameleon)."""
    n_img, n_tok = valid_mask_2d.shape
    if int(valid_mask_2d.sum()) != n_img * n_tok:
        return {}
    p3 = preds_flat.view(n_img, n_tok, -1)
    t3 = trues_flat.view(n_img, n_tok, -1)
    out = {}
    for name, rmask in spatial_region_masks_cpu(grid).items():
        out[name] = r2_score(p3[:, rmask].reshape(-1, p3.shape[-1]), t3[:, rmask].reshape(-1, t3.shape[-1]))
    return out


def load_ref_detail(csv_path: Path, site: str) -> float | None:
    if not csv_path.is_file():
        return None
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if (
                row["split"] == "test"
                and row["view"] == "none"
                and row["token_idx"] == "-1"
                and row["readout"] == "dense"
                and row["metric"] == "r2_detail"
                and row["site"] == site
            ):
                return float(row["value"])
    return None


def fit_detail_ridge(
    X_cpu: dict[str, torch.Tensor],
    Yd_dev: dict[str, torch.Tensor],
    valid_idx: dict[str, torch.Tensor],
    valid_mask_test_2d: torch.Tensor,
    grid: int,
    dev: torch.device,
) -> dict:
    """Exact float64 normal-equation Ridge on current-patch detail residuals."""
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
    p_all, t_all = torch.cat(preds), torch.cat(trues)
    return {
        "r2_detail": r2_score(p_all, t_all),
        "lambda": LAMBDAS[r.best],
        "spatial": spatial_r2_breakdown(p_all, t_all, valid_mask_test_2d, grid),
    }


def fit_next_patch_detail_ridge(
    X_3d: dict[str, torch.Tensor],
    Yd_3d_cpu: dict[str, torch.Tensor],
    grid: int,
    dev: torch.device,
) -> dict:
    """Zero-cost diagnostic: exact float64 Ridge predicting next raster patch Y_detail[t+1] from X[t]."""
    d = X_3d["train"].shape[-1]
    d_out = Yd_3d_cpu["train"].shape[-1]
    n_tok = X_3d["train"].shape[1]
    r = Ridge(d, d_out, LAMBDAS, dev)

    for sp in ("train", "val"):
        n_img = X_3d[sp].shape[0]
        # Process images in small batches to avoid allocating full contiguous sliced copies
        step_img = max(1, RIDGE_CHUNK // max(n_tok - 1, 1))
        for i0 in range(0, n_img, step_img):
            xb = X_3d[sp][i0 : i0 + step_img, :-1].reshape(-1, d).to(dev).float()
            yb = Yd_3d_cpu[sp][i0 : i0 + step_img, 1:].reshape(-1, d_out).to(dev).float()
            if sp == "train":
                r.update(xb, yb)
            else:
                r.val_update(xb, yb)
        if sp == "train":
            r.solve()
    r.select()

    n_test = X_3d["test"].shape[0]
    step_img = max(1, RIDGE_CHUNK // max(n_tok - 1, 1))
    preds, trues = [], []
    for i0 in range(0, n_test, step_img):
        xb = X_3d["test"][i0 : i0 + step_img, :-1].reshape(-1, d).to(dev).float()
        preds.append(r.predict(xb).cpu().view(-1, n_tok - 1, d_out))
        trues.append(Yd_3d_cpu["test"][i0 : i0 + step_img, 1:].float().cpu())
    p3 = torch.cat(preds, dim=0)
    t3 = torch.cat(trues, dim=0)
    cols = torch.arange(n_tok - 1) % grid
    same_row = cols != (grid - 1)
    right_edge = cols == (grid - 1)
    return {
        "r2_detail_all_t_plus_1": r2_score(p3.reshape(-1, d_out), t3.reshape(-1, d_out)),
        "r2_detail_same_row_t_plus_1": r2_score(p3[:, same_row].reshape(-1, d_out), t3[:, same_row].reshape(-1, d_out)),
        "r2_detail_right_edge_t_plus_1": r2_score(
            p3[:, right_edge].reshape(-1, d_out), t3[:, right_edge].reshape(-1, d_out)
        ),
        "lambda": LAMBDAS[r.best],
    }


def fit_detail_mlp_fast(
    X_cpu: dict[str, torch.Tensor],
    Yd_dev: dict[str, torch.Tensor],
    valid_idx: dict[str, torch.Tensor],
    valid_mask_test_2d: torch.Tensor,
    n_tok_per_img: int,
    grid: int,
    dev: torch.device,
    width: int = 2048,
    epochs: int = 40,
    patience: int = 6,
    bs: int = 4096,
    wd: float = 1e-2,
    seed: int = 0,
    super_imgs: int = 256,
) -> dict:
    """2048-GELU MLP trained on detail residuals.

    Moves `X_train` directly onto the 32 GB GPU (`23.44 GiB` in bfloat16 for 3k*1024*4096) when it
    fits so training epochs have zero PCIe transfer, and pins `X_val` in host RAM for fast eval.
    Automatically falls back to CPU super-batch streaming if GPU allocation OOMs.
    """
    d = X_cpu["train"].shape[1]
    p_out = Yd_dev["train"].shape[1]
    n_tr_total = int(X_cpu["train"].shape[0])
    n_tr_img = n_tr_total // n_tok_per_img
    all_tr_valid = int(valid_idx["train"].numel()) == n_tr_total and n_tr_img * n_tok_per_img == n_tr_total

    # Exact float64 feature mean & std over valid train tokens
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

    # Try keeping X_train resident on GPU (huge speedup on V100-32GB!)
    X_train_gpu = None
    train_on_gpu = False
    if dev.type == "cuda":
        try:
            X_train_gpu = X_cpu["train"].to(dev)
            train_on_gpu = True
            print(
                f"[mlp] X_train resident on GPU ({X_train_gpu.numel() * X_train_gpu.element_size() / 2**30:.2f} GiB)",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            X_train_gpu = None
            train_on_gpu = False
            torch.cuda.empty_cache()
            print("[mlp] X_train OOM on GPU; falling back to CPU super-batch streaming", flush=True)
    else:
        X_train_gpu = X_cpu["train"]
        train_on_gpu = True

    X_val_src = X_cpu["val"]
    if dev.type == "cuda":
        try:
            X_val_src = X_cpu["val"].pin_memory()
        except RuntimeError:
            X_val_src = X_cpu["val"]

    if all_tr_valid and not train_on_gpu:
        X_tr_img = X_cpu["train"].view(n_tr_img, n_tok_per_img, d)
        Yd_tr_img = Yd_dev["train"].view(n_tr_img, n_tok_per_img, p_out)
    else:
        X_tr_img = None
        Yd_tr_img = None

    tr_d = valid_idx["train"].to(dev) if train_on_gpu else None

    @torch.no_grad()
    def eval_split(net, sp: str):
        idx_c = valid_idx[sp].cpu()
        idx_d = valid_idx[sp].to(dev)
        n = int(idx_c.numel())
        src = X_val_src if sp == "val" else X_cpu[sp]
        sse = 0.0
        preds = [] if sp == "test" else None
        trues = [] if sp == "test" else None
        for i in range(0, n, RIDGE_CHUNK):
            jc = idx_c[i : i + RIDGE_CHUNK]
            jd = idx_d[i : i + RIDGE_CHUNK]
            xb = src[jc].to(dev, non_blocking=True).float()
            xb = (xb - mu) / sd
            pr = net(xb)
            yb = Yd_dev[sp][jd].float()
            sse += float(((pr - yb) ** 2).sum())
            if sp == "test":
                preds.append(pr.cpu())
                trues.append(yb.cpu())
        mse = sse / (n * p_out)
        if sp == "test":
            p_all, t_all = torch.cat(preds), torch.cat(trues)
            return mse, r2_score(p_all, t_all), spatial_r2_breakdown(p_all, t_all, valid_mask_test_2d, grid)
        return mse, None, None

    best, per_lr = None, {}
    for lr in LRS:
        t_lr = time.time()
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        gen_cpu = torch.Generator().manual_seed(seed + int(round(lr * 1e6)))
        net = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, p_out)).to(dev)
        nn.init.zeros_(net[2].bias)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        steps_per_ep = -(-n_valid_tr // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps_per_ep * epochs, 1))
        top, bad, state, hist = float("inf"), 0, None, []

        for ep in range(epochs):
            net.train()
            if train_on_gpu:
                perm = tr_d[torch.randperm(n_valid_tr, device=dev)]
                for i in range(0, n_valid_tr, bs):
                    j = perm[i : i + bs]
                    xb = (X_train_gpu[j].float() - mu) / sd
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
            m, _, _ = eval_split(net, "val")
            hist.append(m)
            if m < top:
                top, bad, state = m, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break

        lr_s = round(time.time() - t_lr, 1)
        per_lr[str(lr)] = {
            "val_mse": top,
            "best_epoch": hist.index(top) + 1,
            "epochs_run": len(hist),
            "walltime_s": lr_s,
        }
        print(
            f"[mlp lr={lr:<6g}] val_mse={top:.6f}  best_ep={hist.index(top) + 1}/{len(hist)}  ({lr_s}s)",
            flush=True,
        )
        if best is None or top < best[0]:
            best = (top, lr, state)

    net.load_state_dict(best[2])
    net.eval()
    _, test_r2, spatial = eval_split(net, "test")
    if X_train_gpu is not None and dev.type == "cuda":
        del X_train_gpu
    return {
        "r2_detail": test_r2,
        "lr": best[1],
        "train_on_gpu": train_on_gpu,
        "spatial": spatial,
        "per_lr": per_lr,
    }


def run_mock(out_path: Path) -> None:
    torch.manual_seed(0)
    dev = torch.device("cpu")
    grid = 4
    n_tok = grid * grid
    d, d_out = 32, 3 * 7 * 7
    w_true = torch.randn(d, d_out) * 0.2
    X_3d, X_flat, Yd_3d_cpu, Yd_dev, valid_idx, valid_2d = {}, {}, {}, {}, {}, {}
    for sp, n_img in (("train", 12), ("val", 4), ("test", 4)):
        x = torch.randn(n_img, n_tok, d)
        x[0, 0, 0] = 267077.4  # extreme llm.32 value bfloat16 check
        x_bf16 = x.to(torch.bfloat16)
        assert torch.isfinite(x_bf16.float()).all()
        y_raw = torch.tanh(x.reshape(-1, d) / 10.0) @ w_true + 0.05 * torch.randn(n_img * n_tok, d_out)
        yd = detail_of(y_raw).half().view(n_img, n_tok, d_out)
        X_3d[sp] = x_bf16
        X_flat[sp] = x_bf16.reshape(-1, d)
        Yd_3d_cpu[sp] = yd
        Yd_dev[sp] = yd.reshape(-1, d_out).to(dev)
        valid_2d[sp] = torch.ones(n_img, n_tok, dtype=torch.bool)
        valid_idx[sp] = torch.arange(n_img * n_tok, dtype=torch.long)

    r_res = fit_detail_ridge(X_flat, Yd_dev, valid_idx, valid_2d["test"], grid, dev)
    r_next = fit_next_patch_detail_ridge(X_3d, Yd_3d_cpu, grid, dev)
    m_res = fit_detail_mlp_fast(
        X_flat, Yd_dev, valid_idx, valid_2d["test"], n_tok, grid, dev, width=64, epochs=3, patience=2, bs=64
    )
    assert np.isfinite(r_res["r2_detail"]) and np.isfinite(m_res["r2_detail"])
    assert np.isfinite(r_next["r2_detail_same_row_t_plus_1"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"mock": True, "pass": True, "ridge": r_res, "next_patch_ridge": r_next, "mlp": m_res}, indent=2)
    )
    print(f"[MOCK OK] wrote {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-csv", default="")
    ap.add_argument("--site", default="llm.32")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--fp32-from", type=int, default=12)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    out_path = Path(a.out)
    if a.mock:
        run_mock(out_path)
        return

    t0 = time.time()
    site = a.site.strip()
    make = load_adapter_fn(a.adapter)
    adapter = make(dtype=a.dtype, device=a.device)
    adapter.model.requires_grad_(False)
    promo_handles = promote_chameleon_late_layers_fp32(adapter, a.fp32_from)
    dev = adapter.device
    model_name = adapter.name

    grid = adapter.grid
    n_tok = grid * grid
    patch = geometry.nominal_patch_size(adapter, 224)["llm"]
    d_out = 3 * patch * patch
    taps = {site: adapter.tap(site)}

    data = {sp: Coco(sp, a.split_seed, a.data_root, a.limit, masks=False) for sp in ("train", "val", "test")}

    enc0 = adapter.encode(data["train"][0].image)
    with torch.no_grad(), capture(taps) as acts0:
        adapter.forward(enc0)
    dim = int(acts0[site].shape[-1])
    total_ram_gib = sum(len(data[sp]) * n_tok * dim * 2 for sp in data) / 2**30
    print(
        f"[setup] model={model_name} site={site} fp32_from={a.fp32_from} patch={patch} "
        f"grid={grid} dim={dim} host_ram_bf16={total_ram_gib:.2f} GiB",
        flush=True,
    )

    # ---- Stage 1: Causal forward pass -> in-RAM bfloat16 tensors (zero disk I/O) ----
    X_3d: dict[str, torch.Tensor] = {}
    Yd_3d_cpu: dict[str, torch.Tensor] = {}
    valid_2d: dict[str, torch.Tensor] = {}
    nan_inf_total = 0
    max_abs_seen = 0.0

    for sp in ("train", "val", "test"):
        n_img = len(data[sp])
        x_buf = torch.empty((n_img, n_tok, dim), dtype=torch.bfloat16)
        yd_buf = torch.empty((n_img, n_tok, d_out), dtype=torch.float16)
        val_buf = torch.empty((n_img, n_tok), dtype=torch.bool)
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
                yd_buf[i] = detail_of(pix.float()).half().cpu()
                val_buf[i] = valid.cpu()
                pos = enc.stages["llm"].pos.to(dev)
                h = acts[site].flatten(0, -2)[pos]
                if not torch.isfinite(h).all():
                    nan_inf_total += int((~torch.isfinite(h)).sum())
                ma = float(h.abs().max())
                if ma > max_abs_seen:
                    max_abs_seen = ma
                x_buf[i] = h.detach().to(torch.bfloat16).cpu()
                if (i + 1) % 200 == 0 or i + 1 == n_img:
                    rate = (i + 1) / max(time.time() - t_sp, 1e-6)
                    eta = (n_img - i - 1) / max(rate, 1e-6) / 60.0
                    print(f"[cache {sp}] {i + 1}/{n_img}  {rate:.2f} img/s  eta {eta:.1f} min", flush=True)
        X_3d[sp] = x_buf
        Yd_3d_cpu[sp] = yd_buf
        valid_2d[sp] = val_buf

    t_cache = time.time() - t0
    peak_cache_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None
    print(
        f"[cache done] {t_cache:.1f}s  peak_cache_gpu_gb={peak_cache_gb}  "
        f"nan_inf_total={nan_inf_total}  max_abs={max_abs_seen:.1f}",
        flush=True,
    )

    # Unload Chameleon-7B so full 32 GB V100 is free for Ridge + GPU-resident MLP
    for h in promo_handles:
        h.remove()
    del adapter, taps, acts0
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    if nan_inf_total > 0:
        raise RuntimeError(f"detected {nan_inf_total} non-finite values during caching!")

    X_flat = {sp: X_3d[sp].reshape(-1, dim) for sp in ("train", "val", "test")}
    Yd_dev = {sp: Yd_3d_cpu[sp].reshape(-1, d_out).to(dev) for sp in ("train", "val", "test")}
    valid_idx = {sp: valid_2d[sp].reshape(-1).nonzero().squeeze(1) for sp in ("train", "val", "test")}

    ref_bf16 = load_ref_detail(Path(a.ref_csv), site) if a.ref_csv else None

    # ---- Stage 2A: Exact float64 Ridge (current patch t + next patch t+1 diagnostic) ----
    ts = time.time()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    r_res = fit_detail_ridge(X_flat, Yd_dev, valid_idx, valid_2d["test"], grid, dev)
    r_next = fit_next_patch_detail_ridge(X_3d, Yd_3d_cpu, grid, dev)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    t_ridge = round(time.time() - ts, 1)
    print(
        f"[{site} ridge] r2_detail={r_res['r2_detail']:.4f} (lam={r_res['lambda']}, ref_bf16={ref_bf16})  "
        f"t+1_same_row={r_next['r2_detail_same_row_t_plus_1']:.4f}  "
        f"t+1_right_edge={r_next['r2_detail_right_edge_t_plus_1']:.4f}  ({t_ridge}s)",
        flush=True,
    )

    # Save intermediate result right after Ridge (crash-safe)
    res = {
        "model": model_name,
        "site": site,
        "fp32_from": a.fp32_from,
        "split_seed": a.split_seed,
        "n_images": {k: len(v) for k, v in data.items()},
        "patch": patch,
        "grid": grid,
        "n_tok": n_tok,
        "dim": dim,
        "nan_inf_total": nan_inf_total,
        "max_abs": round(max_abs_seen, 2),
        "cache_walltime_s": round(t_cache, 1),
        "peak_cache_gpu_gb": peak_cache_gb,
        "ref_ascend_bf16_r2_detail": ref_bf16,
        "detail_ridge": r_res,
        "next_patch_detail_ridge": r_next,
        "ridge_walltime_s": t_ridge,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))

    # Free Yd_3d_cpu (already on GPU in Yd_dev) before MLP
    del Yd_3d_cpu
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- Stage 2B: Exact 2048-GELU detail MLP (GPU-resident X_train when it fits) ----
    tm = time.time()
    m_res = fit_detail_mlp_fast(X_flat, Yd_dev, valid_idx, valid_2d["test"], n_tok, grid, dev)
    t_mlp = round(time.time() - tm, 1)
    diff = m_res["r2_detail"] - r_res["r2_detail"]

    res["detail_mlp"] = m_res
    res["mlp_minus_ridge"] = diff
    res["mlp_walltime_s"] = t_mlp
    res["peak_mlp_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None
    res["walltime_s"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(res, indent=2))
    print(
        f"[{site} DONE] detail_ridge={r_res['r2_detail']:.4f}  detail_mlp={m_res['r2_detail']:.4f} "
        f"(lr={m_res['lr']}, train_on_gpu={m_res['train_on_gpu']})  diff={diff:+.4f}  "
        f"mlp_s={t_mlp}  total_s={res['walltime_s']}  peak_mlp_gpu_gb={res['peak_mlp_gpu_gb']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
