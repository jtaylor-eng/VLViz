"""Audit H1 closure: train a 2048-unit GELU MLP directly on within-cell pixel detail
residuals Y_detail = Y - cell_mean(Y), early-stopping on val detail MSE (with cosine LR
decay and LR sweep 1e-4..3e-3), to test whether nonlinear detail survives at LLM sites."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vlviz.core.dense import Ridge

LRS = (1e-4, 3e-4, 1e-3, 3e-3)
LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
CHUNK = 8192


def detail_of(y: torch.Tensor) -> torch.Tensor:
    """Subtract each cell's 3-channel mean colour from y [N, 3*p*p]."""
    n = y.shape[0]
    c = y.view(n, 3, -1)
    return (c - c.mean(-1, keepdim=True)).reshape(n, -1)


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    t = target.double()
    sse = float(((pred.double() - t) ** 2).sum())
    sst = float(((t - t.mean(0, keepdim=True)) ** 2).sum())
    return 1.0 - sse / sst


def chunks(idx):
    for i in range(0, len(idx), CHUNK):
        yield idx[i : i + CHUNK]


def fit_detail_ridge(X, Yd, idx):
    dev = X["train"].device
    r = Ridge(X["train"].shape[1], Yd["train"].shape[1], LAMBDAS, dev)
    for j in chunks(idx["train"]):
        r.update(X["train"][j].float(), Yd["train"][j].float())
    r.solve()
    for j in chunks(idx["val"]):
        r.val_update(X["val"][j].float(), Yd["val"][j].float())
    r.select()
    preds = torch.cat([r.predict(X["test"][j].float()) for j in chunks(idx["test"])])
    trues = torch.cat([Yd["test"][j].float() for j in chunks(idx["test"])])
    return {"r2_detail": r2_score(preds, trues), "lambda": LAMBDAS[r.best]}


def fit_detail_mlp(X, Yd, idx, width=2048, epochs=40, patience=6, bs=4096, wd=1e-2, seed=0):
    dev = X["train"].device
    d, p_out = X["train"].shape[1], Yd["train"].shape[1]
    s1 = torch.zeros(d, dtype=torch.float64, device=dev)
    s2 = torch.zeros(d, dtype=torch.float64, device=dev)
    for j in chunks(idx["train"]):
        x = X["train"][j].double()
        s1 += x.sum(0)
        s2 += (x**2).sum(0)
    n = len(idx["train"])
    mu = (s1 / n).float()
    sd = (s2 / n - (s1 / n) ** 2).clamp(min=0).sqrt().float()
    sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
    inp = lambda sp, j: (X[sp][j].float() - mu) / sd  # noqa: E731

    @torch.no_grad()
    def val_mse(net):
        sse = sum(float(((net(inp("val", j)) - Yd["val"][j].float()) ** 2).sum()) for j in chunks(idx["val"]))
        return sse / (len(idx["val"]) * p_out)

    best, per_lr = None, {}
    for lr in LRS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, p_out)).to(dev)
        nn.init.zeros_(net[2].bias)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        steps = -(-n // bs) * epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        top, bad, state, hist = float("inf"), 0, None, []
        for _ in range(epochs):
            perm = idx["train"][torch.randperm(n, device=dev)]
            for i in range(0, n, bs):
                j = perm[i : i + bs]
                loss = F.mse_loss(net(inp("train", j)), Yd["train"][j].float())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            m = val_mse(net)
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
    with torch.no_grad():
        preds = torch.cat([net(inp("test", j)) for j in chunks(idx["test"])])
        trues = torch.cat([Yd["test"][j].float() for j in chunks(idx["test"])])
    return {"r2_detail": r2_score(preds, trues), "lr": best[1], "per_lr": per_lr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sites", type=lambda s: s.split(","))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    cache = Path(a.cache)
    meta = json.loads((cache / "meta.json").read_text())
    sites = a.sites or meta["sites"]

    def load(split, name):
        arr = np.load(cache / f"{split}_{name}.npy", mmap_mode="r")
        x = torch.cat([torch.from_numpy(np.array(arr[i : i + 128])).to(dev) for i in range(0, len(arr), 128)])
        return x.flatten(0, 1)

    splits = ("train", "val", "test")
    stage_data = {}
    for st in sorted({meta["stage"][s] for s in sites}):
        Yd = {sp: detail_of(load(sp, f"{st}_pix").float()).half() for sp in splits}
        valid = {sp: load(sp, f"{st}_valid").nonzero().squeeze(1) for sp in splits}
        stage_data[st] = (Yd, valid)

    res = {"model": meta["model"], "sites": {}}
    for s in sites:
        Yd, valid = stage_data[meta["stage"][s]]
        X = {sp: load(sp, s) for sp in splits}
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        r_res = fit_detail_ridge(X, Yd, valid)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        m_res = fit_detail_mlp(X, Yd, valid)
        res["sites"][s] = {"detail_ridge": r_res, "detail_mlp": m_res, "mlp_minus_ridge": m_res["r2_detail"] - r_res["r2_detail"]}
        print(f"[{s}] detail_ridge={r_res['r2_detail']:.4f} (lam={r_res['lambda']})  detail_mlp={m_res['r2_detail']:.4f} (lr={m_res['lr']})  diff={m_res['r2_detail'] - r_res['r2_detail']:+.4f}", flush=True)
        del X
        torch.cuda.empty_cache()

    res["walltime_s"] = round(time.time() - t0, 1)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out} in {res['walltime_s']} s", flush=True)


if __name__ == "__main__":
    main()
