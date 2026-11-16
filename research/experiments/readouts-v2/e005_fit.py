"""e005: probes fit offline on one model's cached activations (`vlviz cache`), test split scored.
Per site:
  dense     ridge (the v1 probe: must reproduce e003), a one-hidden-layer MLP (width 2048, GELU,
            AdamW, LR chosen on val, early stopping on val), both on the valid tokens;
  semantic  for box and for mask labels: the lstsq probe of `--semantic-solver lstsq` (protocol
            selection, and the best unweighted fit), and multinomial logistic regression fit to
            convergence with L-BFGS (L2 chosen on val by macro-F1), on the same LayerNorm inputs.
Per stage: the prior control, the same MLP fed only the token's cell (4 numbers) and the
multi-hot of the classes annotated in the image.
The JSON is rewritten after every arm, so a killed job keeps what finished.
usage: python e005_fit.py --cache <dir>/<model name> --out fit.json [--sites a,b] [--synthetic N,T,d]"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vlviz.core.dense import Ridge
from vlviz.core.semantic import LstsqProbes, confusion, macro_f1

RIDGE_LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # the v1 grid
LSQ_LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)  # the e004 grid
L2S = (1e-2, 1e-3, 1e-4, 1e-5)  # logistic: loss = mean CE + l2 / 2 * |W|^2, warm started in this order
LRS = (1e-4, 3e-4, 1e-3)
CHUNK = 8192


class DenseSplit:
    """R2 split into each cell's mean colour and the detail around it, around the split's own
    mean target: the formulas of vlviz.run."""

    def __init__(self, p_out, dev):
        self.n, self.sum = 0, torch.zeros(p_out, dtype=torch.float64, device=dev)
        self.sq = self.sq_mean = self.sse = self.sse_mean = 0.0

    def add(self, pred, pix):
        n, pp = pix.shape[0], pix.shape[1] // 3
        pix, err = pix.double(), pred.double() - pix.double()
        cell = lambda x: x.view(n, 3, -1).mean(-1)  # noqa: E731
        self.n += n
        self.sum += pix.sum(0)
        self.sq += float((pix**2).sum())
        self.sq_mean += pp * float((cell(pix) ** 2).sum())
        self.sse += float((err**2).sum())
        self.sse_mean += pp * float((cell(err) ** 2).sum())

    def result(self):
        pp = self.sum.numel() // 3
        sst = self.sq - float((self.sum**2).sum()) / self.n
        sst_mean = self.sq_mean - pp * float((self.sum.view(3, pp).mean(1) ** 2).sum()) / self.n
        return {
            "r2": 1 - self.sse / sst, "r2_mean": 1 - self.sse_mean / sst_mean, "r2_detail": 1 - (self.sse - self.sse_mean) / (sst - sst_mean),
            "var_mean_frac": sst_mean / sst, "mse": self.sse / (self.n * self.sum.numel()),
        }  # fmt: skip


def chunks(idx):
    for i in range(0, len(idx), CHUNK):
        yield idx[i : i + CHUNK]


def fit_ridge(X, Y, idx):
    """X, Y: split -> all tokens on the GPU; idx: split -> rows to use (valid tokens)."""
    dev = X["train"].device
    r = Ridge(X["train"].shape[1], Y["train"].shape[1], RIDGE_LAMBDAS, dev)
    for j in chunks(idx["train"]):
        r.update(X["train"][j].float(), Y["train"][j].float())
    r.solve()
    for j in chunks(idx["val"]):
        r.val_update(X["val"][j].float(), Y["val"][j].float())
    r.select()
    st = DenseSplit(Y["test"].shape[1], dev)
    for j in chunks(idx["test"]):
        st.add(r.predict(X["test"][j].float()), Y["test"][j].float())
    return {**st.result(), "lambda": RIDGE_LAMBDAS[r.best], "n_train": len(idx["train"])}


def fit_mlp(X, Y, idx, width=2048, epochs=60, patience=4, bs=4096, seed=0):
    """Inputs standardized per feature with train statistics; the output bias starts at the
    train target mean. Per LR: early stopping on val MSE; the best (LR, epoch) is scored on test."""
    dev = X["train"].device
    d, p_out = X["train"].shape[1], Y["train"].shape[1]
    s1, s2, ys = torch.zeros(d, dtype=torch.float64, device=dev), torch.zeros(d, dtype=torch.float64, device=dev), torch.zeros(p_out, dtype=torch.float64, device=dev)
    for j in chunks(idx["train"]):
        x = X["train"][j].double()
        s1, s2, ys = s1 + x.sum(0), s2 + (x**2).sum(0), ys + Y["train"][j].double().sum(0)
    n = len(idx["train"])
    mu = (s1 / n).float()
    sd = (s2 / n - (s1 / n) ** 2).clamp(min=0).sqrt().float()
    sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
    inp = lambda split, j: (X[split][j].float() - mu) / sd  # noqa: E731

    @torch.no_grad()
    def mse(net, split):
        sse = sum(float(((net(inp(split, j)) - Y[split][j].float()) ** 2).sum()) for j in chunks(idx[split]))
        return sse / (len(idx[split]) * p_out)

    best, per_lr = None, {}
    for lr in LRS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, p_out)).to(dev)
        net[2].bias.data.copy_((ys / n).float())
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        top, bad, state, hist = float("inf"), 0, None, []
        for ep in range(epochs):
            perm = idx["train"][torch.randperm(n, device=dev)]
            for i in range(0, n, bs):
                j = perm[i : i + bs]
                loss = F.mse_loss(net(inp("train", j)), Y["train"][j].float())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            hist.append(mse(net, "val"))
            if hist[-1] < top:
                top, bad, state = hist[-1], 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        per_lr[str(lr)] = {"val_mse": top, "best_epoch": hist.index(top) + 1, "epochs_run": len(hist)}
        if best is None or top < best[0]:
            best = (top, lr, state)
    net.load_state_dict(best[2])
    st = DenseSplit(p_out, dev)
    with torch.no_grad():
        for j in chunks(idx["test"]):
            st.add(net(inp("test", j)), Y["test"][j].float())
    return {**st.result(), "lr": best[1], "per_lr": per_lr, "epoch_cap": epochs}


def score(logits, y, img, n_classes):
    """Test metrics of vlviz.run: acc, macro-F1, and the within-image score with its
    position-blind ceiling on images with at least two labelled classes (token weighted)."""
    pred = logits.argmax(-1)
    hit = major = cnt = 0
    _, sizes = torch.unique_consecutive(img, return_counts=True)
    for lg, yy in zip(logits.split(sizes.tolist()), y.split(sizes.tolist())):
        present, n_tok = torch.unique(yy, return_counts=True)
        if len(present) >= 2:
            hit += int((present[lg[:, present].argmax(-1)] == yy).sum())
            major += int((yy == present[n_tok.argmax()]).sum())
            cnt += len(yy)
    return {
        "acc": float((pred == y).double().mean()), "macro_f1": macro_f1(confusion(pred, y, n_classes)),
        "within_acc": hit / max(cnt, 1), "within_major": major / max(cnt, 1), "n_test": len(y), "n_within": cnt,
    }  # fmt: skip


def fit_semantic(X, lab, img, n_classes, max_iter=600):
    """X: split -> all tokens (raw, GPU); lab: split -> [n] long labels (-1 unlabelled); img: image index per token."""
    dev, d = X["train"].device, X["train"].shape[1]
    idx = {s: (lab[s] >= 0).nonzero().squeeze(1) for s in lab}
    y = {s: lab[s][idx[s]] for s in lab}
    out = {"n_train": len(idx["train"])}
    # ---- lstsq, exactly as vlviz.run feeds it ----
    t0 = time.time()
    counts = torch.bincount(y["train"], minlength=n_classes).double()
    cw = torch.where(counts > 0, counts.sum() / ((counts > 0).sum() * counts.clamp(min=1)), 0.0)
    probe = LstsqProbes({"s": d}, n_classes, LSQ_LAMBDAS, {"s": cw}, dev)
    for j in chunks(idx["train"]):
        probe.update("s", X["train"][j], lab["train"][j])
    probe.solve()
    for j in chunks(idx["val"]):
        probe.val_update("s", X["val"][j], lab["val"][j])
    probe.select()
    xt = torch.cat([Ridge._bias(LstsqProbes._x(X["test"][j]), torch.float32) for j in chunks(idx["test"])])
    fit, lam = probe.chosen("s")
    out["lstsq"] = {**score(xt @ probe.weight("s"), y["test"], img["test"][idx["test"]], n_classes), "fit": fit, "lambda": lam, "val_macro_f1": probe.val_f1["s"]}
    plain_f1 = [macro_f1(c) for c in probe.conf[("s", "plain")]]
    i = max(range(len(plain_f1)), key=plain_f1.__getitem__)
    out["lstsq_plain"] = {**score(xt @ probe.fits["s"]["plain"].W[i], y["test"], img["test"][idx["test"]], n_classes), "lambda": LSQ_LAMBDAS[i], "val_macro_f1": plain_f1[i]}
    out["lstsq_s"] = round(time.time() - t0, 1)
    del probe
    # ---- logistic regression to convergence ----
    t0 = time.time()
    xtr = torch.cat([LstsqProbes._x(X["train"][j]) for j in chunks(idx["train"])])
    xv = torch.cat([Ridge._bias(LstsqProbes._x(X["val"][j]), torch.float32) for j in chunks(idx["val"])])
    W = torch.zeros(d + 1, n_classes, device=dev, requires_grad=True)
    best, per_l2 = None, {}
    for l2 in L2S:
        opt = torch.optim.LBFGS([W], lr=1.0, max_iter=max_iter, max_eval=2 * max_iter, history_size=20, tolerance_grad=1e-5, tolerance_change=1e-10, line_search_fn="strong_wolfe")
        evals = [0]

        def closure():
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(xtr @ W[:-1] + W[-1], y["train"]) + 0.5 * l2 * (W[:-1] ** 2).sum()
            loss.backward()
            evals[0] += 1
            return loss

        opt.step(closure)
        loss = float(closure().detach())
        with torch.no_grad():
            f1 = macro_f1(confusion((xv @ W).argmax(-1), y["val"], n_classes))
            per_l2[str(l2)] = {"val_macro_f1": f1, "train_loss": loss, "grad_max": float(W.grad.abs().max()), "iters": opt.state[opt._params[0]]["n_iter"], "evals": evals[0]}
            if best is None or f1 > best[0]:
                best = (f1, l2, W.detach().clone())
    out["logistic"] = {**score(xt @ best[2], y["test"], img["test"][idx["test"]], n_classes), "l2": best[1], "val_macro_f1": best[0], "per_l2": per_l2, "max_iter": max_iter}
    out["logistic_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sites", type=lambda s: s.split(","))
    ap.add_argument("--synthetic", help="N,T,d: random data of this size instead of a cache (throughput probe)")
    ap.add_argument("--max-iter", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    if a.synthetic:
        n_img, n_tok, d = (int(v) for v in a.synthetic.split(","))
        g = torch.Generator().manual_seed(0)
        meta = {"model": "synthetic", "sites": ["llm.0"], "stage": {"llm.0": "llm"}, "classes": [str(i) for i in range(80)]}
        sizes = {"train": n_img, "val": n_img // 3, "test": n_img // 3}

        def load(split, name):
            n = sizes[split]
            if name == "llm.0":
                return torch.randn(n * n_tok, d, generator=g).half().to(dev)
            if name == "llm_pix":
                return torch.rand(n * n_tok, 588, generator=g).half().to(dev)
            if name == "llm_valid":
                return torch.ones(n * n_tok, dtype=torch.bool, device=dev)
            if name in ("llm_box", "llm_mask"):
                return torch.where(torch.rand(n * n_tok, generator=g) < 0.43, torch.randint(0, 80, (n * n_tok,), generator=g), -1).to(dev)
            if name == "llm_cells":
                return torch.rand(n * n_tok, 4, generator=g).to(dev)
            return torch.rand(n, 80, generator=g) < 0.05  # present
    else:
        cache = Path(a.cache)
        meta = json.loads((cache / "meta.json").read_text())

        def load(split, name):
            arr = np.load(cache / f"{split}_{name}.npy", mmap_mode="r")
            x = torch.cat([torch.from_numpy(np.array(arr[i : i + 128])).to(dev) for i in range(0, len(arr), 128)])
            return x if name == "present" else x.flatten(0, 1)

    sites = a.sites or meta["sites"]
    n_classes = len(meta["classes"])
    res = {"model": meta["model"], "cache_meta": {k: v for k, v in meta.items() if k != "classes"}, "sites": {}, "prior": {}, "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        res["walltime_s"] = round(time.time() - t_start, 1)
        res["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None
        out.write_text(json.dumps(res, indent=1))

    def timed(name, fn, *args, **kw):
        t0 = time.time()
        r = fn(*args, **kw)
        r["seconds"] = round(time.time() - t0, 1)
        show = {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}
        print(f"[{name}] {r['seconds']} s  {show}", flush=True)
        return r

    splits = ("train", "val", "test")
    stage_data = {}
    for st in sorted({meta["stage"][s] for s in sites}):
        Y = {sp: load(sp, f"{st}_pix") for sp in splits}
        valid = {sp: load(sp, f"{st}_valid").nonzero().squeeze(1) for sp in splits}
        n_tok = Y["train"].shape[0] // load("train", "present").shape[0]
        img = {sp: torch.arange(Y[sp].shape[0] // n_tok, device=dev).repeat_interleave(n_tok) for sp in splits}
        labels = {kind: {sp: load(sp, f"{st}_{kind}").long() for sp in splits} for kind in ("box", "mask")}
        stage_data[st] = (Y, valid, img, labels)
        # prior control: position and image-level class list only
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        P = {sp: torch.cat([load(sp, f"{st}_cells").float(), load(sp, "present")[img[sp]].float()], 1) for sp in splits}
        res["prior"][st] = timed(f"{st} prior mlp", fit_mlp, P, Y, valid, epochs=a.epochs)
        del P
        save()
    for s in sites:
        Y, valid, img, labels = stage_data[meta["stage"][s]]
        X = {sp: load(sp, s) for sp in splits}
        r = res["sites"].setdefault(s, {"d": X["train"].shape[1]})
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        r["ridge"] = timed(f"{s} ridge", fit_ridge, X, Y, valid)
        save()
        for kind in ("box", "mask"):
            r[f"semantic_{kind}"] = timed(f"{s} semantic {kind}", fit_semantic, X, labels[kind], img, n_classes, max_iter=a.max_iter)
            save()
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        r["mlp"] = timed(f"{s} mlp", fit_mlp, X, Y, valid, epochs=a.epochs)
        save()
        del X
        torch.cuda.empty_cache()
    print(f"wrote {out} in {res['walltime_s']} s")


if __name__ == "__main__":
    main()
