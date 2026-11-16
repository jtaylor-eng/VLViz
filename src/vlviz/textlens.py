"""`vlviz textlens`: tuned-lens translators trained on text instead of at image positions.

The model's LLM runs text-only on the COCO captions of the train-split images; each site's
translator is trained to match the final layer's next-token distribution at the text positions
(KL(final || lens), the same loss as `vlviz run`). Nothing here sees an image, so the lens is
not fitted to what the model emits at image positions. One translator set per learning rate is
trained in the same pass; per site, the (learning rate, epoch) with the lowest KL on the
val-split captions is kept.

Needs the optional adapter method `encode_text(texts) -> Encoded` (a text-only batch whose
"llm" stage lists the text positions, BOS excluded) and a `forward` that accepts it.

Writes <out> (state dict of a `core.tuned_lens.TunedLens`, read by `--text-lens`) and
<out stem>.json (val KL per site, learning rate and epoch, the logit-lens KL, the choice).
"""

import json
import random
import time
from pathlib import Path

import torch

from vlviz.adapter import Adapter
from vlviz.core.semantic import key as site_key
from vlviz.core.tuned_lens import TunedLens, kl_per_token
from vlviz.data.coco import Coco, default_root
from vlviz.hooks import capture


def split_captions(split: str, seed: int, root, limit: int | None, path: str | None) -> list[str]:
    """Every caption of the split's images, in image order (the split rule is Coco's)."""
    data = Coco(split, seed, root, limit)
    path = Path(path) if path else data.root / "annotations" / "captions_val2017.json"
    by_image: dict[int, list[str]] = {}
    for a in json.loads(path.read_text())["annotations"]:
        by_image.setdefault(a["image_id"], []).append(" ".join(a["caption"].split()))
    return [c for i in data.ids for c in by_image.get(i, []) if c]


def textlens(
    adapter: Adapter,
    out: str,
    sites: tuple[str, ...] | None = None,
    lrs: tuple[float, ...] = (1e-4, 3e-4, 1e-3),
    epochs: int = 8,
    batch: int = 32,
    split_seed: int = 0,
    limit: int | None = None,
    data_root: str | None = None,
    captions: str | None = None,
    seed: int = 0,
) -> dict:
    if not hasattr(adapter, "encode_text"):
        raise ValueError(f"{adapter.name}: the adapter has no encode_text (text-only forward)")
    final = adapter.lens_sites[-1]
    sites = tuple(sites) if sites else tuple(adapter.lens_sites[:-1])
    if unknown := set(sites) - set(adapter.lens_sites[:-1]):
        raise ValueError(f"not lens sites below the final one: {sorted(unknown)}")
    dev = adapter.device
    adapter.model.requires_grad_(False)
    root = data_root or default_root()
    text = {s: split_captions(s, split_seed, root, limit, captions) for s in ("train", "val")}
    if not text["train"] or not text["val"]:
        raise ValueError("no captions for the split's images")
    taps = {s: adapter.tap(s) for s in (*sites, final)}

    def forward(texts):
        """{site: [N, d]} at the text positions of one batch, and the final layer's log-probs."""
        enc = adapter.encode_text(texts)
        with torch.no_grad(), capture(taps) as acts:
            adapter.forward(enc)
            pos = enc.stages["llm"].pos.to(dev)
            h = {s: acts[s].flatten(0, -2)[pos] for s in taps}
            return h, torch.log_softmax(adapter.unembed(h[final]).float(), -1)

    h, _ = forward(text["train"][:2])
    dims = {s: h[s].shape[-1] for s in sites}
    torch.manual_seed(seed)
    steps = -(-len(text["train"]) // batch) * epochs
    lenses = {lr: TunedLens(dims).to(dev) for lr in lrs}
    opts = {lr: torch.optim.AdamW(lenses[lr].parameters(), lr=lr, weight_decay=0.0) for lr in lrs}
    scheds = {lr: torch.optim.lr_scheduler.CosineAnnealingLR(opts[lr], steps) for lr in lrs}
    logit = TunedLens({}).to(dev)

    @torch.no_grad()
    def val_kl(models: dict) -> tuple[dict, int]:
        """Mean KL per text token on the val captions: {name: {site: kl}}."""
        tot = {m: dict.fromkeys(sites, 0.0) for m in models}
        n = 0
        for i in range(0, len(text["val"]), batch):
            h, target = forward(text["val"][i : i + batch])
            n += len(target)
            for m, lens in models.items():
                for s in sites:
                    tot[m][s] += float(kl_per_token(lens.logp(s, h[s], adapter.unembed), target).sum())
        return {m: {s: v / n for s, v in d.items()} for m, d in tot.items()}, n

    t_start = time.time()
    base, n_val = val_kl({"logit": logit})
    print(f"[textlens] {adapter.name}: {len(text['train'])} train / {len(text['val'])} val captions, {n_val} val tokens, {len(sites)} sites, lrs {lrs}", flush=True)
    print("[textlens] logit lens val KL: " + "  ".join(f"{s} {base['logit'][s]:.3f}" for s in sites), flush=True)
    hist = {s: {str(lr): [] for lr in lrs} for s in sites}  # site -> lr -> val KL per epoch
    best: dict[str, tuple] = {}  # site -> (kl, lr, epoch, translator state on CPU)
    order = list(range(len(text["train"])))
    rng = random.Random(seed)
    n_tokens = 0
    for ep in range(epochs):
        rng.shuffle(order)
        t0, loss_sum, n_steps = time.time(), dict.fromkeys(lrs, 0.0), 0
        for i in range(0, len(order), batch):
            h, target = forward([text["train"][j] for j in order[i : i + batch]])
            n_tokens += len(target)
            n_steps += 1
            for lr in lrs:
                for s in sites:
                    loss_sum[lr] += float(lenses[lr].backward(s, h[s], target, adapter.unembed))
                opts[lr].step()
                opts[lr].zero_grad(set_to_none=True)
                scheds[lr].step()
        train_s = time.time() - t0
        scores, _ = val_kl(lenses)
        for lr in lrs:
            for s in sites:
                kl = scores[lr][s]
                hist[s][str(lr)].append(kl)
                if s not in best or kl < best[s][0]:
                    best[s] = (kl, lr, ep + 1, {k: v.detach().cpu().clone() for k, v in lenses[lr].t[site_key(s)].state_dict().items()})
        mid = sites[len(sites) // 2]
        print(
            f"[textlens] epoch {ep + 1}/{epochs}  {n_steps / train_s:.2f} steps/s  train KL (mean over sites) "
            + "  ".join(f"{lr:g}: {loss_sum[lr] / n_steps / len(sites):.3f}" for lr in lrs)
            + f"  val KL {mid} "
            + "  ".join(f"{lr:g}: {scores[lr][mid]:.3f}" for lr in lrs),
            flush=True,
        )

    chosen = TunedLens(dims)
    for s in sites:
        chosen.t[site_key(s)].load_state_dict(best[s][3])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(chosen.state_dict(), out)
    meta = {
        "model": adapter.name,
        "sites": list(sites),
        "final": final,
        "lrs": list(lrs),
        "epochs": epochs,
        "batch": batch,
        "split_seed": split_seed,
        "limit": limit,
        "n_captions": {k: len(v) for k, v in text.items()},
        "n_val_tokens": n_val,
        "n_train_tokens_per_epoch": n_tokens // epochs,
        "logit_val_kl": base["logit"],
        "val_kl": hist,
        "chosen": {s: {"val_kl": best[s][0], "lr": best[s][1], "epoch": best[s][2]} for s in sites},
        "walltime_s": round(time.time() - t_start, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("[textlens] chosen: " + "  ".join(f"{s} KL {best[s][0]:.3f} (lr {best[s][1]:g}, epoch {best[s][2]})" for s in sites), flush=True)
    print(f"wrote {out} in {meta['walltime_s']} s", flush=True)
    return meta
