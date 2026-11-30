"""Fast logit-entropy, next-token NLL, residual-norm, and top-token diagnostic
comparing text-caption tokens vs COCO image tokens for Qwen3-VL-8B and HiDream-O1-Image.
Resolves why HiDream has tiny text-only KL (0.71 -> 0.21 nats) while image lens hits collapse."""

import argparse
import collections
import importlib.util
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from vlviz.data.coco import Coco
from vlviz.hooks import capture


def load_factory(spec: str):
    path, _, name = spec.partition(":")
    ms = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(ms)
    ms.loader.exec_module(mod)
    return getattr(mod, name or "make")


@torch.no_grad()
def summarize_logits(logits: torch.Tensor, vocab: list[str], top_n: int = 12) -> dict:
    # logits: [N, V] float32
    x = logits.float()
    logp = F.log_softmax(x, dim=-1)
    p = logp.exp()
    ent = -(p * logp).sum(dim=-1)
    top1_p, top1_id = p.max(dim=-1)
    std = x.std(dim=-1)
    ctr = collections.Counter(top1_id.tolist())
    n = x.shape[0]
    top_tokens = [
        {"id": tid, "token": vocab[tid] if tid < len(vocab) else f"<{tid}>", "frac": round(cnt / n, 4)}
        for tid, cnt in ctr.most_common(top_n)
    ]
    return {
        "n_tokens": int(n),
        "logit_std_mean": round(float(std.mean()), 4),
        "entropy_nats_mean": round(float(ent.mean()), 4),
        "perplexity_exp_ent": round(float(math.exp(min(float(ent.mean()), 20.0))), 2),
        "top1_prob_mean": round(float(top1_p.mean()), 4),
        "unique_top1": len(ctr),
        "top_tokens": top_tokens,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--arg", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-images", type=int, default=20)
    ap.add_argument("--n-captions", type=int, default=50)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    kwargs = dict(kv.split("=", 1) for kv in args.arg)
    adapter = load_factory(args.adapter)(**kwargs)
    adapter.model.requires_grad_(False)
    vocab = adapter.vocab()

    coco = Coco(args.split, 0, args.data_root, limit=args.n_images, masks=False)
    cap_path = coco.root / "annotations" / "captions_train2017.json"
    caps_raw = json.loads(cap_path.read_text())["annotations"]
    captions = [c["caption"] for c in caps_raw[: args.n_captions]]

    # 1. Text captions diagnostic
    probe_sites = ["llm.0", "llm.5", "llm.18", "llm.27", "llm.32", "llm.36"]
    taps = {s: adapter.tap(s) for s in probe_sites if s in adapter.sites}
    final_site = adapter.lens_sites[-1]

    enc_txt = adapter.encode_text(captions)
    with capture(taps) as acts_txt:
        adapter.forward(enc_txt)

    pos_t = enc_txt.stages["llm"].pos
    h_norms_txt = {}
    for s in taps:
        h = acts_txt[s].flatten(0, -2)[pos_t.to(acts_txt[s].device)].float()
        h_norms_txt[s] = round(float(h.norm(dim=-1).mean()), 4)

    # Next-token NLL on captions (predicting token t+1 from position t, excluding padding)
    input_ids = enc_txt.inputs["input_ids"]
    attn = enc_txt.inputs["attention_mask"].bool()
    h_final_grid = acts_txt[final_site]  # [B, T, D]
    logits_grid = adapter.unembed(h_final_grid).float()  # [B, T, V]
    shift_logits = logits_grid[:, :-1, :]
    shift_targets = input_ids[:, 1:]
    shift_mask = attn[:, 1:] & attn[:, :-1]
    nll = F.cross_entropy(shift_logits[shift_mask], shift_targets[shift_mask]).item()

    h_fin_t = h_final_grid.flatten(0, -2)[pos_t.to(h_final_grid.device)]
    logits_fin_t = adapter.unembed(h_fin_t).float().cpu()
    mid_site = "llm.18" if "llm.18" in taps else adapter.lens_sites[len(adapter.lens_sites) // 2]
    h_mid_t = acts_txt[mid_site].flatten(0, -2)[pos_t.to(acts_txt[mid_site].device)]
    logits_mid_t = adapter.unembed(h_mid_t).float().cpu()
    p_fin_t = F.softmax(logits_fin_t, dim=-1)
    kl_mid_fin_t = float(
        (p_fin_t * (F.log_softmax(logits_fin_t, dim=-1) - F.log_softmax(logits_mid_t, dim=-1))).sum(dim=-1).mean()
    )

    # 2. Image tokens diagnostic
    img_logits = {s: [] for s in [mid_site, "llm.32", final_site] if s in taps}
    img_norms = {s: [] for s in taps}
    for i in range(len(coco)):
        enc = adapter.encode(coco[i].image)
        with capture(taps) as acts:
            adapter.forward(enc)
        pos = enc.stages["llm"].pos
        for s in taps:
            h = acts[s].flatten(0, -2)[pos.to(acts[s].device)]
            img_norms[s].append(float(h.float().norm(dim=-1).mean()))
            if s in img_logits:
                img_logits[s].append(adapter.unembed(h).float().cpu())

    res = {
        "model": adapter.name,
        "n_captions": len(captions),
        "n_images": len(coco),
        "text": {
            "next_token_nll": round(nll, 4),
            "next_token_ppl": round(math.exp(min(nll, 20.0)), 2),
            "logit_kl_mid_to_final": round(kl_mid_fin_t, 4),
            "h_l2_norm": h_norms_txt,
            "final": summarize_logits(logits_fin_t, vocab),
            "mid": summarize_logits(logits_mid_t, vocab),
        },
        "image": {
            "h_l2_norm": {s: round(sum(v) / len(v), 4) for s, v in img_norms.items()},
            "sites": {s: summarize_logits(torch.cat(v, dim=0), vocab) for s, v in img_logits.items()},
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"wrote {out_path}", flush=True)
    print(
        f"[{adapter.name}] text NLL={res['text']['next_token_nll']} (ppl={res['text']['next_token_ppl']}), "
        f"text H(final)={res['text']['final']['entropy_nats_mean']}, logit_std={res['text']['final']['logit_std_mean']}, "
        f"img H(final)={res['image']['sites'][final_site]['entropy_nats_mean']}, "
        f"img_norm(llm.32->36)={res['image']['h_l2_norm'].get('llm.32')}->{res['image']['h_l2_norm'].get(final_site)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
