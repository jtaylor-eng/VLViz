"""e004 mechanistic decomposition of Janus-Pro-7B VQ's llm.0 -> llm.8 pixel rebound.

Partitions test-split dense R2 (`r2`, `r2_mean`, `r2_detail`, `patch=9`, `split_seed=0`) into:
  1. `vq_decode`: LlamaGen native bidirectional convolutional VQ decoder ceiling.
  2. `codebook_lookup`: exact Bayes-optimal single-code lookup E[Y | c_i] over 16,384 VQ codes
     (empirical-Bayes shrinkage alpha tuned on val; answers whether a single code bounds r2_detail).
  3. `llm_self_only`: DeepSeek-LLM layers (llm.0, llm.4, llm.8, llm.30) with a 4D attention mask
     where each image token attends ONLY to the fixed 11-token text prefix and itself (zero
     cross-token image-to-image attention; isolates per-token LLM FFN decoding from spatial context).
     Fits a fresh Ridge probe per site and (optionally) also scores the saved full-causal v2_s0 probe.
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch

from vlviz.core import geometry
from vlviz.core.dense import Ridge
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture

LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)


def load_adapter_fn(spec: str):
    path, fn = spec.split(":")
    mod_spec = importlib.util.spec_from_file_location("_adapter_mod", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn)


def build_self_only_mask(p_len: int, n_img: int, s_len: int, device, dtype) -> torch.Tensor:
    """4D additive mask [1, 1, S, S]: prefix causal, image token -> prefix + self only, suffix causal."""
    total = p_len + n_img + s_len
    neg = torch.finfo(dtype).min
    mask = torch.full((1, 1, total, total), neg, device=device, dtype=dtype)
    for q in range(total):
        if q < p_len:
            mask[0, 0, q, : q + 1] = 0.0
        elif q < p_len + n_img:
            mask[0, 0, q, :p_len] = 0.0
            mask[0, 0, q, q] = 0.0
        else:
            mask[0, 0, q, : q + 1] = 0.0
    return mask


class DenseStats:
    """Exact same r2 / r2_mean / r2_detail accumulator as src/vlviz/run.py."""

    def __init__(self, d_out: int, device):
        self.n = 0
        self.sum = torch.zeros(d_out, dtype=torch.float64, device=device)
        self.sq = 0.0
        self.sq_mean = 0.0
        self.sse = 0.0
        self.sse_mean = 0.0

    def update(self, pred: torch.Tensor, pix: torch.Tensor) -> None:
        n = pix.shape[0]
        pp = pix.shape[1] // 3
        p64 = pix.double()
        e64 = pred.double() - p64
        self.n += n
        self.sum += p64.sum(0)
        self.sq += float((p64**2).sum())
        self.sq_mean += pp * float((p64.view(n, 3, pp).mean(-1) ** 2).sum())
        self.sse += float((e64**2).sum())
        self.sse_mean += pp * float((e64.view(n, 3, pp).mean(-1) ** 2).sum())

    def summary(self) -> dict[str, float]:
        pp = self.sum.numel() // 3
        sst = self.sq - float((self.sum**2).sum()) / self.n
        sst_mean = self.sq_mean - pp * float((self.sum.view(3, pp).mean(1) ** 2).sum()) / self.n
        sst_detail = sst - sst_mean
        sse_detail = self.sse - self.sse_mean
        return {
            "n_tokens": int(self.n),
            "r2": 1.0 - self.sse / sst,
            "r2_mean": 1.0 - self.sse_mean / sst_mean,
            "r2_detail": 1.0 - sse_detail / sst_detail,
            "var_mean_frac": sst_mean / sst,
            "mse": self.sse / (self.n * self.sum.numel()),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="path/to/adapter.py:make")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sites", default="llm.0,llm.4,llm.8,llm.30")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--v2-probes", default="", help="optional path to full-causal v2_s0/probes.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()

    t0 = time.time()
    sites = a.sites.split(",")
    make = load_adapter_fn(a.adapter)
    adapter = make(route="vq", device=a.device, dtype=a.dtype)
    adapter.model.requires_grad_(False)
    dev = adapter.device
    dt = adapter.dtype

    p_len = int(adapter.prefix_ids.shape[1])
    s_len = int(adapter.suffix_ids.numel())
    n_img = adapter.grid * adapter.grid
    self_mask = build_self_only_mask(p_len, n_img, s_len, dev, dt)
    taps = {s: adapter.tap(s) for s in sites}
    emb_layer = adapter.llm.get_input_embeddings()
    prefix_emb = emb_layer(adapter.prefix_ids)
    suffix_emb = emb_layer(adapter.suffix_ids) if s_len > 0 else None

    patch = geometry.nominal_patch_size(adapter, 224)["llm"]
    d_out = 3 * patch * patch
    sq_cells = geometry.grid_boxes(adapter.grid, adapter.grid, (0.0, 0.0, 1.0, 1.0)).to(dev).float()
    n_codes = int(adapter.vq.config.codebook_size)

    data = {sp: Coco(sp, a.split_seed, a.data_root, a.limit, masks=False) for sp in ("train", "val", "test")}

    @torch.no_grad()
    def run_self_only(pixels: torch.Tensor):
        quant, _, (_, _, indices) = adapter.vq.encode(pixels)
        codes = indices.view(-1)
        img_embeds = adapter.gen_aligner.layers(adapter.gen_embed(codes.view(1, -1)))
        parts = [prefix_emb, img_embeds]
        if suffix_emb is not None:
            parts.append(suffix_emb)
        inputs_embeds = torch.cat(parts, dim=1)
        with capture(taps) as acts:
            adapter.llm(inputs_embeds=inputs_embeds, attention_mask=self_mask, use_cache=False)
        return quant, codes, acts

    # Sanity check on train[0]: token 0 under self_only must match full causal forward.
    enc0 = adapter.encode(data["train"][0].image)
    pos0 = enc0.stages["llm"].pos.to(dev)
    with torch.no_grad(), capture(taps) as acts_causal:
        adapter.forward(enc0)
    _, _, acts_self0 = run_self_only(enc0.inputs["pixel_values"])
    dims = {s: int(acts_self0[s].shape[-1]) for s in sites}
    tok0_max_diff = {
        s: float((acts_causal[s].flatten(0, -2)[pos0[0]] - acts_self0[s].flatten(0, -2)[pos0[0]]).abs().max())
        for s in sites
    }
    llm0_max_diff = float((acts_causal["llm.0"].flatten(0, -2)[pos0] - acts_self0["llm.0"].flatten(0, -2)[pos0]).abs().max())
    print(f"[sanity] patch={patch} n_codes={n_codes} llm0_all_diff={llm0_max_diff:.2e} tok0_diff={tok0_max_diff}", flush=True)
    assert llm0_max_diff == 0.0, f"llm.0 mismatch: {llm0_max_diff}"

    # 1. Train pass: accumulate codebook lookup table + self-only Ridge probes.
    code_cnt = torch.zeros(n_codes, dtype=torch.float64, device=dev)
    code_sum = torch.zeros(n_codes, d_out, dtype=torch.float64, device=dev)
    ridge = {s: Ridge(dims[s], d_out, LAMBDAS, dev) for s in sites}

    t_tr = time.time()
    for i in range(len(data["train"])):
        sample = data["train"][i]
        enc = adapter.encode(sample.image)
        cells = enc.stages["llm"].boxes.to(dev).float()
        pos = enc.stages["llm"].pos.to(dev)
        target = canonical(sample.image, 224).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch)
        _, codes, acts = run_self_only(enc.inputs["pixel_values"])
        if valid.any():
            pv = pix[valid]
            cv = codes[valid]
            code_cnt.index_add_(0, cv, torch.ones_like(cv, dtype=torch.float64))
            code_sum.index_add_(0, cv, pv.double())
            for s in sites:
                h = acts[s].flatten(0, -2)[pos][valid]
                ridge[s].update(h, pv)
        if (i + 1) % 200 == 0 or i + 1 == len(data["train"]):
            rate = (i + 1) / (time.time() - t_tr)
            print(f"[train] {i + 1}/{len(data['train'])}  {rate:.2f} img/s", flush=True)

    for r in ridge.values():
        r.solve()
    mu_global = code_sum.sum(0) / code_cnt.sum().clamp(min=1.0)
    pp = patch * patch

    def lookup_table(alpha: float) -> torch.Tensor:
        return ((code_sum + alpha * mu_global[None]) / (code_cnt[:, None] + alpha).clamp(min=1e-12)).float()

    tables = {al: lookup_table(al) for al in ALPHAS}
    val_sse_tot = {al: 0.0 for al in ALPHAS}
    val_sse_mean = {al: 0.0 for al in ALPHAS}
    val_sse_detail = {al: 0.0 for al in ALPHAS}

    # 2. Val pass: select Ridge lambda and empirical-Bayes alpha for codebook lookup.
    t_va = time.time()
    for i in range(len(data["val"])):
        sample = data["val"][i]
        enc = adapter.encode(sample.image)
        cells = enc.stages["llm"].boxes.to(dev).float()
        pos = enc.stages["llm"].pos.to(dev)
        target = canonical(sample.image, 224).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch)
        _, codes, acts = run_self_only(enc.inputs["pixel_values"])
        if valid.any():
            pv = pix[valid]
            cv = codes[valid]
            p64 = pv.double()
            nv = pv.shape[0]
            for al, tab in tables.items():
                e64 = tab[cv].double() - p64
                sse = float((e64**2).sum())
                ssem = pp * float((e64.view(nv, 3, pp).mean(-1) ** 2).sum())
                val_sse_tot[al] += sse
                val_sse_mean[al] += ssem
                val_sse_detail[al] += sse - ssem
            for s in sites:
                h = acts[s].flatten(0, -2)[pos][valid]
                ridge[s].val_update(h, pv)
        if (i + 1) % 200 == 0 or i + 1 == len(data["val"]):
            rate = (i + 1) / (time.time() - t_va)
            print(f"[val] {i + 1}/{len(data['val'])}  {rate:.2f} img/s", flush=True)

    for r in ridge.values():
        r.select()
    best_al_tot = min(ALPHAS, key=lambda al: val_sse_tot[al])
    best_al_mean = min(ALPHAS, key=lambda al: val_sse_mean[al])
    best_al_detail = min(ALPHAS, key=lambda al: val_sse_detail[al])

    # Optional: load full-causal v2_s0 ridge probes for cross-evaluation on self-only acts.
    causal_W = {}
    if a.v2_probes:
        pstate = torch.load(a.v2_probes, map_location=dev, weights_only=False)
        for s in sites:
            if s in pstate["ridge"]:
                causal_W[s] = pstate["ridge"][s].to(dev).float()

    # 3. Test pass: score vq_decode, input-alignment sanity, codebook_lookup, and llm_self_only.
    st_vq_dec = DenseStats(d_out, dev)
    st_inp_check = DenseStats(d_out, dev)
    st_code_tot = DenseStats(d_out, dev)
    st_code_comp = DenseStats(d_out, dev)
    st_self = {s: DenseStats(d_out, dev) for s in sites}
    st_causal_on_self = {s: DenseStats(d_out, dev) for s in causal_W}
    test_seen = 0
    test_total = 0

    tab_tot = tables[best_al_tot]
    tab_mean = tables[best_al_mean]
    tab_detail = tables[best_al_detail]

    def split_mean_detail(y: torch.Tensor):
        c = y.view(y.shape[0], 3, pp)
        m = c.mean(-1, keepdim=True)
        return m.expand_as(c).reshape_as(y), (c - m).reshape_as(y)

    t_te = time.time()
    for i in range(len(data["test"])):
        sample = data["test"][i]
        enc = adapter.encode(sample.image)
        cells = enc.stages["llm"].boxes.to(dev).float()
        pos = enc.stages["llm"].pos.to(dev)
        target = canonical(sample.image, 224).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch)
        pixels = enc.inputs["pixel_values"]
        quant, codes, acts = run_self_only(pixels)
        with torch.no_grad():
            dec = adapter.vq.decode(quant)
        dec_01 = (dec[0].float() * 0.5 + 0.5).clamp(0.0, 1.0)
        inp_01 = (pixels[0].float() * 0.5 + 0.5).clamp(0.0, 1.0)
        dec_pix, _ = geometry.pixel_targets(dec_01, sq_cells, patch)
        inp_pix, _ = geometry.pixel_targets(inp_01, sq_cells, patch)

        if valid.any():
            pv = pix[valid]
            cv = codes[valid]
            test_total += int(cv.numel())
            test_seen += int((code_cnt[cv] > 0).sum())
            st_vq_dec.update(dec_pix[valid], pv)
            st_inp_check.update(inp_pix[valid], pv)
            st_code_tot.update(tab_tot[cv], pv)
            m_pred, _ = split_mean_detail(tab_mean[cv])
            _, d_pred = split_mean_detail(tab_detail[cv])
            st_code_comp.update(m_pred + d_pred, pv)
            for s in sites:
                h = acts[s].flatten(0, -2)[pos][valid]
                st_self[s].update(ridge[s].predict(h), pv)
                if s in causal_W:
                    hb = torch.cat([h.float(), h.new_ones(h.shape[0], 1, dtype=torch.float32)], 1)
                    st_causal_on_self[s].update(hb @ causal_W[s], pv)
        if (i + 1) % 200 == 0 or i + 1 == len(data["test"]):
            rate = (i + 1) / (time.time() - t_te)
            print(f"[test] {i + 1}/{len(data['test'])}  {rate:.2f} img/s", flush=True)

    nonzero = code_cnt[code_cnt > 0]
    res = {
        "model": adapter.name,
        "split_seed": a.split_seed,
        "n_images": {k: len(v) for k, v in data.items()},
        "patch": patch,
        "n_codes": n_codes,
        "sanity": {
            "llm0_all_diff": llm0_max_diff,
            "tok0_max_diff": tok0_max_diff,
            "input_alignment_check": st_inp_check.summary(),
        },
        "vq_decode": st_vq_dec.summary(),
        "codebook_lookup": {
            "train_codes_used": int((code_cnt > 0).sum()),
            "train_code_count_median": float(nonzero.median()) if nonzero.numel() else 0.0,
            "test_token_coverage": test_seen / max(test_total, 1),
            "alpha_tot": best_al_tot,
            "alpha_mean": best_al_mean,
            "alpha_detail": best_al_detail,
            "single_alpha": st_code_tot.summary(),
            "per_component_alpha": st_code_comp.summary(),
        },
        "llm_self_only": {
            s: {**st_self[s].summary(), "lambda": LAMBDAS[ridge[s].best]} for s in sites
        },
        "causal_probe_on_self_only": {
            s: st_causal_on_self[s].summary() for s in causal_W
        },
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
        "walltime_s": round(time.time() - t0, 1),
    }

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"== summary (wrote {out} in {res['walltime_s']} s)", flush=True)
    print(f"  input_align   : r2={res['sanity']['input_alignment_check']['r2']:.4f} mean={res['sanity']['input_alignment_check']['r2_mean']:.4f} detail={res['sanity']['input_alignment_check']['r2_detail']:.4f}")
    print(f"  vq_decode     : r2={res['vq_decode']['r2']:.4f} mean={res['vq_decode']['r2_mean']:.4f} detail={res['vq_decode']['r2_detail']:.4f}")
    c1 = res["codebook_lookup"]["per_component_alpha"]
    print(f"  codebook_lkp  : r2={c1['r2']:.4f} mean={c1['r2_mean']:.4f} (al={best_al_mean}) detail={c1['r2_detail']:.4f} (al={best_al_detail}) cov={res['codebook_lookup']['test_token_coverage']:.4f}")
    for s in sites:
        r = res["llm_self_only"][s]
        print(f"  self_only {s:6s}: r2={r['r2']:.4f} mean={r['r2_mean']:.4f} detail={r['r2_detail']:.4f} (lam={r['lambda']})")
    for s in causal_W:
        r = res["causal_probe_on_self_only"][s]
        print(f"  cprobe->self {s:6s}: r2={r['r2']:.4f} mean={r['r2_mean']:.4f} detail={r['r2_detail']:.4f}")


if __name__ == "__main__":
    main()
