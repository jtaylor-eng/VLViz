"""e002 Track A parity smoke (retry of e001): Chameleon-7B hybrid fp16/fp32 on Pitzer V100-32GB.

Fix over e001 (job 58545417):
  In e001, pure float16 matched Ascend bf16 to <= 0.011 through llm.16 with 0 NaN/Inf,
  but overflowed float16 range (> 65504) between llm.16 and llm.32 (7.39M NaN / 66.47M Inf).
  This script promotes llm_layers[fp32_from:] (default 12), model.model.norm, and lm_head
  to float32 (exponent range 10^38, matching bfloat16) while keeping vqmodel + layers[0:fp32_from]
  in float16 (~22.8 GB peak VRAM on V100-32GB).

Verifies on N (default 50) COCO val2017 test images (split_seed=0):
  1. Zero NaNs / Infs across vq.0, llm.0, 4, 8, 12, 16, 20, 24, 28, 32 (and logs max_abs per layer).
  2. Exact VQ codebook index extraction via vqmodel.quantize hook (8,192 codes, 32x32=1,024).
  3. 4D self-only attention mask invariants on image 0:
     - llm.0 identical across all 1,024 tokens (max_abs_diff == 0.0)
     - image token 0 identical across llm.0..llm.32 (max_abs_diff <= 1e-3)
     - image tokens 1..1023 diverge cleanly at llm.4..llm.32 (mask genuinely active)
  4. Parity of frozen Ascend bf16 dense ridge & semantic probes evaluated on Pitzer hybrid fp16/fp32
     activations against saved sequence-mixing sm_v2_s0 test metrics (including llm.32!).
  5. Measured V100-32GB throughput (img/s) and peak GPU memory for full Track A walltime sizing.
"""

import argparse
import csv
import importlib.util
import json
import math
import time
from pathlib import Path

import torch

from vlviz.core import geometry
from vlviz.core.dense import Ridge
from vlviz.core.semantic import confusion, load_semantic, macro_f1
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture


def load_adapter_fn(spec: str):
    path, fn = spec.split(":")
    mod_spec = importlib.util.spec_from_file_location("_chameleon_adapter", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn)


def promote_chameleon_late_layers_fp32(adapter, fp32_from: int) -> list:
    """Promote Chameleon llm_layers[fp32_from:], norm, and lm_head to float32 with dtype-casting pre-hooks."""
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


def build_self_only_mask(seq_len: int, pos: torch.Tensor, device, dtype) -> torch.Tensor:
    """4D additive mask [1, 1, S, S]: prefix causal, image token -> prefix + self only, suffix causal."""
    p_start = int(pos[0])
    p_end = int(pos[-1]) + 1
    if int(pos.numel()) != p_end - p_start or not torch.equal(pos.cpu(), torch.arange(p_start, p_end)):
        raise ValueError(f"expected contiguous image positions, got len={pos.numel()} span=[{p_start},{p_end})")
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


class DenseStats:
    """Exact same float64 r2 / r2_mean / r2_detail accumulator as src/vlviz/run.py."""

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
        if self.n == 0:
            return {"n_tokens": 0}
        pp = self.sum.numel() // 3
        sst = self.sq - float((self.sum**2).sum()) / self.n
        sst_mean = self.sq_mean - pp * float((self.sum.view(3, pp).mean(1) ** 2).sum()) / self.n
        sst_detail = sst - sst_mean
        sse_detail = self.sse - self.sse_mean
        return {
            "n_tokens": int(self.n),
            "r2": 1.0 - self.sse / max(sst, 1e-12),
            "r2_mean": 1.0 - self.sse_mean / max(sst_mean, 1e-12),
            "r2_detail": 1.0 - sse_detail / max(sst_detail, 1e-12),
            "mse": self.sse / (self.n * self.sum.numel()),
        }


def load_ref_metrics(csv_path: Path, sites: list[str]) -> dict[str, dict[str, float]]:
    ref: dict[str, dict[str, float]] = {s: {} for s in sites}
    if not csv_path.is_file():
        return ref
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row["split"] != "test" or row["view"] != "none" or row["token_idx"] != "-1":
                continue
            s = row["site"]
            if s not in ref:
                continue
            key = f"{row['readout']}.{row['metric']}"
            ref[s][key] = float(row["value"])
    return ref


def run_mock(out_path: Path, fp32_from: int) -> None:
    # Verify mask + fp16->fp32 promotion hook on a tiny dummy stack.
    pos = torch.arange(2, 10)
    mask = build_self_only_mask(14, pos, torch.device("cpu"), torch.float16)
    assert mask.shape == (1, 1, 14, 14)
    assert float(mask[0, 0, 2, 0]) == 0.0 and float(mask[0, 0, 2, 2]) == 0.0 and float(mask[0, 0, 2, 3]) < -1e4
    assert float(mask[0, 0, 7, 1]) == 0.0 and float(mask[0, 0, 7, 7]) == 0.0 and float(mask[0, 0, 7, 2]) < -1e4

    class DummyLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, attention_mask=None):
            out = self.lin(hidden_states)
            if attention_mask is not None:
                assert attention_mask.dtype == hidden_states.dtype
            return (out,)

    class DummyAdapter:
        def __init__(self):
            self.llm_layers = torch.nn.ModuleList([DummyLayer().half() for _ in range(4)])
            self.norm = torch.nn.LayerNorm(8).half()
            self.head = torch.nn.Linear(8, 16).half()

    da = DummyAdapter()
    handles = promote_chameleon_late_layers_fp32(da, 2)
    x = torch.randn(1, 14, 8, dtype=torch.float16)
    for layer in da.llm_layers:
        x = layer(x, attention_mask=mask)[0]
    y = da.head(da.norm(x))
    assert y.dtype == torch.float32 and torch.isfinite(y).all()
    for h in handles:
        h.remove()

    st = DenseStats(3 * 7 * 7, torch.device("cpu"))
    t = torch.randn(32, 3 * 7 * 7)
    st.update(t, t)
    sm = st.summary()
    assert abs(sm["r2"] - 1.0) < 1e-6 and abs(sm["r2_detail"] - 1.0) < 1e-6
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"mock": True, "pass": True, "fp32_from": fp32_from}, indent=2))
    print(f"[MOCK OK] wrote {out_path}", flush=True)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--ref-csv", default="")
    ap.add_argument("--sites", default="vq.0,llm.0,llm.4,llm.8,llm.16,llm.32")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--fp32-from", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    out_path = Path(a.out)
    if a.mock:
        run_mock(out_path, a.fp32_from)
        return

    t0 = time.time()
    sites = [s.strip() for s in a.sites.split(",") if s.strip()]
    llm_sites = [s for s in sites if s.startswith("llm.")]
    diag_sites = ["llm.0", "llm.4", "llm.8", "llm.12", "llm.16", "llm.20", "llm.24", "llm.28", "llm.32"]
    all_tapped_sites = list(dict.fromkeys(sites + diag_sites))

    make = load_adapter_fn(a.adapter)
    adapter = make(dtype=a.dtype, device=a.device)
    adapter.model.requires_grad_(False)
    promo_handles = promote_chameleon_late_layers_fp32(adapter, a.fp32_from)
    dev = adapter.device
    dt = adapter.model.dtype
    assert dt == getattr(torch, a.dtype), f"unexpected adapter.model.dtype={dt} after fp32 promotion"

    n_codes = int(adapter.model.config.vq_config.num_embeddings)
    patch = geometry.nominal_patch_size(adapter, 224)["llm"]
    d_out = 3 * patch * patch

    pstate = torch.load(a.probes, map_location=dev, weights_only=False)
    ridge_W = {s: pstate["ridge"][s].to(dev).float() for s in sites if s in pstate.get("ridge", {})}
    ref = load_ref_metrics(Path(a.ref_csv), sites) if a.ref_csv else {s: {} for s in sites}

    data = Coco("test", a.split_seed, a.data_root, a.limit, masks=True)
    n_classes = len(data.names)

    taps = {s: adapter.tap(s) for s in all_tapped_sites}
    taps["_vq_codes"] = (adapter.model.model.vqmodel.quantize, "out", lambda o: o[2])

    # ---- Sanity check on test[0]: mask invariance + VQ codes + dims ----
    enc0 = adapter.encode(data[0].image)
    seq_len = int(enc0.inputs["input_ids"].shape[1])
    pos0 = enc0.stages["llm"].pos.to(dev)
    self_mask = build_self_only_mask(seq_len, pos0, dev, dt)

    with capture(taps) as acts_c0:
        adapter.forward(enc0)
    self_inputs0 = {k: v for k, v in enc0.inputs.items() if k != "attention_mask"}
    self_inputs0["attention_mask"] = self_mask
    with capture(taps) as acts_s0:
        adapter.model(**self_inputs0, use_cache=False)

    codes_c0 = acts_c0["_vq_codes"].reshape(-1)
    codes_s0 = acts_s0["_vq_codes"].reshape(-1)
    codes_match = bool(torch.equal(codes_c0, codes_s0))
    dims = {s: int(acts_c0[s].shape[-1]) for s in sites}
    sem = load_semantic(pstate["semantic"], dims, n_classes, dev) if pstate.get("semantic") else None

    tok0_max_diff = {}
    tok_other_mean_diff = {}
    llm0_all_diff = float(
        (acts_c0["llm.0"].flatten(0, -2)[pos0].float() - acts_s0["llm.0"].flatten(0, -2)[pos0].float()).abs().max()
    )
    for s in llm_sites:
        hc = acts_c0[s].flatten(0, -2)[pos0].float()
        hs = acts_s0[s].flatten(0, -2)[pos0].float()
        tok0_max_diff[s] = float((hc[0] - hs[0]).abs().max())
        tok_other_mean_diff[s] = float((hc[1:] - hs[1:]).abs().mean())

    print(
        f"[sanity] base_dtype={dt} fp32_from={a.fp32_from} patch={patch} n_codes={n_codes} "
        f"seq_len={seq_len} codes_len={codes_c0.numel()} codes_match={codes_match} llm0_all_diff={llm0_all_diff:.2e}",
        flush=True,
    )
    print(f"[sanity] tok0_max_diff={tok0_max_diff}", flush=True)
    print(f"[sanity] tok_other_mean_diff={tok_other_mean_diff}", flush=True)

    # ---- Evaluate N test images in both causal and self-only modes ----
    st_causal = {s: DenseStats(d_out, dev) for s in ridge_W}
    st_self = {s: DenseStats(d_out, dev) for s in llm_sites if s in ridge_W}
    nan_causal = {s: 0 for s in all_tapped_sites}
    inf_causal = {s: 0 for s in all_tapped_sites}
    nan_self = {s: 0 for s in all_tapped_sites if s.startswith("llm.")}
    inf_self = {s: 0 for s in all_tapped_sites if s.startswith("llm.")}
    max_abs_causal = {s: 0.0 for s in all_tapped_sites}
    max_abs_self = {s: 0.0 for s in all_tapped_sites if s.startswith("llm.")}

    sem_conf = {s: torch.zeros(n_classes, n_classes, dtype=torch.long, device=dev) for s in sites}
    within_num = {s: 0.0 for s in sites}
    within_maj = {s: 0.0 for s in sites}
    within_den = {s: 0 for s in sites}

    t_causal = 0.0
    t_self = 0.0
    for i in range(len(data)):
        sample = data[i]
        enc = adapter.encode(sample.image)
        if int(enc.inputs["input_ids"].shape[1]) != seq_len:
            seq_len = int(enc.inputs["input_ids"].shape[1])
            self_mask = build_self_only_mask(seq_len, enc.stages["llm"].pos.to(dev), dev, dt)

        cells = enc.stages["llm"].boxes.to(dev).float()
        target = canonical(sample.image, 224).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch)
        classes = sample.classes.to(dev)
        crowd = None if sample.crowd is None else sample.crowd.to(dev)
        labels, _ = geometry.mask_labels(cells, sample.masks.to(dev), classes, None, crowd)

        tc0 = time.time()
        with capture(taps) as acts_c:
            adapter.forward(enc)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_causal += time.time() - tc0

        self_in = {k: v for k, v in enc.inputs.items() if k != "attention_mask"}
        self_in["attention_mask"] = self_mask
        ts0 = time.time()
        with capture(taps) as acts_s:
            adapter.model(**self_in, use_cache=False)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_self += time.time() - ts0

        for s in all_tapped_sites:
            st_name = "vq" if s.startswith("vq.") else "llm"
            pos = enc.stages[st_name].pos.to(dev)
            hc = acts_c[s].flatten(0, -2)[pos]
            nan_causal[s] += int(torch.isnan(hc).sum())
            inf_causal[s] += int(torch.isinf(hc).sum())
            max_abs_causal[s] = max(max_abs_causal[s], float(hc.float().abs().max()))

            if s.startswith("llm."):
                hs = acts_s[s].flatten(0, -2)[pos]
                nan_self[s] += int(torch.isnan(hs).sum())
                inf_self[s] += int(torch.isinf(hs).sum())
                max_abs_self[s] = max(max_abs_self[s], float(hs.float().abs().max()))

        for s in sites:
            st_name = "vq" if s.startswith("vq.") else "llm"
            pos = enc.stages[st_name].pos.to(dev)
            hc = acts_c[s].flatten(0, -2)[pos]
            if s in ridge_W and valid.any():
                pred = Ridge._bias(hc[valid], torch.float32) @ ridge_W[s]
                st_causal[s].update(pred, pix[valid])

            if sem is not None:
                m = labels >= 0
                if m.any():
                    logits = sem.logits(s, hc[m])
                    y = labels[m]
                    sem_conf[s] += confusion(logits.argmax(-1), y, n_classes)
                    present, n_tok = torch.unique(y, return_counts=True)
                    if len(present) >= 2:
                        major = present[n_tok.argmax()]
                        within = present[logits[:, present].argmax(-1)]
                        within_num[s] += float((within == y).sum())
                        within_maj[s] += float((y == major).sum())
                        within_den[s] += int(y.numel())

            if s in st_self and valid.any():
                hs = acts_s[s].flatten(0, -2)[pos]
                pred_s = Ridge._bias(hs[valid], torch.float32) @ ridge_W[s]
                st_self[s].update(pred_s, pix[valid])

        if (i + 1) % 10 == 0 or i + 1 == len(data):
            print(
                f"[eval] {i + 1}/{len(data)}  causal={((i + 1) / max(t_causal, 1e-6)):.2f} img/s  "
                f"self_only={((i + 1) / max(t_self, 1e-6)):.2f} img/s",
                flush=True,
            )

    for h in promo_handles:
        h.remove()

    causal_summary = {}
    parity_deltas = {}
    for s in sites:
        ds = st_causal[s].summary() if s in st_causal else {}
        f1 = macro_f1(sem_conf[s]) if sem is not None else float("nan")
        wm = (within_num[s] - within_maj[s]) / max(within_den[s], 1) if within_den[s] > 0 else float("nan")
        causal_summary[s] = {**ds, "macro_f1": f1, "within_margin": wm}
        if ref.get(s):
            parity_deltas[s] = {
                "r2_detail_pitzer": ds.get("r2_detail"),
                "r2_detail_bf16_1k": ref[s].get("dense.r2_detail"),
                "r2_detail_diff": (ds["r2_detail"] - ref[s]["dense.r2_detail"])
                if ("r2_detail" in ds and "dense.r2_detail" in ref[s])
                else None,
                "r2_mean_pitzer": ds.get("r2_mean"),
                "r2_mean_bf16_1k": ref[s].get("dense.r2_mean"),
                "r2_mean_diff": (ds["r2_mean"] - ref[s]["dense.r2_mean"])
                if ("r2_mean" in ds and "dense.r2_mean" in ref[s])
                else None,
                "within_margin_pitzer": wm,
                "within_margin_bf16_1k": (
                    ref[s]["semantic.within_acc"] - ref[s]["semantic.within_major"]
                    if ("semantic.within_acc" in ref[s] and "semantic.within_major" in ref[s])
                    else None
                ),
            }

    total_nans = sum(nan_causal.values()) + sum(nan_self.values())
    total_infs = sum(inf_causal.values()) + sum(inf_self.values())
    max_tok0 = max(tok0_max_diff.values()) if tok0_max_diff else 0.0
    llm8_other = tok_other_mean_diff.get("llm.8", 0.0)
    max_r2_diff = max(
        abs(p["r2_detail_diff"]) for p in parity_deltas.values() if p.get("r2_detail_diff") is not None
    )
    checks = {
        "zero_nan_inf": (total_nans == 0 and total_infs == 0),
        "codes_exact_match": codes_match and int(codes_c0.numel()) == 1024 and int(codes_c0.min()) >= 0 and int(codes_c0.max()) < n_codes,
        "llm0_exact_match": llm0_all_diff == 0.0,
        "tok0_within_1e3": (not math.isnan(max_tok0)) and (max_tok0 <= 1e-3),
        "mask_actually_active": (not math.isnan(llm8_other)) and (llm8_other > 0.05),
        "parity_within_0p02": max_r2_diff <= 0.02,
    }
    res = {
        "model": adapter.name,
        "base_dtype": str(dt),
        "fp32_from": a.fp32_from,
        "split_seed": a.split_seed,
        "limit": len(data),
        "patch": patch,
        "n_codes": n_codes,
        "sanity": {
            "codes_match": codes_match,
            "codes_len": int(codes_c0.numel()),
            "codes_min": int(codes_c0.min()),
            "codes_max": int(codes_c0.max()),
            "llm0_all_diff": llm0_all_diff,
            "tok0_max_diff": tok0_max_diff,
            "tok_other_mean_diff": tok_other_mean_diff,
        },
        "max_abs_causal": max_abs_causal,
        "max_abs_self": max_abs_self,
        "nan_causal": nan_causal,
        "inf_causal": inf_causal,
        "nan_self": nan_self,
        "inf_self": inf_self,
        "causal_frozen_probe": causal_summary,
        "self_only_causal_probe_preview": {s: st_self[s].summary() for s in st_self},
        "parity_vs_ascend_bf16_1k": parity_deltas,
        "throughput": {
            "causal_img_per_s": round(len(data) / max(t_causal, 1e-6), 3),
            "self_only_img_per_s": round(len(data) / max(t_self, 1e-6), 3),
            "causal_total_s": round(t_causal, 2),
            "self_only_total_s": round(t_self, 2),
        },
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
        "walltime_s": round(time.time() - t0, 1),
        "checks": checks,
        "all_hard_checks_pass": all(checks.values()),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))

    print(f"\n== Chameleon-7B hybrid fp16/fp32 (fp32_from={a.fp32_from}) parity summary ==", flush=True)
    print("  site   | pitzer r2_det | bf16_1k r2_det | delta   | r2_mean | max_abs_c | self->cprobe r2_det", flush=True)
    for s in sites:
        p = parity_deltas.get(s, {})
        rd = causal_summary[s].get("r2_detail", float("nan"))
        rm = causal_summary[s].get("r2_mean", float("nan"))
        ref_d = p.get("r2_detail_bf16_1k")
        diff_d = p.get("r2_detail_diff")
        sd = res["self_only_causal_probe_preview"].get(s, {}).get("r2_detail")
        ref_s = f"{ref_d:.4f}" if ref_d is not None else "  n/a "
        dif_s = f"{diff_d:+.4f}" if diff_d is not None else "  n/a "
        sd_s = f"{sd:+.4f}" if sd is not None else "  n/a "
        print(
            f"  {s:6s} |     {rd:8.4f}  |     {ref_s}     | {dif_s} | {rm:7.4f} | {max_abs_causal[s]:9.1f} |     {sd_s}",
            flush=True,
        )
    print(f"max_abs_causal={ {k: round(v, 1) for k, v in max_abs_causal.items()} }", flush=True)
    print(f"checks={checks}  peak_gpu_gb={res['peak_gpu_gb']}  walltime_s={res['walltime_s']}", flush=True)
    print(f"wrote {out_path}", flush=True)

    hard_fail = not (
        checks["zero_nan_inf"]
        and checks["codes_exact_match"]
        and checks["llm0_exact_match"]
        and checks["tok0_within_1e3"]
        and checks["mask_actually_active"]
    )
    if hard_fail or math.isnan(causal_summary["llm.32"]["r2_detail"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
