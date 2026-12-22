"""e001 Track A parity smoke: Chameleon-7B fp16 on Pitzer V100-32GB vs saved Ascend bf16.

Verifies on N (default 50) COCO val2017 test images (split_seed=0):
  1. Zero NaNs / Infs across vq.0, llm.0, llm.4, llm.8, llm.16, llm.32 in float16.
  2. Exact VQ codebook index extraction via vqmodel.quantize hook (8,192 codes, 32x32=1,024).
  3. 4D self-only attention mask invariants on image 0:
     - llm.0 identical across all 1,024 tokens (max_abs_diff == 0.0)
     - image token 0 identical across llm.0..llm.32 (max_abs_diff <= 1e-3 target)
     - image tokens 1..1023 diverge cleanly at llm.4..llm.32 (mask genuinely active)
  4. Parity of frozen Ascend bf16 dense ridge & semantic probes evaluated on Pitzer fp16
     activations against saved sequence-mixing sm_v2_s0 test metrics.
  5. Measured V100-32GB throughput (img/s) and peak GPU memory for e002 walltime sizing.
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


def run_mock(out_path: Path) -> None:
    pos = torch.arange(2, 10)
    mask = build_self_only_mask(14, pos, torch.device("cpu"), torch.float16)
    assert mask.shape == (1, 1, 14, 14)
    # Token 0 of image (idx 2): attends to prefix 0,1 and self 2 only
    assert float(mask[0, 0, 2, 0]) == 0.0 and float(mask[0, 0, 2, 2]) == 0.0
    assert float(mask[0, 0, 2, 3]) < -1e4
    # Token 5 of image (idx 7): attends to prefix 0,1 and self 7, NOT image token 2..6
    assert float(mask[0, 0, 7, 1]) == 0.0 and float(mask[0, 0, 7, 7]) == 0.0
    assert float(mask[0, 0, 7, 2]) < -1e4 and float(mask[0, 0, 7, 6]) < -1e4
    # Suffix token (idx 10): causal to 0..10
    assert float(mask[0, 0, 10, 9]) == 0.0 and float(mask[0, 0, 10, 11]) < -1e4
    st = DenseStats(3 * 7 * 7, torch.device("cpu"))
    y = torch.randn(32, 3 * 7 * 7)
    st.update(y, y)
    sm = st.summary()
    assert abs(sm["r2"] - 1.0) < 1e-6 and abs(sm["r2_detail"] - 1.0) < 1e-6
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"mock": True, "pass": True, "mask_shape": list(mask.shape)}, indent=2))
    print(f"[MOCK OK] wrote {out_path}", flush=True)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--ref-csv", default="")
    ap.add_argument("--sites", default="vq.0,llm.0,llm.4,llm.8,llm.16,llm.32")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    out_path = Path(a.out)
    if a.mock:
        run_mock(out_path)
        return

    t0 = time.time()
    sites = [s.strip() for s in a.sites.split(",") if s.strip()]
    llm_sites = [s for s in sites if s.startswith("llm.")]
    make = load_adapter_fn(a.adapter)
    adapter = make(dtype=a.dtype, device=a.device)
    adapter.model.requires_grad_(False)
    dev = adapter.device
    dt = adapter.model.dtype

    n_codes = int(adapter.model.config.vq_config.num_embeddings)
    patch = geometry.nominal_patch_size(adapter, 224)["llm"]
    d_out = 3 * patch * patch

    pstate = torch.load(a.probes, map_location=dev, weights_only=False)
    ridge_W = {s: pstate["ridge"][s].to(dev).float() for s in sites if s in pstate.get("ridge", {})}
    ref = load_ref_metrics(Path(a.ref_csv), sites) if a.ref_csv else {s: {} for s in sites}

    data = Coco("test", a.split_seed, a.data_root, a.limit, masks=True)
    n_classes = len(data.names)

    taps = {s: adapter.tap(s) for s in sites}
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
        f"[sanity] dtype={dt} patch={patch} n_codes={n_codes} seq_len={seq_len} "
        f"codes_len={codes_c0.numel()} codes_range=[{int(codes_c0.min())},{int(codes_c0.max())}] "
        f"codes_match={codes_match} llm0_all_diff={llm0_all_diff:.2e}",
        flush=True,
    )
    print(f"[sanity] tok0_max_diff={tok0_max_diff}", flush=True)
    print(f"[sanity] tok_other_mean_diff={tok_other_mean_diff}", flush=True)

    # ---- Evaluate N test images in both causal and self-only modes ----
    st_causal = {s: DenseStats(d_out, dev) for s in ridge_W}
    st_self = {s: DenseStats(d_out, dev) for s in llm_sites if s in ridge_W}
    nan_causal = {s: 0 for s in sites}
    inf_causal = {s: 0 for s in sites}
    nan_self = {s: 0 for s in llm_sites}
    inf_self = {s: 0 for s in llm_sites}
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

        for s in sites:
            st_name = "vq" if s.startswith("vq.") else "llm"
            pos = enc.stages[st_name].pos.to(dev)
            hc = acts_c[s].flatten(0, -2)[pos]
            nan_causal[s] += int(torch.isnan(hc).sum())
            inf_causal[s] += int(torch.isinf(hc).sum())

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

            if s in st_self:
                hs = acts_s[s].flatten(0, -2)[pos]
                nan_self[s] += int(torch.isnan(hs).sum())
                inf_self[s] += int(torch.isinf(hs).sum())
                if valid.any():
                    pred_s = Ridge._bias(hs[valid], torch.float32) @ ridge_W[s]
                    st_self[s].update(pred_s, pix[valid])

        if (i + 1) % 10 == 0 or i + 1 == len(data):
            print(
                f"[eval] {i + 1}/{len(data)}  causal={((i + 1) / max(t_causal, 1e-6)):.2f} img/s  "
                f"self_only={((i + 1) / max(t_self, 1e-6)):.2f} img/s",
                flush=True,
            )

    causal_summary = {}
    parity_deltas = {}
    for s in sites:
        ds = st_causal[s].summary() if s in st_causal else {}
        f1 = macro_f1(sem_conf[s]) if sem is not None else float("nan")
        wm = (within_num[s] - within_maj[s]) / max(within_den[s], 1) if within_den[s] > 0 else float("nan")
        causal_summary[s] = {**ds, "macro_f1": f1, "within_margin": wm}
        if ref.get(s):
            parity_deltas[s] = {
                "r2_detail_fp16": ds.get("r2_detail"),
                "r2_detail_bf16_1k": ref[s].get("dense.r2_detail"),
                "r2_detail_diff": (ds["r2_detail"] - ref[s]["dense.r2_detail"])
                if ("r2_detail" in ds and "dense.r2_detail" in ref[s])
                else None,
                "r2_mean_fp16": ds.get("r2_mean"),
                "r2_mean_bf16_1k": ref[s].get("dense.r2_mean"),
                "r2_mean_diff": (ds["r2_mean"] - ref[s]["dense.r2_mean"])
                if ("r2_mean" in ds and "dense.r2_mean" in ref[s])
                else None,
                "within_margin_fp16": wm,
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
    checks = {
        "zero_nan_inf": (total_nans == 0 and total_infs == 0),
        "codes_exact_match": codes_match and int(codes_c0.numel()) == 1024 and int(codes_c0.min()) >= 0 and int(codes_c0.max()) < n_codes,
        "llm0_exact_match": llm0_all_diff == 0.0,
        "tok0_within_1e3": max_tok0 <= 1e-3,
        "mask_actually_active": llm8_other > 0.05,
    }
    res = {
        "model": adapter.name,
        "dtype": str(dt),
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

    print("\n== Chameleon-7B fp16 parity summary ==", flush=True)
    print(f"  site   | fp16 r2_det | bf16_1k r2_det | delta   | fp16 r2_mean | self->cprobe r2_det", flush=True)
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
        print(f"  {s:6s} |   {rd:8.4f}  |     {ref_s}     | {dif_s} |    {rm:8.4f}  |     {sd_s}", flush=True)
    print(f"checks={checks}  peak_gpu_gb={res['peak_gpu_gb']}  walltime_s={res['walltime_s']}", flush=True)
    print(f"wrote {out_path}", flush=True)

    # Hard failure only on structural / numerical corruption (NaN/Inf, broken mask, mismatched codes).
    hard_fail = not (checks["zero_nan_inf"] and checks["codes_exact_match"] and checks["llm0_exact_match"] and checks["mask_actually_active"])
    if hard_fail or math.isnan(causal_summary["llm.8"]["r2_detail"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
