"""e001 Track B parity smoke: Qwen3-VL-2B & Qwen3-VL-8B fp16 on Pitzer V100-32GB.

Validates both checkpoints in one fast gpudebug-exp job (~15 min total):
  1. Qwen/Qwen3-VL-2B-Instruct (saved Ascend bf16 ii_v2_s0/probes.pt):
     - Zero NaN/Inf in fp16 on V100-32GB; DeepStack visual-only vs full forward parity.
     - 50-test-image resample_patch across none,patch_ds0,patch_ds1,patch_ds2,patch_ds_all,zero_ds_all
       and parity of `none` against saved Ascend bf16 ii_v2_s0 test metrics.
     - Track B2 hook invariants on pair 0: patch_llm0_only (llm.0 -> donor, ds.0..2 -> host)
       and self_only_after_3 (llm.0..3 exact match, tok0 <= 2e-3, tok1..N diverge).
  2. Qwen/Qwen3-VL-8B-Instruct (saved Ascend bf16 e002_base_s0/probes.pt + e002_means_s0/ds_means.pt):
     - Zero NaN/Inf in fp16 on V100-32GB.
     - 50-test-image resample_patch across none,patch_ds0,patch_ds_all,mean_ds_all and parity
       against saved Ascend bf16 e002_base_s0 and e004_resample_s0.
     - Track B2 hook invariants on pair 0.
"""

import argparse
from contextlib import ExitStack, contextmanager
import csv
import gc
import importlib.util
import json
import time
from pathlib import Path

import torch

from vlviz.data.coco import Coco
from vlviz.hooks import capture, patch


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_self_only_mask(seq_len: int, pos: torch.Tensor, device, dtype) -> torch.Tensor:
    """4D additive mask [1, 1, S, S]: prefix causal, image token -> prefix + self only, suffix causal."""
    p_start = int(pos[0])
    p_end = int(pos[-1]) + 1
    if int(pos.numel()) != p_end - p_start or not torch.equal(pos.cpu(), torch.arange(p_start, p_end)):
        raise ValueError(f"non-contiguous visual token positions: len={pos.numel()} span=[{p_start},{p_end})")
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
def patch_llm0_only_ctx(adapter, pos: torch.Tensor, donor_llm0: torch.Tensor):
    """Replace visual positions of llm.0 (input to llm_layers[0]) with donor_llm0; keep ds.0..2 host."""

    def pre_hook(module, args):
        h = args[0].clone()
        h[0, pos] = donor_llm0.to(device=h.device, dtype=h.dtype)
        return (h, *args[1:])

    handle = adapter.llm_layers[0].register_forward_pre_hook(pre_hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def self_only_after_ctx(adapter, start_layer: int, self_mask: torch.Tensor):
    """Mask cross-token image-to-image attention for llm_layers[start_layer:]."""

    def pre_hook(module, args, kwargs):
        nk = dict(kwargs)
        nk["attention_mask"] = self_mask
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


def read_vlviz_ref(csv_path: Path) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    if not csv_path.is_file():
        return out
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row["split"] == "test" and row["view"] == "none" and row["token_idx"] == "-1":
                out[(row["site"], row["readout"], row["metric"])] = float(row["value"])
    return out


def read_resample_csv(csv_path: Path) -> dict[tuple[str, str, str, str, str], float]:
    out: dict[tuple[str, str, str, str, str], float] = {}
    if not csv_path.is_file():
        return out
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            out[(row["condition"], row["site"], row["role"], row["readout"], row["metric"])] = float(row["value"])
    return out


@torch.no_grad()
def verify_b2_hooks(adapter, rp_mod, data_fast) -> dict:
    """Verify patch_llm0_only and self_only_after_3 invariants on the first matched-grid test pair."""
    dev = adapter.device
    dt = adapter.model.dtype
    grids: dict[tuple[int, ...], int] = {}
    host_i = donor_j = None
    for i in range(len(data_fast)):
        enc = adapter.encode(data_fast[i].image)
        g = tuple(int(x) for x in enc.inputs["image_grid_thw"][0].tolist())
        if g in grids:
            host_i, donor_j = grids[g], i
            break
        grids[g] = i
    if host_i is None:
        raise RuntimeError("no matched-grid pair found for Track B2 hook check")

    enc_h = adapter.encode(data_fast[host_i].image)
    enc_d = adapter.encode(data_fast[donor_j].image)
    pos = enc_h.stages["llm"].pos.to(dev)
    ds_pos = enc_h.stages["ds"].pos.to(dev)
    n_llm = len(adapter.llm_layers)
    mid_s = f"llm.{n_llm // 2}"
    fin_s = f"llm.{n_llm}"
    check_sites = ["ds.0", "ds.1", "ds.2", "llm.0", "llm.1", "llm.3", "llm.4", mid_s, fin_s]
    taps = {s: adapter.tap(s) for s in check_sites}
    vis_taps = {"llm0_vis": (adapter.visual.merger, "out"), **{f"ds.{k}": adapter.tap(f"ds.{k}") for k in range(3)}}

    # 1. Host baseline & donor visual-only extraction
    with capture(taps) as h_base:
        adapter.forward(enc_h)
    with capture(taps) as d_full:
        adapter.forward(enc_d)
    with capture(vis_taps) as d_vis:
        rp_mod._forward_visual_only(adapter, enc_d)

    donor_llm0_vis = d_vis["llm0_vis"].flatten(0, -2)[ds_pos]
    donor_llm0_full = d_full["llm.0"].flatten(0, -2)[pos]
    merger_vs_llm0_diff = float((donor_llm0_vis.float() - donor_llm0_full.float()).abs().max())
    donor_ds = [d_vis[f"ds.{k}"].detach() for k in range(3)]

    nan_count = sum(int(torch.isnan(v).sum()) + int(torch.isinf(v).sum()) for v in h_base.values())

    # 2. Verify patch_llm0_only: llm.0 == donor, ds.0..2 == host
    with patch_llm0_only_ctx(adapter, pos, donor_llm0_vis), capture(taps) as h_rev:
        adapter.forward(enc_h)
    rev_llm0_vs_donor = float((h_rev["llm.0"].flatten(0, -2)[pos].float() - donor_llm0_full.float()).abs().max())
    rev_ds_vs_host = max(
        float((h_rev[f"ds.{k}"].float() - h_base[f"ds.{k}"].float()).abs().max()) for k in range(3)
    )
    rev_fin_shift = float((h_rev[fin_s].flatten(0, -2)[pos].float() - h_base[fin_s].flatten(0, -2)[pos].float()).abs().mean())

    # 3. Verify patch_ds_all + self_only_after_3
    seq_len = int(enc_h.inputs["input_ids"].shape[1])
    self_mask = build_self_only_mask(seq_len, pos, dev, dt)
    with rp_mod._patch_ds_context(adapter, "patch_ds_all", donor_ds), capture(taps) as h_pall:
        adapter.forward(enc_h)
    with (
        rp_mod._patch_ds_context(adapter, "patch_ds_all", donor_ds),
        self_only_after_ctx(adapter, 3, self_mask),
        capture(taps) as h_sa3,
    ):
        adapter.forward(enc_h)

    sa3_pre3_diff = max(
        float((h_sa3[s].flatten(0, -2)[pos].float() - h_pall[s].flatten(0, -2)[pos].float()).abs().max())
        for s in ("llm.0", "llm.1", "llm.3")
    )
    sa3_tok0_diff = {
        s: float((h_sa3[s].flatten(0, -2)[pos[0]].float() - h_pall[s].flatten(0, -2)[pos[0]].float()).abs().max())
        for s in ("llm.4", mid_s, fin_s)
    }
    sa3_other_mean_diff = {
        s: float((h_sa3[s].flatten(0, -2)[pos[1:]].float() - h_pall[s].flatten(0, -2)[pos[1:]].float()).abs().mean())
        for s in ("llm.4", mid_s, fin_s)
    }
    nan_count += sum(int(torch.isnan(v).sum()) + int(torch.isinf(v).sum()) for v in h_sa3.values())

    return {
        "pair": [host_i, donor_j],
        "seq_len": seq_len,
        "n_vis_tokens": int(pos.numel()),
        "nan_inf_count": nan_count,
        "merger_vs_llm0_max_diff": merger_vs_llm0_diff,
        "patch_llm0_only_vs_donor_max_diff": rev_llm0_vs_donor,
        "patch_llm0_only_ds_vs_host_max_diff": rev_ds_vs_host,
        "patch_llm0_only_final_mean_shift": rev_fin_shift,
        "self_only_after_3_pre3_max_diff": sa3_pre3_diff,
        "self_only_after_3_tok0_max_diff": sa3_tok0_diff,
        "self_only_after_3_other_mean_diff": sa3_other_mean_diff,
        "hooks_pass": (
            nan_count == 0
            and merger_vs_llm0_diff <= 1e-4
            and rev_llm0_vs_donor <= 1e-4
            and rev_ds_vs_host == 0.0
            and rev_fin_shift > 0.05
            and sa3_pre3_diff == 0.0
            and sa3_other_mean_diff[mid_s] > 0.05
        ),
    }


def run_mock(out_dir: Path) -> None:
    pos = torch.arange(3, 9)
    mask = build_self_only_mask(12, pos, torch.device("cpu"), torch.float16)
    assert mask.shape == (1, 1, 12, 12)
    assert float(mask[0, 0, 3, 2]) == 0.0 and float(mask[0, 0, 3, 3]) == 0.0 and float(mask[0, 0, 3, 4]) < -1e4
    assert float(mask[0, 0, 7, 2]) == 0.0 and float(mask[0, 0, 7, 7]) == 0.0 and float(mask[0, 0, 7, 4]) < -1e4
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "summary.json"
    p.write_text(json.dumps({"mock": True, "pass": True}, indent=2))
    print(f"[MOCK OK] wrote {p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--resample-mod", required=True)
    ap.add_argument("--probes-2b", required=True)
    ap.add_argument("--ref-csv-2b", default="")
    ap.add_argument("--probes-8b", required=True)
    ap.add_argument("--means-8b", required=True)
    ap.add_argument("--ref-csv-8b", default="")
    ap.add_argument("--ref-resample-8b", default="")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-8b", action="store_true")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    if a.mock:
        run_mock(out_dir)
        return

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_mod = load_module(a.adapter.split(":")[0], "_qwen3vl_adapter")
    make_fn = getattr(adapter_mod, a.adapter.split(":")[1] if ":" in a.adapter else "make")
    rp_mod = load_module(a.resample_mod, "_resample_patch")

    data_fast = Coco("test", a.split_seed, a.data_root, a.limit, masks=False)
    data_full = Coco("test", a.split_seed, a.data_root, a.limit, masks=True)

    results: dict = {"dtype": a.dtype, "split_seed": a.split_seed, "limit": a.limit}

    # ==================== PART 1: Qwen3-VL-2B-Instruct ====================
    print("=== PART 1: Qwen3-VL-2B-Instruct fp16 parity + resample smoke ===", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    adapter_2b = make_fn(
        model_id="Qwen/Qwen3-VL-2B-Instruct",
        dtype=a.dtype,
        device=a.device,
    )
    hooks_2b = verify_b2_hooks(adapter_2b, rp_mod, data_fast)
    print(f"[2B hooks] {json.dumps(hooks_2b)}", flush=True)

    sites_2b = ("pre.0", "pre.1", "pre.2", "llm.0", "llm.4", "llm.7", "llm.11", "llm.14", "llm.18", "llm.21", "llm.25", "llm.28")
    conds_2b = ("none", "patch_ds0", "patch_ds1", "patch_ds2", "patch_ds_all", "zero_ds_all")
    sum_2b = rp_mod.resample_patch(
        adapter_2b,
        probes_path=a.probes_2b,
        out_dir=out_dir / "qwen3vl_2b",
        split="test",
        split_seed=a.split_seed,
        limit=a.limit,
        data_root=a.data_root,
        conditions=conds_2b,
        sites=sites_2b,
        dataset=data_full,
        dataset_fast=data_fast,
    )
    m2b = read_resample_csv(out_dir / "qwen3vl_2b" / "metrics.csv")
    ref2b = read_vlviz_ref(Path(a.ref_csv_2b)) if a.ref_csv_2b else {}
    parity_2b = {}
    for s in ("pre.0", "pre.1", "pre.2", "llm.0", "llm.4", "llm.28"):
        fp_d = m2b.get(("none", s, "host", "dense", "r2_detail"))
        bf_d = ref2b.get((s, "dense", "r2_detail"))
        parity_2b[s] = {
            "r2_detail_fp16": fp_d,
            "r2_detail_bf16_1k": bf_d,
            "r2_detail_diff": (fp_d - bf_d) if (fp_d is not None and bf_d is not None) else None,
            "r2_mean_fp16": m2b.get(("none", s, "host", "dense", "r2_mean")),
            "r2_mean_bf16_1k": ref2b.get((s, "dense", "r2_mean")),
        }
    preview_2b = {
        "patch_ds0_pre1_host_r2_detail": m2b.get(("patch_ds0", "pre.1", "host", "dense", "r2_detail")),
        "patch_ds0_pre1_donor_r2_detail": m2b.get(("patch_ds0", "pre.1", "donor", "dense", "r2_detail")),
        "patch_ds0_pre1_p_choose_donor": m2b.get(("patch_ds0", "pre.1", "conflict", "semantic", "p_choose_donor")),
        "patch_ds_all_llm4_p_choose_donor": m2b.get(("patch_ds_all", "llm.4", "conflict", "semantic", "p_choose_donor")),
        "patch_ds_all_llm28_p_choose_donor": m2b.get(("patch_ds_all", "llm.28", "conflict", "semantic", "p_choose_donor")),
    }
    nan_2b = sum(1 for v in m2b.values() if v != v)
    results["qwen3vl_2b"] = {
        "hooks": hooks_2b,
        "resample_summary": sum_2b,
        "parity_vs_ascend_bf16_1k": parity_2b,
        "preview": preview_2b,
        "csv_nan_count": nan_2b,
    }
    print(f"[2B parity] {json.dumps(parity_2b)}", flush=True)
    print(f"[2B preview] {json.dumps(preview_2b)}", flush=True)

    del adapter_2b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # ==================== PART 2: Qwen3-VL-8B-Instruct ====================
    if not a.skip_8b:
        print("\n=== PART 2: Qwen3-VL-8B-Instruct fp16 parity + resample smoke ===", flush=True)
        adapter_8b = make_fn(
            model_id="Qwen/Qwen3-VL-8B-Instruct",
            dtype=a.dtype,
            device=a.device,
            mean_path=a.means_8b,
        )
        hooks_8b = verify_b2_hooks(adapter_8b, rp_mod, data_fast)
        print(f"[8B hooks] {json.dumps(hooks_8b)}", flush=True)

        sites_8b = ("pre.0", "llm.0", "llm.1", "llm.3", "llm.9", "llm.18", "llm.32", "llm.36")
        conds_8b = ("none", "patch_ds0", "patch_ds_all", "mean_ds_all")
        sum_8b = rp_mod.resample_patch(
            adapter_8b,
            probes_path=a.probes_8b,
            out_dir=out_dir / "qwen3vl_8b",
            split="test",
            split_seed=a.split_seed,
            limit=a.limit,
            data_root=a.data_root,
            conditions=conds_8b,
            sites=sites_8b,
            dataset=data_full,
            dataset_fast=data_fast,
        )
        m8b = read_resample_csv(out_dir / "qwen3vl_8b" / "metrics.csv")
        ref8b = read_vlviz_ref(Path(a.ref_csv_8b)) if a.ref_csv_8b else {}
        ref8b_rp = read_resample_csv(Path(a.ref_resample_8b)) if a.ref_resample_8b else {}
        parity_8b = {}
        for s in ("pre.0", "llm.0", "llm.1", "llm.3", "llm.36"):
            fp_d = m8b.get(("none", s, "host", "dense", "r2_detail"))
            bf_d = ref8b.get((s, "dense", "r2_detail"))
            parity_8b[s] = {
                "r2_detail_fp16": fp_d,
                "r2_detail_bf16_1k": bf_d,
                "r2_detail_diff": (fp_d - bf_d) if (fp_d is not None and bf_d is not None) else None,
            }
        preview_8b = {
            "patch_ds0_llm1_donor_r2_detail": m8b.get(("patch_ds0", "llm.1", "donor", "dense", "r2_detail")),
            "patch_ds0_llm1_donor_r2_detail_bf16_987": ref8b_rp.get(("patch_ds0", "llm.1", "donor", "dense", "r2_detail")),
            "patch_ds_all_llm3_p_choose_donor": m8b.get(("patch_ds_all", "llm.3", "conflict", "semantic", "p_choose_donor")),
            "patch_ds_all_llm3_p_choose_donor_bf16_987": ref8b_rp.get(("patch_ds_all", "llm.3", "conflict", "semantic", "p_choose_donor")),
            "patch_ds_all_llm36_p_choose_donor": m8b.get(("patch_ds_all", "llm.36", "conflict", "semantic", "p_choose_donor")),
            "patch_ds_all_llm36_p_choose_donor_bf16_987": ref8b_rp.get(("patch_ds_all", "llm.36", "conflict", "semantic", "p_choose_donor")),
            "mean_ds_all_llm1_host_r2_detail": m8b.get(("mean_ds_all", "llm.1", "host", "dense", "r2_detail")),
        }
        nan_8b = sum(1 for v in m8b.values() if v != v)
        results["qwen3vl_8b"] = {
            "hooks": hooks_8b,
            "resample_summary": sum_8b,
            "parity_vs_ascend_bf16_1k": parity_8b,
            "preview": preview_8b,
            "csv_nan_count": nan_8b,
        }
        print(f"[8B parity] {json.dumps(parity_8b)}", flush=True)
        print(f"[8B preview] {json.dumps(preview_8b)}", flush=True)

    results["walltime_s"] = round(time.time() - t0, 1)
    all_pass = bool(results["qwen3vl_2b"]["hooks"]["hooks_pass"] and results["qwen3vl_2b"]["csv_nan_count"] == 0)
    if "qwen3vl_8b" in results:
        all_pass = all_pass and bool(results["qwen3vl_8b"]["hooks"]["hooks_pass"] and results["qwen3vl_8b"]["csv_nan_count"] == 0)
    results["all_hard_checks_pass"] = all_pass

    out_json = out_dir / "summary.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_json}  all_hard_checks_pass={all_pass}  walltime_s={results['walltime_s']}", flush=True)
    if not all_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
