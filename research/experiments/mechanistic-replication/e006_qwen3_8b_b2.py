"""e006 Track B2: Causal mechanism dissection of DeepStack recovery on Qwen3-VL-8B-Instruct (~987 exact-grid pairs).

Reuses saved Ascend `e002_base_s0/probes.pt` and `e002_means_s0/ds_means.pt`.
Stages:
  1. Collect paired train/val/test `patch_ds_all` activations across `llm.1, llm.2, llm.3, llm.5, llm.9, llm.18, llm.36`
     (streaming dense host/donor Ridge probes + computing exact train `llm0_mean` on the fly!).
  2. Run full ~987 exact-grid test-pair Track B2 causal interventions across 6 conditions:
     `none, patch_ds_all, patch_llm0_only, patch_ds_all_self_after_3, none_self_after_3, mean_llm0`
     across 14 sites (`pre.0, llm.0, 1, 2, 3, 4, 5, 9, 14, 18, 23, 27, 32, 36`).
  3. Unload Qwen3-VL-8B (frees all 32 GB VRAM) -> solve & evaluate fresh protocol-v2 L-BFGS host & donor
     semantic probes + weight-space cosine/Grassmann geometry against frozen baseline `e002_base_s0/probes.pt`.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen3_b2_lib as lib  # noqa: E402


def run_mock(out_dir: Path) -> None:
    pos = torch.arange(3, 11)
    sm = lib.build_self_only_mask(15, 3, 11, torch.device("cpu"), torch.float16)
    assert float(sm[0, 0, 5, 2]) == 0.0 and float(sm[0, 0, 5, 5]) == 0.0 and float(sm[0, 0, 5, 4]) < -1e4
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "summary.json"
    p.write_text(json.dumps({"mock": True, "pass": True, "model": "qwen3vl_8b"}, indent=2))
    print(f"[MOCK OK] wrote {p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--means", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    if a.mock:
        run_mock(out_dir)
        return

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_mod = lib.load_module(a.adapter.split(":")[0], "_qwen3vl_adapter")
    make_fn = getattr(adapter_mod, a.adapter.split(":")[1] if ":" in a.adapter else "make")
    adapter = make_fn(
        model_id="Qwen/Qwen3-VL-8B-Instruct",
        dtype=a.dtype,
        device=a.device,
        mean_path=a.means,
    )
    lib.fix_inplace_deepstack(adapter)
    dev = adapter.device

    print("=== STAGE 1: Collect paired train/val/test patch_ds_all activations + llm0_mean ===", flush=True)
    probe_sites = ("llm.1", "llm.2", "llm.3", "llm.5", "llm.9", "llm.18", "llm.36")
    bundle = lib.collect_patch_ds_all_splits(
        adapter,
        probe_sites=probe_sites,
        split_seed=a.split_seed,
        data_root=a.data_root,
        limit=a.limit,
        compute_llm0_mean=True,
    )
    llm0_mean = bundle["llm0_mean"]
    torch.save({"llm.0": llm0_mean}, out_dir / "llm0_mean_8b.pt")

    print("\n=== STAGE 2: Full ~987-pair Track B2 causal interventions (6 conditions, 14 sites) ===", flush=True)
    conditions = (
        "none",
        "patch_ds_all",
        "patch_llm0_only",
        "patch_ds_all_self_after_3",
        "none_self_after_3",
        "mean_llm0",
    )
    sites = (
        "pre.0",
        "llm.0",
        "llm.1",
        "llm.2",
        "llm.3",
        "llm.4",
        "llm.5",
        "llm.9",
        "llm.14",
        "llm.18",
        "llm.23",
        "llm.27",
        "llm.32",
        "llm.36",
    )
    inter_summary = lib.run_interventions_test(
        adapter,
        probes_path=Path(a.probes),
        out_dir=out_dir / "interventions",
        conditions=conditions,
        sites=sites,
        llm0_mean=llm0_mean,
        split="test",
        split_seed=a.split_seed,
        limit=a.limit,
        data_root=a.data_root,
    )

    print("\n=== STAGE 3: Unload 8B VLM -> solve retrained Host-vs-Donor L-BFGS probes ===", flush=True)
    del adapter
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    retrain_summary = lib.solve_retrained_host_donor_probes(
        bundle,
        base_probes_path=Path(a.probes),
        out_json_path=out_dir / "retrained_host_donor.json",
        dev=dev,
    )

    top_summary = {
        "model": "qwen3vl_8b",
        "dtype": a.dtype,
        "split_seed": a.split_seed,
        "limit": a.limit,
        "llm0_mean_norm": float(llm0_mean.norm()),
        "interventions": inter_summary,
        "retrained_sites": list(probe_sites),
        "retrained_solve_walltime_s": retrain_summary["solve_walltime_s"],
        "walltime_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(top_summary, indent=2))
    print(f"\n== e006_qwen3_8b_b2 finished in {top_summary['walltime_s']} s ==", flush=True)


if __name__ == "__main__":
    main()
