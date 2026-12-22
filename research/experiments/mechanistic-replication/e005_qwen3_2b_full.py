"""e005 Track B1 + B2 on Qwen3-VL-2B-Instruct (3k/1k/1k, split_seed=0, ~987 exact-grid test pairs).

Stages:
  1. Augment saved Ascend `ii_v2_s0/probes.pt` with protocol-v2 baseline probes for `llm.1, llm.2, llm.3`
     + compute `ds_means_2b.pt` and `llm0_mean_2b.pt` on COCO val2017 train split (3k images).
  2. Run full ~987 exact-grid test-pair interventions across 11 conditions:
     - Track B1 (7): `none, patch_ds0, patch_ds1, patch_ds2, patch_ds_all, mean_ds_all, zero_ds_all`
     - Track B2 (4): `patch_llm0_only, patch_ds_all_self_after_3, none_self_after_3, mean_llm0`
     across all 15 sites (`pre.0..2, llm.0, 1, 2, 3, 4, 7, 11, 14, 18, 21, 25, 28`).
  3. Collect paired train/val/test `patch_ds_all` activations across `llm.1, llm.2, llm.3, llm.4, llm.7, llm.14, llm.28`,
     unload model, and solve fresh protocol-v2 L-BFGS host-vs-donor semantic + dense probes and weight geometry.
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
    donor_of, paired, singletons, nb = lib.pair_exact_grid([(1, 4, 4), (1, 4, 4), (1, 6, 4), (1, 4, 4)])
    assert paired == [0, 1, 3] and singletons == [2] and nb == 1
    Wa = torch.randn(32, 8)
    Wb = Wa + 0.1 * torch.randn(32, 8)
    gm = lib._subspace_metrics(Wa, Wb)
    assert gm["mean_class_cos"] > 0.9
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "summary.json"
    p.write_text(json.dumps({"mock": True, "pass": True, "model": "qwen3vl_2b"}, indent=2))
    print(f"[MOCK OK] wrote {p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base-probes", required=True)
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
    adapter = make_fn(model_id="Qwen/Qwen3-VL-2B-Instruct", dtype=a.dtype, device=a.device)
    lib.fix_inplace_deepstack(adapter)
    dev = adapter.device

    probes_ext_path = out_dir / "probes_2b_ext.pt"
    ds_means_path = out_dir / "ds_means_2b.pt"
    llm0_mean_path = out_dir / "llm0_mean_2b.pt"

    print("=== STAGE 1: Augment 2B baseline probes (llm.1, llm.2, llm.3) + ds_means + llm0_mean ===", flush=True)
    aug_summary = lib.augment_probes_and_means(
        adapter,
        base_probes_path=Path(a.base_probes),
        extra_sites=("llm.1", "llm.2", "llm.3"),
        out_probes_path=probes_ext_path,
        out_means_path=ds_means_path,
        out_llm0_mean_path=llm0_mean_path,
        split_seed=a.split_seed,
        data_root=a.data_root,
        limit=a.limit,
    )
    ds_means_obj = torch.load(ds_means_path, map_location="cpu", weights_only=True)
    lib.register_ds_means(adapter, [ds_means_obj[f"ds.{k}"] for k in range(3)])
    llm0_mean = torch.load(llm0_mean_path, map_location="cpu", weights_only=True)["llm.0"]

    print("\n=== STAGE 2: Full ~987-pair Track B1 + B2 test interventions (11 conditions, 15 sites) ===", flush=True)
    conditions = (
        "none",
        "patch_ds0",
        "patch_ds1",
        "patch_ds2",
        "patch_ds_all",
        "mean_ds_all",
        "zero_ds_all",
        "patch_llm0_only",
        "patch_ds_all_self_after_3",
        "none_self_after_3",
        "mean_llm0",
    )
    sites = (
        "pre.0",
        "pre.1",
        "pre.2",
        "llm.0",
        "llm.1",
        "llm.2",
        "llm.3",
        "llm.4",
        "llm.7",
        "llm.11",
        "llm.14",
        "llm.18",
        "llm.21",
        "llm.25",
        "llm.28",
    )
    inter_summary = lib.run_interventions_test(
        adapter,
        probes_path=probes_ext_path,
        out_dir=out_dir / "interventions",
        conditions=conditions,
        sites=sites,
        llm0_mean=llm0_mean,
        split="test",
        split_seed=a.split_seed,
        limit=a.limit,
        data_root=a.data_root,
    )

    print("\n=== STAGE 3: Retrained Host-vs-Donor probes on patch_ds_all (train/val/test) ===", flush=True)
    probe_sites = ("llm.1", "llm.2", "llm.3", "llm.4", "llm.7", "llm.14", "llm.28")
    bundle = lib.collect_patch_ds_all_splits(
        adapter,
        probe_sites=probe_sites,
        split_seed=a.split_seed,
        data_root=a.data_root,
        limit=a.limit,
        compute_llm0_mean=False,
    )

    # Free VLM VRAM before L-BFGS solves
    del adapter
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    retrain_summary = lib.solve_retrained_host_donor_probes(
        bundle,
        base_probes_path=probes_ext_path,
        out_json_path=out_dir / "retrained_host_donor.json",
        dev=dev,
    )

    top_summary = {
        "model": "qwen3vl_2b",
        "dtype": a.dtype,
        "split_seed": a.split_seed,
        "limit": a.limit,
        "augment": aug_summary,
        "interventions": inter_summary,
        "retrained_sites": list(probe_sites),
        "retrained_solve_walltime_s": retrain_summary["solve_walltime_s"],
        "walltime_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(top_summary, indent=2))
    print(f"\n== e005_qwen3_2b_full finished in {top_summary['walltime_s']} s ==", flush=True)


if __name__ == "__main__":
    main()
