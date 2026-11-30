"""e001 gate: verify router decisions on 50 COCO val2017 test images and log stats."""

import argparse
import json
import statistics
import time
from pathlib import Path

from vlviz.data.coco import Coco


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    import importlib.util

    spec = importlib.util.spec_from_file_location("adapter", args.adapter_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    t0 = time.time()
    adapter = mod.make(mode="router")
    print(f"[e001_check] loaded {adapter.name} in {time.time() - t0:.1f}s, sites={len(adapter.sites)}, lens_sites={len(adapter.lens_sites)}", flush=True)

    # Also test router on the two synthetic check.py images so we know their exact routing behavior.
    from vlviz.check import _image

    synth = {}
    for w, h in ((640, 480), (375, 500)):
        r = adapter.route_image(_image(w, h, w))
        synth[f"{w}x{h}"] = r
        print(f"[e001_check] synthetic {w}x{h}: n_tiles={r['n_tiles']} flags={r['compress_flags']} p64={[round(p[0], 3) for p in r['gate_probs']]}", flush=True)

    ds = Coco("test", split_seed=0, root=args.data_root, limit=args.limit, masks=False)
    records = []
    t1 = time.time()
    for i in range(len(ds)):
        s = ds[i]
        r = adapter.route_image(s.image)
        r["image_id"] = int(s.image_id)
        records.append(r)
    dt = time.time() - t1

    total_tiles = sum(r["n_tiles"] for r in records)
    comp_tiles = sum(sum(r["compress_flags"]) for r in records)
    crop_total = sum(r["n_tiles"] - (1 if r["has_thumbnail"] else 0) for r in records)
    crop_comp = sum(sum(r["compress_flags"][:-1] if r["has_thumbnail"] else r["compress_flags"]) for r in records)
    thumb_total = sum(1 for r in records if r["has_thumbnail"])
    thumb_comp = sum(int(r["compress_flags"][-1]) for r in records if r["has_thumbnail"])
    all_p64 = [p[0] for r in records for p in r["gate_probs"]]

    summary = {
        "n_images": len(records),
        "elapsed_s": round(dt, 2),
        "img_per_s": round(len(records) / max(dt, 1e-6), 2),
        "total_tiles": total_tiles,
        "compressed_tiles": comp_tiles,
        "compress_frac": round(comp_tiles / max(total_tiles, 1), 4),
        "crop_compress_frac": round(crop_comp / max(crop_total, 1), 4),
        "thumb_compress_frac": round(thumb_comp / max(thumb_total, 1), 4),
        "p64_min": round(min(all_p64), 4),
        "p64_median": round(statistics.median(all_p64), 4),
        "p64_mean": round(statistics.mean(all_p64), 4),
        "p64_max": round(max(all_p64), 4),
        "synthetic": synth,
        "sample_records": records[:5],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[e001_check] COCO test ({len(records)} imgs, {total_tiles} tiles): compress={comp_tiles}/{total_tiles} ({summary['compress_frac']:.1%}), crop={summary['crop_compress_frac']:.1%}, thumb={summary['thumb_compress_frac']:.1%}, p64=[{summary['p64_min']:.3f}, med={summary['p64_median']:.3f}, {summary['p64_max']:.3f}] in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
