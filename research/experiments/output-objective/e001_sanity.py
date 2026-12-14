"""e001 sanity: exact weight diff, vlviz check, and 4-image COCO val captioning for
Qwen3-VL-8B-Instruct vs HiDream-O1-Image-8B (native head and Qwen unembed)."""

import gc
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from vlviz.check import check
from vlviz.data.coco import Coco

QWEN_ID = "Qwen/Qwen3-VL-8B-Instruct"
HIDREAM_ID = "HiDream-ai/HiDream-O1-Image"


def load_adapter_mod(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem + "_" + path.parent.name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def group_of(key: str) -> str:
    if key.startswith("model.visual.patch_embed"):
        return "visual.patch_embed"
    if key.startswith("model.visual.pos_embed"):
        return "visual.pos_embed"
    if key.startswith("model.visual.blocks."):
        return "visual.blocks"
    if key.startswith("model.visual.merger"):
        return "visual.merger"
    if key.startswith("model.visual.deepstack_merger_list."):
        idx = key.split(".")[3]
        return f"visual.deepstack_merger.{idx}"
    if key.startswith("model.language_model.embed_tokens"):
        return "llm.embed_tokens"
    if key.startswith("model.language_model.layers."):
        return "llm.layers"
    if key.startswith("model.language_model.norm"):
        return "llm.norm"
    if key.startswith("lm_head"):
        return "lm_head"
    return "other"


def layer_bucket(key: str) -> str | None:
    parts = key.split(".")
    if key.startswith("model.visual.blocks."):
        return f"vit.{parts[3]}"
    if key.startswith("model.language_model.layers."):
        return f"llm.{parts[3]}"
    return None


def compute_weight_diff(qwen_id: str = QWEN_ID, hidream_id: str = HIDREAM_ID) -> dict:
    offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    q_idx = json.loads(Path(hf_hub_download(qwen_id, "model.safetensors.index.json", local_files_only=offline)).read_text())["weight_map"]
    h_idx = json.loads(Path(hf_hub_download(hidream_id, "model.safetensors.index.json", local_files_only=offline)).read_text())["weight_map"]

    shared = sorted(set(q_idx) & set(h_idx))
    q_only = sorted(set(q_idx) - set(h_idx))
    h_only = sorted(set(h_idx) - set(q_idx))

    q_shards = {s: hf_hub_download(qwen_id, s, local_files_only=offline) for s in set(q_idx.values())}
    h_shards = {s: hf_hub_download(hidream_id, s, local_files_only=offline) for s in set(h_idx.values())}

    q_handles = {s: safe_open(p, framework="pt", device="cpu") for s, p in q_shards.items()}
    h_handles = {s: safe_open(p, framework="pt", device="cpu") for s, p in h_shards.items()}

    def new_stat():
        return {"n_tensors": 0, "n_params": 0, "q_sq": 0.0, "h_sq": 0.0, "diff_sq": 0.0, "max_abs": 0.0, "exact_zero": 0}

    groups = defaultdict(new_stat)
    per_layer = defaultdict(new_stat)
    per_key_special = {}

    for k in shared:
        qt = q_handles[q_idx[k]].get_tensor(k).float()
        ht = h_handles[h_idx[k]].get_tensor(k).float()
        diff = (ht - qt).abs()
        n = qt.numel()
        q_sq = float((qt * qt).sum())
        h_sq = float((ht * ht).sum())
        d_sq = float((diff * diff).sum())
        mx = float(diff.max())
        ez = int((diff == 0).sum())

        for bucket_dict, bname in [(groups, group_of(k)), (per_layer, layer_bucket(k))]:
            if bname is None:
                continue
            st = bucket_dict[bname]
            st["n_tensors"] += 1
            st["n_params"] += n
            st["q_sq"] += q_sq
            st["h_sq"] += h_sq
            st["diff_sq"] += d_sq
            st["max_abs"] = max(st["max_abs"], mx)
            st["exact_zero"] += ez

        if k in ("lm_head.weight", "model.language_model.norm.weight", "model.language_model.embed_tokens.weight"):
            per_key_special[k] = {
                "shape": list(qt.shape),
                "l2_qwen": round(q_sq**0.5, 6),
                "l2_hidream": round(h_sq**0.5, 6),
                "l2_diff": round(d_sq**0.5, 6),
                "rel_l2_diff": round((d_sq / max(q_sq, 1e-30)) ** 0.5, 6),
                "max_abs_diff": round(mx, 6),
                "exact_zero_frac": round(ez / n, 6),
            }

    extra_hidream = {}
    for k in h_only:
        ht = h_handles[h_idx[k]].get_tensor(k).float()
        extra_hidream[k] = {"shape": list(ht.shape), "l2": round(float(ht.norm()), 6)}

    def finalize(d):
        out = {}
        for name, st in sorted(d.items()):
            out[name] = {
                "n_tensors": st["n_tensors"],
                "n_params": st["n_params"],
                "l2_qwen": round(st["q_sq"] ** 0.5, 4),
                "l2_hidream": round(st["h_sq"] ** 0.5, 4),
                "l2_diff": round(st["diff_sq"] ** 0.5, 4),
                "rel_l2_diff": round((st["diff_sq"] / max(st["q_sq"], 1e-30)) ** 0.5, 6),
                "max_abs_diff": round(st["max_abs"], 6),
                "exact_zero_frac": round(st["exact_zero"] / max(st["n_params"], 1), 6),
            }
        return out

    return {
        "n_shared": len(shared),
        "qwen_only": q_only,
        "hidream_only": extra_hidream,
        "groups": finalize(groups),
        "per_layer": finalize(per_layer),
        "special_keys": per_key_special,
    }


@torch.no_grad()
def caption_samples(adapter, samples) -> list[dict]:
    out = []
    for s in samples:
        enc = adapter.encode(s.image)
        gen = adapter.model.generate(**enc.inputs, max_new_tokens=64, do_sample=False)
        prompt_len = enc.inputs["input_ids"].shape[1]
        text = adapter.processor.tokenizer.decode(gen[0, prompt_len:], skip_special_tokens=True).strip()
        out.append({
            "image_id": int(s.image_id),
            "size": list(s.image.size),
            "n_vit_tokens": int(len(enc.stages["vit"].pos)),
            "n_llm_tokens": int(len(enc.stages["llm"].pos)),
            "caption": text,
        })
    return out


def main():
    repo = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print("=== 1. Weight diff: Qwen3-VL-8B-Instruct vs HiDream-O1-Image ===", flush=True)
    t0 = time.time()
    wdiff = compute_weight_diff()
    print(f"Weight diff computed in {time.time() - t0:.1f}s (shared={wdiff['n_shared']}, hidream_only={len(wdiff['hidream_only'])})", flush=True)
    for g, st in wdiff["groups"].items():
        print(f"  {g:28s}  params={st['n_params']:10d}  rel_l2={st['rel_l2_diff']:.6f}  max={st['max_abs_diff']:.5f}  zero={st['exact_zero_frac']:.4f}", flush=True)

    val_data = Coco("val", seed=0, limit=4, masks=False)
    samples = [val_data[i] for i in range(4)]

    q_mod = load_adapter_mod(repo / "models/qwen3vl/adapter.py")
    h_mod = load_adapter_mod(repo / "models/hidream_o1/adapter.py")

    results = {"weight_diff": wdiff, "models": {}}

    specs = [
        ("qwen3vl_8b", q_mod.make, {}),
        ("hidream_o1_8b", h_mod.make, {}),
        ("hidream_o1_8b_qwen_unembed", h_mod.make, {"unembed_from": "qwen"}),
    ]
    all_ok = True
    for label, fn, kwargs in specs:
        print(f"\n=== 2. Check & caption: {label} ({kwargs}) ===", flush=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        ad = fn(**kwargs)
        load_s = round(time.time() - t0, 1)
        ok = check(ad)
        all_ok &= bool(ok)
        caps = caption_samples(ad, samples)
        peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print(f"[{label}] check={'OK' if ok else 'FAILED'}  load={load_s}s  peak_gpu={peak_gb} GB", flush=True)
        for c in caps:
            print(f"  img {c['image_id']} {c['size']} (vit={c['n_vit_tokens']}, llm={c['n_llm_tokens']}): {c['caption']!r}", flush=True)
        results["models"][label] = {
            "check_ok": bool(ok),
            "load_s": load_s,
            "peak_gpu_gb": peak_gb,
            "captions": caps,
        }
        del ad
        gc.collect()
        torch.cuda.empty_cache()

    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_json}", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
