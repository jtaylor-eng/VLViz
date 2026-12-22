#!/usr/bin/env python3
"""Causal-behavioral evaluation harness for VLViz same-weights interventions.

Evaluates Qwen3-VL-8B (DeepStack ablations), InternVL3.5-8B-Flash (visual token compression
routing), and Mono-InternVL-2B (visual-expert FFN swap) on:
  1. OCRBench (1,000 items, exact official lmms-eval matcher)
  2. Area-Stratified COCO val2017 Test VQA (1,000 items, split_seed=0)

Self-contained under research/experiments/behavioral-validation/ without modifying src/vlviz/
or models/. Imports each model's adapter.py directly via importlib.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch
from PIL import Image

from scorers import (
    OCRBENCH_CATEGORIES,
    score_coco_vqa_item,
    score_ocrbench_item,
    summarize_coco_vqa,
    summarize_ocrbench,
)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def git_sha(repo: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def load_ocrbench_items(
    ocr_dir: Path, stratified_limit: int = 0, categories: list[str] | None = None
) -> list[dict]:
    items = [json.loads(line) for line in (ocr_dir / "items.jsonl").read_text().splitlines() if line.strip()]
    for it in items:
        it["abs_image_path"] = str(ocr_dir / it["image_path"])
    if categories:
        allowed = set(categories)
        unknown = allowed - set(OCRBENCH_CATEGORIES)
        if unknown:
            raise ValueError(f"Unknown --ocr-categories: {sorted(unknown)}")
        items = [it for it in items if it["question_type"] in allowed]
    if stratified_limit <= 0 or stratified_limit >= len(items):
        return items

    # Deterministically take stratified_limit // 10 items per category, explicitly including
    # the largest SROIE image (id=743, 4961x7016) to stress-test peak VRAM in smokes.
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_cat[it["question_type"]].append(it)
    per_cat = max(1, stratified_limit // len(OCRBENCH_CATEGORIES))
    selected: list[dict] = []
    for cat in OCRBENCH_CATEGORIES:
        pool = by_cat[cat]
        step = max(1, len(pool) // per_cat)
        chosen = [pool[i * step] for i in range(min(per_cat, len(pool)))]
        if cat == "Key Information Extraction":
            biggest = [x for x in pool if x["id"] == 743]
            if biggest and all(x["id"] != 743 for x in chosen):
                chosen[-1] = biggest[0]
        selected.extend(chosen)
    return selected[:stratified_limit]


def load_coco_vqa_items(coco_vqa_json: Path, coco_root: Path, limit: int = 0) -> list[dict]:
    payload = json.loads(coco_vqa_json.read_text())
    items = payload["items"]
    for it in items:
        it["abs_image_path"] = str(coco_root / "val2017" / it["file_name"])
    if limit > 0:
        return items[:limit]
    return items


def check_scores_finite(scores) -> bool:
    if not scores:
        return True
    for s in scores:
        if not torch.isfinite(s).all().item():
            return False
    return True


def _normalize_qwen_cond(cond: str) -> str:
    if cond in ("base", "baseline", "none"):
        return "base"
    if cond == "mean_all":
        return "mean_ds_all"
    if cond == "zero_all":
        return "zero_ds_all"
    return cond


def _clean_greedy_gen_config(model) -> None:
    for obj in (model, getattr(model, "language_model", None)):
        gc = getattr(obj, "generation_config", None)
        if gc is not None:
            gc.do_sample = False
            for k in ("temperature", "top_p", "top_k"):
                if hasattr(gc, k):
                    setattr(gc, k, None)


class Qwen3VLRunner:
    def __init__(self, repo: Path, dtype: str, mean_path: str | None, max_pixels: int):
        mod = load_module(repo / "models/qwen3vl/adapter.py", "vlviz_qwen3vl_adapter")
        self.adapter = mod.make(dtype=dtype, mean_path=mean_path, max_pixels=max_pixels)
        # Ensure transformers v5 Qwen2VLImageProcessorFast respects max_pixels cap
        ip = getattr(self.adapter.processor, "image_processor", None)
        if ip is not None:
            if hasattr(ip, "size") and isinstance(ip.size, dict) and "longest_edge" in ip.size:
                if ip.size["longest_edge"] > max_pixels:
                    ip.size["longest_edge"] = max_pixels
            if hasattr(ip, "max_pixels") and ip.max_pixels is not None and ip.max_pixels > max_pixels:
                ip.max_pixels = max_pixels
            print(
                f"qwen3vl image_processor cap: size={getattr(ip, 'size', None)} max_pixels={getattr(ip, 'max_pixels', None)}",
                flush=True,
            )
        self.dtype = dtype
        self.model_name = self.adapter.name
        _clean_greedy_gen_config(self.adapter.model)

    @torch.no_grad()
    def check_ds_means_parity(self, coco_root: Path, n_images: int = 20) -> dict:
        """Verify DeepStack activations in active dtype are finite and match expected norm scale."""
        from vlviz.data.coco import Coco

        ds = Coco("train", seed=0, root=coco_root, limit=n_images, masks=False)
        sums = [None] * len(self.adapter.deepstack_mergers)
        tok_norms = [[] for _ in self.adapter.deepstack_mergers]
        counts = [0] * len(self.adapter.deepstack_mergers)
        nan_count = 0

        handles = []
        for k, mod in enumerate(self.adapter.deepstack_mergers):
            def _make_hook(idx):
                def _hook(_m, _inp, out):
                    nonlocal nan_count
                    t = out[0] if isinstance(out, tuple) else out
                    if not torch.isfinite(t).all().item():
                        nan_count += 1
                    flat = t.detach().float().reshape(-1, t.shape[-1])
                    s = flat.sum(dim=0).cpu()
                    sums[idx] = s if sums[idx] is None else (sums[idx] + s)
                    counts[idx] += flat.shape[0]
                    tok_norms[idx].append(flat.norm(dim=-1).mean().item())
                return _hook
            handles.append(mod.register_forward_hook(_make_hook(k)))

        try:
            for i in range(len(ds)):
                enc = self.adapter.encode(ds[i].image)
                self.adapter.forward(enc)
        finally:
            for h in handles:
                h.remove()

        out = {"n_images": len(ds), "dtype": self.dtype, "nan_events": nan_count, "sites": {}}
        for k in range(len(self.adapter.deepstack_mergers)):
            mu_cur = sums[k] / max(1, counts[k])
            info = {
                "n_tokens": counts[k],
                "mean_l2_norm": round(mu_cur.norm().item(), 4),
                "tok_l2_norm_mean": round(sum(tok_norms[k]) / len(tok_norms[k]), 4),
            }
            if hasattr(self.adapter, "ds_means") and self.adapter.ds_means is not None:
                ref = self.adapter.ds_means[k].detach().float().cpu().reshape(-1)
                cos = torch.nn.functional.cosine_similarity(mu_cur.unsqueeze(0), ref.unsqueeze(0)).item()
                info["cos_vs_saved_3k_means"] = round(cos, 5)
                info["saved_3k_mean_l2_norm"] = round(ref.norm().item(), 4)
            out["sites"][f"ds.{k}"] = info
        return out

    @torch.no_grad()
    def generate_one(
        self, img: Image.Image, question: str, condition: str, max_new_tokens: int, verify_hook: bool = False
    ) -> dict:
        cond = _normalize_qwen_cond(condition)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.adapter.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.adapter.processor(text=[prompt], images=[img.convert("RGB")], return_tensors="pt")
        inputs = {k: v.to(self.adapter.device) for k, v in inputs.items()}
        in_len = int(inputs["input_ids"].shape[1])
        n_vis = int((inputs["input_ids"][0] == self.adapter.image_token_id).sum().item())

        self.adapter.model.model.rope_deltas = None
        ctx = nullcontext() if cond == "base" else self.adapter.conditions[cond]()

        hook_report = None
        t0 = time.perf_counter()
        with ctx:
            verify_handles = []
            calls = [0] * len(self.adapter.deepstack_mergers)
            max_diffs = [None] * len(self.adapter.deepstack_mergers)
            if verify_hook:
                for k, m in enumerate(self.adapter.deepstack_mergers):
                    def _mk(idx):
                        def _h(_m, _inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            calls[idx] += 1
                            if cond in (f"mean_ds{idx}", "mean_ds_all"):
                                ref = self.adapter.ds_means[idx].to(t.device, t.dtype).expand_as(t)
                                max_diffs[idx] = float((t - ref).abs().max().item())
                            elif cond in (f"zero_ds{idx}", "zero_ds_all"):
                                max_diffs[idx] = float(t.abs().max().item())
                        return _h
                    verify_handles.append(m.register_forward_hook(_mk(k)))
            try:
                out = self.adapter.model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            finally:
                for h in verify_handles:
                    h.remove()
        elapsed = time.perf_counter() - t0

        if verify_hook:
            hook_report = {"ds_calls": calls, "patched_max_abs_diff": max_diffs}
            assert calls == [1, 1, 1], f"expected DeepStack prefill-only [1,1,1] calls, got {calls}"
            for k, d in enumerate(max_diffs):
                if d is not None:
                    assert d < 1e-3, f"DeepStack hook verification failed on ds.{k}: max_abs_diff={d}"

        gen_ids = out.sequences[0, in_len:]
        finite = check_scores_finite(out.scores)
        pred = self.adapter.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        eos_id = self.adapter.processor.tokenizer.eos_token_id
        hit_eos = bool(len(gen_ids) < max_new_tokens or (eos_id is not None and int(gen_ids[-1]) == eos_id))
        return {
            "prediction": pred,
            "n_gen_tokens": int(len(gen_ids)),
            "n_visual_tokens": n_vis,
            "hit_eos": hit_eos,
            "has_nan": not finite,
            "latency_s": round(elapsed, 4),
            "hook_report": hook_report,
        }


class InternVL35FlashRunner:
    def __init__(self, repo: Path, dtype: str, min_num: int = 2, max_num: int = 4, use_thumbnail: bool = True):
        self.mod = load_module(repo / "models/internvl35_flash/adapter.py", "vlviz_internvl35_adapter")
        self.adapter = self.mod.make(
            dtype=dtype, mode="force_256", min_num=min_num, max_num=max_num, use_thumbnail=use_thumbnail
        )
        self.dtype = dtype
        self.model_name = self.adapter.name
        _clean_greedy_gen_config(self.adapter.model)
        template = self.adapter.model.conv_template.copy()
        self.eos_sep = template.sep.strip()
        sep_id = self.adapter.tokenizer.convert_tokens_to_ids(self.eos_sep)
        self.eos_ids = sorted(
            {x for x in (sep_id, self.adapter.tokenizer.eos_token_id) if x is not None and x >= 0}
        )
        self.pad_id = (
            self.adapter.tokenizer.pad_token_id
            if self.adapter.tokenizer.pad_token_id is not None
            else self.eos_ids[0]
        )
        print(f"internvl35_flash eos_sep={self.eos_sep!r} eos_ids={self.eos_ids}", flush=True)

    @torch.no_grad()
    def generate_one(
        self, img: Image.Image, question: str, condition: str, max_new_tokens: int, verify_hook: bool = False
    ) -> dict:
        if condition not in ("force_256", "force_64", "router"):
            raise ValueError(f"unknown InternVL3.5-Flash condition {condition!r}")
        a = self.adapter
        t0 = time.perf_counter()

        tiles, regions, grid_shape = self.mod.dynamic_preprocess_with_regions(
            img, a.min_num, a.max_num, a.image_size, a.use_thumbnail
        )
        t_count = len(tiles)
        pixel_values = torch.stack([a.transform(t) for t in tiles]).to(a.device, a.dtype)
        vit_out = a.model.vision_model(
            pixel_values=pixel_values, output_hidden_states=False, return_dict=True
        ).last_hidden_state
        vit_spatial = vit_out[:, 1:, :].reshape(t_count, a.vit_grid, a.vit_grid, -1)

        gate_probs = None
        if condition == "force_256":
            compress_flags = [False] * t_count
        elif condition == "force_64":
            compress_flags = [True] * t_count
        else:
            compress_flags, gate_probs = a._route_from_vit_spatial(vit_spatial)

        cfg = a.model.config
        idx_64 = [i for i, c in enumerate(compress_flags) if c]
        idx_256 = [i for i, c in enumerate(compress_flags) if not c]
        embeds_by_tile: list[torch.Tensor | None] = [None] * t_count

        if idx_64:
            x64 = vit_spatial[idx_64]
            x64 = a.model.pixel_shuffle(x64, scale_factor=cfg.downsample_ratio ** 2)
            x64 = x64.reshape(x64.shape[0], -1, x64.shape[-1])
            x64 = a.model.mlp2(x64)
            for k, tile_idx in enumerate(idx_64):
                embeds_by_tile[tile_idx] = x64[k]

        if idx_256:
            x256 = vit_spatial[idx_256]
            x256 = a.model.pixel_shuffle(x256, scale_factor=cfg.downsample_ratio)
            x256 = x256.reshape(x256.shape[0], -1, x256.shape[-1])
            x256 = a.model.mlp1(x256)
            for k, tile_idx in enumerate(idx_256):
                embeds_by_tile[tile_idx] = x256[k]

        vit_embeds = torch.cat(embeds_by_tile, dim=0)
        n_vis = int(vit_embeds.shape[0])

        template = a.model.conv_template.copy()
        template.system_message = a.model.system_message
        template.append_message(template.roles[0], f"<image>\n{question}")
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        image_tokens = self.mod.IMG_START_TOKEN + self.mod.IMG_CONTEXT_TOKEN * n_vis + self.mod.IMG_END_TOKEN
        query = query.replace("<image>", image_tokens, 1)

        tok = a.tokenizer(query, return_tensors="pt")
        input_ids = tok["input_ids"].to(a.device)
        attention_mask = tok["attention_mask"].to(a.device)

        input_embeds = a.model.language_model.get_input_embeddings()(input_ids).clone()
        selected = input_ids[0] == a.img_context_token_id
        assert int(selected.sum().item()) == n_vis, f"selected {selected.sum().item()} != n_vis {n_vis}"
        input_embeds[0, selected] = vit_embeds.to(device=input_embeds.device, dtype=input_embeds.dtype)

        out = a.model.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            eos_token_id=self.eos_ids,
            pad_token_id=self.pad_id,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=True,
        )
        elapsed = time.perf_counter() - t0

        finite = check_scores_finite(out.scores)
        gen_ids = out.sequences[0]
        raw = a.tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred = raw.split(self.eos_sep)[0].strip()
        n_gen = len(out.scores)
        hit_eos = bool(n_gen < max_new_tokens or (len(gen_ids) > 0 and int(gen_ids[-1]) in self.eos_ids))

        hook_report = None
        if verify_hook:
            expected_vis = sum(64 if c else 256 for c in compress_flags)
            assert n_vis == expected_vis, f"n_vis {n_vis} != expected {expected_vis}"
            hook_report = {
                "condition": condition,
                "n_tiles": t_count,
                "n_compressed_tiles": sum(compress_flags),
                "n_visual_tokens": n_vis,
            }

        return {
            "prediction": pred,
            "n_gen_tokens": int(n_gen),
            "n_visual_tokens": n_vis,
            "n_tiles": t_count,
            "n_compressed_tiles": sum(compress_flags),
            "compress_frac": round(sum(compress_flags) / t_count, 4),
            "compress_flags": compress_flags,
            "gate_probs": [[round(p[0], 4), round(p[1], 4)] for p in gate_probs] if gate_probs else None,
            "hit_eos": hit_eos,
            "has_nan": not finite,
            "latency_s": round(elapsed, 4),
            "hook_report": hook_report,
        }


class MonoInternVLRunner:
    def __init__(self, repo: Path, dtype: str, max_num: int = 4, use_thumbnail: bool = True):
        self.mod = load_module(repo / "models/mono_internvl/adapter.py", "vlviz_mono_internvl_adapter")
        self.adapter = self.mod.make(dtype=dtype, max_num=max_num, use_thumbnail=use_thumbnail)
        self.dtype = dtype
        self.model_name = self.adapter.name
        _clean_greedy_gen_config(self.adapter.model)
        template = self.adapter.model.conv_template.copy()
        self.eos_sep = template.sep
        sep_id = self.adapter.tokenizer.convert_tokens_to_ids(self.eos_sep)
        self.eos_ids = sorted(
            {x for x in (sep_id, self.adapter.tokenizer.eos_token_id) if x is not None and x >= 0}
        )
        self.pad_id = (
            self.adapter.tokenizer.pad_token_id
            if self.adapter.tokenizer.pad_token_id is not None
            else self.eos_ids[0]
        )
        print(f"mono_internvl eos_sep={self.eos_sep!r} eos_ids={self.eos_ids}", flush=True)

    @torch.no_grad()
    def generate_one(
        self, img: Image.Image, question: str, condition: str, max_new_tokens: int, verify_hook: bool = False
    ) -> dict:
        a = self.adapter
        cond = "base" if condition in ("base", "baseline", "none") else condition
        tiles, _regions = self.mod.dynamic_preprocess(
            img, min_num=1, max_num=a.max_num, image_size=a.image_size, use_thumbnail=a.use_thumbnail
        )
        num_tiles = len(tiles)
        n_vis = a.num_image_token * num_tiles
        pixel_values = torch.stack([a.transform(t) for t in tiles]).to(a.device, a.dtype)

        template = a.model.conv_template.copy()
        template.system_message = a.model.system_message
        template.append_message(template.roles[0], f"<image>\n{question}")
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        image_tokens = self.mod.IMG_START_TOKEN + self.mod.IMG_CONTEXT_TOKEN * n_vis + self.mod.IMG_END_TOKEN
        query = query.replace("<image>", image_tokens, 1)

        tok = a.tokenizer(query, return_tensors="pt")
        input_ids = tok["input_ids"].to(a.device)
        attention_mask = tok["attention_mask"].to(a.device)

        ctx = nullcontext() if cond == "base" else a.conditions[cond]()
        hook_report = None
        t0 = time.perf_counter()
        with ctx:
            verify_handles = []
            seen_masks: dict[str, list[float]] = {}
            if verify_hook and cond.startswith("text_ffn_from_"):
                start_l = int(cond.split("_")[-1])
                probe_layers = [start_l] + ([start_l - 1] if start_l > 0 else [])
                for l_idx in probe_layers:
                    key = f"llm.{l_idx}"
                    seen_masks[key] = []
                    def _mk(k):
                        def _pre(_m, args, kwargs):
                            if kwargs.get("past_key_value") is None:
                                vm = kwargs.get("visual_token_mask")
                                seen_masks[k].append(float(vm.sum().item()) if vm is not None else -1.0)
                            return args, kwargs
                        return _pre
                    verify_handles.append(
                        a.llm_layers[l_idx].register_forward_pre_hook(_mk(key), with_kwargs=True)
                    )
            try:
                out = a.model.generate(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    eos_token_id=self.eos_ids,
                    pad_token_id=self.pad_id,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            finally:
                for h in verify_handles:
                    h.remove()
        elapsed = time.perf_counter() - t0

        if verify_hook and cond.startswith("text_ffn_from_"):
            start_l = int(cond.split("_")[-1])
            assert seen_masks[f"llm.{start_l}"] == [0.0], (
                f"expected zeroed visual_token_mask at layer {start_l}, got {seen_masks}"
            )
            if start_l > 0:
                assert seen_masks[f"llm.{start_l - 1}"] == [float(n_vis)], (
                    f"expected intact visual_token_mask ({n_vis}) at layer {start_l - 1}, got {seen_masks}"
                )
            hook_report = {"prefill_visual_mask_sums": seen_masks}

        finite = check_scores_finite(out.scores)
        gen_ids = out.sequences[0]
        raw = a.tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred = raw.split(self.eos_sep)[0].strip()
        n_gen = len(out.scores)
        hit_eos = bool(n_gen < max_new_tokens or (len(gen_ids) > 0 and int(gen_ids[-1]) in self.eos_ids))
        return {
            "prediction": pred,
            "n_gen_tokens": int(n_gen),
            "n_visual_tokens": n_vis,
            "n_tiles": num_tiles,
            "hit_eos": hit_eos,
            "has_nan": not finite,
            "latency_s": round(elapsed, 4),
            "hook_report": hook_report,
        }


def run_benchmark(
    runner,
    benchmark: str,
    items: list[dict],
    condition: str,
    out_dir: Path,
    max_new_tokens: int,
    sha: str,
    resume: bool = False,
) -> dict:
    run_dir = out_dir / runner.model_name / condition / benchmark
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    pred_path = run_dir / "predictions.jsonl"

    if resume and summary_path.exists() and pred_path.exists():
        prev = json.loads(summary_path.read_text())
        if prev.get("n") == len(items):
            print(f"[SKIP] {runner.model_name}/{condition}/{benchmark} already complete (n={len(items)})", flush=True)
            return prev

    torch.cuda.reset_peak_memory_stats()
    records = []
    t_start = time.perf_counter()
    hook_report = None

    for idx, it in enumerate(items):
        with Image.open(it["abs_image_path"]) as im_raw:
            img = im_raw.convert("RGB")
        res = runner.generate_one(
            img,
            it["question"],
            condition=condition,
            max_new_tokens=max_new_tokens,
            verify_hook=(idx == 0),
        )
        if idx == 0:
            hook_report = res.get("hook_report")

        if benchmark == "ocrbench":
            score = score_ocrbench_item(res["prediction"], it["answer"], it["dataset"])
            rec = {
                "id": it["id"],
                "dataset": it["dataset"],
                "question_type": it["question_type"],
                "question": it["question"],
                "answer": it["answer"],
                "prediction": res["prediction"],
                "score": score,
                "n_gen_tokens": res["n_gen_tokens"],
                "n_visual_tokens": res["n_visual_tokens"],
                "hit_eos": res["hit_eos"],
                "has_nan": res["has_nan"],
                "latency_s": res["latency_s"],
            }
        else:
            score, details = score_coco_vqa_item(res["prediction"], it)
            rec = {
                "id": it["id"],
                "image_id": it["image_id"],
                "stratum": it["stratum"],
                "task": it["task"],
                "subtype": it["subtype"],
                "target_class": it["target_class"],
                "area_frac": it["area_frac"],
                "question": it["question"],
                "answer": it["answer"],
                "prediction": res["prediction"],
                "score": score,
                "unparseable": details.get("unparseable", False),
                "score_details": details,
                "n_gen_tokens": res["n_gen_tokens"],
                "n_visual_tokens": res["n_visual_tokens"],
                "hit_eos": res["hit_eos"],
                "has_nan": res["has_nan"],
                "latency_s": res["latency_s"],
            }
        # Attach InternVL3.5-Flash tile routing metadata when present
        for extra_k in ("n_tiles", "n_compressed_tiles", "compress_frac", "compress_flags", "gate_probs"):
            if extra_k in res:
                rec[extra_k] = res[extra_k]
        records.append(rec)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
            cur_acc = sum(r["score"] for r in records) / len(records)
            el = time.perf_counter() - t_start
            nans = sum(1 for r in records if r["has_nan"])
            print(
                f"  [{runner.model_name} | {condition} | {benchmark}] "
                f"{idx + 1}/{len(items)} acc={cur_acc:.4f} nans={nans} "
                f"rate={(idx + 1)/el:.2f} it/s elapsed={el:.1f}s",
                flush=True,
            )

    elapsed_total = time.perf_counter() - t_start
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    metrics = summarize_ocrbench(records) if benchmark == "ocrbench" else summarize_coco_vqa(records)
    n_nan = sum(1 for r in records if r["has_nan"])
    n_trunc = sum(1 for r in records if not r["hit_eos"])
    avg_vis_tok = sum(r["n_visual_tokens"] for r in records) / max(1, len(records))
    avg_gen_tok = sum(r["n_gen_tokens"] for r in records) / max(1, len(records))

    summary = {
        "model": runner.model_name,
        "condition": condition,
        "benchmark": benchmark,
        "dtype": runner.dtype,
        "git_sha": sha,
        "max_new_tokens": max_new_tokens,
        "elapsed_s": round(elapsed_total, 2),
        "items_per_s": round(len(records) / max(elapsed_total, 1e-6), 4),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "n_nan": n_nan,
        "n_truncated": n_trunc,
        "avg_visual_tokens": round(avg_vis_tok, 2),
        "avg_gen_tokens": round(avg_gen_tok, 2),
        "hook_report": hook_report,
        **metrics,
    }
    if records and "compress_frac" in records[0]:
        tot_tiles = sum(r["n_tiles"] for r in records)
        tot_comp = sum(r["n_compressed_tiles"] for r in records)
        summary["tile_compress_frac"] = round(tot_comp / max(1, tot_tiles), 5)
        summary["total_tiles"] = tot_tiles
        summary["total_compressed_tiles"] = tot_comp

    pred_path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"DONE {runner.model_name}/{condition}/{benchmark}: acc={summary['acc']:.4f} "
        f"nans={n_nan} trunc={n_trunc} peak_vram={peak_vram_gb:.2f}GB rate={summary['items_per_s']:.2f} it/s",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--model", choices=("qwen3vl", "internvl35_flash", "mono_internvl"), required=True)
    ap.add_argument("--conditions", type=str, required=True, help="Comma-separated conditions")
    ap.add_argument("--benchmarks", type=str, default="ocrbench,coco_vqa")
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("VLVIZ_DATA", ".")))
    ap.add_argument("--coco-vqa-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dtype", type=str, default="float16")
    ap.add_argument("--mean-path", type=str, default=None)
    ap.add_argument("--qwen-max-pixels", type=int, default=1310720)
    ap.add_argument("--max-new-tokens-ocr", type=int, default=64)
    ap.add_argument("--max-new-tokens-coco", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="Limit COCO VQA items (0=all 1000)")
    ap.add_argument("--stratified-ocr-limit", type=int, default=0, help="Stratified OCRBench limit (0=all 1000)")
    ap.add_argument(
        "--ocr-categories",
        type=str,
        default="",
        help="Optional comma-separated OCRBench question_type filter (empty=all 10 categories)",
    )
    ap.add_argument("--check-ds-means-parity", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    sha = git_sha(args.repo)
    print(
        f"eval_behavioral start: sha={sha} model={args.model} dtype={args.dtype} "
        f"conditions={args.conditions} benchmarks={args.benchmarks} "
        f"limit={args.limit} ocr_limit={args.stratified_ocr_limit}",
        flush=True,
    )

    if args.model == "qwen3vl":
        runner = Qwen3VLRunner(args.repo, dtype=args.dtype, mean_path=args.mean_path, max_pixels=args.qwen_max_pixels)
    elif args.model == "internvl35_flash":
        runner = InternVL35FlashRunner(args.repo, dtype=args.dtype)
    else:
        runner = MonoInternVLRunner(args.repo, dtype=args.dtype)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    coco_root = args.data_root / "COCO2017VAL"
    ocr_dir = args.data_root / "benchmarks" / "ocrbench"

    if args.check_ds_means_parity and isinstance(runner, Qwen3VLRunner):
        parity = runner.check_ds_means_parity(coco_root, n_images=20)
        parity_path = args.out_dir / runner.model_name / "ds_means_fp16_parity.json"
        parity_path.parent.mkdir(parents=True, exist_ok=True)
        parity_path.write_text(json.dumps(parity, indent=2) + "\n")
        print("ds_means fp16 parity:", json.dumps(parity), flush=True)

    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    ocr_cats = [c.strip() for c in args.ocr_categories.split(",") if c.strip()]
    items_by_bench = {}
    if "ocrbench" in benchmarks:
        items_by_bench["ocrbench"] = load_ocrbench_items(
            ocr_dir, stratified_limit=args.stratified_ocr_limit, categories=ocr_cats or None
        )
    if "coco_vqa" in benchmarks:
        items_by_bench["coco_vqa"] = load_coco_vqa_items(args.coco_vqa_json, coco_root, limit=args.limit)

    all_summaries = []
    for cond in conditions:
        for bench in benchmarks:
            max_tok = args.max_new_tokens_ocr if bench == "ocrbench" else args.max_new_tokens_coco
            s = run_benchmark(
                runner,
                bench,
                items_by_bench[bench],
                condition=cond,
                out_dir=args.out_dir,
                max_new_tokens=max_tok,
                sha=sha,
                resume=args.resume,
            )
            all_summaries.append(s)

    print("=== SUMMARY TABLE ===", flush=True)
    for s in all_summaries:
        extra = ""
        if s["benchmark"] == "coco_vqa":
            c_acc = s["by_stratum"]["coarse"]["acc"]
            sm_acc = s["by_stratum"]["small"]["acc"]
            extra = f" coarse={c_acc:.4f} small={sm_acc:.4f}"
        if "tile_compress_frac" in s:
            extra += f" comp_frac={s['tile_compress_frac']:.3f}"
        print(
            f"{s['model']:20s} {s['condition']:18s} {s['benchmark']:10s} "
            f"n={s['n']:4d} acc={s['acc']:.4f}{extra} nans={s['n_nan']} "
            f"vram={s['peak_vram_gb']:.2f}GB rate={s['items_per_s']:.2f}it/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
