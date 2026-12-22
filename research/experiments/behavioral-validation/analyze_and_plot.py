#!/usr/bin/env python3
"""Cross-intervention behavioral validation analysis and publication figures.

Reads the finished JSONL prediction logs under runs/behavioral_validation/
(e003, e004, e006, e007), pairs every same-weights intervention against its
exact VLViz internal readout deltas (from Axis 2/3/4 split_seed=0 metrics.csv),
writes behavioral_summary.json, and generates four publication figures under
research/experiments/behavioral-validation/figures/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUNS = REPO / "runs" / "behavioral_validation"
FIGS = HERE / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 20000

TEXT_REC_CATS = {
    "Regular Text Recognition",
    "Irregular Text Recognition",
    "Artistic Text Recognition",
    "Handwriting Recognition",
    "Digit String Recognition",
    "Non-Semantic Text Recognition",
}
HMER_CAT = "Handwritten Mathematical Expression Recognition"

# Exact VLViz internal readouts on COCO val2017 held-out test split (split_seed=0,
# frozen protocol v2, directly verified from metrics.csv in Axis 2/3/4).
# Each entry records:
#   early_r2_detail : early-LLM dense detail (Qwen llm.1, InternVL llm.0, Mono llm.12)
#   early_r2_mean   : early-LLM cell-mean color (Qwen llm.1, InternVL llm.0, Mono llm.12)
#   mid_r2_detail   : post-injection / mid-early dense detail (Qwen llm.5, InternVL llm.5, Mono llm.12)
#   mid_f1          : peak/mid-LLM semantic macro-F1 (Qwen llm.5, InternVL llm.14, Mono llm.15)
#   final_f1        : final-LLM semantic macro-F1 (Qwen llm.36, InternVL llm.36, Mono llm.24)
#   final_margin    : final-LLM local semantic margin within_acc - within_major
#   peak_lens_text  : peak post-injection text-lens per-token top-5 hit
#                     (Qwen llm.23, InternVL llm.14, Mono llm.18)
#   peak_lens_tobj  : object-level text-lens hit at that same site
#   final_lens_logit: final-layer untranslated logit-lens per-token top-5 hit
#                     (Qwen llm.36, InternVL llm.36, Mono llm.24)
#   final_lens_lobj : final-layer untranslated logit-lens obj_hit
VLVIZ_INTERNAL: dict[str, dict[str, dict[str, float]]] = {
    "qwen3vl_8b": {
        "base": {
            "early_r2_detail": 0.2111, "early_r2_mean": 0.6699, "mid_r2_detail": 0.1587,
            "mid_f1": 0.6847, "final_f1": 0.6298, "final_margin": 0.1118,
            "peak_lens_text": 0.0789, "peak_lens_tobj": 0.4477,
            "final_lens_logit": 0.0285, "final_lens_lobj": 0.2674,
        },
        "mean_ds0": {
            "early_r2_detail": 0.0440, "early_r2_mean": 0.3434, "mid_r2_detail": 0.0834,
            "mid_f1": 0.6869, "final_f1": 0.6371, "final_margin": 0.1113,
            "peak_lens_text": 0.0703, "peak_lens_tobj": 0.4335,
            "final_lens_logit": 0.0299, "final_lens_lobj": 0.2689,
        },
        "mean_ds1": {
            "early_r2_detail": 0.2111, "early_r2_mean": 0.6699, "mid_r2_detail": 0.1688,
            "mid_f1": 0.6753, "final_f1": 0.6220, "final_margin": 0.1052,
            "peak_lens_text": 0.0743, "peak_lens_tobj": 0.4370,
            "final_lens_logit": 0.0253, "final_lens_lobj": 0.2435,
        },
        "mean_ds2": {
            "early_r2_detail": 0.2111, "early_r2_mean": 0.6699, "mid_r2_detail": 0.1680,
            "mid_f1": 0.6659, "final_f1": 0.6261, "final_margin": 0.1102,
            "peak_lens_text": 0.0742, "peak_lens_tobj": 0.4420,
            "final_lens_logit": 0.0272, "final_lens_lobj": 0.2554,
        },
        "mean_all": {
            "early_r2_detail": 0.0440, "early_r2_mean": 0.3434, "mid_r2_detail": 0.0368,
            "mid_f1": 0.6636, "final_f1": 0.6339, "final_margin": 0.1116,
            "peak_lens_text": 0.0635, "peak_lens_tobj": 0.4201,
            "final_lens_logit": 0.0271, "final_lens_lobj": 0.2537,
        },
    },
    "internvl35_8b_flash": {
        "force_256": {
            "early_r2_detail": 0.1551, "early_r2_mean": 0.5988, "mid_r2_detail": 0.1127,
            "mid_f1": 0.6693, "final_f1": 0.5889, "final_margin": 0.1330,
            "peak_lens_text": 0.2109, "peak_lens_tobj": 0.6159,
            "final_lens_logit": 0.0393, "final_lens_lobj": 0.4839,  # llm.32 peak obj_hit
        },
        "force_64": {
            "early_r2_detail": 0.0666, "early_r2_mean": 0.4716, "mid_r2_detail": 0.0635,
            "mid_f1": 0.6202, "final_f1": 0.5295, "final_margin": 0.1199,
            "peak_lens_text": 0.2250, "peak_lens_tobj": 0.5954,
            "final_lens_logit": 0.0479, "final_lens_lobj": 0.4302,
        },
        "router": {
            "early_r2_detail": 0.0749, "early_r2_mean": 0.4827, "mid_r2_detail": 0.0679,
            "mid_f1": 0.6684, "final_f1": 0.5895, "final_margin": 0.1383,
            "peak_lens_text": 0.2297, "peak_lens_tobj": 0.6190,
            "final_lens_logit": 0.0462, "final_lens_lobj": 0.4791,
        },
    },
    "mono_internvl_2b": {
        "base": {
            "early_r2_detail": 0.0763, "early_r2_mean": 0.5590, "mid_r2_detail": 0.0763,
            "mid_f1": 0.4694, "final_f1": 0.3587, "final_margin": 0.0332,
            "peak_lens_text": 0.0984, "peak_lens_tobj": 0.4255,
            "final_lens_logit": 0.0276, "final_lens_lobj": 0.1517,
        },
        "text_ffn_from_16": {
            "early_r2_detail": 0.0763, "early_r2_mean": 0.5590, "mid_r2_detail": 0.0763,
            "mid_f1": 0.4694, "final_f1": 0.4824, "final_margin": 0.0634,
            "peak_lens_text": 0.0601, "peak_lens_tobj": 0.3090,
            "final_lens_logit": 0.0043, "final_lens_lobj": 0.0652,
        },
        "text_ffn_from_12": {
            "early_r2_detail": 0.0763, "early_r2_mean": 0.5590, "mid_r2_detail": 0.0763,
            "mid_f1": 0.4484, "final_f1": 0.4504, "final_margin": 0.0711,
            "peak_lens_text": 0.0041, "peak_lens_tobj": 0.0738,
            "final_lens_logit": 0.0001, "final_lens_lobj": 0.0030,
        },
        "text_ffn_from_8": {
            "early_r2_detail": 0.3986, "early_r2_mean": 0.8500, "mid_r2_detail": 0.3986,
            "mid_f1": 0.2678, "final_f1": 0.2767, "final_margin": 0.0071,
            "peak_lens_text": 0.0000, "peak_lens_tobj": 0.0002,
            "final_lens_logit": 0.0000, "final_lens_lobj": 0.0000,
        },
    },
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def paired_stats(base_scores: list[int], alt_scores: list[int], rng: np.random.Generator) -> dict[str, Any]:
    b = np.asarray(base_scores, dtype=np.int32)
    a = np.asarray(alt_scores, dtype=np.int32)
    assert len(b) == len(a) and len(b) > 0
    n = len(b)
    n10 = int(((b == 1) & (a == 0)).sum())
    n01 = int(((b == 0) & (a == 1)).sum())
    p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    diff = a - b
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": n,
        "base_acc": float(b.mean()),
        "alt_acc": float(a.mean()),
        "delta": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n10": n10,
        "n01": n01,
        "mcnemar_p": p,
    }


def acc_ci(scores: list[int], rng: np.random.Generator) -> dict[str, float]:
    arr = np.asarray(scores, dtype=np.int32)
    idx = rng.integers(0, len(arr), size=(N_BOOT, len(arr)))
    boot = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(arr), "acc": float(arr.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def build_spliced_qwen_ocr(cond: str) -> list[dict[str, Any]]:
    e3 = load_jsonl(RUNS / f"e003_qwen3vl/qwen3vl_8b/{cond}/ocrbench/predictions.jsonl")
    e7 = {r["id"]: r for r in load_jsonl(RUNS / f"e007_qwen3vl_doc256/qwen3vl_8b/{cond}/ocrbench/predictions.jsonl")}
    return [e7[r["id"]] if r["id"] in e7 else r for r in e3]


def analyze_all() -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    out: dict[str, Any] = {"tests": {}, "interventions": [], "correlations": {}}

    # ------------------------------------------------------------------
    # Test 1: Qwen3-VL-8B (e003 raw + e003/e007 spliced)
    # ------------------------------------------------------------------
    q_conds = ["base", "mean_ds0", "mean_ds1", "mean_ds2", "mean_all"]
    q_ocr_raw = {c: load_jsonl(RUNS / f"e003_qwen3vl/qwen3vl_8b/{c}/ocrbench/predictions.jsonl") for c in q_conds}
    q_ocr_spl = {c: build_spliced_qwen_ocr(c) for c in q_conds}
    q_doc256 = {c: load_jsonl(RUNS / f"e007_qwen3vl_doc256/qwen3vl_8b/{c}/ocrbench/predictions.jsonl") for c in q_conds}
    q_coco = {c: load_jsonl(RUNS / f"e003_qwen3vl/qwen3vl_8b/{c}/coco_vqa/predictions.jsonl") for c in q_conds}

    def subset_scores(rows: list[dict[str, Any]], pred) -> list[int]:
        return [int(r["score"]) for r in rows if pred(r)]

    t1: dict[str, Any] = {"conditions": {}, "deltas_vs_base": {}, "categories_spliced": {}}
    for c in q_conds:
        t1["conditions"][c] = {
            "ocr_raw": acc_ci([int(r["score"]) for r in q_ocr_raw[c]], rng),
            "ocr_spliced": acc_ci([int(r["score"]) for r in q_ocr_spl[c]], rng),
            "doc256": acc_ci([int(r["score"]) for r in q_doc256[c]], rng),
            "doc64": acc_ci(subset_scores(q_ocr_raw[c], lambda r: r["question_type"] == "Doc-oriented VQA"), rng),
            "textrec_hmer": acc_ci(subset_scores(q_ocr_spl[c], lambda r: r["question_type"] in TEXT_REC_CATS or r["question_type"] == HMER_CAT), rng),
            "textrec": acc_ci(subset_scores(q_ocr_spl[c], lambda r: r["question_type"] in TEXT_REC_CATS), rng),
            "digit_string": acc_ci(subset_scores(q_ocr_spl[c], lambda r: r["question_type"] == "Digit String Recognition"), rng),
            "hmer": acc_ci(subset_scores(q_ocr_spl[c], lambda r: r["question_type"] == HMER_CAT), rng),
            "coco_all": acc_ci([int(r["score"]) for r in q_coco[c]], rng),
            "coco_coarse": acc_ci(subset_scores(q_coco[c], lambda r: r["stratum"] == "coarse"), rng),
            "coco_small": acc_ci(subset_scores(q_coco[c], lambda r: r["stratum"] == "small"), rng),
            "coco_binary": acc_ci(subset_scores(q_coco[c], lambda r: r["task"] == "binary"), rng),
            "coco_open": acc_ci(subset_scores(q_coco[c], lambda r: r["task"] == "open_name"), rng),
        }
    for c in q_conds[1:]:
        t1["deltas_vs_base"][c] = {
            "ocr_raw": paired_stats([int(r["score"]) for r in q_ocr_raw["base"]], [int(r["score"]) for r in q_ocr_raw[c]], rng),
            "ocr_spliced": paired_stats([int(r["score"]) for r in q_ocr_spl["base"]], [int(r["score"]) for r in q_ocr_spl[c]], rng),
            "doc256": paired_stats([int(r["score"]) for r in q_doc256["base"]], [int(r["score"]) for r in q_doc256[c]], rng),
            "textrec_hmer": paired_stats(
                subset_scores(q_ocr_spl["base"], lambda r: r["question_type"] in TEXT_REC_CATS or r["question_type"] == HMER_CAT),
                subset_scores(q_ocr_spl[c], lambda r: r["question_type"] in TEXT_REC_CATS or r["question_type"] == HMER_CAT),
                rng,
            ),
            "digit_string": paired_stats(
                subset_scores(q_ocr_spl["base"], lambda r: r["question_type"] == "Digit String Recognition"),
                subset_scores(q_ocr_spl[c], lambda r: r["question_type"] == "Digit String Recognition"),
                rng,
            ),
            "hmer": paired_stats(
                subset_scores(q_ocr_spl["base"], lambda r: r["question_type"] == HMER_CAT),
                subset_scores(q_ocr_spl[c], lambda r: r["question_type"] == HMER_CAT),
                rng,
            ),
            "coco_all": paired_stats([int(r["score"]) for r in q_coco["base"]], [int(r["score"]) for r in q_coco[c]], rng),
            "coco_coarse": paired_stats(subset_scores(q_coco["base"], lambda r: r["stratum"] == "coarse"), subset_scores(q_coco[c], lambda r: r["stratum"] == "coarse"), rng),
            "coco_small": paired_stats(subset_scores(q_coco["base"], lambda r: r["stratum"] == "small"), subset_scores(q_coco[c], lambda r: r["stratum"] == "small"), rng),
            "coco_binary": paired_stats(subset_scores(q_coco["base"], lambda r: r["task"] == "binary"), subset_scores(q_coco[c], lambda r: r["task"] == "binary"), rng),
            "coco_open": paired_stats(subset_scores(q_coco["base"], lambda r: r["task"] == "open_name"), subset_scores(q_coco[c], lambda r: r["task"] == "open_name"), rng),
        }
    cats = sorted({r["question_type"] for r in q_ocr_spl["base"]})
    for cat in cats:
        t1["categories_spliced"][cat] = {
            c: float(np.mean(subset_scores(q_ocr_spl[c], lambda r, cat=cat: r["question_type"] == cat)))
            for c in q_conds
        }
        t1["categories_spliced"][cat]["delta_all_vs_base"] = paired_stats(
            subset_scores(q_ocr_spl["base"], lambda r, cat=cat: r["question_type"] == cat),
            subset_scores(q_ocr_spl["mean_all"], lambda r, cat=cat: r["question_type"] == cat),
            rng,
        )
    out["tests"]["qwen3vl_8b"] = t1

    # ------------------------------------------------------------------
    # Test 2: InternVL3.5-8B-Flash (e004)
    # ------------------------------------------------------------------
    i_conds = ["force_256", "force_64", "router"]
    i_ocr = {c: load_jsonl(RUNS / f"e004_internvl35/internvl35_8b_flash/{c}/ocrbench/predictions.jsonl") for c in i_conds}
    i_coco = {c: load_jsonl(RUNS / f"e004_internvl35/internvl35_8b_flash/{c}/coco_vqa/predictions.jsonl") for c in i_conds}
    t2: dict[str, Any] = {"conditions": {}, "deltas_vs_f256": {}, "router_vs_f64": {}, "categories": {}}
    for c in i_conds:
        t2["conditions"][c] = {
            "ocr": acc_ci([int(r["score"]) for r in i_ocr[c]], rng),
            "doc": acc_ci(subset_scores(i_ocr[c], lambda r: r["question_type"] == "Doc-oriented VQA"), rng),
            "kie": acc_ci(subset_scores(i_ocr[c], lambda r: r["question_type"] == "Key Information Extraction"), rng),
            "textrec_hmer": acc_ci(subset_scores(i_ocr[c], lambda r: r["question_type"] in TEXT_REC_CATS or r["question_type"] == HMER_CAT), rng),
            "coco_all": acc_ci([int(r["score"]) for r in i_coco[c]], rng),
            "coco_coarse": acc_ci(subset_scores(i_coco[c], lambda r: r["stratum"] == "coarse"), rng),
            "coco_small": acc_ci(subset_scores(i_coco[c], lambda r: r["stratum"] == "small"), rng),
            "coco_binary": acc_ci(subset_scores(i_coco[c], lambda r: r["task"] == "binary"), rng),
            "coco_open": acc_ci(subset_scores(i_coco[c], lambda r: r["task"] == "open_name"), rng),
            "ocr_avg_vis_tok": float(np.mean([r["n_visual_tokens"] for r in i_ocr[c]])),
            "coco_avg_vis_tok": float(np.mean([r["n_visual_tokens"] for r in i_coco[c]])),
        }
    for c in ["force_64", "router"]:
        t2["deltas_vs_f256"][c] = {
            "ocr": paired_stats([int(r["score"]) for r in i_ocr["force_256"]], [int(r["score"]) for r in i_ocr[c]], rng),
            "doc": paired_stats(subset_scores(i_ocr["force_256"], lambda r: r["question_type"] == "Doc-oriented VQA"), subset_scores(i_ocr[c], lambda r: r["question_type"] == "Doc-oriented VQA"), rng),
            "kie": paired_stats(subset_scores(i_ocr["force_256"], lambda r: r["question_type"] == "Key Information Extraction"), subset_scores(i_ocr[c], lambda r: r["question_type"] == "Key Information Extraction"), rng),
            "textrec_hmer": paired_stats(
                subset_scores(i_ocr["force_256"], lambda r: r["question_type"] in TEXT_REC_CATS or r["question_type"] == HMER_CAT),
                subset_scores(i_ocr[c], lambda r: r["question_type"] in TEXT_REC_CATS or r["question_type"] == HMER_CAT),
                rng,
            ),
            "coco_all": paired_stats([int(r["score"]) for r in i_coco["force_256"]], [int(r["score"]) for r in i_coco[c]], rng),
            "coco_coarse": paired_stats(subset_scores(i_coco["force_256"], lambda r: r["stratum"] == "coarse"), subset_scores(i_coco[c], lambda r: r["stratum"] == "coarse"), rng),
            "coco_small": paired_stats(subset_scores(i_coco["force_256"], lambda r: r["stratum"] == "small"), subset_scores(i_coco[c], lambda r: r["stratum"] == "small"), rng),
            "coco_binary": paired_stats(subset_scores(i_coco["force_256"], lambda r: r["task"] == "binary"), subset_scores(i_coco[c], lambda r: r["task"] == "binary"), rng),
            "coco_open": paired_stats(subset_scores(i_coco["force_256"], lambda r: r["task"] == "open_name"), subset_scores(i_coco[c], lambda r: r["task"] == "open_name"), rng),
        }
    t2["router_vs_f64"] = {
        "ocr": paired_stats([int(r["score"]) for r in i_ocr["force_64"]], [int(r["score"]) for r in i_ocr["router"]], rng),
        "coco_all": paired_stats([int(r["score"]) for r in i_coco["force_64"]], [int(r["score"]) for r in i_coco["router"]], rng),
        "coco_small": paired_stats(subset_scores(i_coco["force_64"], lambda r: r["stratum"] == "small"), subset_scores(i_coco["router"], lambda r: r["stratum"] == "small"), rng),
    }
    for cat in cats:
        r_rows = [r for r in i_ocr["router"] if r["question_type"] == cat]
        f256_rows = [r for r in i_ocr["force_256"] if r["question_type"] == cat]
        f64_rows = [r for r in i_ocr["force_64"] if r["question_type"] == cat]
        # Compute exact tile compression fraction under router
        comp_tiles = sum(int(r.get("n_compressed_tiles", 0)) for r in r_rows)
        tot_tiles = sum(int(r.get("n_tiles", 0)) for r in r_rows)
        comp_frac = comp_tiles / tot_tiles if tot_tiles > 0 else 0.0
        t2["categories"][cat] = {
            "n": len(r_rows),
            "force_256": float(np.mean([r["score"] for r in f256_rows])),
            "force_64": float(np.mean([r["score"] for r in f64_rows])),
            "router": float(np.mean([r["score"] for r in r_rows])),
            "delta_f64": paired_stats([int(r["score"]) for r in f256_rows], [int(r["score"]) for r in f64_rows], rng),
            "delta_router": paired_stats([int(r["score"]) for r in f256_rows], [int(r["score"]) for r in r_rows], rng),
            "router_comp_frac": float(comp_frac),
            "router_tok_save": float(1.0 - np.mean([r["n_visual_tokens"] for r in r_rows]) / np.mean([r["n_visual_tokens"] for r in f256_rows])),
        }
    out["tests"]["internvl35_8b_flash"] = t2

    # ------------------------------------------------------------------
    # Test 3: Mono-InternVL-2B (e006)
    # ------------------------------------------------------------------
    m_conds = ["base", "text_ffn_from_16", "text_ffn_from_12", "text_ffn_from_8"]
    m_ocr = {c: load_jsonl(RUNS / f"e006_mono_fp32/mono_internvl_2b/{c}/ocrbench/predictions.jsonl") for c in m_conds}
    m_coco = {c: load_jsonl(RUNS / f"e006_mono_fp32/mono_internvl_2b/{c}/coco_vqa/predictions.jsonl") for c in m_conds}
    t3: dict[str, Any] = {"conditions": {}, "deltas_vs_base": {}, "consecutive_deltas": {}}
    for c in m_conds:
        t3["conditions"][c] = {
            "ocr": acc_ci([int(r["score"]) for r in m_ocr[c]], rng),
            "textrec_hmer": acc_ci(subset_scores(m_ocr[c], lambda r: r["question_type"] in TEXT_REC_CATS or r["question_type"] == HMER_CAT), rng),
            "coco_all": acc_ci([int(r["score"]) for r in m_coco[c]], rng),
            "coco_coarse": acc_ci(subset_scores(m_coco[c], lambda r: r["stratum"] == "coarse"), rng),
            "coco_small": acc_ci(subset_scores(m_coco[c], lambda r: r["stratum"] == "small"), rng),
            "coco_binary": acc_ci(subset_scores(m_coco[c], lambda r: r["task"] == "binary"), rng),
            "coco_open": acc_ci(subset_scores(m_coco[c], lambda r: r["task"] == "open_name"), rng),
            "coco_coarse_open": acc_ci(subset_scores(m_coco[c], lambda r: r["stratum"] == "coarse" and r["task"] == "open_name"), rng),
            "coco_small_open": acc_ci(subset_scores(m_coco[c], lambda r: r["stratum"] == "small" and r["task"] == "open_name"), rng),
        }
    for c in m_conds[1:]:
        t3["deltas_vs_base"][c] = {
            "ocr": paired_stats([int(r["score"]) for r in m_ocr["base"]], [int(r["score"]) for r in m_ocr[c]], rng),
            "textrec_hmer": paired_stats(
                subset_scores(m_ocr["base"], lambda r: r["question_type"] in TEXT_REC_CATS or r["question_type"] == HMER_CAT),
                subset_scores(m_ocr[c], lambda r: r["question_type"] in TEXT_REC_CATS or r["question_type"] == HMER_CAT),
                rng,
            ),
            "coco_all": paired_stats([int(r["score"]) for r in m_coco["base"]], [int(r["score"]) for r in m_coco[c]], rng),
            "coco_coarse": paired_stats(subset_scores(m_coco["base"], lambda r: r["stratum"] == "coarse"), subset_scores(m_coco[c], lambda r: r["stratum"] == "coarse"), rng),
            "coco_small": paired_stats(subset_scores(m_coco["base"], lambda r: r["stratum"] == "small"), subset_scores(m_coco[c], lambda r: r["stratum"] == "small"), rng),
            "coco_binary": paired_stats(subset_scores(m_coco["base"], lambda r: r["task"] == "binary"), subset_scores(m_coco[c], lambda r: r["task"] == "binary"), rng),
            "coco_open": paired_stats(subset_scores(m_coco["base"], lambda r: r["task"] == "open_name"), subset_scores(m_coco[c], lambda r: r["task"] == "open_name"), rng),
        }
    for prev, nxt in zip(m_conds[:-1], m_conds[1:]):
        t3["consecutive_deltas"][f"{prev}_to_{nxt}"] = {
            "ocr": paired_stats([int(r["score"]) for r in m_ocr[prev]], [int(r["score"]) for r in m_ocr[nxt]], rng),
            "coco_open": paired_stats(subset_scores(m_coco[prev], lambda r: r["task"] == "open_name"), subset_scores(m_coco[nxt], lambda r: r["task"] == "open_name"), rng),
            "coco_binary": paired_stats(subset_scores(m_coco[prev], lambda r: r["task"] == "binary"), subset_scores(m_coco[nxt], lambda r: r["task"] == "binary"), rng),
        }
    out["tests"]["mono_internvl_2b"] = t3

    # ------------------------------------------------------------------
    # Paired cross-intervention table (n=9 non-baseline interventions)
    # ------------------------------------------------------------------
    specs = [
        ("qwen3vl_8b", "base", "mean_ds0", "Qwen: mean_ds0"),
        ("qwen3vl_8b", "base", "mean_ds1", "Qwen: mean_ds1"),
        ("qwen3vl_8b", "base", "mean_ds2", "Qwen: mean_ds2"),
        ("qwen3vl_8b", "base", "mean_all", "Qwen: mean_all"),
        ("internvl35_8b_flash", "force_256", "force_64", "InternVL: force_64"),
        ("internvl35_8b_flash", "force_256", "router", "InternVL: router"),
        ("mono_internvl_2b", "base", "text_ffn_from_16", "Mono: ffn_from_16"),
        ("mono_internvl_2b", "base", "text_ffn_from_12", "Mono: ffn_from_12"),
        ("mono_internvl_2b", "base", "text_ffn_from_8", "Mono: ffn_from_8"),
    ]
    rows = []
    for model, base_c, alt_c, label in specs:
        v_base = VLVIZ_INTERNAL[model][base_c]
        v_alt = VLVIZ_INTERNAL[model][alt_c]
        if model == "qwen3vl_8b":
            d = t1["deltas_vs_base"][alt_c]
            d_ocr = d["ocr_spliced"]["delta"]
            d_ocr_p = d["ocr_spliced"]["mcnemar_p"]
            d_trh = d["textrec_hmer"]["delta"]
        elif model == "internvl35_8b_flash":
            d = t2["deltas_vs_f256"][alt_c]
            d_ocr = d["ocr"]["delta"]
            d_ocr_p = d["ocr"]["mcnemar_p"]
            d_trh = d["textrec_hmer"]["delta"]
        else:
            d = t3["deltas_vs_base"][alt_c]
            d_ocr = d["ocr"]["delta"]
            d_ocr_p = d["ocr"]["mcnemar_p"]
            d_trh = d["textrec_hmer"]["delta"]

        row = {
            "model": model,
            "condition": alt_c,
            "label": label,
            # Internal VLViz deltas
            "d_early_r2_detail": v_alt["early_r2_detail"] - v_base["early_r2_detail"],
            "d_mid_r2_detail": v_alt["mid_r2_detail"] - v_base["mid_r2_detail"],
            "d_early_r2_mean": v_alt["early_r2_mean"] - v_base["early_r2_mean"],
            "d_mid_f1": v_alt["mid_f1"] - v_base["mid_f1"],
            "d_final_f1": v_alt["final_f1"] - v_base["final_f1"],
            "d_final_margin": v_alt["final_margin"] - v_base["final_margin"],
            "d_peak_lens_text": v_alt["peak_lens_text"] - v_base["peak_lens_text"],
            "d_peak_lens_tobj": v_alt["peak_lens_tobj"] - v_base["peak_lens_tobj"],
            "d_final_lens_logit": v_alt["final_lens_logit"] - v_base["final_lens_logit"],
            "d_final_lens_lobj": v_alt["final_lens_lobj"] - v_base["final_lens_lobj"],
            # Relative fractional retention of peak text lens & final logit lens
            "rel_peak_lens_text": (v_alt["peak_lens_text"] - v_base["peak_lens_text"]) / v_base["peak_lens_text"],
            "rel_final_lens_logit": (v_alt["final_lens_logit"] - v_base["final_lens_logit"]) / v_base["final_lens_logit"],
            # Behavioral deltas
            "d_ocr": d_ocr,
            "d_ocr_p": d_ocr_p,
            "d_textrec_hmer": d_trh,
            "d_coco": d["coco_all"]["delta"],
            "d_coco_coarse": d["coco_coarse"]["delta"],
            "d_coco_small": d["coco_small"]["delta"],
            "d_coco_binary": d["coco_binary"]["delta"],
            "d_coco_open": d["coco_open"]["delta"],
        }
        rows.append(row)
    out["interventions"] = rows

    # Cross-intervention correlations (all n=9; plus non-Mono n=6 where dense interventions dominate)
    internal_keys = [
        "d_early_r2_detail", "d_mid_r2_detail", "d_early_r2_mean", "d_mid_f1",
        "d_final_f1", "d_final_margin",
        "d_peak_lens_text", "d_peak_lens_tobj", "rel_peak_lens_text",
        "d_final_lens_logit", "d_final_lens_lobj", "rel_final_lens_logit",
    ]
    behav_keys = ["d_ocr", "d_textrec_hmer", "d_coco", "d_coco_open", "d_coco_small", "d_coco_coarse"]
    for subset_name, subset_rows in [("all_9", rows), ("dense_6_qwen_internvl", [r for r in rows if r["model"] != "mono_internvl_2b"])]:
        corr_tbl: dict[str, dict[str, dict[str, float]]] = {}
        for ik in internal_keys:
            corr_tbl[ik] = {}
            x = np.array([r[ik] for r in subset_rows], dtype=float)
            for bk in behav_keys:
                y = np.array([r[bk] for r in subset_rows], dtype=float)
                if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                    pr, pp, sr, sp = float("nan"), float("nan"), float("nan"), float("nan")
                else:
                    pr, pp = pearsonr(x, y)
                    sr, sp = spearmanr(x, y)
                corr_tbl[ik][bk] = {
                    "pearson_r": float(pr), "pearson_p": float(pp),
                    "spearman_rho": float(sr), "spearman_p": float(sp),
                }
        out["correlations"][subset_name] = corr_tbl

    with open(HERE / "behavioral_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


# ======================================================================
# Publication Figures
# ======================================================================

PALETTE = {
    "qwen": "#0072B2",      # Okabe-Ito blue
    "internvl": "#E69F00",  # Okabe-Ito orange
    "mono": "#D55E00",      # Okabe-Ito vermillion
    "green": "#009E73",     # Okabe-Ito bluish green
    "purple": "#CC79A7",    # Okabe-Ito reddish purple
    "sky": "#56B4E9",       # Okabe-Ito sky blue
    "gray": "#555555",
    "dark": "#1A1A1A",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "grid.alpha": 0.25,
    })


def plot_fig1_overview(data: dict[str, Any]) -> None:
    """3-panel executive overview across all three same-weights causal interventions."""
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=180)

    # --- Panel A: Test 1 Qwen3-VL-8B DeepStack ---
    ax = axes[0]
    t1 = data["tests"]["qwen3vl_8b"]
    conds = ["base", "mean_ds0", "mean_ds1", "mean_ds2", "mean_all"]
    xlabels = ["base", "ds0", "ds1", "ds2", "all"]
    x = np.arange(len(conds))
    w = 0.21
    series = [
        ("OCRBench (spliced 1k)", [t1["conditions"][c]["ocr_spliced"]["acc"] * 100 for c in conds], PALETTE["qwen"]),
        ("TextRec+HMER (n=400)", [t1["conditions"][c]["textrec_hmer"]["acc"] * 100 for c in conds], PALETTE["sky"]),
        ("Digit String (n=50)", [t1["conditions"][c]["digit_string"]["acc"] * 100 for c in conds], PALETTE["mono"]),
        ("COCO VQA (n=1000)", [t1["conditions"][c]["coco_all"]["acc"] * 100 for c in conds], PALETTE["green"]),
    ]
    for idx, (lbl, vals, col) in enumerate(series):
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        if idx in (0, 2):
            for bi, b in enumerate(bars):
                if bi in (0, 1, 4):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{vals[bi]:.1f}",
                            ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(42, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. Test 1: Qwen3-VL-8B DeepStack\n(Single-branch null; super-additive all)")
    ax.grid(True, axis="y")
    ax.legend(loc="lower left", fontsize=7.4)
    ax.annotate("Digit Str: -20.0 pp\n(p=0.0063)", xy=(4 + 0.5 * w, 54.5), xytext=(2.45, 58.5),
                fontsize=7.3, color=PALETTE["mono"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["mono"], lw=0.8),
                arrowprops=dict(arrowstyle="->", color=PALETTE["mono"], lw=1.0))

    # --- Panel B: Test 2 InternVL3.5-8B-Flash Compression ---
    ax = axes[1]
    t2 = data["tests"]["internvl35_8b_flash"]
    iconds = ["force_256", "router", "force_64"]
    ixlabels = ["force_256\n(100% tok)", "router\n(61–75% tok)", "force_64\n(25% tok)"]
    ix = np.arange(len(iconds))
    w2 = 0.20
    iseries = [
        ("OCRBench (n=1000)", [t2["conditions"][c]["ocr"]["acc"] * 100 for c in iconds], PALETTE["qwen"]),
        ("Doc-VQA (n=200)", [t2["conditions"][c]["doc"]["acc"] * 100 for c in iconds], PALETTE["internvl"]),
        ("KIE (n=200)", [t2["conditions"][c]["kie"]["acc"] * 100 for c in iconds], PALETTE["mono"]),
        ("COCO VQA (n=1000)", [t2["conditions"][c]["coco_all"]["acc"] * 100 for c in iconds], PALETTE["green"]),
    ]
    for idx, (lbl, vals, col) in enumerate(iseries):
        bars = ax.bar(ix + (idx - 1.5) * w2, vals, width=w2, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for bi, b in enumerate(bars):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.9, f"{vals[bi]:.1f}",
                    ha="center", va="bottom", fontsize=7.0, color=col, fontweight="bold")
    ax.set_xticks(ix)
    ax.set_xticklabels(ixlabels)
    ax.set_ylim(48, 102)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("B. Test 2: InternVL3.5-8B-Flash\n(Router recovers 85.5% of OCR loss)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=2, fontsize=7.2)
    ax.annotate("force_64: -6.2 pp OCR\n(p=5.8e-11), -16 pp Doc/KIE",
                xy=(2 - 1.5 * w2, 75.5), xytext=(0.68, 52.0),
                fontsize=7.3, color=PALETTE["dark"],
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7E6", ec=PALETTE["internvl"], lw=0.8),
                arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.9))

    # --- Panel C: Test 3 Mono-InternVL-2B Expert Swap ---
    ax = axes[2]
    t3 = data["tests"]["mono_internvl_2b"]
    mconds = ["base", "text_ffn_from_16", "text_ffn_from_12", "text_ffn_from_8"]
    mxlabels = ["base", "L=16", "L=12", "L=8"]
    mx = np.arange(len(mconds))
    ax.plot(mx, [t3["conditions"][c]["coco_binary"]["acc"] * 100 for c in mconds],
            marker="o", lw=2.2, color=PALETTE["green"], label="COCO Binary (n=600)")
    ax.plot(mx, [t3["conditions"][c]["coco_open"]["acc"] * 100 for c in mconds],
            marker="s", lw=2.2, color=PALETTE["qwen"], label="COCO Open Name (n=400)")
    ax.plot(mx, [t3["conditions"][c]["ocr"]["acc"] * 100 for c in mconds],
            marker="D", lw=2.2, color=PALETTE["mono"], label="OCRBench (n=1000)")
    ax.plot(mx, [VLVIZ_INTERNAL["mono_internvl_2b"][c]["final_f1"] * 100 for c in mconds],
            marker="^", lw=2.0, ls="--", color=PALETTE["purple"], label="VLViz llm.24 F1 (probe)")
    ax.plot(mx, [VLVIZ_INTERNAL["mono_internvl_2b"][c]["peak_lens_text"] * 1000 for c in mconds],
            marker="v", lw=1.8, ls=":", color=PALETTE["internvl"], label="VLViz lens_text (×10)")
    ax.set_xticks(mx)
    ax.set_xticklabels(mxlabels)
    ax.set_ylim(-5, 108)
    ax.set_ylabel("Accuracy / Probe F1 (%)  [lens_text ×10]")
    ax.set_title("C. Test 3: Mono-InternVL-2B FFN Swap\n(L=16: F1 rises +12.3pp, OCR drops -36.6pp)")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.0)
    ax.annotate("F1 RISES\n35.9→48.2%", xy=(1, 48.24), xytext=(1.95, 76.0),
                fontsize=7.4, color=PALETTE["purple"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE["purple"], lw=0.7),
                arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.0))
    ax.annotate("L=16: OCR -36.6pp\nOpen -16.0pp | Bin -0.3pp", xy=(1, 33.9), xytext=(1.55, 29.0),
                fontsize=7.0, color=PALETTE["mono"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFF0EB", ec=PALETTE["mono"], lw=0.8),
                arrowprops=dict(arrowstyle="->", color=PALETTE["mono"], lw=0.9))

    fig.suptitle("Same-Weights Causal Behavioral Validation Across Three VLViz Interventions (OCRBench 1k + COCO VQA 1k)",
                 fontsize=12.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGS / "fig1_overview_three_tests.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def plot_fig2_qwen_deepstack(data: dict[str, Any]) -> None:
    """Test 1 Qwen3-VL-8B DeepStack truncation audit and category-level dissection."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=180)
    t1 = data["tests"]["qwen3vl_8b"]
    conds = ["base", "mean_ds0", "mean_ds1", "mean_ds2", "mean_all"]
    labels = ["base", "mean_ds0", "mean_ds1", "mean_ds2", "mean_all"]

    # Panel A: e003 (max=64) vs e007 (max=256) Doc-VQA and raw vs spliced 1k OCRBench
    ax = axes[0]
    x = np.arange(len(conds))
    w = 0.20
    doc64 = [t1["conditions"][c]["doc64"]["acc"] * 100 for c in conds]
    doc256 = [t1["conditions"][c]["doc256"]["acc"] * 100 for c in conds]
    raw1k = [t1["conditions"][c]["ocr_raw"]["acc"] * 100 for c in conds]
    spl1k = [t1["conditions"][c]["ocr_spliced"]["acc"] * 100 for c in conds]
    b1 = ax.bar(x - 1.5 * w, doc64, w, label="Doc-VQA max=64 (e003, ~85% trunc)", color="#BBBBBB", edgecolor="white")
    b2 = ax.bar(x - 0.5 * w, doc256, w, label="Doc-VQA max=256 (e007, ~7% trunc)", color=PALETTE["internvl"], edgecolor="white")
    b3 = ax.bar(x + 0.5 * w, raw1k, w, label="OCRBench 1k raw (e003)", color=PALETTE["sky"], edgecolor="white")
    b4 = ax.bar(x + 1.5 * w, spl1k, w, label="OCRBench 1k spliced (e003+e007)", color=PALETTE["qwen"], edgecolor="white")
    for bars, col in [(b2, "#9A6700"), (b4, PALETTE["qwen"])]:
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7.1, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(58, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. Doc-VQA Truncation Audit (e003 vs e007)\n& Unconfounded Spliced 1k OCRBench")
    ax.grid(True, axis="y")
    ax.legend(loc="lower left", fontsize=7.6)
    ax.annotate("Spliced mean_all:\n-1.90 pp (p=0.0145)", xy=(4 + 1.5 * w, spl1k[4]),
                xytext=(2.35, 76.5), fontsize=7.8, color=PALETTE["qwen"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#EEF7FC", ec=PALETTE["qwen"], lw=0.8),
                arrowprops=dict(arrowstyle="->", color=PALETTE["qwen"], lw=1.0))

    # Panel B: Per-category deltas (mean_ds0 vs mean_all) on spliced OCRBench + COCO
    ax = axes[1]
    cat_order = [
        ("Digit String Recognition", "Digit String (n=50)"),
        ("Non-Semantic Text Recognition", "Non-Semantic (n=50)"),
        ("Handwritten Mathematical Expression Recognition", "HMER (n=100)"),
        ("Regular Text Recognition", "Regular Text (n=50)"),
        ("Key Information Extraction", "KIE (n=200)"),
        ("Artistic Text Recognition", "Artistic Text (n=50)"),
        ("Doc-oriented VQA", "Doc-VQA max256 (n=200)"),
        ("Scene Text-centric VQA", "Scene Text VQA (n=200)"),
        ("Irregular Text Recognition", "Irregular Text (n=50)"),
        ("Handwriting Recognition", "Handwriting (n=50)"),
    ]
    y = np.arange(len(cat_order) + 2)
    ylabels = [short for _, short in cat_order] + ["COCO Small (n=500)", "COCO Coarse (n=500)"]
    d_ds0 = []
    d_all = []
    for cat, _ in cat_order:
        base_v = t1["categories_spliced"][cat]["base"]
        d_ds0.append((t1["categories_spliced"][cat]["mean_ds0"] - base_v) * 100)
        d_all.append((t1["categories_spliced"][cat]["mean_all"] - base_v) * 100)
    d_ds0.extend([t1["deltas_vs_base"]["mean_ds0"]["coco_small"]["delta"] * 100,
                  t1["deltas_vs_base"]["mean_ds0"]["coco_coarse"]["delta"] * 100])
    d_all.extend([t1["deltas_vs_base"]["mean_all"]["coco_small"]["delta"] * 100,
                  t1["deltas_vs_base"]["mean_all"]["coco_coarse"]["delta"] * 100])

    h = 0.36
    ax.axvline(0, color="#333333", lw=1.0)
    ax.barh(y + h / 2, d_ds0, height=h, color=PALETTE["sky"], label="mean_ds0 (eliminates llm.1 R²_detail spike)")
    ax.barh(y - h / 2, d_all, height=h, color=PALETTE["mono"], label="mean_all (all 3 DeepStack branches)")
    for yi, (v0, va) in enumerate(zip(d_ds0, d_all)):
        if abs(va) >= 5.0:
            ax.text(va - 0.5, yi - h / 2, f"{va:+.1f} pp", ha="right", va="center",
                    fontsize=7.6, color=PALETTE["mono"], fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(-25.5, 6.0)
    ax.set_xlabel("Accuracy Delta vs base (percentage points)")
    ax.set_title("B. Category-Level Super-Additivity:\nSingle ds.0 Null vs mean_all Character-Boundary Collapse")
    ax.grid(True, axis="x")
    ax.legend(loc="lower left", fontsize=7.6)

    fig.suptitle("Test 1 DeepStack Dissection (Qwen3-VL-8B): Transient Early Detail Is Redundant Alone, Necessary Collectively for Uncontextualized Sequences",
                 fontsize=10.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGS / "fig2_qwen_deepstack_dissection.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def plot_fig3_internvl_router(data: dict[str, Any]) -> None:
    """Test 2 InternVL3.5-8B-Flash category recovery and content-adaptive router scatter."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), dpi=180)
    t2 = data["tests"]["internvl35_8b_flash"]

    # Panel A: Grouped accuracy by OCRBench macro-group + COCO strata
    ax = axes[0]
    groups = [
        ("Doc-VQA\n(n=200)", t2["conditions"]["force_256"]["doc"]["acc"], t2["conditions"]["router"]["doc"]["acc"], t2["conditions"]["force_64"]["doc"]["acc"]),
        ("KIE\n(n=200)", t2["conditions"]["force_256"]["kie"]["acc"], t2["conditions"]["router"]["kie"]["acc"], t2["conditions"]["force_64"]["kie"]["acc"]),
        ("Scene VQA\n(n=200)", t2["categories"]["Scene Text-centric VQA"]["force_256"], t2["categories"]["Scene Text-centric VQA"]["router"], t2["categories"]["Scene Text-centric VQA"]["force_64"]),
        ("TextRec+HMER\n(n=400)", t2["conditions"]["force_256"]["textrec_hmer"]["acc"], t2["conditions"]["router"]["textrec_hmer"]["acc"], t2["conditions"]["force_64"]["textrec_hmer"]["acc"]),
        ("COCO Small\n(n=500)", t2["conditions"]["force_256"]["coco_small"]["acc"], t2["conditions"]["router"]["coco_small"]["acc"], t2["conditions"]["force_64"]["coco_small"]["acc"]),
        ("COCO Coarse\n(n=500)", t2["conditions"]["force_256"]["coco_coarse"]["acc"], t2["conditions"]["router"]["coco_coarse"]["acc"], t2["conditions"]["force_64"]["coco_coarse"]["acc"]),
    ]
    x = np.arange(len(groups))
    w = 0.25
    v256 = [g[1] * 100 for g in groups]
    vrtr = [g[2] * 100 for g in groups]
    v64 = [g[3] * 100 for g in groups]
    ax.bar(x - w, v256, w, label="force_256 (0% comp)", color=PALETTE["qwen"], edgecolor="white")
    ax.bar(x, vrtr, w, label="router (adaptive)", color=PALETTE["green"], edgecolor="white")
    ax.bar(x + w, v64, w, label="force_64 (100% comp)", color=PALETTE["mono"], edgecolor="white")
    for i in (0, 1):
        rec = (vrtr[i] - v64[i]) / max(v256[i] - v64[i], 1e-6) * 100
        ax.text(x[i], max(v256[i], vrtr[i]) + 1.5, f"{rec:.0f}% rec",
                ha="center", va="bottom", fontsize=7.8, color=PALETTE["green"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.4)
    ax.set_ylim(55, 96)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. Uniform 4× Compression Breaks Dense Layouts\nWhile Adaptive Router Recovers 81–103%")
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel B: Content-adaptive scatter — force_64 drop vs router tile compression fraction
    ax = axes[1]
    short_map = {
        "Doc-oriented VQA": "Doc-VQA",
        "Key Information Extraction": "KIE",
        "Scene Text-centric VQA": "Scene VQA",
        "Handwritten Mathematical Expression Recognition": "HMER",
        "Regular Text Recognition": "Regular",
        "Irregular Text Recognition": "Irregular",
        "Artistic Text Recognition": "Artistic",
        "Handwriting Recognition": "Handwriting",
        "Digit String Recognition": "Digit Str",
        "Non-Semantic Text Recognition": "Non-Sem",
    }
    xs, ys, ns, lbls, cols = [], [], [], [], []
    for cat, short in short_map.items():
        cinfo = t2["categories"][cat]
        xs.append(cinfo["delta_f64"]["delta"] * 100)
        ys.append(cinfo["router_comp_frac"] * 100)
        ns.append(cinfo["n"])
        lbls.append(short)
        cols.append(PALETTE["mono"] if cinfo["delta_f64"]["delta"] < -0.05 else PALETTE["qwen"])
    # Add COCO VQA point
    xs.append(t2["deltas_vs_f256"]["force_64"]["coco_all"]["delta"] * 100)
    ys.append(52.49)  # exact e004 COCO router tile compression fraction
    ns.append(1000)
    lbls.append("COCO VQA (1k)")
    cols.append(PALETTE["green"])

    xs_arr, ys_arr = np.array(xs), np.array(ys)
    r_val, p_val = pearsonr(xs_arr, ys_arr)
    rho_val, sp_val = spearmanr(xs_arr, ys_arr)

    sizes = [45 + 0.14 * n for n in ns]
    ax.scatter(xs_arr, ys_arr, s=sizes, c=cols, alpha=0.88, edgecolors="#222222", linewidth=0.8, zorder=3)
    ax.axvline(0, color="#888888", ls="--", lw=0.9)
    offsets = {
        "Doc-VQA": (1.8, -5.0),
        "KIE": (1.6, 5.5),
        "HMER": (-4.5, 4.5),
        "Scene VQA": (1.4, -3.5),
        "Regular": (-5.5, 5.5),
        "Irregular": (1.6, 4.5),
        "Non-Sem": (1.6, -4.5),
        "Artistic": (-5.8, -3.5),
        "Handwriting": (-6.8, -4.0),
        "Digit Str": (-2.5, 7.5),
        "COCO VQA (1k)": (-7.2, 4.0),
    }
    for xv, yv, lb in zip(xs_arr, ys_arr, lbls):
        dx, dy = offsets.get(lb, (0.6, 2.0))
        ax.annotate(lb, xy=(xv, yv), xytext=(xv + dx, yv + dy), fontsize=7.6, color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
    ax.set_xlim(-18.5, 7.5)
    ax.set_ylim(-2, 88)
    ax.set_xlabel("Uniform force_64 Accuracy Drop vs force_256 (pp)")
    ax.set_ylabel("Native Router Tile Compression Fraction (%)")
    ax.set_title("B. Router Spares Dense-Layout Tasks (Doc/KIE 16–22%)\nWhile Compressing Cropped Text & COCO (53–76%)")
    ax.grid(True)

    fig.suptitle("Test 2 Adaptive Compression Dissection (InternVL3.5-8B-Flash): Content-Adaptive Protection Explains 85.5% OCR Recovery",
                 fontsize=11.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGS / "fig3_internvl_router_adaptivity.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def plot_fig4_correlations(data: dict[str, Any]) -> None:
    """4-panel cross-intervention VLViz internal readout vs downstream behavior synthesis."""
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), dpi=180)
    rows = data["interventions"]

    model_style = {
        "qwen3vl_8b": (PALETTE["qwen"], "o", "Qwen3-VL-8B (DeepStack)"),
        "internvl35_8b_flash": (PALETTE["internvl"], "s", "InternVL3.5-Flash (Compression)"),
        "mono_internvl_2b": (PALETTE["mono"], "D", "Mono-InternVL-2B (FFN Swap)"),
    }
    short_tag = {
        "mean_ds0": "ds0", "mean_ds1": "ds1", "mean_ds2": "ds2", "mean_all": "ds_all",
        "force_64": "f64", "router": "router",
        "text_ffn_from_16": "L=16", "text_ffn_from_12": "L=12", "text_ffn_from_8": "L=8",
    }

    def scatter_panel(ax, xk: str, yk: str, xlabel: str, ylabel: str, title: str,
                      x_scale: float = 100.0, y_scale: float = 100.0,
                      offsets: dict[str, tuple[float, float]] | None = None,
                      highlight_dissoc: bool = False):
        xs = np.array([r[xk] * x_scale for r in rows])
        ys = np.array([r[yk] * y_scale for r in rows])
        r_all, p_all = pearsonr(xs, ys)
        rho_all, sp_all = spearmanr(xs, ys)
        ax.axhline(0, color="#999999", ls="--", lw=0.9)
        ax.axvline(0, color="#999999", ls="--", lw=0.9)
        for m, (col, mk, mlabel) in model_style.items():
            sub = [r for r in rows if r["model"] == m]
            ax.scatter([r[xk] * x_scale for r in sub], [r[yk] * y_scale for r in sub],
                       c=col, marker=mk, s=75, edgecolors="#222222", linewidth=0.8, label=mlabel, zorder=4)
        for r in rows:
            tag = short_tag[r["condition"]]
            xv, yv = r[xk] * x_scale, r[yk] * y_scale
            dx, dy = (offsets or {}).get(tag, (0.8, 1.5))
            ax.annotate(tag, xy=(xv, yv), xytext=(xv + dx, yv + dy), fontsize=8.0,
                        fontweight="bold" if tag in ("L=16", "L=12", "ds0", "ds_all", "f64") else "normal",
                        color=model_style[r["model"]][0])
        if highlight_dissoc:
            rect = mpatches.FancyBboxPatch((6.5, -72), 7.8, 42, boxstyle="round,pad=0.3",
                                           fc="#FFF0EB", ec=PALETTE["mono"], ls="--", lw=1.0, alpha=0.65, zorder=1)
            ax.add_patch(rect)
            ax.text(10.4, -27.5, "Dissociation zone:\nF1 rises, OCR collapses",
                    ha="center", va="bottom", fontsize=7.6, color=PALETTE["mono"], fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\n(n=9: r={r_all:+.2f} [p={p_all:.3g}], ρ={rho_all:+.2f} [p={sp_all:.3g}])")
        ax.grid(True)

    # Panel A: Δ Final-layer Semantic F1 vs Δ OCRBench
    scatter_panel(
        axes[0, 0], "d_final_f1", "d_ocr",
        "Δ Final-Layer Linear Semantic Probe F1 (pp)",
        "Δ OCRBench Accuracy (pp)",
        "A. Final Linear Semantic F1 Dissociates From Generation",
        offsets={
            "L=16": (-3.2, 4.0), "L=12": (-3.2, 4.0), "L=8": (1.2, 3.0),
            "f64": (-3.2, -7.0), "router": (1.0, -6.5),
            "ds_all": (1.2, -10.5), "ds0": (1.1, 3.5), "ds1": (-3.5, 3.5), "ds2": (-2.5, -7.5),
        },
        highlight_dissoc=True,
    )
    axes[0, 0].set_xlim(-11.0, 15.8)
    axes[0, 0].set_ylim(-78, 14)
    axes[0, 0].legend(loc="center left", bbox_to_anchor=(0.01, 0.42), fontsize=7.6)

    # Panel B: Relative Δ Peak Text-Lens Top-5 Hit vs Δ OCRBench
    scatter_panel(
        axes[0, 1], "rel_peak_lens_text", "d_ocr",
        "Relative Δ Peak Text-Lens Verbalizability (%)",
        "Δ OCRBench Accuracy (pp)",
        "B. Vocabulary Accessibility Tracks Generation Monotonically",
        offsets={
            "L=16": (4.0, 2.5), "L=12": (5.0, 3.0), "L=8": (5.0, -5.5),
            "f64": (-11.0, -7.5), "router": (3.0, 4.0),
            "ds_all": (-14.0, -9.5), "ds0": (-14.0, 5.5), "ds1": (-2.5, 6.0), "ds2": (-2.5, -9.0),
        },
    )
    axes[0, 1].set_xlim(-112, 24)
    axes[0, 1].set_ylim(-78, 14)

    # Panel C: Early Δ R²_detail vs Δ TextRec+HMER (non-Mono dense interventions + Mono context)
    ax = axes[1, 0]
    dense_rows = [r for r in rows if r["model"] != "mono_internvl_2b"]
    xs_d = np.array([r["d_early_r2_detail"] * 100 for r in dense_rows])
    ys_d = np.array([r["d_textrec_hmer"] * 100 for r in dense_rows])
    xs_m = np.array([r["d_mid_r2_detail"] * 100 for r in dense_rows])
    r_early, p_early = pearsonr(xs_d, ys_d)
    r_mid, p_mid = pearsonr(xs_m, ys_d)
    ax.axhline(0, color="#999999", ls="--", lw=0.9)
    ax.axvline(0, color="#999999", ls="--", lw=0.9)
    for r in dense_rows:
        col, mk, _ = model_style[r["model"]]
        tag = short_tag[r["condition"]]
        ax.scatter(r["d_mid_r2_detail"] * 100, r["d_textrec_hmer"] * 100, c=col, marker=mk, s=85,
                   edgecolors="#222222", linewidth=0.8, zorder=4)
        # Also draw hollow early marker for mean_ds0 to show llm.1 -> llm.5 bounce!
        if tag == "ds0":
            ax.scatter(r["d_early_r2_detail"] * 100, r["d_textrec_hmer"] * 100, facecolors="none",
                       edgecolors=col, marker="o", s=85, linewidth=1.6, zorder=4)
            ax.annotate("", xy=(r["d_mid_r2_detail"] * 100, r["d_textrec_hmer"] * 100),
                        xytext=(r["d_early_r2_detail"] * 100, r["d_textrec_hmer"] * 100),
                        arrowprops=dict(arrowstyle="->", color=col, ls="--", lw=1.1))
            ax.text(-16.7, 0.75, "ds0 @ llm.1\n(-16.7 pp)", ha="center", va="bottom", fontsize=7.5, color=col)
            ax.text(-7.5, 0.75, "ds0 @ llm.5\n(ds.1 bounce)", ha="center", va="bottom", fontsize=7.5, color=col, fontweight="bold")
        elif tag == "ds_all":
            ax.annotate("ds_all (-5.0 pp,\np=8.2e-4)", xy=(r["d_mid_r2_detail"] * 100, r["d_textrec_hmer"] * 100),
                        xytext=(-14.5, -3.7), fontsize=7.8, color=col, fontweight="bold")
        elif tag == "f64":
            ax.annotate("f64 (TextRec -0.3pp;\nDoc/KIE -16pp!)", xy=(r["d_mid_r2_detail"] * 100, r["d_textrec_hmer"] * 100),
                        xytext=(-10.8, -2.5), fontsize=7.6, color=col, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=col, lw=0.9))
        elif tag == "router":
            ax.annotate("router", xy=(r["d_mid_r2_detail"] * 100, r["d_textrec_hmer"] * 100),
                        xytext=(-5.5, -1.6), fontsize=7.8, color=col)
        elif tag == "ds1":
            ax.annotate("ds1", xy=(r["d_mid_r2_detail"] * 100, r["d_textrec_hmer"] * 100),
                        xytext=(r["d_mid_r2_detail"] * 100 - 0.6, r["d_textrec_hmer"] * 100 + 0.45),
                        fontsize=7.8, color=col)
        else:
            ax.annotate(tag, xy=(r["d_mid_r2_detail"] * 100, r["d_textrec_hmer"] * 100),
                        xytext=(r["d_mid_r2_detail"] * 100 - 0.6, r["d_textrec_hmer"] * 100 - 0.70),
                        fontsize=7.8, color=col)
    ax.set_xlim(-19.5, 3.0)
    ax.set_ylim(-6.2, 2.2)
    ax.set_xlabel("Δ Mid-Early Dense Detail R²_detail at llm.5 (pp)  [hollow = llm.1]")
    ax.set_ylabel("Δ Pure TextRec+HMER Accuracy (pp)")
    ax.set_title(f"C. Dense Detail vs Pure Reading (Test 1 & 2, n=6)\n(llm.5 r={r_mid:+.2f} [p={p_mid:.3g}] vs transient llm.1 r={r_early:+.2f})")
    ax.grid(True)

    # Panel D: Mechanistic Spotlight — Mono-InternVL-2B at L=16
    ax = axes[1, 1]
    metrics = [
        ("VLViz llm.24\nMacro-F1", +12.37, PALETTE["purple"], "Probe ↑"),
        ("VLViz llm.24\nLocal Margin", +3.02, PALETTE["purple"], "Probe ↑"),
        ("VLViz llm.18\nText Lens", -3.83, PALETTE["internvl"], "Lens ↓\n(-39% rel)"),
        ("VLViz llm.24\nLogit Lens", -2.33, PALETTE["internvl"], "Lens ↓\n(-84% rel)"),
        ("COCO Binary\n(n=600)", -0.33, PALETTE["green"], "p=0.50\n(598/600 eq)"),
        ("COCO Open\nName (n=400)", -16.00, PALETTE["qwen"], "p=2.1e-11"),
        ("OCRBench\n(n=1000)", -36.60, PALETTE["mono"], "p=4.8e-89"),
    ]
    mx = np.arange(len(metrics))
    vals = [m[1] for m in metrics]
    cols = [m[2] for m in metrics]
    bars = ax.bar(mx, vals, color=cols, edgecolor="white", width=0.62)
    ax.axhline(0, color="#222222", lw=1.0)
    ax.axvline(3.5, color="#888888", ls=":", lw=1.2)
    for b, (lbl, v, col, note) in zip(bars, metrics):
        if v >= 0:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:+.1f}pp\n{note}",
                    ha="center", va="bottom", fontsize=7.1, color=col, fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width() / 2, v - 1.0, f"{v:+.1f}pp\n{note}",
                    ha="center", va="top", fontsize=7.1, color=col, fontweight="bold")
    ax.text(1.5, 19.8, "Internal VLViz Readouts", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#444444")
    ax.text(5.0, 19.8, "Downstream Generation", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#444444")
    ax.set_xticks(mx)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=7.6)
    ax.set_ylim(-48, 22)
    ax.set_ylabel("Delta: text_ffn_from_16 minus base (pp)")
    ax.set_title("D. Sharpest Causal Dissociation (Mono-InternVL L=16):\nVerification Intact, Lexical Emission Collapses With Lens")
    ax.grid(True, axis="y")

    fig.suptitle("Cross-Intervention Causal Link Between VLViz Internal Readouts and Downstream Generation (n = 9 Same-Weights Interventions)",
                 fontsize=11.6, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIGS / "fig4_readout_vs_behavior_correlations.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    data = analyze_all()
    plot_fig1_overview(data)
    plot_fig2_qwen_deepstack(data)
    plot_fig3_internvl_router(data)
    plot_fig4_correlations(data)

    # Print key cross-intervention correlation table for REPORT.md verification
    print("\n=== Cross-Intervention Correlations (all n=9) ===")
    c9 = data["correlations"]["all_9"]
    for ik in ["d_final_f1", "d_final_margin", "d_mid_f1", "d_peak_lens_text", "rel_peak_lens_text",
               "d_peak_lens_tobj", "d_final_lens_logit", "rel_final_lens_logit", "d_early_r2_detail", "d_mid_r2_detail"]:
        vals = []
        for bk in ["d_ocr", "d_coco", "d_coco_open", "d_coco_small"]:
            d = c9[ik][bk]
            vals.append(f"{bk}: r={d['pearson_r']:+.3f}(p={d['pearson_p']:.3g}) rho={d['spearman_rho']:+.3f}")
        print(f"{ik:20s} | " + " | ".join(vals))

    print("\n=== Dense-Only Correlations (Qwen + InternVL, n=6) ===")
    c6 = data["correlations"]["dense_6_qwen_internvl"]
    for ik in ["d_early_r2_detail", "d_mid_r2_detail", "d_early_r2_mean", "d_mid_f1", "d_final_f1"]:
        vals = []
        for bk in ["d_ocr", "d_textrec_hmer", "d_coco_small"]:
            d = c6[ik][bk]
            vals.append(f"{bk}: r={d['pearson_r']:+.3f}(p={d['pearson_p']:.3g}) rho={d['spearman_rho']:+.3f}")
        print(f"{ik:20s} | " + " | ".join(vals))


if __name__ == "__main__":
    main()
