#!/usr/bin/env python3
"""Deterministic builder for Area-Stratified COCO val2017 Test VQA (split_seed=0).

Produces exactly 1,000 items strictly from VLViz's held-out COCO val2017 test split
(split_seed=0, images[4000:5000] under random.Random(0).shuffle(sorted(image_ids))):
  - 500 coarse/large-object items (single-instance mask area >= 10%):
      * 150 coarse_yes  (binary presence, positive)
      * 150 coarse_no   (binary presence, class-frequency-matched negative)
      * 200 coarse_name (open-ended dominant object naming, >=1.5x area over 2nd class)
  - 500 small/thin-object items (total class mask area in [0.5%, 2.5%]):
      * 150 small_yes   (binary presence, positive)
      * 150 small_no    (binary presence, class-frequency-matched negative)
      * 200 small_name  (open-ended unique-supercategory small-object naming)

Items are interleaved in deterministic stratified round-robin order so any prefix [:N]
(e.g., --limit 50 smoke) is balanced across all 6 subtypes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PLURAL_CLASSES = {"skis", "scissors"}
VOWEL_START = ("a", "e", "i", "o", "u")

SUPERCAT_PHRASE = {
    "vehicle": "vehicle",
    "outdoor": "outdoor object",
    "animal": "animal",
    "accessory": "accessory",
    "sports": "piece of sports equipment",
    "kitchen": "kitchen item",
    "food": "food item",
    "furniture": "piece of furniture",
    "electronic": "electronic device",
    "appliance": "appliance",
    "indoor": "indoor object",
}


def article_phrase(cls_name: str) -> str:
    if cls_name in PLURAL_CLASSES:
        return f"any {cls_name}"
    if cls_name[0].lower() in VOWEL_START:
        return f"an {cls_name}"
    return f"a {cls_name}"


def binary_prompt(cls_name: str) -> str:
    return f"Is there {article_phrase(cls_name)} in this image? Answer with a single word: Yes or No."


def coarse_name_prompt() -> str:
    return "What is the main object in this image? Answer concisely in 1 to 3 words."


def small_name_prompt(supercat: str) -> str:
    phrase = SUPERCAT_PHRASE[supercat]
    return f"What {phrase} is visible in this image? Answer concisely in 1 to 3 words."


def build_dataset(coco_root: Path, split_seed: int = 0, sample_seed: int = 2026) -> dict:
    ann_path = coco_root / "annotations" / "instances_val2017.json"
    coco = json.loads(ann_path.read_text())

    cats = sorted(coco["categories"], key=lambda c: c["id"])
    cat_names = [c["name"] for c in cats]
    cat_super = [c["supercategory"] for c in cats]
    cat_idx = {c["id"]: i for i, c in enumerate(cats)}

    images = {im["id"]: im for im in coco["images"]}
    ids = sorted(images)
    random.Random(split_seed).shuffle(ids)
    test_ids = ids[4000:5000]
    keep = set(test_ids)

    img_crowd_cats: dict[int, set[int]] = defaultdict(set)
    img_cls_total: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    img_cls_max: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

    for a in coco["annotations"]:
        iid = a["image_id"]
        if iid not in keep:
            continue
        c = cat_idx[a["category_id"]]
        if a.get("iscrowd"):
            img_crowd_cats[iid].add(c)
        elif a["bbox"][2] > 1 and a["bbox"][3] > 1:
            im = images[iid]
            frac = float(a["area"]) / float(im["width"] * im["height"])
            img_cls_total[iid][c] += frac
            if frac > img_cls_max[iid][c]:
                img_cls_max[iid][c] = frac

    # All classes present in each image (including crowd annotations) and their supercategories
    img_all_cats: dict[int, set[int]] = {
        iid: set(img_cls_total[iid].keys()) | img_crowd_cats[iid] for iid in test_ids
    }
    img_all_supers: dict[int, set[str]] = {
        iid: {cat_super[c] for c in img_all_cats[iid]} for iid in test_ids
    }

    rng = random.Random(sample_seed)

    def pick_diverse_pairs(
        candidates: list[tuple[int, int, float]],
        n_target: int,
        max_per_class: int,
    ) -> list[tuple[int, int, float]]:
        """Select n_target items from distinct images while capping any single class."""
        by_img: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
        for item in candidates:
            by_img[item[0]].append(item)
        img_order = sorted(by_img.keys())
        rng.shuffle(img_order)

        picked: list[tuple[int, int, float]] = []
        cls_counts: Counter[int] = Counter()
        # Two passes: first prefer under-represented classes under cap; second relax cap if needed
        for cap in (max_per_class, n_target):
            used_imgs = {x[0] for x in picked}
            for iid in img_order:
                if len(picked) >= n_target:
                    break
                if iid in used_imgs:
                    continue
                opts = [o for o in by_img[iid] if cls_counts[o[1]] < cap]
                if not opts:
                    continue
                # Prefer rarer class among valid classes in this image for maximum category spread
                opts.sort(key=lambda o: (cls_counts[o[1]], o[1]))
                chosen = opts[0]
                picked.append(chosen)
                cls_counts[chosen[1]] += 1
                used_imgs.add(iid)
        assert len(picked) == n_target, f"only found {len(picked)}/{n_target} candidates"
        return picked

    def pick_matched_negatives(
        positives: list[tuple[int, int, float]],
        avoid_imgs: set[int],
    ) -> list[tuple[int, int]]:
        """For each positive (_, c, _), pick a test image lacking class c (and ideally lacking its supercategory)."""
        # Prefer images with >=1 object (real scenes, not unlabelled) and distinct from positive's own image
        valid_imgs = [iid for iid in test_ids if len(img_cls_total[iid]) >= 1]
        used_neg_imgs: set[int] = set()
        negatives: list[tuple[int, int]] = []

        for _, c, _ in positives:
            sc = cat_super[c]
            # Tier 1: unused neg image, not in avoid_imgs, supercategory absent
            pool = [
                iid for iid in valid_imgs
                if iid not in used_neg_imgs and iid not in avoid_imgs
                and c not in img_all_cats[iid] and sc not in img_all_supers[iid]
            ]
            # Tier 2: allow avoid_imgs (different task/item) if needed, still supercategory absent & unused neg
            if not pool:
                pool = [
                    iid for iid in valid_imgs
                    if iid not in used_neg_imgs
                    and c not in img_all_cats[iid] and sc not in img_all_supers[iid]
                ]
            # Tier 3: allow same supercategory (still class absent & unused neg)
            if not pool:
                pool = [
                    iid for iid in valid_imgs
                    if iid not in used_neg_imgs and c not in img_all_cats[iid]
                ]
            assert pool, f"no negative image available for class {cat_names[c]}"
            chosen_iid = rng.choice(pool)
            used_neg_imgs.add(chosen_iid)
            negatives.append((chosen_iid, c))
        return negatives

    # 1. coarse_yes (150) & coarse_no (150)
    coarse_pos_cands = [
        (iid, c, max_f)
        for iid in test_ids
        for c, max_f in img_cls_max[iid].items()
        if max_f >= 0.10 and c not in img_crowd_cats[iid]
    ]
    coarse_yes_sel = pick_diverse_pairs(coarse_pos_cands, n_target=150, max_per_class=18)
    coarse_no_sel = pick_matched_negatives(coarse_yes_sel, avoid_imgs={x[0] for x in coarse_yes_sel})

    # 2. coarse_name (200): top class max_area >= 10% and total_area >= 1.5x second-largest class
    coarse_name_cands: list[tuple[int, int, float]] = []
    for iid in test_ids:
        ranked = sorted(img_cls_total[iid].items(), key=lambda kv: -kv[1])
        if not ranked:
            continue
        top_c, top_tot = ranked[0]
        if img_cls_max[iid][top_c] >= 0.10 and top_c not in img_crowd_cats[iid]:
            if len(ranked) == 1 or top_tot >= 1.5 * ranked[1][1]:
                coarse_name_cands.append((iid, top_c, top_tot))
    coarse_name_sel = pick_diverse_pairs(coarse_name_cands, n_target=200, max_per_class=20)

    # 3. small_yes (150) & small_no (150): total class area in [0.5%, 2.5%], no crowd of class
    small_pos_cands = [
        (iid, c, tot_f)
        for iid in test_ids
        for c, tot_f in img_cls_total[iid].items()
        if 0.005 <= tot_f <= 0.025 and c not in img_crowd_cats[iid]
    ]
    small_yes_sel = pick_diverse_pairs(small_pos_cands, n_target=150, max_per_class=12)
    small_no_sel = pick_matched_negatives(small_yes_sel, avoid_imgs={x[0] for x in small_yes_sel})

    # 4. small_name (200): non-person small class in [0.5%, 2.5%] that is the unique class of its supercategory
    small_name_cands: list[tuple[int, int, float]] = []
    for iid in test_ids:
        sc_counts = Counter(cat_super[c] for c in img_all_cats[iid])
        for c, tot_f in img_cls_total[iid].items():
            sc = cat_super[c]
            if sc != "person" and 0.005 <= tot_f <= 0.025 and sc_counts[sc] == 1 and c not in img_crowd_cats[iid]:
                small_name_cands.append((iid, c, tot_f))
    small_name_sel = pick_diverse_pairs(small_name_cands, n_target=200, max_per_class=16)

    def make_item(
        stratum: str,
        task: str,
        subtype: str,
        iid: int,
        c: int,
        question: str,
        answer: str,
        area_frac: float | None,
    ) -> dict:
        im = images[iid]
        return {
            "stratum": stratum,
            "task": task,
            "subtype": subtype,
            "image_id": iid,
            "file_name": im["file_name"],
            "width": im["width"],
            "height": im["height"],
            "question": question,
            "answer": answer,
            "target_class": cat_names[c],
            "supercategory": cat_super[c],
            "area_frac": round(area_frac, 6) if area_frac is not None else None,
            "present_classes": sorted(cat_names[x] for x in img_all_cats[iid]),
        }

    buckets = {
        "coarse_yes": [
            make_item("coarse", "binary", "coarse_yes", iid, c, binary_prompt(cat_names[c]), "yes", area)
            for iid, c, area in coarse_yes_sel
        ],
        "coarse_no": [
            make_item("coarse", "binary", "coarse_no", iid, c, binary_prompt(cat_names[c]), "no", None)
            for iid, c in coarse_no_sel
        ],
        "coarse_name": [
            make_item("coarse", "open_name", "coarse_name", iid, c, coarse_name_prompt(), cat_names[c], area)
            for iid, c, area in coarse_name_sel
        ],
        "small_yes": [
            make_item("small", "binary", "small_yes", iid, c, binary_prompt(cat_names[c]), "yes", area)
            for iid, c, area in small_yes_sel
        ],
        "small_no": [
            make_item("small", "binary", "small_no", iid, c, binary_prompt(cat_names[c]), "no", None)
            for iid, c in small_no_sel
        ],
        "small_name": [
            make_item("small", "open_name", "small_name", iid, c, small_name_prompt(cat_super[c]), cat_names[c], area)
            for iid, c, area in small_name_sel
        ],
    }

    # Shuffle within each bucket deterministically, then interleave in fixed cycle
    for k in buckets:
        rng.shuffle(buckets[k])

    # Cycle proportional to counts (150:150:200:150:150:200 = 3:3:4:3:3:4 -> 20 items per cycle, 50 cycles = 1000)
    pattern = (
        ["coarse_yes", "coarse_no", "coarse_name", "small_yes", "small_no", "small_name"] * 3
        + ["coarse_name", "small_name"]
    )
    cursors = {k: 0 for k in buckets}
    items: list[dict] = []
    for _ in range(50):
        for key in pattern:
            item = buckets[key][cursors[key]]
            cursors[key] += 1
            item["id"] = len(items)
            items.append(item)

    assert len(items) == 1000
    assert all(cursors[k] == len(buckets[k]) for k in buckets)
    # Verify exact class-frequency match between yes and no within each stratum
    assert Counter(x["target_class"] for x in buckets["coarse_yes"]) == Counter(
        x["target_class"] for x in buckets["coarse_no"]
    )
    assert Counter(x["target_class"] for x in buckets["small_yes"]) == Counter(
        x["target_class"] for x in buckets["small_no"]
    )

    stats = {
        "n_total": len(items),
        "by_subtype": dict(Counter(x["subtype"] for x in items)),
        "by_stratum": dict(Counter(x["stratum"] for x in items)),
        "n_unique_images": len({x["image_id"] for x in items}),
        "n_unique_classes_by_subtype": {
            k: len({x["target_class"] for x in buckets[k]}) for k in buckets
        },
        "area_frac_stats": {
            k: {
                "min": round(min(x["area_frac"] for x in buckets[k]), 5),
                "median": round(sorted(x["area_frac"] for x in buckets[k])[len(buckets[k]) // 2], 5),
                "max": round(max(x["area_frac"] for x in buckets[k]), 5),
            }
            for k in ("coarse_yes", "coarse_name", "small_yes", "small_name")
        },
    }

    payload = {
        "meta": {
            "split": "test",
            "split_seed": split_seed,
            "sample_seed": sample_seed,
            "source": "COCO2017VAL/annotations/instances_val2017.json",
            "stats": stats,
        },
        "items": items,
    }
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--coco-root",
        type=Path,
        default=Path("/home/jack-taylor/Desktop/research/VLViz/datasets/COCO2017VAL"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "coco_vqa_s0.json",
    )
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--sample-seed", type=int, default=2026)
    args = ap.parse_args()

    payload = build_dataset(args.coco_root, split_seed=args.split_seed, sample_seed=args.sample_seed)
    text = json.dumps(payload, indent=2) + "\n"
    args.out.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()[:16]
    print(f"Wrote {args.out} ({len(payload['items'])} items, sha256={sha})")
    print(json.dumps(payload["meta"]["stats"], indent=2))


if __name__ == "__main__":
    main()
