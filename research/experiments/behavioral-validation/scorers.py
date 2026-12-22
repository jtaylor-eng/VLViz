"""Official OCRBench and Area-Stratified COCO Test VQA scorers.

Zero third-party dependencies so every model venv and CPU analysis script can import this directly.
"""

from __future__ import annotations

import re
from collections import defaultdict

# Official OCRBench category list (10 categories, 1,000 total items).
OCRBENCH_CATEGORIES = (
    "Regular Text Recognition",
    "Irregular Text Recognition",
    "Artistic Text Recognition",
    "Handwriting Recognition",
    "Digit String Recognition",
    "Non-Semantic Text Recognition",
    "Scene Text-centric VQA",
    "Doc-oriented VQA",
    "Key Information Extraction",
    "Handwritten Mathematical Expression Recognition",
)

# Exact SYNONYMS table from src/vlviz/data/coco.py plus standard irregular/morphological forms
# for open-ended COCO object naming.
COCO_SYNONYMS: dict[str, list[str]] = {
    "person": ["man", "woman", "people", "boy", "girl", "child", "children", "player", "men", "women", "human", "guy", "lady", "kid", "skier", "surfer", "skateboarder", "rider", "cyclist", "worker"],
    "bicycle": ["bike", "bicycles", "bikes", "cycle"],
    "car": ["cars", "vehicle", "taxi", "sedan", "suv", "automobile", "cab", "jeep"],
    "motorcycle": ["motorbike", "bike", "motorcycles", "motorbikes", "scooter", "moped"],
    "airplane": ["plane", "aircraft", "jet", "airplanes", "planes", "airliner"],
    "bus": ["buses", "coach", "trolley"],
    "train": ["trains", "locomotive", "subway", "tram"],
    "truck": ["trucks", "van", "pickup", "lorry", "semi", "fire truck", "firetruck"],
    "boat": ["boats", "ship", "ships", "kayak", "canoe", "sailboat", "yacht", "ferry", "raft"],
    "traffic light": ["traffic lights", "light", "signal", "stoplight", "traffic signal"],
    "fire hydrant": ["fire hydrants", "hydrant", "hydrants"],
    "stop sign": ["stop signs", "sign", "stop"],
    "parking meter": ["parking meters", "meter", "meters"],
    "bench": ["benches", "park bench"],
    "bird": ["birds", "pigeon", "duck", "goose", "seagull", "owl", "eagle", "parrot", "swan", "crow", "chicken", "rooster", "flamingo", "pelican"],
    "cat": ["cats", "kitten", "kittens", "feline"],
    "dog": ["dogs", "puppy", "puppies", "hound", "canine"],
    "horse": ["horses", "pony", "ponies", "foal", "mare", "stallion"],
    "sheep": ["lamb", "lambs", "ram", "ewe"],
    "cow": ["cows", "cattle", "bull", "calf", "ox", "heifer"],
    "elephant": ["elephants"],
    "bear": ["bears", "grizzly", "polar bear", "panda"],
    "zebra": ["zebras"],
    "giraffe": ["giraffes"],
    "backpack": ["backpacks", "rucksack", "knapsack", "bookbag"],
    "umbrella": ["umbrellas", "parasol"],
    "handbag": ["handbags", "bag", "bags", "purse", "purses", "tote"],
    "tie": ["ties", "necktie", "neckties", "bow tie", "bowtie"],
    "suitcase": ["suitcases", "luggage", "baggage", "briefcase"],
    "frisbee": ["frisbees", "flying disc"],
    "skis": ["ski", "skiis"],
    "snowboard": ["snowboards"],
    "sports ball": ["ball", "balls", "soccer ball", "basketball", "baseball", "tennis ball", "football", "volleyball", "rugby ball"],
    "kite": ["kites"],
    "baseball bat": ["baseball bats", "bat", "bats"],
    "baseball glove": ["baseball gloves", "glove", "gloves", "mitt", "baseball mitt"],
    "skateboard": ["skateboards"],
    "surfboard": ["surfboards", "board"],
    "tennis racket": ["tennis rackets", "racket", "rackets", "racquet", "tennis racquet"],
    "bottle": ["bottles", "water bottle", "wine bottle"],
    "wine glass": ["wine glasses", "glass", "glasses", "goblet"],
    "cup": ["cups", "mug", "mugs", "coffee cup", "teacup"],
    "fork": ["forks"],
    "knife": ["knives", "blade"],
    "spoon": ["spoons"],
    "bowl": ["bowls"],
    "banana": ["bananas"],
    "apple": ["apples"],
    "sandwich": ["sandwiches", "burger", "hamburger", "sub", "hoagie"],
    "orange": ["oranges", "tangerine", "citrus", "mandarin"],
    "broccoli": ["brocolli"],
    "carrot": ["carrots"],
    "hot dog": ["hot dogs", "hotdog", "hotdogs", "sausage", "frankfurter"],
    "pizza": ["pizzas", "pizza slice"],
    "donut": ["donuts", "doughnut", "doughnuts"],
    "cake": ["cakes", "cupcake", "cupcakes", "pastry", "pie"],
    "chair": ["chairs", "stool", "stools", "armchair", "seat"],
    "couch": ["couches", "sofa", "sofas", "loveseat", "settee"],
    "potted plant": ["potted plants", "plant", "plants", "houseplant", "flower pot", "flowerpot"],
    "bed": ["beds", "mattress", "bunk bed"],
    "dining table": ["dining tables", "table", "tables", "desk"],
    "toilet": ["toilets", "commode"],
    "tv": ["tvs", "television", "televisions", "monitor", "monitors", "screen", "flat screen"],
    "laptop": ["laptops", "computer", "computers", "notebook", "macbook"],
    "mouse": ["mice", "computer mouse"],
    "remote": ["remotes", "controller", "controllers", "remote control", "wii remote"],
    "keyboard": ["keyboards"],
    "cell phone": ["cell phones", "phone", "phones", "smartphone", "mobile phone", "cellphone", "iphone"],
    "microwave": ["microwaves", "microwave oven"],
    "oven": ["ovens", "stove", "range"],
    "toaster": ["toasters", "toaster oven"],
    "sink": ["sinks", "basin", "washbasin"],
    "refrigerator": ["refrigerators", "fridge", "fridges", "freezer"],
    "book": ["books", "novel", "magazine", "notebook", "textbook"],
    "clock": ["clocks", "watch", "clock tower", "wall clock", "alarm clock"],
    "vase": ["vases", "jar", "pitcher"],
    "scissors": ["scissor", "shears"],
    "teddy bear": ["teddy bears", "teddy", "bear", "stuffed animal", "plush"],
    "hair drier": ["hair dryer", "dryer", "hairdryer", "blow dryer"],
    "toothbrush": ["toothbrushes"],
}


def _fold_fullwidth_ascii(text: str) -> str:
    """Exact lmms-eval OCRBench helper: fold fullwidth ASCII and ideographic space."""
    folded = []
    for char in text:
        codepoint = ord(char)
        if 0xFF01 <= codepoint <= 0xFF5E:
            folded.append(chr(codepoint - 0xFEE0))
        elif codepoint == 0x3000:
            folded.append(" ")
        else:
            folded.append(char)
    return "".join(folded)


def score_ocrbench_item(prediction: str, answers: list[str] | str, dataset: str) -> int:
    """Exact official lmms-eval OCRBench scorer (returns 0 or 1)."""
    pred = prediction.strip()
    gt_list = answers if isinstance(answers, list) else [answers]

    if dataset == "HME100k":
        predict = pred.strip().replace("\n", " ").replace(" ", "")
        for gt in gt_list:
            answer = gt.strip().replace("\n", " ").replace(" ", "")
            if answer and answer in predict:
                return 1
        return 0

    predict = _fold_fullwidth_ascii(pred).lower().strip().replace("\n", " ")
    for gt in gt_list:
        answer = _fold_fullwidth_ascii(gt).lower().strip().replace("\n", " ")
        if answer and answer in predict:
            return 1
    return 0


def parse_binary_yes_no(prediction: str) -> str | None:
    """Parse a binary Yes/No response; returns 'yes', 'no', or None if unparseable/ambiguous."""
    text = prediction.strip().lower()
    if not text:
        return None
    # Strip leading punctuation/markdown
    cleaned = re.sub(r"^[^a-z]+", "", text)
    if re.match(r"^yes\b", cleaned):
        return "yes"
    if re.match(r"^no\b", cleaned):
        return "no"
    # Fallback: unambiguous single occurrence anywhere in short answer
    has_yes = bool(re.search(r"\byes\b", text))
    has_no = bool(re.search(r"\bno\b", text))
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    return None


def score_coco_vqa_item(prediction: str, item: dict) -> tuple[int, dict]:
    """Score one COCO VQA item (binary or open_name). Returns (0|1, details)."""
    task = item["task"]
    if task == "binary":
        parsed = parse_binary_yes_no(prediction)
        gt = item["answer"].strip().lower()
        return (1 if parsed == gt else 0), {"parsed": parsed, "unparseable": parsed is None}

    if task == "open_name":
        text = re.sub(r"[^a-z0-9\s-]", " ", prediction.lower()).replace("-", " ")
        text = re.sub(r"\s+", " ", text).strip()
        target = item["target_class"].lower()
        candidates = [target]
        if not target.endswith("s"):
            candidates.append(target + "s")
        candidates.extend(COCO_SYNONYMS.get(target, []))
        for cand in candidates:
            c_norm = re.sub(r"\s+", " ", cand.lower().replace("-", " ")).strip()
            if re.search(rf"(?:^|\b){re.escape(c_norm)}(?:\b|$)", text):
                return 1, {"matched": cand, "unparseable": False}
        return 0, {"matched": None, "unparseable": len(text) == 0}

    raise ValueError(f"unknown COCO VQA task {task!r}")


def summarize_ocrbench(records: list[dict]) -> dict:
    total = len(records)
    correct = sum(r["score"] for r in records)
    by_cat: dict[str, list[int]] = defaultdict(list)
    for r in records:
        by_cat[r["question_type"]].append(r["score"])
    cat_summary = {
        cat: {
            "n": len(by_cat[cat]),
            "correct": sum(by_cat[cat]),
            "acc": round(sum(by_cat[cat]) / len(by_cat[cat]), 6) if by_cat[cat] else None,
        }
        for cat in OCRBENCH_CATEGORIES
        if by_cat[cat]
    }
    rec_cats = OCRBENCH_CATEGORIES[:6]
    rec_scores = [s for c in rec_cats for s in by_cat[c]]
    return {
        "n": total,
        "correct": correct,
        "acc": round(correct / total, 6) if total else 0.0,
        "text_recognition_acc": round(sum(rec_scores) / len(rec_scores), 6) if rec_scores else None,
        "by_category": cat_summary,
    }


def summarize_coco_vqa(records: list[dict]) -> dict:
    total = len(records)
    correct = sum(r["score"] for r in records)
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    by_subtype: dict[str, list[dict]] = defaultdict(list)
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_stratum[r["stratum"]].append(r)
        by_subtype[r["subtype"]].append(r)
        by_task[r["task"]].append(r)

    def _agg(rs: list[dict]) -> dict:
        n = len(rs)
        c = sum(x["score"] for x in rs)
        unp = sum(1 for x in rs if x.get("unparseable"))
        return {
            "n": n,
            "correct": c,
            "acc": round(c / n, 6) if n else 0.0,
            "unparseable": unp,
        }

    return {
        "n": total,
        "correct": correct,
        "acc": round(correct / total, 6) if total else 0.0,
        "unparseable": sum(1 for r in records if r.get("unparseable")),
        "by_stratum": {k: _agg(v) for k, v in sorted(by_stratum.items())},
        "by_task": {k: _agg(v) for k, v in sorted(by_task.items())},
        "by_subtype": {k: _agg(v) for k, v in sorted(by_subtype.items())},
    }
