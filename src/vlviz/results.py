"""Long-format results table: one row per (run, site, readout, metric[, token])."""

import csv
import sys
from pathlib import Path

COLUMNS = [
    "model",
    "condition",
    "tag",  # run name within (model, condition); "" when there is only one
    "split",
    "view",
    "site",
    "stage",
    "depth_norm",  # site index within its stage / (stage sites - 1)
    "readout",  # semantic | control | dense | lens | lens_logit | lens_text
    "metric",
    "token_idx",  # spatial stages: row * grid + col on the image grid; else token index; -1 = aggregate
    "value",
]


def write(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read(*paths: str | Path) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                r.setdefault("tag", "")
                r["depth_norm"] = float(r["depth_norm"])
                r["token_idx"] = int(r["token_idx"])
                r["value"] = float(r["value"])
                rows.append(r)
    return rows


GROUP = {"semantic": "semantic", "control": "semantic", "lens": "lens", "dense": "dense"}
GROUP |= {"lens_logit": "lens_logit", "lens_text": "lens_text"}  # --lens-mode logit / text: nothing to select


def select(csv_paths, out: str | Path) -> dict:
    """Merge runs that differ only in tag (the learning-rate grid) into one table: every
    (model, condition, site) takes, per readout, the run that is best on val. Semantic
    (and its control) by macro-F1, lens by KL, dense from the first run that has it (ridge
    does not depend on the learning rate). Rows are written with tag "selected".
    Returns {model/condition: {readout: {tag: number of sites that chose it}}}."""
    rows = read(*csv_paths)
    score: dict = {}
    for r in rows:
        if r["split"] != "val" or r["token_idx"] != -1:
            continue
        key = (r["model"], r["condition"], r["site"], GROUP[r["readout"]])
        if (r["readout"], r["metric"]) == ("semantic", "macro_f1"):
            score.setdefault(key, {})[r["tag"]] = r["value"]
        elif (r["readout"], r["metric"]) == ("lens", "kl"):
            score.setdefault(key, {})[r["tag"]] = -r["value"]
        elif r["readout"] in ("dense", "lens_logit", "lens_text"):
            score.setdefault(key, {}).setdefault(r["tag"], 0.0)
    chosen = {key: max(tags, key=tags.get) for key, tags in score.items()}  # ties: first run listed
    # Warn if multiple tags supply dense test r2 for the same (model, condition, site) with differing values.
    dense_r2: dict[tuple, dict[str, float]] = {}
    for r in rows:
        if r["split"] == "test" and r["token_idx"] == -1 and r["readout"] == "dense" and r["metric"] == "r2":
            dense_r2.setdefault((r["model"], r["condition"], r["site"]), {})[r["tag"]] = r["value"]
    for key, by_tag in dense_r2.items():
        if len(by_tag) > 1 and max(by_tag.values()) - min(by_tag.values()) > 1e-3:
            print(f"WARNING vlviz select: conflicting dense r2 across tags for {key}: {by_tag} (keeping first-listed)", file=sys.stderr)
    kept = []
    for r in rows:
        if chosen.get((r["model"], r["condition"], r["site"], GROUP[r["readout"]])) == r["tag"]:
            kept.append({**r, "tag": "selected"})
    write(out, kept)
    counts: dict = {}
    for (model, condition, _, group), tag in chosen.items():
        c = counts.setdefault(f"{model}/{condition}", {}).setdefault(group, {})
        c[tag] = c.get(tag, 0) + 1
    return counts
