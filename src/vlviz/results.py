"""Long-format results table: one row per (run, site, readout, metric[, token])."""

import csv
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
    "readout",  # semantic | control | dense | lens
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
