#!/usr/bin/env python3
"""Markdown table of the aggregate test rows of one or more vlviz CSVs (stdlib only).
usage: table.py agg/<model>/selected.csv [more.csv ...]      one table per file
       table.py --sites llm.0,llm.32 agg/*/selected.csv      one row per file and site
"""
import csv
import sys

COLS = [("semantic", "macro_f1", "semantic F1"), ("control", "macro_f1", "control F1"),
        ("dense", "r2", "dense R2"), ("lens", "topk_hit", "lens top-5 hit"),
        ("lens", "topk_hit_ctrl", "top-5 ctrl"), ("lens", "obj_hit", "object hit"),
        ("lens", "kl", "lens KL")]


def load(path):
    rows, order, name = {}, [], path
    for r in csv.DictReader(open(path)):
        if r["split"] != "test" or r["token_idx"] != "-1":
            continue
        name = f'{r["model"]}/{r["tag"]}'
        if r["site"] not in order:
            order.append(r["site"])
        rows[r["site"], r["readout"], r["metric"]] = float(r["value"])
    order.sort(key=lambda s: (s.split(".")[0] != "vit", int(s.split(".")[1])))
    return name, order, rows


def line(cells):
    return "| " + " | ".join(cells) + " |"


def cells(rows, site):
    return [f"{rows[site, a, b]:.3f}" if (site, a, b) in rows else "" for a, b, _ in COLS]


args = sys.argv[1:]
sites = None
if args and args[0] == "--sites":
    sites, args = args[1].split(","), args[2:]
head = [c for _, _, c in COLS]
if sites:
    print(line(["run", "site"] + head))
    print(line(["---"] * (len(head) + 2)))
    for p in args:
        name, order, rows = load(p)
        for s in sites:
            if s in order:
                print(line([name, s] + cells(rows, s)))
else:
    for p in args:
        name, order, rows = load(p)
        print(f"\n{name}\n")
        print(line(["site"] + head))
        print(line(["---"] * (len(head) + 1)))
        for s in order:
            print(line([s] + cells(rows, s)))
