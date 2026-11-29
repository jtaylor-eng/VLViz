"""Functional sanity for Mono-InternVL: greedy captions on 4 COCO test images (baseline + text_ffn_from_0).
usage: python sanity.py [--max-num 4]   (GPU, offline, VLVIZ_DATA set)"""

import argparse
import importlib.util
from pathlib import Path

import torch

from vlviz.data.coco import Coco

spec = importlib.util.spec_from_file_location("adapter", Path(__file__).with_name("adapter.py"))
adapter_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter_module)

ap = argparse.ArgumentParser()
ap.add_argument("--max-num", type=int, default=4)
args = ap.parse_args()

data = Coco("test", 0, None, 4)
a = adapter_module.make(max_num=args.max_num)
for i in range(len(data)):
    sample = data[i]
    enc = a.encode(sample.image)
    with torch.no_grad():
        resp = a.model.chat(
            a.tokenizer,
            enc.inputs["pixel_values"],
            "<image>\nDescribe the image briefly.",
            dict(max_new_tokens=48, do_sample=False),
        )
    labels = sorted({data.names[c] for c in sample.classes.tolist()})
    print(f"{a.name} image {sample.image_id} tiles={enc.inputs['pixel_values'].shape[0]} labels={labels}\n    -> {resp}", flush=True)
