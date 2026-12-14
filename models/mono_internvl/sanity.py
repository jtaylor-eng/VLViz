"""Functional sanity for Mono-InternVL: greedy captions on 4 COCO test images.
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
eos_id = a.tokenizer.convert_tokens_to_ids(a.model.conv_template.sep)
for i in range(len(data)):
    sample = data[i]
    enc = a.encode(sample.image)
    with torch.no_grad():
        out = a.model.generate(
            pixel_values=enc.inputs["pixel_values"],
            input_ids=enc.inputs["input_ids"],
            attention_mask=enc.inputs["attention_mask"],
            max_new_tokens=48,
            do_sample=False,
            eos_token_id=eos_id,
        )
    seq = out.sequences if hasattr(out, "sequences") else out
    resp = a.tokenizer.batch_decode(seq, skip_special_tokens=True)[0].split(a.model.conv_template.sep)[0].strip()
    labels = sorted({data.names[c] for c in sample.classes.tolist()})
    print(f"{a.name} image {sample.image_id} tiles={enc.inputs['pixel_values'].shape[0]} labels={labels}\n    -> {resp}", flush=True)
