"""Functional sanity for the Prismatic adapter: greedy captions for a few COCO test images.
`vlviz check` proves that unembed(final site) equals the logits of the forward pass the adapter
built; it cannot tell whether that forward pass is the released model (wrong feature layer,
normalization or weights would still pass). A sensible caption that names the labelled objects can.
usage: python sanity.py <model_id> [<model_id> ...]   (GPU, offline, VLVIZ_DATA set)"""

import gc
import importlib.util
import sys
from pathlib import Path

import torch

from vlviz.data.coco import Coco

spec = importlib.util.spec_from_file_location("adapter", Path(__file__).with_name("adapter.py"))
adapter_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter_module)

data = Coco("test", 0, None, 4)
for model_id in sys.argv[1:]:
    a = adapter_module.make(model_id=model_id)
    for i in range(len(data)):
        sample = data[i]
        enc = a.encode(sample.image)
        with torch.no_grad():
            feats = a.vit.get_intermediate_layers(enc.inputs["pixel_values"], n={a.read})[0]
            emb = a.llm.get_input_embeddings()(a.input_ids)
            x = torch.cat([emb[:, :1], a.projector(feats), emb[:, 1:]], 1)
            mask = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
            out = a.llm.generate(inputs_embeds=x, attention_mask=mask, max_new_tokens=48, do_sample=False, pad_token_id=a.tokenizer.pad_token_id)
        text = a.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        labels = sorted({data.names[c] for c in sample.classes.tolist()})
        print(f"{a.name} image {sample.image_id} labels {labels}\n    -> {text}", flush=True)
    del a
    gc.collect()
    torch.cuda.empty_cache()
