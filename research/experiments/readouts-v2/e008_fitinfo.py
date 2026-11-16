"""Print, as JSON, the per-L2 fit record of the logistic probe in a run's probes.pt:
{site: {"l2": chosen, "fit": [{l2, train_loss, grad_max, iters}, ...], "val_f1": [...]}}.
Runs on the login node (reads one small file; no GPU): python e008_fitinfo.py <run dir>"""
import json
import sys

import torch

sem = torch.load(sys.argv[1] + "/probes.pt", map_location="cpu", weights_only=False)["semantic"]
print(json.dumps({s: {"l2": v["l2"], "fit": v["fit"], "val_f1": v.get("val_f1")} for s, v in sem.items()}, indent=1))
