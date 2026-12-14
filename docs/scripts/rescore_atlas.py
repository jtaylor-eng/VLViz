#!/usr/bin/env python3
"""Rescore a completed Protocol v2 VLViz run (from probes.pt + manifest.json) on the
1k test split, outputting 1D sequence-position binned matrices (N_SEQ_BINS x N_LLM_SITES)
and 2D spatial grid slices (N_LLM_SITES x SPATIAL_SIDE x SPATIAL_SIDE) for all 6 atlas
metrics, plus an exact site-level parity check against the run's existing metrics.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch

from vlviz.adapter import stage_of
from vlviz.core import geometry, tuned_lens
from vlviz.core.dense import Ridge
from vlviz.core.semantic import key as site_key
from vlviz.core.semantic import load_semantic
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture


def _load_factory(spec: str):
    path_str, fn_name = spec.rsplit(":", 1)
    p = Path(path_str).resolve()
    mod_name = f"_vlviz_adapter_{abs(hash(str(p)))}"
    sp = importlib.util.spec_from_file_location(mod_name, p)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[mod_name] = mod
    sp.loader.exec_module(mod)
    return getattr(mod, fn_name)


def _parse_arg(val: str):
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.lower() == "none":
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return ""


class BinMeter:
    """Fixed-size float64 sum/count accumulator over integer bin indices [0..n_bins-1]."""

    def __init__(self, n_bins: int, device):
        self.n_bins = n_bins
        self.sum = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.cnt = torch.zeros(n_bins, dtype=torch.float64, device=device)

    def add(self, idx: torch.Tensor, val: torch.Tensor) -> None:
        if idx.numel() == 0:
            return
        valid = (idx >= 0) & (idx < self.n_bins)
        if not valid.any():
            return
        i = idx[valid]
        v = val[valid].double()
        self.sum.index_add_(0, i, v)
        self.cnt.index_add_(0, i, torch.ones_like(v))

    def means(self) -> list[float | None]:
        out = []
        s = self.sum.cpu().tolist()
        c = self.cnt.cpu().tolist()
        for sv, cv in zip(s, c):
            out.append(None if cv == 0 else sv / cv)
        return out

    def total_mean(self) -> float | None:
        c = float(self.cnt.sum().item())
        return None if c == 0 else float(self.sum.sum().item()) / c


class DenseBinStats:
    """Sufficient statistics per bin for exact R2, R2_mean, and R2_detail around the
    site-level test split target mean (guaranteed consistent with run.py's dstat)."""

    def __init__(self, n_bins: int, d_pix: int, device):
        self.n_bins = n_bins
        self.d_pix = d_pix
        self.pp = d_pix // 3
        self.n = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.sum_pix = torch.zeros(n_bins, d_pix, dtype=torch.float64, device=device)
        self.sum_cell = torch.zeros(n_bins, 3, dtype=torch.float64, device=device)
        self.sq = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.sq_mean = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.sse = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.sse_mean = torch.zeros(n_bins, dtype=torch.float64, device=device)

    def add(self, idx: torch.Tensor, pix: torch.Tensor, err: torch.Tensor) -> None:
        if idx.numel() == 0:
            return
        valid = (idx >= 0) & (idx < self.n_bins)
        if not valid.any():
            return
        i = idx[valid]
        p64 = pix[valid].double()
        e64 = err[valid].double()
        m = p64.shape[0]
        c_p = p64.view(m, 3, self.pp).mean(-1)  # [m, 3]
        c_e = e64.view(m, 3, self.pp).mean(-1)  # [m, 3]

        self.n.index_add_(0, i, torch.ones(m, dtype=torch.float64, device=i.device))
        self.sum_pix.index_add_(0, i, p64)
        self.sum_cell.index_add_(0, i, c_p)
        self.sq.index_add_(0, i, (p64 ** 2).sum(-1))
        self.sq_mean.index_add_(0, i, self.pp * (c_p ** 2).sum(-1))
        self.sse.index_add_(0, i, (e64 ** 2).sum(-1))
        self.sse_mean.index_add_(0, i, self.pp * (c_e ** 2).sum(-1))

    def compute(self, site_mu: torch.Tensor, site_mu_cell: torch.Tensor) -> dict[str, list[float | None]]:
        mu_sq = float((site_mu ** 2).sum().item())
        mu_c_sq = float((site_mu_cell ** 2).sum().item())
        dot_pix = (self.sum_pix @ site_mu).cpu().tolist()
        dot_cell = (self.sum_cell @ site_mu_cell).cpu().tolist()
        n_l = self.n.cpu().tolist()
        sq_l = self.sq.cpu().tolist()
        sqm_l = self.sq_mean.cpu().tolist()
        sse_l = self.sse.cpu().tolist()
        ssem_l = self.sse_mean.cpu().tolist()

        r2_l, r2m_l, r2d_l = [], [], []
        for b in range(self.n_bins):
            nb = n_l[b]
            if nb == 0:
                r2_l.append(None)
                r2m_l.append(None)
                r2d_l.append(None)
                continue
            sst = sq_l[b] - 2.0 * dot_pix[b] + nb * mu_sq
            sst_m = sqm_l[b] - 2.0 * self.pp * dot_cell[b] + nb * self.pp * mu_c_sq
            sst_d = sst - sst_m
            r2_l.append(None if sst <= 1e-12 else 1.0 - sse_l[b] / sst)
            r2m_l.append(None if sst_m <= 1e-12 else 1.0 - ssem_l[b] / sst_m)
            r2d_l.append(None if sst_d <= 1e-9 * max(sst, 1e-12) else 1.0 - (sse_l[b] - ssem_l[b]) / sst_d)
        return {"dense_r2": r2_l, "dense_r2_mean": r2m_l, "dense_r2_detail": r2d_l}


def _check_parity(run_dir: Path, llm_sites: list[str], agg: dict[str, dict[str, float | None]]) -> dict[str, float]:
    mcsv = run_dir / "metrics.csv"
    if not mcsv.is_file():
        return {}
    ref = defaultdict(dict)
    with mcsv.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test" and r["view"] == "none" and r["stage"] == "llm" and int(r["token_idx"]) == -1:
                ref[(r["readout"], r["metric"])][r["site"]] = float(r["value"])

    pairs = {
        "semantic_acc": lambda s: ref[("semantic", "acc")].get(s),
        "semantic_margin": lambda s: (
            ref[("semantic", "within_acc")][s] - ref[("semantic", "within_major")][s]
            if s in ref[("semantic", "within_acc")] and s in ref[("semantic", "within_major")]
            else None
        ),
        "dense_r2_mean": lambda s: ref[("dense", "r2_mean")].get(s),
        "dense_r2_detail": lambda s: ref[("dense", "r2_detail")].get(s),
        "lens_logit": lambda s: ref[("lens_logit", "topk_hit")].get(s),
        "lens_text": lambda s: ref[("lens_text", "topk_hit")].get(s),
    }
    max_diffs: dict[str, float] = {}
    for m_key, fn in pairs.items():
        diffs = []
        for s in llm_sites:
            rv = fn(s)
            gv = agg[m_key].get(s)
            if rv is not None and gv is not None:
                diffs.append(abs(rv - gv))
        if diffs:
            max_diffs[m_key] = round(max(diffs), 6)
    return max_diffs


def main() -> None:
    ap = argparse.ArgumentParser(description="Rescore Protocol v2 run into 1D sequence-position + 2D spatial atlas JSON.")
    ap.add_argument("--adapter", required=True, help="path/to/adapter.py:make")
    ap.add_argument("--arg", action="append", default=[], metavar="K=V")
    ap.add_argument("--run", required=True, type=Path, help="Existing v2 run directory with probes.pt & manifest.json")
    ap.add_argument("--out", required=True, type=Path, help="Output JSON path")
    ap.add_argument("--n-seq-bins", type=int, default=24)
    ap.add_argument("--spatial-side", type=int, default=8)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=None, help="Limit test images (smoke test)")
    args = ap.parse_args()

    t0 = time.time()
    manifest = json.loads((args.run / "manifest.json").read_text())
    cfg = manifest["config"]
    condition = cfg.get("condition", "baseline")
    split_seed = int(cfg.get("split_seed", 0))
    res = int(cfg.get("res", 224))
    topk = int(cfg.get("topk", 5))
    grid = int(cfg.get("grid", 24))
    patches = manifest.get("patch", {})

    llm_sites = [s for s in manifest["sites"] if stage_of(s) == "llm"]
    if not llm_sites:
        raise ValueError(f"No llm sites in {args.run}/manifest.json")

    kwargs = {}
    for kv in args.arg:
        k, v = kv.split("=", 1)
        kwargs[k] = _parse_arg(v)

    adapter = _load_factory(args.adapter)(**kwargs)
    dev = adapter.device
    adapter.model.requires_grad_(False)

    final_site = adapter.lens_sites[-1]
    assert final_site in llm_sites, f"Final lens site {final_site!r} not in {llm_sites}"

    taps = {s: adapter.tap(s) for s in llm_sites}
    ds = Coco("test", split_seed, args.data_root, args.limit, masks=True)
    n_classes = len(ds.names)

    n_seq = args.n_seq_bins
    sp_side = args.spatial_side
    n_sp = sp_side * sp_side

    with adapter.conditions.get(condition, nullcontext)():
        # Peek first image for dims and vocab
        sample0 = ds[0]
        enc0 = adapter.encode(sample0.image)
        with torch.no_grad(), capture(taps) as acts0:
            adapter.forward(enc0)
        dims = {s: acts0[s].shape[-1] for s in llm_sites}
        st0 = enc0.stages["llm"]
        h0 = acts0[final_site].flatten(0, -2)[st0.pos.to(dev)]
        vocab = adapter.unembed(h0[:1]).shape[-1]

        # Load saved probes.pt
        state = torch.load(args.run / "probes.pt", map_location=dev, weights_only=False)
        # load_semantic needs dims for all sites in state["semantic"] (or filtered to llm_sites)
        sem_state = state["semantic"]
        sem_dims = {s: manifest["site_dims"][s] for s in manifest["sites"] if s in manifest.get("site_dims", {})}
        sem_dims.update(dims)
        sem = load_semantic(sem_state, sem_dims, n_classes, dev)

        ridge_W = {s: state["ridge"][s].to(dev).float() for s in llm_sites if s in state["ridge"]}

        lenses = {"lens_logit": tuned_lens.TunedLens({}).to(dev)}
        lens_dims = {s: dims[s] for s in llm_sites if s != final_site}
        if state.get("lens_text") is not None:
            want = {site_key(s) for s in lens_dims}
            filtered = {k: v for k, v in state["lens_text"].items() if k.split(".")[1] in want}
            have = {k.split(".")[1] for k in filtered}
            lt = tuned_lens.TunedLens({s: d for s, d in lens_dims.items() if site_key(s) in have}, cfg.get("lens_rank")).to(dev)
            lt.load_state_dict(filtered)
            lenses["lens_text"] = lt

        name_mask, syn_mask = tuned_lens.class_vocab_masks(adapter.vocab(), ds.names, ds.synonyms, vocab, dev)
        verbal = (name_mask | syn_mask).any(1)

        p_llm = int(patches["llm"])
        d_pix = 3 * p_llm * p_llm

        # Accumulators: seq (24 bins), spatial (64 bins), and site-level (1 bin)
        seq_m = {
            name: {s: BinMeter(n_seq, dev) for s in llm_sites}
            for name in ("acc", "within_acc", "within_major", "lens_logit", "lens_text")
        }
        sp_m = {
            name: {s: BinMeter(n_sp, dev) for s in llm_sites}
            for name in ("acc", "within_acc", "within_major", "lens_logit", "lens_text")
        }
        agg_m = {
            name: {s: BinMeter(1, dev) for s in llm_sites}
            for name in ("acc", "within_acc", "within_major", "lens_logit", "lens_text")
        }

        seq_dense = {s: DenseBinStats(n_seq, d_pix, dev) for s in llm_sites if s in ridge_W}
        sp_dense = {s: DenseBinStats(n_sp, d_pix, dev) for s in llm_sites if s in ridge_W}
        agg_dense = {s: DenseBinStats(1, d_pix, dev) for s in llm_sites if s in ridge_W}

        n_tokens_hist = []
        t_eval = time.time()
        with torch.no_grad():
            for i in range(len(ds)):
                sample = ds[i]
                enc = adapter.encode(sample.image)
                st = enc.stages["llm"]
                pos = st.pos.to(dev)
                n_tok = int(pos.numel())
                n_tokens_hist.append(n_tok)

                cells = st.boxes.to(dev).float()
                classes = sample.classes.to(dev)
                crowd = None if sample.crowd is None else sample.crowd.to(dev)
                labels, _ = geometry.mask_labels(cells, sample.masks.to(dev), classes, None, crowd)

                target_img = canonical(sample.image, res).to(dev)
                pix, valid_pix = geometry.pixel_targets(target_img, cells, p_llm)

                # Exact 1D visual token sequence position bin [0..n_seq-1]
                seq_bin = (torch.arange(n_tok, device=dev) * n_seq // max(n_tok, 1)).clamp(max=n_seq - 1)
                # 2D spatial grid bin [0..n_sp-1] (n_sp for off-image padding -> ignored by BinMeter)
                sp_bin = geometry.grid_bins(cells, sp_side)
                grid24_bin = geometry.grid_bins(cells, grid)
                on_img = grid24_bin != (grid * grid)
                zero_bin = torch.zeros(n_tok, dtype=torch.long, device=dev)

                with capture(taps) as acts:
                    adapter.forward(enc)

                m_lbl = labels >= 0
                has_lbl = bool(m_lbl.any())
                if has_lbl:
                    y = labels[m_lbl]
                    present, n_t = torch.unique(y, return_counts=True)
                    major = present[n_t.argmax()]
                    has_multi = len(present) >= 2
                    mv = m_lbl & verbal[labels.clamp(min=0)]
                    has_mv = bool(mv.any())
                else:
                    has_multi = False
                    has_mv = False

                for s in llm_sites:
                    h = acts[s].flatten(0, -2)[pos]

                    # --- Semantic ---
                    if has_lbl:
                        logits = sem.logits(s, h[m_lbl])
                        pred = logits.argmax(-1)
                        acc_hit = (pred == y).double()
                        sb_m, spb_m, zb_m = seq_bin[m_lbl], sp_bin[m_lbl], zero_bin[m_lbl]
                        seq_m["acc"][s].add(sb_m, acc_hit)
                        sp_m["acc"][s].add(spb_m, acc_hit)
                        agg_m["acc"][s].add(zb_m, acc_hit)

                        if has_multi:
                            within = present[logits[:, present].argmax(-1)]
                            w_hit = (within == y).double()
                            maj_hit = (y == major).double()
                            seq_m["within_acc"][s].add(sb_m, w_hit)
                            seq_m["within_major"][s].add(sb_m, maj_hit)
                            sp_m["within_acc"][s].add(spb_m, w_hit)
                            sp_m["within_major"][s].add(spb_m, maj_hit)
                            agg_m["within_acc"][s].add(zb_m, w_hit)
                            agg_m["within_major"][s].add(zb_m, maj_hit)

                    # --- Dense ---
                    if s in ridge_W and valid_pix.any():
                        pred_pix = Ridge._bias(h[valid_pix], torch.float32) @ ridge_W[s]
                        err = pred_pix - pix[valid_pix]
                        pv = pix[valid_pix]
                        seq_dense[s].add(seq_bin[valid_pix], pv, err)
                        sp_dense[s].add(sp_bin[valid_pix], pv, err)
                        agg_dense[s].add(zero_bin[valid_pix], pv, err)

                    # --- Verbalize (Logit & Text lens) ---
                    if has_mv:
                        yv = labels[mv]
                        sb_v, spb_v, zb_v = seq_bin[mv], sp_bin[mv], zero_bin[mv]
                        for lname, lmod in lenses.items():
                            logp = lmod.logp(s, h, adapter.unembed)
                            top = logp.topk(topk, -1).indices
                            eff = tuned_lens.effective_mask(top[on_img] if on_img.any() else top, name_mask, syn_mask)
                            hit = eff[yv[:, None], top[mv]].any(-1).double()
                            seq_m[lname][s].add(sb_v, hit)
                            sp_m[lname][s].add(spb_v, hit)
                            agg_m[lname][s].add(zb_v, hit)

                if (i + 1) % 100 == 0 or (i + 1) == len(ds):
                    rate = (i + 1) / max(time.time() - t_eval, 1e-6)
                    print(f"[rescore {adapter.name}/{condition}] {i + 1}/{len(ds)}  {rate:.2f} img/s", flush=True)

    # Assemble [n_seq][n_depths] and [n_depths][sp_side][sp_side]
    n_dep = len(llm_sites)
    peers = [s for s in adapter.sites if stage_of(s) == "llm"]
    depths = [round(peers.index(s) / max(len(peers) - 1, 1), 6) for s in llm_sites]

    metric_names = ["semantic_acc", "semantic_margin", "dense_r2_mean", "dense_r2_detail", "dense_r2", "lens_logit", "lens_text"]
    seq_out: dict[str, list[list[float | None]]] = {k: [[None] * n_dep for _ in range(n_seq)] for k in metric_names}
    sp_out: dict[str, list[list[list[float | None]]]] = {
        k: [[[None] * sp_side for _ in range(sp_side)] for _ in range(n_dep)] for k in metric_names
    }
    agg_out: dict[str, dict[str, float | None]] = {k: {} for k in metric_names}

    def _r4(v: float | None) -> float | None:
        return None if v is None else round(float(v), 4)

    def _r3(v: float | None) -> float | None:
        return None if v is None else round(float(v), 3)

    for d_idx, s in enumerate(llm_sites):
        # Semantic acc & margin
        acc_seq = seq_m["acc"][s].means()
        wa_seq = seq_m["within_acc"][s].means()
        wm_seq = seq_m["within_major"][s].means()
        ll_seq = seq_m["lens_logit"][s].means()
        lt_seq = seq_m["lens_text"][s].means()

        acc_sp = sp_m["acc"][s].means()
        wa_sp = sp_m["within_acc"][s].means()
        wm_sp = sp_m["within_major"][s].means()
        ll_sp = sp_m["lens_logit"][s].means()
        lt_sp = sp_m["lens_text"][s].means()

        agg_out["semantic_acc"][s] = agg_m["acc"][s].total_mean()
        wa_a, wm_a = agg_m["within_acc"][s].total_mean(), agg_m["within_major"][s].total_mean()
        agg_out["semantic_margin"][s] = None if (wa_a is None or wm_a is None) else wa_a - wm_a
        agg_out["lens_logit"][s] = agg_m["lens_logit"][s].total_mean()
        agg_out["lens_text"][s] = agg_m["lens_text"][s].total_mean()

        for b in range(n_seq):
            seq_out["semantic_acc"][b][d_idx] = _r4(acc_seq[b])
            seq_out["semantic_margin"][b][d_idx] = _r4(None if (wa_seq[b] is None or wm_seq[b] is None) else wa_seq[b] - wm_seq[b])
            seq_out["lens_logit"][b][d_idx] = _r4(ll_seq[b])
            seq_out["lens_text"][b][d_idx] = _r4(lt_seq[b])

        for b in range(n_sp):
            r, c = divmod(b, sp_side)
            sp_out["semantic_acc"][d_idx][r][c] = _r3(acc_sp[b])
            sp_out["semantic_margin"][d_idx][r][c] = _r3(None if (wa_sp[b] is None or wm_sp[b] is None) else wa_sp[b] - wm_sp[b])
            sp_out["lens_logit"][d_idx][r][c] = _r3(ll_sp[b])
            sp_out["lens_text"][d_idx][r][c] = _r3(lt_sp[b])

        # Dense
        if s in agg_dense:
            ad = agg_dense[s]
            n_tot = float(ad.n[0].item())
            site_mu = ad.sum_pix[0] / max(n_tot, 1.0)
            site_mu_cell = ad.sum_cell[0] / max(n_tot, 1.0)
            d_agg = ad.compute(site_mu, site_mu_cell)
            d_seq = seq_dense[s].compute(site_mu, site_mu_cell)
            d_sp = sp_dense[s].compute(site_mu, site_mu_cell)

            for mk in ("dense_r2", "dense_r2_mean", "dense_r2_detail"):
                agg_out[mk][s] = d_agg[mk][0]
                for b in range(n_seq):
                    seq_out[mk][b][d_idx] = _r4(d_seq[mk][b])
                for b in range(n_sp):
                    r, c = divmod(b, sp_side)
                    sp_out[mk][d_idx][r][c] = _r3(d_sp[mk][b])

    parity = _check_parity(args.run, llm_sites, agg_out) if args.limit is None else {}
    elapsed = round(time.time() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None

    result = {
        "model": adapter.name,
        "condition": condition,
        "run_dir": str(args.run),
        "split_seed": split_seed,
        "n_images": len(ds),
        "n_tokens_median": sorted(n_tokens_hist)[len(n_tokens_hist) // 2],
        "n_tokens_min": min(n_tokens_hist),
        "n_tokens_max": max(n_tokens_hist),
        "n_layers": len(peers) - 1,
        "sites": llm_sites,
        "depths": depths,
        "n_seq_bins": n_seq,
        "spatial_side": sp_side,
        "metrics": seq_out,
        "spatial": sp_out,
        "aggregates": {mk: {s: _r4(v) for s, v in sm.items()} for mk, sm in agg_out.items()},
        "parity_max_abs_diff": parity,
        "provenance": {
            "adapter_repo_sha": _git_sha(Path(args.adapter.rsplit(":", 1)[0]).resolve().parent),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "walltime_s": elapsed,
            "peak_gpu_gb": peak_gb,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":")))
    print(f"DONE {adapter.name}/{condition} in {elapsed}s (peak {peak_gb} GB) | parity={parity} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
