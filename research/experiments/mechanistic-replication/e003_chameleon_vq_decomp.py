"""e003 Track A1: Full Chameleon-7B 4-way causal VQ decomposition (3k/1k/1k, split_seed=0).

Ports Axis 5 (`token-representation/vq_decomp.py`) to `nopperl/chameleon-7b-hf`
(`32x32 = 1,024` discrete VQ tokens, 8,192 codebook, hybrid fp16 + fp32_from=12 verified in e002).

Computes on COCO val2017 (`split_seed=0`, 3k train / 1k val / 1k test, `patch=7`):
  1. `codebook_lookup`: exact Bayes-optimal single-code lookup E[Y | c_i] over 8,192 VQ codes
     (empirical-Bayes shrinkage alpha tuned on 1k val, single-alpha & per-component alpha).
  2. `vq.0` (256-d continuous pre-quant) and `vq_quant` (256-d post-quantized code vector)
     fresh Ridge probes.
  3. `llm_self_only`: 32-layer Chameleon-7B with 4D self-only attention mask (each image token
     attends ONLY to text prefix + itself; zero image-to-image attention) across
     `llm.0, llm.4, llm.8, llm.12, llm.16, llm.32` — fresh Ridge probe per site + cross-eval
     of saved full-causal Ascend `sm_v2_s0/probes.pt` Ridge probes.
  4. Spatial raster breakdown (top-left tok0, top row, left col, interior, right edge) for
     `codebook_lookup`, `llm.0`, and `llm_self_only` sites.
  5. Direct comparison against saved full-causal Ascend `bf16` `sm_v2_s0/metrics.csv` to
     quantify the exact cross-token causal attention share of the `llm.0 -> peak` detail rebound.
"""

import argparse
import csv
import importlib.util
import json
import math
import time
from pathlib import Path

import torch

from vlviz.core import geometry
from vlviz.core.dense import Ridge
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture

LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)


def load_adapter_fn(spec: str):
    path, fn = spec.split(":")
    mod_spec = importlib.util.spec_from_file_location("_chameleon_adapter", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn)


def promote_chameleon_late_layers_fp32(adapter, fp32_from: int) -> list:
    """Promote Chameleon llm_layers[fp32_from:], norm, and lm_head to float32."""
    if fp32_from < 0 or fp32_from >= len(adapter.llm_layers):
        return []
    handles = []
    for i in range(fp32_from, len(adapter.llm_layers)):
        layer = adapter.llm_layers[i]
        layer.to(torch.float32)

        def _pre_hook(module, args, kwargs):
            new_args = list(args)
            if new_args and torch.is_tensor(new_args[0]) and new_args[0].dtype != torch.float32:
                new_args[0] = new_args[0].to(torch.float32)
            new_kwargs = dict(kwargs)
            if "hidden_states" in new_kwargs and torch.is_tensor(new_kwargs["hidden_states"]):
                if new_kwargs["hidden_states"].dtype != torch.float32:
                    new_kwargs["hidden_states"] = new_kwargs["hidden_states"].to(torch.float32)
            am = new_kwargs.get("attention_mask")
            if torch.is_tensor(am) and am.is_floating_point() and am.dtype != torch.float32:
                new_kwargs["attention_mask"] = am.to(torch.float32)
            return tuple(new_args), new_kwargs

        handles.append(layer.register_forward_pre_hook(_pre_hook, with_kwargs=True))

    adapter.norm.to(torch.float32)
    adapter.head.to(torch.float32)
    return handles


def build_self_only_mask(seq_len: int, pos: torch.Tensor, device, dtype) -> torch.Tensor:
    """4D additive mask [1, 1, S, S]: prefix causal, image token -> prefix + self only, suffix causal."""
    p_start = int(pos[0])
    p_end = int(pos[-1]) + 1
    if int(pos.numel()) != p_end - p_start or not torch.equal(pos.cpu(), torch.arange(p_start, p_end)):
        raise ValueError(f"expected contiguous image positions, got len={pos.numel()} span=[{p_start},{p_end})")
    neg = torch.finfo(dtype).min
    mask = torch.full((1, 1, seq_len, seq_len), neg, device=device, dtype=dtype)
    for q in range(seq_len):
        if q < p_start:
            mask[0, 0, q, : q + 1] = 0.0
        elif q < p_end:
            mask[0, 0, q, :p_start] = 0.0
            mask[0, 0, q, q] = 0.0
        else:
            mask[0, 0, q, : q + 1] = 0.0
    return mask


class DenseStats:
    """Exact same float64 r2 / r2_mean / r2_detail accumulator as src/vlviz/run.py."""

    def __init__(self, d_out: int, device):
        self.n = 0
        self.sum = torch.zeros(d_out, dtype=torch.float64, device=device)
        self.sq = 0.0
        self.sq_mean = 0.0
        self.sse = 0.0
        self.sse_mean = 0.0

    def update(self, pred: torch.Tensor, pix: torch.Tensor) -> None:
        n = pix.shape[0]
        if n == 0:
            return
        pp = pix.shape[1] // 3
        p64 = pix.double()
        e64 = pred.double() - p64
        self.n += n
        self.sum += p64.sum(0)
        self.sq += float((p64**2).sum())
        self.sq_mean += pp * float((p64.view(n, 3, pp).mean(-1) ** 2).sum())
        self.sse += float((e64**2).sum())
        self.sse_mean += pp * float((e64.view(n, 3, pp).mean(-1) ** 2).sum())

    def summary(self) -> dict[str, float]:
        if self.n == 0:
            return {"n_tokens": 0}
        pp = self.sum.numel() // 3
        sst = self.sq - float((self.sum**2).sum()) / self.n
        sst_mean = self.sq_mean - pp * float((self.sum.view(3, pp).mean(1) ** 2).sum()) / self.n
        sst_detail = sst - sst_mean
        sse_detail = self.sse - self.sse_mean
        return {
            "n_tokens": int(self.n),
            "r2": 1.0 - self.sse / max(sst, 1e-12),
            "r2_mean": 1.0 - self.sse_mean / max(sst_mean, 1e-12),
            "r2_detail": 1.0 - sse_detail / max(sst_detail, 1e-12),
            "var_mean_frac": sst_mean / max(sst, 1e-12),
            "mse": self.sse / (self.n * self.sum.numel()),
        }


def spatial_region_masks(grid: int, device) -> dict[str, torch.Tensor]:
    """Boolean masks over grid*grid raster positions."""
    idx = torch.arange(grid * grid, device=device)
    r = idx // grid
    c = idx % grid
    return {
        "tok0": (r == 0) & (c == 0),
        "top_row": (r == 0),
        "left_col": (c == 0),
        "right_edge": (c == grid - 1),
        "interior": (r > 0) & (r < grid - 1) & (c > 0) & (c < grid - 1),
    }


def load_ref_metrics(csv_path: Path, sites: list[str]) -> dict[str, dict[str, float]]:
    ref: dict[str, dict[str, float]] = {s: {} for s in sites}
    if not csv_path.is_file():
        return ref
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row["split"] != "test" or row["view"] != "none" or row["token_idx"] != "-1":
                continue
            s = row["site"]
            if s in ref and row["readout"] == "dense":
                ref[s][row["metric"]] = float(row["value"])
    return ref


def run_mock(out_path: Path, fp32_from: int) -> None:
    pos = torch.arange(2, 18)
    mask = build_self_only_mask(22, pos, torch.device("cpu"), torch.float16)
    assert mask.shape == (1, 1, 22, 22)
    assert float(mask[0, 0, 5, 0]) == 0.0 and float(mask[0, 0, 5, 5]) == 0.0 and float(mask[0, 0, 5, 4]) < -1e4

    rmasks = spatial_region_masks(4, torch.device("cpu"))
    assert int(rmasks["tok0"].sum()) == 1 and int(rmasks["interior"].sum()) == 4 and int(rmasks["right_edge"].sum()) == 4

    # Verify empirical-Bayes lookup + Ridge end-to-end on synthetic data
    torch.manual_seed(0)
    n_codes, d_out = 16, 3 * 7 * 7
    code_y = torch.randn(n_codes, d_out)
    codes_tr = torch.randint(0, n_codes, (256,))
    y_tr = code_y[codes_tr] + 0.05 * torch.randn(256, d_out)
    cnt = torch.zeros(n_codes, dtype=torch.float64)
    csum = torch.zeros(n_codes, d_out, dtype=torch.float64)
    cnt.index_add_(0, codes_tr, torch.ones_like(codes_tr, dtype=torch.float64))
    csum.index_add_(0, codes_tr, y_tr.double())
    tab = (csum / cnt[:, None].clamp(min=1.0)).float()
    st = DenseStats(d_out, torch.device("cpu"))
    st.update(tab[codes_tr], y_tr)
    assert st.summary()["r2_detail"] > 0.95

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"mock": True, "pass": True, "fp32_from": fp32_from}, indent=2))
    print(f"[MOCK OK] wrote {out_path}", flush=True)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sites", default="llm.0,llm.4,llm.8,llm.12,llm.16,llm.32")
    ap.add_argument("--v2-probes", default="", help="saved full-causal sm_v2_s0/probes.pt")
    ap.add_argument("--ref-csv", default="", help="saved full-causal sm_v2_s0/metrics.csv")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--fp32-from", type=int, default=12)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    out_path = Path(a.out)
    if a.mock:
        run_mock(out_path, a.fp32_from)
        return

    t0 = time.time()
    llm_sites = [s.strip() for s in a.sites.split(",") if s.strip()]
    ridge_sites = ["vq.0", "vq_quant"] + llm_sites

    make = load_adapter_fn(a.adapter)
    adapter = make(dtype=a.dtype, device=a.device)
    adapter.model.requires_grad_(False)
    promo_handles = promote_chameleon_late_layers_fp32(adapter, a.fp32_from)
    dev = adapter.device
    dt = adapter.model.dtype

    n_codes = int(adapter.model.config.vq_config.num_embeddings)
    patch = geometry.nominal_patch_size(adapter, 224)["llm"]
    d_out = 3 * patch * patch
    pp = patch * patch
    grid = adapter.grid
    rmasks = spatial_region_masks(grid, dev)

    taps = {s: adapter.tap(s) for s in ["vq.0"] + llm_sites}
    taps["vq_quant"] = (
        adapter.model.model.vqmodel.quantize,
        "out",
        lambda o: o[0].flatten(2).transpose(1, 2),
    )
    taps["_vq_codes"] = (adapter.model.model.vqmodel.quantize, "out", lambda o: o[2])

    data = {sp: Coco(sp, a.split_seed, a.data_root, a.limit, masks=False) for sp in ("train", "val", "test")}

    # ---- Sanity check on train[0]: token 0 under self_only must match full causal forward ----
    enc0 = adapter.encode(data["train"][0].image)
    seq_len = int(enc0.inputs["input_ids"].shape[1])
    pos0 = enc0.stages["llm"].pos.to(dev)
    self_mask = build_self_only_mask(seq_len, pos0, dev, dt)

    with capture(taps) as acts_c0:
        adapter.forward(enc0)
    self_in0 = {k: v for k, v in enc0.inputs.items() if k != "attention_mask"}
    self_in0["attention_mask"] = self_mask
    with capture(taps) as acts_s0:
        adapter.model(**self_in0, use_cache=False)

    dims = {s: int(acts_s0[s].shape[-1]) for s in ridge_sites}
    llm0_diff = float(
        (acts_c0["llm.0"].flatten(0, -2)[pos0].float() - acts_s0["llm.0"].flatten(0, -2)[pos0].float()).abs().max()
    )
    tok0_diff = {
        s: float((acts_c0[s].flatten(0, -2)[pos0[0]].float() - acts_s0[s].flatten(0, -2)[pos0[0]].float()).abs().max())
        for s in llm_sites
    }
    tok_other_diff = {
        s: float((acts_c0[s].flatten(0, -2)[pos0[1:]].float() - acts_s0[s].flatten(0, -2)[pos0[1:]].float()).abs().mean())
        for s in llm_sites
    }
    codes0 = acts_s0["_vq_codes"].reshape(-1)
    assert llm0_diff == 0.0, f"llm.0 mismatch: {llm0_diff}"
    assert max(tok0_diff.values()) <= 1e-3, f"tok0 mismatch: {tok0_diff}"
    assert int(codes0.numel()) == grid * grid, f"unexpected codes len {codes0.numel()}"
    print(
        f"[sanity] patch={patch} grid={grid} n_codes={n_codes} fp32_from={a.fp32_from} "
        f"llm0_diff={llm0_diff:.2e} tok0_diff={tok0_diff} other_llm8={tok_other_diff.get('llm.8', float('nan')):.4f}",
        flush=True,
    )

    def run_self_only(enc):
        nonlocal seq_len, self_mask
        sl = int(enc.inputs["input_ids"].shape[1])
        if sl != seq_len:
            seq_len = sl
            self_mask = build_self_only_mask(seq_len, enc.stages["llm"].pos.to(dev), dev, dt)
        s_in = {k: v for k, v in enc.inputs.items() if k != "attention_mask"}
        s_in["attention_mask"] = self_mask
        with capture(taps) as acts:
            adapter.model(**s_in, use_cache=False)
        return acts

    def extract_site(acts, enc, s: str) -> torch.Tensor:
        if s in ("vq.0", "vq_quant"):
            pos = enc.stages["vq"].pos.to(dev)
        else:
            pos = enc.stages["llm"].pos.to(dev)
        return acts[s].flatten(0, -2)[pos]

    # ---- 1. Train pass: accumulate 8,192-code lookup + self-only Ridge probes ----
    code_cnt = torch.zeros(n_codes, dtype=torch.float64, device=dev)
    code_sum = torch.zeros(n_codes, d_out, dtype=torch.float64, device=dev)
    ridge = {s: Ridge(dims[s], d_out, LAMBDAS, dev) for s in ridge_sites}
    nan_inf_total = 0

    t_tr = time.time()
    for i in range(len(data["train"])):
        sample = data["train"][i]
        enc = adapter.encode(sample.image)
        cells = enc.stages["llm"].boxes.to(dev).float()
        target = canonical(sample.image, 224).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch)
        acts = run_self_only(enc)
        codes = acts["_vq_codes"].reshape(-1)
        if valid.any():
            pv = pix[valid]
            cv = codes[valid]
            code_cnt.index_add_(0, cv, torch.ones_like(cv, dtype=torch.float64))
            code_sum.index_add_(0, cv, pv.double())
            for s in ridge_sites:
                h = extract_site(acts, enc, s)[valid]
                if not torch.isfinite(h).all():
                    nan_inf_total += int((~torch.isfinite(h)).sum())
                ridge[s].update(h, pv)
        if (i + 1) % 200 == 0 or i + 1 == len(data["train"]):
            rate = (i + 1) / max(time.time() - t_tr, 1e-6)
            eta = (len(data["train"]) - i - 1) / max(rate, 1e-6) / 60.0
            print(f"[train] {i + 1}/{len(data['train'])}  {rate:.2f} img/s  eta {eta:.1f} min", flush=True)

    for r in ridge.values():
        r.solve()
    mu_global = code_sum.sum(0) / code_cnt.sum().clamp(min=1.0)

    def lookup_table(alpha: float) -> torch.Tensor:
        return ((code_sum + alpha * mu_global[None]) / (code_cnt[:, None] + alpha).clamp(min=1e-12)).float()

    tables = {al: lookup_table(al) for al in ALPHAS}
    val_sse_tot = {al: 0.0 for al in ALPHAS}
    val_sse_mean = {al: 0.0 for al in ALPHAS}
    val_sse_detail = {al: 0.0 for al in ALPHAS}

    # ---- 2. Val pass: select Ridge lambda and empirical-Bayes alpha ----
    t_va = time.time()
    for i in range(len(data["val"])):
        sample = data["val"][i]
        enc = adapter.encode(sample.image)
        cells = enc.stages["llm"].boxes.to(dev).float()
        target = canonical(sample.image, 224).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch)
        acts = run_self_only(enc)
        codes = acts["_vq_codes"].reshape(-1)
        if valid.any():
            pv = pix[valid]
            cv = codes[valid]
            p64 = pv.double()
            nv = pv.shape[0]
            for al, tab in tables.items():
                e64 = tab[cv].double() - p64
                sse = float((e64**2).sum())
                ssem = pp * float((e64.view(nv, 3, pp).mean(-1) ** 2).sum())
                val_sse_tot[al] += sse
                val_sse_mean[al] += ssem
                val_sse_detail[al] += sse - ssem
            for s in ridge_sites:
                h = extract_site(acts, enc, s)[valid]
                ridge[s].val_update(h, pv)
        if (i + 1) % 200 == 0 or i + 1 == len(data["val"]):
            rate = (i + 1) / max(time.time() - t_va, 1e-6)
            print(f"[val] {i + 1}/{len(data['val'])}  {rate:.2f} img/s", flush=True)

    for r in ridge.values():
        r.select()
    best_al_tot = min(ALPHAS, key=lambda al: val_sse_tot[al])
    best_al_mean = min(ALPHAS, key=lambda al: val_sse_mean[al])
    best_al_detail = min(ALPHAS, key=lambda al: val_sse_detail[al])

    # Load saved full-causal Ascend Ridge probes for cross-evaluation on self-only acts
    causal_W = {}
    if a.v2_probes and Path(a.v2_probes).is_file():
        pstate = torch.load(a.v2_probes, map_location=dev, weights_only=False)
        for s in ["vq.0"] + llm_sites:
            if s in pstate.get("ridge", {}):
                causal_W[s] = pstate["ridge"][s].to(dev).float()

    # ---- 3. Test pass: score lookup, vq.0, vq_quant, llm_self_only, causal->self, spatial regions ----
    st_code_tot = DenseStats(d_out, dev)
    st_code_comp = DenseStats(d_out, dev)
    st_self = {s: DenseStats(d_out, dev) for s in ridge_sites}
    st_causal_on_self = {s: DenseStats(d_out, dev) for s in causal_W}
    spatial_targets = ["codebook_lookup", "llm.0", "llm.4", "llm.8", "llm.16", "llm.32"]
    st_spatial = {
        name: {reg: DenseStats(d_out, dev) for reg in rmasks}
        for name in spatial_targets
        if name == "codebook_lookup" or name in ridge_sites
    }

    tab_tot = tables[best_al_tot]
    tab_mean = tables[best_al_mean]
    tab_detail = tables[best_al_detail]
    test_seen = 0
    test_total = 0

    def split_mean_detail(y: torch.Tensor):
        c = y.view(y.shape[0], 3, pp)
        m = c.mean(-1, keepdim=True)
        return m.expand_as(c).reshape_as(y), (c - m).reshape_as(y)

    t_te = time.time()
    for i in range(len(data["test"])):
        sample = data["test"][i]
        enc = adapter.encode(sample.image)
        cells = enc.stages["llm"].boxes.to(dev).float()
        target = canonical(sample.image, 224).to(dev)
        pix, valid = geometry.pixel_targets(target, cells, patch)
        acts = run_self_only(enc)
        codes = acts["_vq_codes"].reshape(-1)
        if valid.any():
            pv = pix[valid]
            cv = codes[valid]
            test_total += int(cv.numel())
            test_seen += int((code_cnt[cv] > 0).sum())
            st_code_tot.update(tab_tot[cv], pv)
            m_pred, _ = split_mean_detail(tab_mean[cv])
            _, d_pred = split_mean_detail(tab_detail[cv])
            comp_pred = m_pred + d_pred
            st_code_comp.update(comp_pred, pv)

            # Spatial breakdown for codebook_lookup (indexed on full 1024-token grid, masked by valid)
            m_full, _ = split_mean_detail(tab_mean[codes])
            _, d_full = split_mean_detail(tab_detail[codes])
            comp_full = m_full + d_full
            for reg, rm in rmasks.items():
                sel = valid & rm
                if sel.any():
                    st_spatial["codebook_lookup"][reg].update(comp_full[sel], pix[sel])

            for s in ridge_sites:
                h_full = extract_site(acts, enc, s)
                if not torch.isfinite(h_full).all():
                    nan_inf_total += int((~torch.isfinite(h_full)).sum())
                h = h_full[valid]
                pred_v = ridge[s].predict(h)
                st_self[s].update(pred_v, pv)
                if s in st_spatial:
                    pred_full = ridge[s].predict(h_full)
                    for reg, rm in rmasks.items():
                        sel = valid & rm
                        if sel.any():
                            st_spatial[s][reg].update(pred_full[sel], pix[sel])
                if s in causal_W:
                    hb = torch.cat([h.float(), h.new_ones(h.shape[0], 1, dtype=torch.float32)], 1)
                    st_causal_on_self[s].update(hb @ causal_W[s], pv)

        if (i + 1) % 200 == 0 or i + 1 == len(data["test"]):
            rate = (i + 1) / max(time.time() - t_te, 1e-6)
            print(f"[test] {i + 1}/{len(data['test'])}  {rate:.2f} img/s", flush=True)

    for h in promo_handles:
        h.remove()

    ref_causal = load_ref_metrics(Path(a.ref_csv), ["vq.0"] + llm_sites) if a.ref_csv else {}

    # Compute cross-token attention shares against full-causal Ascend sm_v2_s0
    attn_decomp = {}
    if ref_causal and "llm.0" in ref_causal and "r2_detail" in ref_causal["llm.0"]:
        base_d = ref_causal["llm.0"]["r2_detail"]
        base_m = ref_causal["llm.0"]["r2_mean"]
        self_llm0_d = st_self["llm.0"].summary()["r2_detail"]
        self_llm0_m = st_self["llm.0"].summary()["r2_mean"]
        for s in llm_sites:
            if s == "llm.0" or "r2_detail" not in ref_causal.get(s, {}):
                continue
            cd = ref_causal[s]["r2_detail"]
            cm = ref_causal[s]["r2_mean"]
            sd = st_self[s].summary()["r2_detail"]
            sm = st_self[s].summary()["r2_mean"]
            jump_d = cd - base_d
            jump_m = cm - base_m
            self_gain_d = sd - self_llm0_d
            self_gain_m = sm - self_llm0_m
            attn_decomp[s] = {
                "causal_r2_detail": cd,
                "self_only_r2_detail": sd,
                "total_detail_jump": jump_d,
                "self_only_detail_gain": self_gain_d,
                "attn_detail_gain": jump_d - self_gain_d,
                "attn_detail_share": (jump_d - self_gain_d) / jump_d if abs(jump_d) > 1e-6 else float("nan"),
                "causal_r2_mean": cm,
                "self_only_r2_mean": sm,
                "total_mean_jump": jump_m,
                "self_only_mean_gain": self_gain_m,
                "attn_mean_share": (jump_m - self_gain_m) / jump_m if abs(jump_m) > 1e-6 else float("nan"),
            }

    nonzero = code_cnt[code_cnt > 0]
    res = {
        "model": adapter.name,
        "base_dtype": str(dt),
        "fp32_from": a.fp32_from,
        "split_seed": a.split_seed,
        "n_images": {k: len(v) for k, v in data.items()},
        "patch": patch,
        "grid": grid,
        "n_codes": n_codes,
        "nan_inf_total": nan_inf_total,
        "sanity": {
            "llm0_all_diff": llm0_diff,
            "tok0_max_diff": tok0_diff,
            "tok_other_mean_diff": tok_other_diff,
        },
        "codebook_lookup": {
            "train_codes_used": int((code_cnt > 0).sum()),
            "train_code_count_median": float(nonzero.median()) if nonzero.numel() else 0.0,
            "test_token_coverage": test_seen / max(test_total, 1),
            "alpha_tot": best_al_tot,
            "alpha_mean": best_al_mean,
            "alpha_detail": best_al_detail,
            "single_alpha": st_code_tot.summary(),
            "per_component_alpha": st_code_comp.summary(),
        },
        "llm_self_only": {
            s: {**st_self[s].summary(), "lambda": LAMBDAS[ridge[s].best]} for s in ridge_sites
        },
        "causal_probe_on_self_only": {s: st_causal_on_self[s].summary() for s in causal_W},
        "ref_causal_ascend_bf16": ref_causal,
        "attn_decomposition": attn_decomp,
        "spatial_breakdown": {
            name: {reg: st.summary() for reg, st in reg_map.items()}
            for name, reg_map in st_spatial.items()
        },
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
        "walltime_s": round(time.time() - t0, 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\n== e003 Chameleon-7B VQ decomposition summary (wrote {out_path} in {res['walltime_s']} s) ==", flush=True)
    c1 = res["codebook_lookup"]["per_component_alpha"]
    print(
        f"  codebook_lkp : r2={c1['r2']:.4f} mean={c1['r2_mean']:.4f} (al={best_al_mean}) "
        f"detail={c1['r2_detail']:.4f} (al={best_al_detail}) used={res['codebook_lookup']['train_codes_used']}/{n_codes} "
        f"cov={res['codebook_lookup']['test_token_coverage']:.4f}",
        flush=True,
    )
    for s in ridge_sites:
        r = res["llm_self_only"][s]
        c_ref = ref_causal.get(s, {}).get("r2_detail")
        c_str = f"causal_ref={c_ref:.4f}" if c_ref is not None else ""
        sh = attn_decomp.get(s, {}).get("attn_detail_share")
        sh_str = f"attn_share={100*sh:.1f}%" if (sh is not None and not math.isnan(sh)) else ""
        print(
            f"  self {s:8s}: r2={r['r2']:.4f} mean={r['r2_mean']:.4f} detail={r['r2_detail']:.4f} "
            f"(lam={r['lambda']}) {c_str} {sh_str}",
            flush=True,
        )
    print(f"  nan_inf_total={nan_inf_total} peak_gpu_gb={res['peak_gpu_gb']}", flush=True)
    if nan_inf_total > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
