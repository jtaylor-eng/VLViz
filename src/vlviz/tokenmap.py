"""Per-token predictions on sample images: each token's cell shows the semantic probe's
top-1 class (left) and the tuned lens's top-1 word (right). Where the cell has an object
label, it is tinted red-to-green by the probability given to the true class (semantic:
the probe's p(class); lens: probability mass on the class's words).
`vlviz tokenmap --adapter ... --run <run dir> -o <dir>` writes one PNG per (image, site)."""

import json
from pathlib import Path

import torch

from vlviz.adapter import Adapter, stage_of
from vlviz.core import geometry, tuned_lens
from vlviz.core.semantic import LinearProbes
from vlviz.data.coco import Coco
from vlviz.hooks import capture
from vlviz.plots import INK, MUTED, RED_GREEN, SURFACE, nearest_sites


@torch.no_grad()
def tokenmaps(adapter: Adapter, run_dir, out, images=(0, 1), depths=(0.5, 1.0), stage=None, data_root=None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    run_dir, out = Path(run_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    cfg, dims, dev = manifest["config"], manifest["site_dims"], adapter.device
    state = torch.load(run_dir / "probes.pt", map_location=dev)
    data = Coco("test", cfg.get("split_seed", cfg["seed"]), data_root or cfg.get("data_root"))
    names = data.names

    sem = lens = None
    if state.get("semantic"):
        sem = LinearProbes(dims, len(names)).to(dev)
        sem.load_state_dict(state["semantic"])
    lens_sites = [s for s in adapter.lens_sites if s in dims]
    final = adapter.lens_sites[-1] if lens_sites else None
    if state.get("lens") is not None and lens_sites:
        lens = tuned_lens.TunedLens({s: dims[s] for s in lens_sites if s != final}, cfg["lens_rank"]).to(dev)
        lens.load_state_dict(state["lens"])
        vocab = adapter.vocab()

    stage = stage or (stage_of(final) if final else stage_of(manifest["sites"][0]))
    peers = [s for s in adapter.sites if stage_of(s) == stage]
    depth = {s: i / max(len(peers) - 1, 1) for i, s in enumerate(peers) if s in dims}
    chosen = list(dict.fromkeys(nearest_sites(depth, depths)))
    taps = {s: adapter.tap(s) for s in chosen}
    cmap = LinearSegmentedColormap.from_list("red_green", RED_GREEN)
    halo = [pe.withStroke(linewidth=1.0, foreground="white")]

    for idx in images:
        sample = data[idx]
        enc = adapter.encode(sample.image)
        st = enc.stages[stage]
        cells = st.boxes.float().to(dev)
        labels, _ = geometry.box_labels(cells, sample.boxes.to(dev), sample.classes.to(dev))
        with capture(taps) as acts:
            adapter.forward(enc)
        w, h_img = sample.image.size
        for site in chosen:
            h = acts[site].flatten(0, -2)[st.pos.to(dev)]
            panels = []  # (title, text per token, p(true) per token or None)
            if sem:
                prob = sem.logits(site, h).softmax(-1)
                p_true = prob.gather(1, labels.clamp(min=0)[:, None]).squeeze(1)
                panels.append(("semantic probe: top-1 class", [names[i] for i in prob.argmax(-1).tolist()], p_true))
            if lens and site in lens_sites:
                logp = lens.logp(site, h, adapter.unembed)
                name_mask, syn_mask = tuned_lens.class_vocab_masks(vocab, names, data.synonyms, logp.shape[-1], dev)
                eff = tuned_lens.effective_mask(logp.topk(cfg["topk"], -1).indices, name_mask, syn_mask)
                p_true = (logp.exp() * eff[labels.clamp(min=0)]).sum(-1)
                # classes with no matching vocab token cannot be scored: leave them untinted
                p_true[~(name_mask | syn_mask).any(1)[labels.clamp(min=0)]] = float("nan")
                words = [vocab[i].strip() if i < len(vocab) else "?" for i in logp.argmax(-1).tolist()]
                panels.append(("tuned lens: top-1 token", words, p_true))
            if not panels:
                continue
            fig, axes = plt.subplots(1, len(panels), figsize=(9.2 * len(panels), 9.2 * h_img / w + 0.9), facecolor=SURFACE, squeeze=False, layout="constrained")
            for ax, (title, texts, p_true) in zip(axes[0], panels):
                ax.imshow(sample.image, extent=(0, 1, 1, 0), aspect="auto")
                ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="white", alpha=0.45, linewidth=0))
                for (x0, y0, x1, y1), text, y, p in zip(cells.tolist(), texts, labels.tolist(), p_true.tolist()):
                    if x0 < 0 or y0 < 0 or x1 > 1 or y1 > 1:
                        continue
                    if y >= 0 and p == p:
                        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=cmap(p), alpha=0.6, linewidth=0))
                    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text[:7], ha="center", va="center", fontsize=4.6,
                            color=INK if y >= 0 else MUTED, path_effects=halo)  # fmt: skip
                ax.set_xlim(0, 1), ax.set_ylim(1, 0)
                ax.set_box_aspect(h_img / w)
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.set_title(title, loc="left", fontsize=10, color=INK)
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
            cbar = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.01)
            cbar.set_label("probability given to the true class (tinted cells have an object label)", fontsize=8, color=MUTED)
            cbar.ax.tick_params(labelsize=7, colors=MUTED, length=0)
            cbar.outline.set_visible(False)
            present = ", ".join(sorted({names[c] for c in sample.classes.tolist()}))
            fig.suptitle(f"{manifest['model']} · {site} ({depth[site]:.0%} depth) · COCO image {sample.image_id} · objects: {present}", x=0.01, ha="left", fontsize=9, color=MUTED)
            path = out / f"tokens_{sample.image_id}_{site}.png"
            fig.savefig(path, dpi=150, facecolor=SURFACE)
            plt.close(fig)
            print(f"wrote {path}", flush=True)
