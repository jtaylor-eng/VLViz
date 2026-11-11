"""Dense reconstructions across depth: what the ridge probe at each site recovers of one
image. `vlviz recon --adapter ... --run <run dir> -o <dir>` writes one PNG per image."""

import json
from pathlib import Path

import torch

from vlviz.adapter import Adapter, stage_of
from vlviz.core import geometry
from vlviz.data.coco import Coco
from vlviz.data.transforms import canonical
from vlviz.hooks import capture
from vlviz.plots import INK, MUTED, SURFACE, nearest_sites


@torch.no_grad()
def reconstruct(adapter: Adapter, run_dir, out, images=(0, 1), depths=(0, 0.25, 0.5, 0.75, 1), data_root=None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir, out = Path(run_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    cfg = manifest["config"]
    ridge = torch.load(run_dir / "probes.pt", map_location="cpu")["ridge"]  # site -> [d + 1, 3 p^2]
    res = cfg["res"]

    by_stage: dict[str, dict[str, float]] = {}  # stage -> site -> normalized depth, ridge sites only
    for stage in dict.fromkeys(stage_of(s) for s in adapter.sites):
        peers = [s for s in adapter.sites if stage_of(s) == stage]
        depth = {s: i / max(len(peers) - 1, 1) for i, s in enumerate(peers) if s in ridge}
        if depth:
            by_stage[stage] = depth
    chosen = {stage: nearest_sites(depth, depths) for stage, depth in by_stage.items()}
    taps = {s: adapter.tap(s) for sites in chosen.values() for s in sites}
    data = Coco("test", cfg.get("split_seed", cfg["seed"]), data_root or cfg.get("data_root"))

    for idx in images:
        sample = data[idx]
        enc = adapter.encode(sample.image)
        target = canonical(sample.image, res)
        with capture(taps) as acts:
            adapter.forward(enc)
        fig, axes = plt.subplots(len(chosen), len(depths) + 1, figsize=(2.1 * (len(depths) + 1), 2.3 * len(chosen) + 0.4), facecolor=SURFACE, squeeze=False, layout="constrained")
        for row, (stage, sites) in zip(axes, chosen.items()):
            st = enc.stages[stage]
            cells = st.boxes.float()
            p = manifest["patch"][stage]
            truth, valid = geometry.pixel_targets(target, cells, p)
            panels = [("target", target)]
            for d, site in zip(depths, sites):
                h = acts[site].flatten(0, -2)[st.pos.to(acts[site].device)].float().cpu()
                pred = torch.cat([h, torch.ones(len(h), 1)], 1) @ ridge[site].float()
                # R² on this image alone, against the image's own mean patch (harsher than the
                # dataset R² in metrics.csv, and negative when the probe does worse than that mean).
                r2 = 1 - ((pred - truth)[valid] ** 2).sum() / ((truth[valid] - truth[valid].mean(0)) ** 2).sum()
                canvas = geometry.paste_patches(pred.clamp(0, 1).view(-1, 3, p, p), cells, res)
                panels.append((f"{d:.0%} depth · {site}\nimage R² {float(r2):.2f}", canvas))
            for ax, (title, img) in zip(row, panels):
                ax.imshow(img.permute(1, 2, 0).numpy())
                ax.set_title(title, fontsize=8, color=INK)
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
            row[0].set_ylabel(stage, fontsize=9, color=INK)
        fig.suptitle(f"{manifest['model']} · COCO image {sample.image_id} · ridge readout of each token's {p}x{p} px cell", x=0.01, ha="left", fontsize=9, color=MUTED)
        path = out / f"recon_{sample.image_id}.png"
        fig.savefig(path, dpi=160, facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {path}", flush=True)
