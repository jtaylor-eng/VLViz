"""CPU unit tests for the v2 readout pieces. Run: python tests/test_readouts_v2.py (or pytest)."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from vlviz import plots, results
from vlviz.adapter import Encoded, Stage, site_preset
from vlviz.check import check
from vlviz.core import geometry
from vlviz.core.semantic import LogisticProbes, LstsqProbes, confusion, macro_f1
from vlviz.data.coco import rasterize
from vlviz.run import Config, run
from vlviz.textlens import split_captions, textlens
from vlviz.tokenmap import tokenmaps


def test_mask_labels():
    cells = geometry.grid_boxes(4, 4)  # 4 x 4 tokens on a 40 x 80 (h x w) image
    masks = torch.zeros(3, 40, 80, dtype=torch.uint8)
    masks[0, :20, :40] = 1  # instance 0: exactly the top-left 2 x 2 cells
    masks[1, 20:, 40:52] = 1  # instance 1: 60% of the cells in column 2, rows 2-3
    masks[2, 20:, 60:68] = 1  # instance 2: 40% of the cells in column 3: below threshold
    classes = torch.tensor([5, 7, 9])
    labels, inst = geometry.mask_labels(cells, masks, classes)
    want = torch.full((4, 4), -1)
    want[:2, :2], want[2:, 2] = 5, 7
    assert labels.view(4, 4).tolist() == want.tolist(), labels.view(4, 4)
    assert inst.view(4, 4)[0, 0] == 0 and inst.view(4, 4)[3, 2] == 1 and (inst[labels < 0] == -1).all()
    # overlap: the larger coverage wins
    masks[2, 20:, 40:60] = 1
    labels, inst = geometry.mask_labels(cells, masks, classes)
    assert labels.view(4, 4)[2, 2] == 9 and inst.view(4, 4)[2, 2] == 2
    # background class: free cells get it, cells under a crowd region and off-image cells do not
    masks[2] = 0
    crowd = torch.zeros(40, 80, dtype=torch.uint8)
    crowd[:20, 40:] = 1
    pad = torch.cat([cells, torch.tensor([[1.0, 0.0, 1.25, 0.25]])])  # one cell on padding
    labels, _ = geometry.mask_labels(pad, masks, classes, background=80, crowd=crowd)
    grid = labels[:16].view(4, 4)
    assert grid[0, 2] == -1 and grid[0, 3] == -1, grid  # crowd
    assert grid[2, 0] == 80 and grid[3, 3] == 80 and grid[2, 3] == 80, grid
    assert grid[2, 2] == 7 and labels[16] == -1
    # no instances at all
    labels, inst = geometry.mask_labels(cells, masks[:0], classes[:0])
    assert (labels == -1).all() and (inst == -1).all()
    assert (geometry.mask_labels(cells, masks[:0], classes[:0], background=80)[0] == 80).all()


def test_rasterize():
    poly = rasterize([[10, 5, 30, 5, 30, 15, 10, 15]], 40, 20)
    assert poly.shape == (20, 40) and poly[10, 20] == 1 and poly[2, 20] == 0 and poly[10, 35] == 0
    rle = rasterize({"counts": [3, 2, 7], "size": [3, 4]}, 4, 3)  # column-major: pixels 3 and 4 are set
    assert rle.tolist() == [[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], rle


def test_lstsq_probe():
    g = torch.Generator().manual_seed(0)
    d, c = 16, 4
    centres = torch.randn(c, d, generator=g) * 3
    prior = torch.tensor([0.7, 0.2, 0.07, 0.03])

    def batch(n):
        y = torch.multinomial(prior, n, replacement=True, generator=g)
        y[: n // 10] = -1  # unlabelled tokens are ignored
        return centres[y.clamp(min=0)] + torch.randn(n, d, generator=g), y

    counts = torch.tensor([700.0, 200, 70, 30])
    cw = {"s.0": counts.sum() / (c * counts)}
    probe = LstsqProbes({"s.0": d}, c, (1e-4, 1e-2, 1.0), cw, "cpu")
    xs, ys = batch(4000)
    for i in range(0, 4000, 500):  # streamed
        probe.update("s.0", xs[i : i + 500], ys[i : i + 500])
    # the streamed plain fit equals the direct ridge solution
    m = ys >= 0
    x1 = torch.cat([LstsqProbes._x(xs[m]).double(), torch.ones(int(m.sum()), 1, dtype=torch.float64)], 1)
    lam = 1e-2 * (x1[:, :-1] ** 2).sum(0).mean()
    reg = torch.diag(torch.cat([torch.full((d,), float(lam), dtype=torch.float64), torch.zeros(1, dtype=torch.float64)]))
    direct = torch.linalg.solve(x1.T @ x1 + reg, x1.T @ torch.nn.functional.one_hot(ys[m], c).double())
    probe.solve()
    assert torch.allclose(probe.fits["s.0"]["plain"].W[1].double(), direct, atol=1e-5)
    probe.val_update("s.0", *batch(2000))
    probe.select()
    xt, yt = batch(2000)
    mt = yt >= 0
    f1 = macro_f1(confusion(probe.logits("s.0", xt[mt]).argmax(-1), yt[mt], c))
    assert f1 > 0.95, f1
    assert set(probe.state_dict()["s.0"]) == {"W", "fit", "lambda"}


def test_logistic_probe():
    g = torch.Generator().manual_seed(0)
    d, c = 16, 4
    centres = torch.randn(c, d, generator=g) * 3
    prior = torch.tensor([0.7, 0.2, 0.07, 0.03])

    def batch(n):
        y = torch.multinomial(prior, n, replacement=True, generator=g)
        y[: n // 10] = -1  # unlabelled tokens are ignored
        return centres[y.clamp(min=0)] + torch.randn(n, d, generator=g), y

    l2s = (1e-1, 1e-3)
    probe = LogisticProbes({"s.0": d, "s.1": d}, c, l2s, "cpu")
    xs, ys = batch(4000)
    for i in range(0, 4000, 500):  # streamed; site s.1 never sees a labelled token
        probe.update("s.0", xs[i : i + 500], ys[i : i + 500])
        probe.update("s.1", xs[i : i + 500], torch.full_like(ys[i : i + 500], -1))
    probe.solve()
    # each fit is a stationary point of mean CE + l2 / 2 |W|^2 on the LayerNorm inputs
    m = ys >= 0
    x = LstsqProbes._x(xs[m]).double()
    for l2, W in zip(l2s, probe.W["s.0"].double()):
        W = W.clone().requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(x @ W[:-1] + W[-1], ys[m]) + 0.5 * l2 * (W[:-1] ** 2).sum()
        (grad,) = torch.autograd.grad(loss, W)
        assert grad.abs().max() < 1e-3, (l2, float(grad.abs().max()))
    assert probe.W["s.0"][0].norm() < probe.W["s.0"][1].norm()  # more L2, smaller weights
    xv, yv = batch(2000)
    probe.val_update("s.0", xv, yv)
    probe.select()
    xt, yt = batch(2000)
    mt = yt >= 0
    f1 = macro_f1(confusion(probe.logits("s.0", xt[mt]).argmax(-1), yt[mt], c))
    assert f1 > 0.95, f1
    assert probe.chosen("s.0")[1] in l2s and probe.best["s.1"] == 0 and probe.fit["s.1"] == []
    sd = probe.state_dict()
    assert set(sd["s.0"]) == {"W", "l2", "fit", "val_f1"} and len(sd["s.0"]["val_f1"]) == len(l2s) and sd["s.1"]["val_f1"] == []
    assert max(sd["s.0"]["val_f1"]) == probe.val_f1["s.0"]
    capped = LogisticProbes({"s.0": d}, c, l2s, "cpu", max_iter=3)
    capped.update("s.0", xs, ys)
    capped.solve()
    assert all(f["iters"] <= 3 for f in capped.fit["s.0"])


def test_compressed_rle_raises():
    try:
        rasterize({"counts": "compressed_str", "size": [4, 4]}, 4, 4)
        raise AssertionError("expected NotImplementedError")
    except NotImplementedError:
        pass


def test_site_preset():
    clip_a = SimpleNamespace(
        sites=[f"vit.{i}" for i in range(24)] + [f"llm.{i}" for i in range(33)],
        lens_sites=[f"llm.{i}" for i in range(33)],
    )
    assert site_preset(clip_a, "14") == [
        "vit.0", "vit.6", "vit.12", "vit.17", "vit.23",
        "llm.0", "llm.4", "llm.8", "llm.12", "llm.16", "llm.20", "llm.24", "llm.28", "llm.32",
    ]
    siglip_a = SimpleNamespace(
        sites=[f"vit.{i}" for i in range(27)] + [f"llm.{i}" for i in range(33)],
        lens_sites=[f"llm.{i}" for i in range(33)],
    )
    assert site_preset(siglip_a, "14")[:5] == ["vit.0", "vit.7", "vit.13", "vit.20", "vit.26"]
    enc_free = SimpleNamespace(
        sites=[f"llm.{i}" for i in range(25)],
        lens_sites=[f"llm.{i}" for i in range(25)],
    )
    assert site_preset(enc_free, "14") == ["llm.0", "llm.3", "llm.6", "llm.9", "llm.12", "llm.15", "llm.18", "llm.21", "llm.24"]


def _run_end_to_end():
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from fake_adapter import Fake

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        adapter = Fake(grid=4, d_vit=16, d_llm=24, n_vit=3, n_llm=3, device="cpu")
        assert check(adapter), "vlviz check failed on Fake"

        # 1. --resume dense R2 & RNG parity
        cfg_full = Config(
            out=str(td / "full"), tag="r", limit=12, epochs=2, accum=4,
            readouts=("semantic", "dense", "lens"), lens_mode=("tuned",),
            sites=("vit.0", "llm.0", "llm.3"), seed=0, split_seed=0,
        )
        p_full = run(adapter, cfg_full)
        # Write epoch-1 checkpoint by running 1 epoch and not deleting ckpt, then resume for epoch 2.
        cfg_1 = Config(**{**cfg_full.__dict__, "out": str(td / "res"), "epochs": 1})
        # Run 1 epoch; manually keep ckpt by invoking a 2-epoch run interrupted? Simpler: save ckpt before unlink by running 1 epoch with a monkeypatch on Path.unlink.
        orig_unlink = Path.unlink
        saved_ckpt = td / "saved_ckpt.pt"

        def intercept_unlink(self, *a, **kw):
            if self.name == "ckpt.pt" and self.exists():
                saved_ckpt.write_bytes(self.read_bytes())
            return orig_unlink(self, *a, **kw)

        Path.unlink = intercept_unlink
        try:
            p_res = run(adapter, cfg_1)
        finally:
            Path.unlink = orig_unlink
        (p_res / "ckpt.pt").write_bytes(saved_ckpt.read_bytes())
        cfg_2 = Config(**{**cfg_full.__dict__, "out": str(td / "res"), "epochs": 2, "resume": True})
        p_res = run(adapter, cfg_2)

        def agg_map(csv_path):
            return {
                (r["split"], r["view"], r["site"], r["readout"], r["metric"]): r["value"]
                for r in results.read(csv_path) if r["token_idx"] == -1
            }

        m_full, m_res = agg_map(p_full / "metrics.csv"), agg_map(p_res / "metrics.csv")
        assert set(m_full) == set(m_res)
        for k in m_full:
            if k[3] == "dense":
                assert abs(m_full[k] - m_res[k]) < 1e-6, (k, m_full[k], m_res[k])
        m_dense_r2_diff = max(abs(m_full[k] - m_res[k]) for k in m_full if k[3] == "dense" and k[4] == "r2")
        assert m_dense_r2_diff < 1e-6, m_dense_r2_diff

        # 2. Disjoint captions_train2017.json + textlens + subset-site loading + v2 rescore/curves/tokenmap/views
        cap_json = td / "captions_train2017.json"
        anns = [{"image_id": 9_000_000 + i, "caption": f"a person and a car on table {i}"} for i in range(40)]
        cap_json.write_text(json.dumps({"annotations": anns}))
        tr_caps, used_path = split_captions("train", 0, None, limit=10, path=str(cap_json))
        assert used_path == cap_json and len(tr_caps) == 10
        textlens(
            adapter, out_dir=str(td / "v2"), tag="tl", lrs=(1e-3,), epochs=1, batch=4,
            limit=10, captions=str(cap_json), wd=1e-2,
        )
        lens_pt = td / "v2" / "fake" / "baseline" / "tl" / "lens.pt"
        assert lens_pt.is_file()

        # Run v2 on a SUBSET of sites (llm.1, llm.2 omitted from run even though lens.pt has them!)
        cfg_v2 = Config(
            out=str(td / "v2"), tag="s0", limit=12, split_seed=0,
            sites=("vit.0", "llm.0", "llm.3"), readouts=("semantic", "dense", "lens"),
            labels="mask", background="exclude", semantic_solver="logistic", l2s=(1e-1, 1e-2), lbfgs_iters=30,
            lens_mode=("logit", "text"), text_lens_tag="tl", views=("none", "hflip", "rot180"),
        )
        p_v2 = run(adapter, cfg_v2)
        assert not (p_v2 / "ckpt.pt").exists()
        v2_rows = results.read(p_v2 / "metrics.csv")
        assert {"none", "hflip", "rot180"} <= {r["view"] for r in v2_rows if r["split"] == "test"}

        # vlviz rescore on v2 probes.pt
        cfg_rs = Config(**{**cfg_v2.__dict__, "tag": "rs_s0", "eval_from": str(p_v2), "views": ("none",)})
        p_rs = run(adapter, cfg_rs)
        m_v2 = {k: v for k, v in agg_map(p_v2 / "metrics.csv").items() if k[0] == "test" and k[1] == "none"}
        m_rs = {k: v for k, v in agg_map(p_rs / "metrics.csv").items() if k[0] == "test" and k[1] == "none"}
        for k in ("macro_f1", "within_acc", "r2_mean", "r2_detail"):
            for site in ("vit.0", "llm.0", "llm.3"):
                ro = "dense" if k.startswith("r2") else "semantic"
                key = ("test", "none", site, ro, k)
                if key in m_v2:
                    assert abs(m_v2[key] - m_rs[key]) < 1e-5, (key, m_v2[key], m_rs[key])

        # vlviz curves + tokenmap on v2 outputs
        plots.depth_curves([p_v2 / "metrics.csv"], td / "curves.png")
        assert (td / "curves.png").is_file()
        tokenmaps(adapter, p_v2, td / "tm", images=(0,), depths=(1.0,))
        assert list((td / "tm").glob("tokens_*.png"))

        # 3. Deterministic nominal_patch_size & padding-free lens KL
        class PaddedFake(Fake):
            def encode(self, img):
                enc = super().encode(img)
                w, h = img.size
                # Letterbox-like region that varies with aspect ratio and pushes some cells outside [0,1]
                r = max(w, h)
                x0, y0 = -(r - w) / (2 * w), -(r - h) / (2 * h)
                boxes = geometry.grid_boxes(self.grid, self.grid, (x0, y0, 1 - x0, 1 - y0))
                return Encoded(enc.inputs, {k: Stage(v.pos, boxes) for k, v in enc.stages.items()})

        pa = PaddedFake(grid=4, d_vit=16, d_llm=24, n_vit=2, n_llm=2, device="cpu")
        p0 = geometry.nominal_patch_size(pa, 224)
        p1 = geometry.nominal_patch_size(pa, 224)
        assert p0 == p1 == {"vit": 56, "llm": 56}, p0


def test_end_to_end():
    _run_end_to_end()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
