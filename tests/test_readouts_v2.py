"""CPU unit tests for the v2 readout pieces. Run: python tests/test_readouts_v2.py (or pytest)."""

import torch

from vlviz.core import geometry
from vlviz.core.semantic import LogisticProbes, LstsqProbes, confusion, macro_f1
from vlviz.data.coco import rasterize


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
