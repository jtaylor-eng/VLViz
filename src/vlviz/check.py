"""Acceptance test for an adapter: `vlviz check --adapter path.py:make`. Needs no dataset.
An adapter is done when this passes and a `vlviz run --limit 150` smoke completes."""

import torch
from PIL import Image

from vlviz.adapter import Adapter, stage_of
from vlviz.core import geometry, tuned_lens
from vlviz.hooks import capture


def _image(w: int, h: int, seed: int) -> Image.Image:
    g = torch.Generator().manual_seed(seed)
    return Image.fromarray(torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.uint8).numpy())


@torch.no_grad()
def check(adapter: Adapter) -> bool:
    ok = True

    def report(name, passed, detail=""):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}", flush=True)

    sites, lens_sites = list(adapter.sites), list(adapter.lens_sites)
    report("site names are unique '<stage>.<i>'", len(set(sites)) == len(sites) and all(s.count(".") == 1 for s in sites), f"{len(sites)} sites")
    report("lens_sites are sites, in the same order", lens_sites == [s for s in sites if s in lens_sites])
    taps = {s: adapter.tap(s) for s in sites}

    def forward(enc):
        with capture(taps) as acts:
            adapter.forward(enc)
        return acts

    def tokens(acts, enc, site):
        return acts[site].flatten(0, -2)[enc.stages[stage_of(site)].pos.to(acts[site].device)]

    for w, h in ((640, 480), (375, 500)):  # landscape and portrait
        tag = f"[{w}x{h}]"
        enc = adapter.encode(_image(w, h, w))
        report(f"{tag} every site's stage is in Encoded.stages", {stage_of(s) for s in sites} <= set(enc.stages), str(sorted(enc.stages)))
        for name, st in enc.stages.items():
            n = len(st.pos)
            good = st.pos.dtype == torch.long and st.pos.ndim == 1 and n > 0
            detail = f"{n} tokens"
            if st.boxes is not None:
                b = st.boxes.float()
                good &= tuple(b.shape) == (n, 4) and bool((b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all())
                inside = geometry.grid_bins(b, 24) < 24 * 24
                good &= bool(inside.any()) and float(b.min()) > -2 and float(b.max()) < 3
                detail += f", {int(inside.sum())} centred in the image, target patch {geometry.patch_size(b, 224)} px at 224"
            report(f"{tag} stage {name!r}: pos and boxes well formed", good, detail)

        acts = forward(enc)
        report(f"{tag} every tap fires", set(acts) == set(sites), f"missing {sorted(set(sites) - set(acts))}")
        if set(acts) != set(sites):
            return False
        shapes = {}
        for s in sites:
            rows = acts[s].flatten(0, -2).shape[0]
            shapes[s] = int(enc.stages[stage_of(s)].pos.max()) < rows and bool(torch.isfinite(tokens(acts, enc, s).float()).all())
        report(f"{tag} pos indexes every site's activation, values finite", all(shapes.values()), f"bad {[s for s, v in shapes.items() if not v]}")
        again = forward(enc)
        same = all(torch.equal(acts[s], again[s]) for s in sites)
        report(f"{tag} forward is deterministic", same)

        if lens_sites:
            final = lens_sites[-1]
            dims = {tokens(acts, enc, s).shape[-1] for s in lens_sites}
            report(f"{tag} lens sites share one width", len(dims) == 1, str(dims))
            logits = adapter.unembed(tokens(acts, enc, final)).float()
            vocab = adapter.vocab()
            report(f"{tag} unembed gives [N, vocab]", logits.ndim == 2 and len(vocab) > 0, f"{tuple(logits.shape)}, {len(vocab)} vocab strings (ids beyond them never match a class)")
            if hasattr(adapter, "logits"):
                ref = adapter.logits(enc).float()
                err = float((logits - ref).abs().max()) if ref.shape == logits.shape else float("inf")
                report(f"{tag} unembed(final site) equals the model's logits", err <= 1e-3 * float(ref.abs().max()), f"max abs diff {err:.3g}")
            else:
                print(f"SKIP  {tag} unembed(final site) equals the model's logits  (adapter has no logits())")

        for name, cond in adapter.conditions.items():
            with cond():
                changed = forward(enc)
            report(f"{tag} condition {name!r} changes an activation", any(not torch.equal(acts[s], changed[s]) for s in sites))

    if lens_sites:
        vocab = adapter.vocab()
        initial = sum(t.startswith(" ") for t in vocab)
        found = [w for w in ("dog", "car", "person", "table") if tuned_lens.word_token_ids(vocab, w)]
        report("vocab() marks word-initial tokens with a leading space", initial > 0 and len(found) == 4, f"{initial} word-initial, matched {found}")
        if hasattr(adapter, "encode_text"):
            t_enc = adapter.encode_text(["A cat sitting on a wooden table.", "Two dogs running in the park."])
            t_taps = {s: adapter.tap(s) for s in lens_sites}
            with capture(t_taps) as t_acts:
                adapter.forward(t_enc)
            t_pos = t_enc.stages["llm"].pos
            t_ok = (
                len(t_pos) > 0
                and set(t_acts) == set(lens_sites)
                and all(
                    int(t_pos.max()) < t_acts[s].flatten(0, -2).shape[0]
                    and bool(torch.isfinite(t_acts[s].flatten(0, -2)[t_pos.to(t_acts[s].device)].float()).all())
                    for s in lens_sites
                )
            )
            report("encode_text() fires all lens_sites with finite activations", t_ok, f"{len(t_pos)} text tokens")

    print("OK" if ok else "FAILED")
    return ok
