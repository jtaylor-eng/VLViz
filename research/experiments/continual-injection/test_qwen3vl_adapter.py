"""CPU unit tests for models/qwen3vl/adapter.py using a miniature Qwen3VLForConditionalGeneration.

Verifies:
1. `vlviz.check.check` passes on landscape & portrait images (including logits, vocab, encode_text,
   and all zero_ds* / mean_ds* conditions).
2. Exact DeepStack residual identity: llm.{k+1} - pre.{k} == ds.{k} at visual token positions.
3. Exact ablation causality: zero_ds{k} leaves upstream stages bit-identical, zeroes ds.{k}, and
   makes llm.{k+1} == pre.{k}; mean_ds{k} sets llm.{k+1} - pre.{k} == mu_{k}.
4. Exact spatial alignment: vit_boxes (block-major) and merged_boxes (raster) match the pixels in
   Qwen2VLImageProcessor's patchified pixel_values.
"""

from pathlib import Path
import sys
import tempfile

from PIL import Image
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "models" / "qwen3vl"))

from adapter import Qwen3VL, _load_means  # noqa: E402
from vlviz.adapter import site_preset  # noqa: E402
from vlviz.check import check  # noqa: E402
from vlviz.core import geometry  # noqa: E402
from vlviz.data.transforms import canonical  # noqa: E402
from vlviz.hooks import capture  # noqa: E402


class _TinyTokenizer:
    """Minimal byte-level-BPE-like tokenizer with Qwen3 chat template & image tokens."""

    def __init__(self):
        self.padding_side = "right"
        self.special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<|vision_start|>": 3,
            "<|vision_end|>": 4,
            "<|image_pad|>": 5,
            "<|video_pad|>": 6,
        }
        words = [
            "user", "assistant", "\n", "Describe", "the", "image", ".", "A", "cat",
            "sitting", "on", "a", "wooden", "table", "Two", "dogs", "running", "in",
            "park", "dog", "car", "person", "chair", "bottle", "cup", "light",
        ]
        self.id_to_tok = [None] * (len(self.special) + 2 * len(words))
        for tok, idx in self.special.items():
            self.id_to_tok[idx] = tok
        cur = len(self.special)
        self.tok_to_id = dict(self.special)
        for w in words:
            for piece in (w, "Ġ" + w):
                self.id_to_tok[cur] = piece
                self.tok_to_id[piece] = cur
                cur += 1
        self.pad_token_id = 0
        self.bos_token_id = None
        self.eos_token_id = 2
        self.image_token = "<|image_pad|>"
        self.video_token = "<|video_pad|>"
        self.image_token_id = 5
        self.video_token_id = 6
        self.vision_start_token = "<|vision_start|>"
        self.vision_end_token = "<|vision_end|>"
        self.vision_start_token_id = 3
        self.vision_end_token_id = 4

    def __len__(self):
        return len(self.id_to_tok)

    def convert_tokens_to_ids(self, tok):
        return self.tok_to_id[tok]

    def convert_ids_to_tokens(self, ids):
        return [self.id_to_tok[i] for i in ids]

    def _encode_one(self, text: str) -> list[int]:
        ids = []
        i = 0
        while i < len(text):
            matched = False
            for sp, sid in self.special.items():
                if text.startswith(sp, i):
                    ids.append(sid)
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            if text[i] == " ":
                i += 1
                j = i
                while j < len(text) and text[j] not in " \n<":
                    j += 1
                w = text[i:j].rstrip(".")
                ids.append(self.tok_to_id.get("Ġ" + w, self.tok_to_id.get("Ġthe")))
                i = j
            elif text[i] == "\n":
                ids.append(self.tok_to_id["\n"])
                i += 1
            else:
                j = i
                while j < len(text) and text[j] not in " \n<":
                    j += 1
                w = text[i:j].rstrip(".")
                ids.append(self.tok_to_id.get(w, self.tok_to_id.get("the")))
                i = j
        return ids

    def __call__(self, texts, return_tensors="pt", padding=False, add_special_tokens=False, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self._encode_one(t) for t in texts]
        max_len = max(len(s) for s in seqs) if padding else len(seqs[0])
        ids = torch.full((len(seqs), max_len), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for row, s in enumerate(seqs):
            ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[row, : len(s)] = 1
        out = {"input_ids": ids, "attention_mask": mask}
        if kwargs.get("return_mm_token_type_ids"):
            out["mm_token_type_ids"] = (ids == self.image_token_id).long()
        class _Batch(dict):
            def __getattr__(self, k):
                return self[k]

            def to(self, dev):
                return _Batch({k: v.to(dev) for k, v in self.items()})

        return _Batch(out)


class _TinyProcessor:
    def __init__(self):
        self.tokenizer = _TinyTokenizer()
        self.image_processor = Qwen2VLImageProcessor(
            patch_size=16,
            temporal_patch_size=2,
            merge_size=2,
            size={"shortest_edge": 64 * 64, "longest_edge": 192 * 192},
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
        )

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|>\n<|im_start|>assistant\n"

    def __call__(self, text, images, return_tensors="pt"):
        img_out = self.image_processor(images=images, return_tensors=return_tensors)
        thw = img_out["image_grid_thw"][0]
        n_img = int(thw.prod().item()) // (self.image_processor.merge_size ** 2)
        expanded = [t.replace("<|image_pad|>", "<|image_pad|>" * n_img, 1) for t in text]
        txt_out = self.tokenizer(expanded, return_tensors=return_tensors, return_mm_token_type_ids=True)
        return {**txt_out, **img_out}


def _make_tiny_adapter(ds_means=None):
    torch.manual_seed(0)
    proc = _TinyProcessor()
    cfg = Qwen3VLConfig(
        image_token_id=5,
        video_token_id=6,
        vision_start_token_id=3,
        vision_end_token_id=4,
        vision_config={
            "depth": 6,
            "deepstack_visual_indexes": [1, 3, 5],
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "num_position_embeddings": 16,
            "out_hidden_size": 48,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        text_config={
            "vocab_size": len(proc.tokenizer),
            "hidden_size": 48,
            "intermediate_size": 96,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 12,
            "max_position_embeddings": 512,
            "bos_token_id": 0,
            "eos_token_id": 2,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 2, 2], "rope_type": "default"},
        },
    )
    model = Qwen3VLForConditionalGeneration(cfg).eval()
    return Qwen3VL(model, proc, name="qwen3vl_tiny", ds_means=ds_means)


def test_check_and_deepstack_identities():
    means = [torch.randn(48) * 0.25 for _ in range(3)]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "ds_means.pt"
        torch.save({f"ds.{k}": m for k, m in enumerate(means)}, p)
        loaded = _load_means(str(p), 3)
        assert all(torch.equal(a, b) for a, b in zip(means, loaded))

    adapter = _make_tiny_adapter(ds_means=means)
    assert check(adapter), "vlviz check failed on tiny Qwen3VL"

    # Check site_preset("14") includes all ds and pre sites
    p14 = site_preset(adapter, "14")
    assert all(f"ds.{k}" in p14 for k in range(3))
    assert all(f"pre.{k}" in p14 for k in range(3))
    assert p14[-1] == adapter.lens_sites[-1]

    # Exact residual addition identity: llm.{k+1} - pre.{k} == ds.{k} at visual positions
    img = Image.fromarray(torch.randint(0, 256, (160, 224, 3), dtype=torch.uint8).numpy())
    enc = adapter.encode(img)
    taps = {s: adapter.tap(s) for s in adapter.sites}
    with torch.no_grad(), capture(taps) as base:
        adapter.forward(enc)

    pos = enc.stages["llm"].pos
    for k in range(3):
        diff = base[f"llm.{k + 1}"][0, pos] - base[f"pre.{k}"][0, pos]
        err = float((diff - base[f"ds.{k}"]).abs().max())
        assert err < 1e-5, f"ds.{k} residual identity failed: max err {err}"

    # Zero-ablation causality per injection
    for k in range(3):
        with torch.no_grad(), adapter.conditions[f"zero_ds{k}"](), capture(taps) as ab:
            adapter.forward(enc)
        # Upstream stages must be bit-identical
        for s in [f"vit.{i}" for i in range(7)] + [f"llm.{i}" for i in range(k + 1)] + [f"pre.{i}" for i in range(k + 1)]:
            assert torch.equal(base[s], ab[s]), f"zero_ds{k} mutated upstream site {s}"
        assert float(ab[f"ds.{k}"].abs().max()) == 0.0
        assert torch.allclose(ab[f"llm.{k + 1}"][0, pos], ab[f"pre.{k}"][0, pos], atol=1e-6)
        assert not torch.equal(base[f"llm.{k + 1}"][0, pos], ab[f"llm.{k + 1}"][0, pos])

    # zero_ds_all
    with torch.no_grad(), adapter.conditions["zero_ds_all"](), capture(taps) as ab_all:
        adapter.forward(enc)
    for k in range(3):
        assert float(ab_all[f"ds.{k}"].abs().max()) == 0.0
        assert torch.allclose(ab_all[f"llm.{k + 1}"][0, pos], ab_all[f"pre.{k}"][0, pos], atol=1e-6)

    # mean_ds{k} and mean_ds_all
    for k in range(3):
        with torch.no_grad(), adapter.conditions[f"mean_ds{k}"](), capture(taps) as mb:
            adapter.forward(enc)
        diff = mb[f"llm.{k + 1}"][0, pos] - mb[f"pre.{k}"][0, pos]
        assert torch.allclose(diff, means[k].expand_as(diff), atol=1e-5), f"mean_ds{k} mismatch"

    with torch.no_grad(), adapter.conditions["mean_ds_all"](), capture(taps) as mb_all:
        adapter.forward(enc)
    for k in range(3):
        diff = mb_all[f"llm.{k + 1}"][0, pos] - mb_all[f"pre.{k}"][0, pos]
        assert torch.allclose(diff, means[k].expand_as(diff), atol=1e-5), f"mean_ds_all mismatch at {k}"

    # Spatial box alignment: quadrant-colored image matches patchified pixel_values
    h, w = 128, 192
    arr = torch.zeros((h, w, 3), dtype=torch.uint8)
    arr[: h // 2, : w // 2] = torch.tensor([255, 0, 0], dtype=torch.uint8)     # top-left: red
    arr[: h // 2, w // 2 :] = torch.tensor([0, 255, 0], dtype=torch.uint8)     # top-right: green
    arr[h // 2 :, : w // 2] = torch.tensor([0, 0, 255], dtype=torch.uint8)     # bottom-left: blue
    arr[h // 2 :, w // 2 :] = torch.tensor([255, 255, 0], dtype=torch.uint8)   # bottom-right: yellow
    qimg = Image.fromarray(arr.numpy())
    qenc = adapter.encode(qimg)
    # Recover per-patch mean RGB from normalized pixel_values: shape [N_vit, C*t*p*p]
    pv = qenc.inputs["pixel_values"].reshape(-1, 3, 2, 16, 16)
    pv_rgb = (pv.mean(dim=(2, 3, 4)) * 0.5 + 0.5).clamp(0, 1)  # undo mean=0.5, std=0.5
    # Compare against canonical image sampled at vit_boxes
    can = canonical(qimg, 224)
    vit_pix, valid = geometry.pixel_targets(can, qenc.stages["vit"].boxes, p=4)
    assert valid.all()
    box_rgb = vit_pix.view(-1, 3, 16).mean(-1)
    max_color_err = float((pv_rgb - box_rgb).abs().max())
    assert max_color_err < 0.05, f"vit_boxes spatial misalignment: max color err {max_color_err}"

    # Merged boxes: each merged box covers its 4 child vit_boxes
    vboxes = qenc.stages["vit"].boxes.view(-1, 4, 4)
    mboxes = qenc.stages["llm"].boxes
    assert torch.allclose(vboxes[:, :, 0].min(1).values, mboxes[:, 0], atol=1e-5)
    assert torch.allclose(vboxes[:, :, 1].min(1).values, mboxes[:, 1], atol=1e-5)
    assert torch.allclose(vboxes[:, :, 2].max(1).values, mboxes[:, 2], atol=1e-5)
    assert torch.allclose(vboxes[:, :, 3].max(1).values, mboxes[:, 3], atol=1e-5)
    print("ALL QWEN3VL ADAPTER UNIT TESTS PASSED")


def test_compute_ds_means():
    import json
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compute_ds_means import compute_ds_means  # noqa: E402

    adapter = _make_tiny_adapter()
    adapter.model.to(torch.bfloat16)
    g = torch.Generator().manual_seed(123)
    imgs = [
        Image.fromarray(torch.randint(0, 256, shape, generator=g, dtype=torch.uint8).numpy())
        for shape in [(128, 192, 3), (192, 128, 3), (160, 160, 3), (128, 160, 3)]
    ]
    dataset = [SimpleNamespace(image=im) for im in imgs]

    # Reference brute-force full-forward mean
    taps = {f"ds.{k}": adapter.tap(f"ds.{k}") for k in range(3)}
    ref = {f"ds.{k}": [] for k in range(3)}
    for item in dataset:
        enc = adapter.encode(item.image)
        with torch.no_grad(), capture(taps) as acts:
            adapter.forward(enc)
        for k in range(3):
            ref[f"ds.{k}"].append(acts[f"ds.{k}"].flatten(0, -2)[enc.stages["ds"].pos].double())
    ref_means = {k: torch.cat(v, 0).mean(0).float() for k, v in ref.items()}

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "means_out"
        meta = compute_ds_means(adapter, out_dir, split_seed=0, norm_samples=2, dataset=dataset)
        assert meta["used_visual_only"] is True
        assert meta["visual_vs_forward_max_abs_diff"] < 1e-6
        assert meta["n_images"] == 4
        assert meta["norm_samples"] == 2
        saved = torch.load(out_dir / "ds_means.pt", map_location="cpu", weights_only=True)
        for k in range(3):
            s = f"ds.{k}"
            assert torch.allclose(saved[s], ref_means[s], atol=1e-5), f"{s} mean mismatch"
            assert "ds_to_pre_norm_ratio_mean" in meta["sites"][s]
            assert "cos_ds_pre_mean" in meta["sites"][s]
        loaded_list = _load_means(str(out_dir / "ds_means.pt"), 3)
        adapter_m = _make_tiny_adapter(ds_means=loaded_list)
        assert set(adapter_m.conditions) >= {"mean_ds0", "mean_ds1", "mean_ds2", "mean_ds_all"}
        assert check(adapter_m), "vlviz check failed with computed ds_means.pt"
        parsed = json.loads((out_dir / "ds_means.json").read_text())
        assert parsed["n_images"] == 4
    print("ALL COMPUTE_DS_MEANS UNIT TESTS PASSED")


def test_resample_patch():
    import csv
    import json
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from resample_patch import DenseAccum, resample_patch  # noqa: E402
    from vlviz.core import tuned_lens  # noqa: E402

    # 1. Exact math check on DenseAccum with pred = 0.2 * y_host + 0.6 * y_donor
    g = torch.Generator().manual_seed(7)
    n, pp = 200, 16
    yh = torch.rand(n, 3 * pp, generator=g)
    yd = torch.rand(n, 3 * pp, generator=g)
    pred = 0.2 * yh + 0.6 * yd
    acc_h = DenseAccum(3 * pp, torch.device("cpu"))
    acc_d = DenseAccum(3 * pp, torch.device("cpu"))
    acc_h.update(pred, yh)
    acc_d.update(pred, yd)
    mh, md = acc_h.metrics(), acc_d.metrics()
    assert abs(mh["slope_detail"] - 0.2) < 0.05, f"unexpected host slope_detail {mh}"
    assert abs(md["slope_detail"] - 0.6) < 0.05, f"unexpected donor slope_detail {md}"
    assert md["r2_detail"] > 0.5 and md["corr_detail"] > 0.85, f"unexpected donor dense metrics {md}"

    # 2. End-to-end tiny Qwen3VL resample_patch across all 7 conditions + singleton exclusion
    means = [torch.randn(48) * 0.1 for _ in range(3)]
    adapter = _make_tiny_adapter(ds_means=means)
    sites = ("pre.0", "pre.1", "pre.2", "llm.0", "llm.1", "llm.2", "llm.3", "llm.6")
    patch_llm = 4
    d_out = 3 * patch_llm * patch_llm
    names = ["person", "cat", "dog", "car"]
    synonyms = [["man"], [], [], ["vehicle"]]

    # 5 images: 2 landscape (128x192), 2 portrait (192x128), 1 square singleton (160x160)
    shapes = [(128, 192), (192, 128), (128, 192), (192, 128), (160, 160)]
    samples = []
    for idx, (h, w) in enumerate(shapes):
        arr = torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.uint8).numpy()
        img = Image.fromarray(arr)
        m0 = torch.zeros((h, w), dtype=torch.uint8)
        m1 = torch.zeros((h, w), dtype=torch.uint8)
        m0[:, : w // 2] = 1
        m1[:, w // 2 :] = 1
        c0 = idx % len(names)
        c1 = (idx + 1) % len(names)
        samples.append(
            SimpleNamespace(
                image_id=100 + idx,
                image=img,
                boxes=torch.tensor([[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 1.0, 1.0]]),
                classes=torch.tensor([c0, c1], dtype=torch.long),
                masks=torch.stack([m0, m1]),
                crowd=None,
            )
        )

    class _MiniDataset(list):
        def __init__(self, items):
            super().__init__(items)
            self.names = names
            self.synonyms = synonyms

    ds = _MiniDataset(samples)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        # Write synthetic baseline probes.pt + manifest.json
        sem_state = {s: {"W": torch.randn(49, len(names)) * 0.1, "l2": 0.01} for s in sites}
        ridge_state = {s: torch.randn(49, d_out) * 0.05 for s in sites}
        lt = tuned_lens.TunedLens({s: 48 for s in sites if s.startswith("llm.") and s != "llm.6"}, None)
        probes_path = tmp_p / "probes.pt"
        torch.save({"semantic": sem_state, "ridge": ridge_state, "lens_text": lt.state_dict()}, probes_path)
        (tmp_p / "manifest.json").write_text(json.dumps({"patch": {"pre": patch_llm, "llm": patch_llm}}))

        out_dir = tmp_p / "resample_out"
        summary = resample_patch(
            adapter,
            probes_path=probes_path,
            out_dir=out_dir,
            conditions=("none", "patch_ds0", "patch_ds1", "patch_ds2", "patch_ds_all", "mean_ds_all", "zero_ds_all"),
            sites=sites,
            dataset=ds,
            res=64,
        )
        assert summary["n_total"] == 5
        assert summary["n_paired"] == 4
        assert summary["n_singletons_excluded"] == 1
        assert summary["used_visual_only"] is True
        assert summary["visual_vs_forward_max_abs_diff"] < 1e-5
        assert all(v == 0.0 for v in summary["upstream_verify_max_abs_diff"].values())
        assert all(v < 1e-4 for v in summary["patch_verify_max_abs_diff"].values())

        rows = list(csv.DictReader(open(out_dir / "metrics.csv")))
        conds_seen = {r["condition"] for r in rows}
        roles_seen = {r["role"] for r in rows}
        readouts_seen = {r["readout"] for r in rows}
        assert conds_seen == {"none", "patch_ds0", "patch_ds1", "patch_ds2", "patch_ds_all", "mean_ds_all", "zero_ds_all"}
        assert roles_seen == {"host", "donor", "conflict"}
        assert readouts_seen == {"dense", "semantic", "lens_logit", "lens_text"}
    print("ALL RESAMPLE_PATCH UNIT TESTS PASSED")


if __name__ == "__main__":
    test_check_and_deepstack_identities()
    test_compute_ds_means()
    test_resample_patch()
