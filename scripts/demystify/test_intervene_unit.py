"""CPU unit tests for bagel_intervene.py helpers (no model). Run on the server (bagel env):
    LUMM_MULTI_IMAGE=1 python scripts/demystify/test_intervene_unit.py
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["LUMM_MULTI_IMAGE"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bagel_intervene as B  # noqa: E402

E = B.E


def rand_img(rng, w, h):
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def arr(im):
    return np.asarray(im, np.float64)


def test_select_indices():
    a = B.select_indices(1000, 300)
    assert a == B.select_indices(1000, 300), "not deterministic"
    assert len(a) == 300 and len(set(a)) == 300 and a == sorted(a) and all(0 <= i < 1000 for i in a)
    assert B.select_indices(150, 300) == list(range(150))
    assert B.select_indices(150, 0) == list(range(150))
    # worker sharding covers the subset exactly once
    shards = [a[w::8] for w in range(8)]
    assert sorted(sum(shards, [])) == a


def test_derangement():
    for n in range(2, 60):
        ids = list(range(100, 100 + 3 * n, 3))
        d = B.derangement(ids)
        assert sorted(d) == ids and sorted(d.values()) == ids, "not a bijection"
        assert all(d[i] != i for i in ids), f"fixed point at n={n}"
    assert B.derangement(list(range(10))) == B.derangement(list(range(10)))


def test_pixel_conditions():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as t:
        tdir = Path(t)
        sizes = [(512, 384), (640, 640), (384, 512), (448, 320)]
        ids = [3, 7, 11, 20]
        for i, (w, h) in zip(ids, sizes):
            rand_img(rng, w, h).save(tdir / f"{i:05d}.png")
        traces = {i: {"idx": i} for i in ids}
        msum = B.mean_sum(tdir, ids)
        manual = sum(arr(Image.open(tdir / f"{i:05d}.png").resize(B.MEAN_SIZE, Image.BICUBIC)) for i in ids)
        assert np.allclose(msum, manual)
        other_of = B.derangement(ids)
        idx = 7
        gen = Image.open(tdir / f"{idx:05d}.png").convert("RGB")
        W, H = gen.size
        last_input = rand_img(rng, 300, 200)

        def P(cond, seed=idx):
            return B.build_pixel_image(cond, idx, gen, tdir, traces, msum, other_of, last_input, seed)

        assert np.array_equal(arr(P("gen")), arr(gen))
        for c, v in [("black", 0), ("gray", 128)]:
            im = P(c)
            assert im.size == (W, H) and (arr(im) == v).all(), c
        nz = P("noise")
        assert nz.size == (W, H) and arr(nz).std() > 60, "noise not uniform-ish"
        assert np.array_equal(arr(P("noise")), arr(nz)), "noise not deterministic per seed"
        assert not np.array_equal(arr(P("noise", seed=8)), arr(nz)), "noise identical across seeds"
        assert np.array_equal(arr(P("noise_s0")), arr(gen)), "sigma=0 must be identity"
        d1 = arr(P("noise_s0.1")) - arr(gen)
        d5 = arr(P("noise_s0.5")) - arr(gen)
        assert 15 < d1.std() < 35 and d5.std() > d1.std() * 2.5, (d1.std(), d5.std())
        assert P("input") is last_input
        assert np.array_equal(arr(P("other")), arr(Image.open(tdir / f"{other_of[idx]:05d}.png")))
        # leave-one-out mean: excludes the item itself, resized back to the item's size
        others = [i for i in ids if i != idx]
        loo = sum(arr(Image.open(tdir / f"{i:05d}.png").resize(B.MEAN_SIZE, Image.BICUBIC)) for i in others) / len(others)
        want = Image.fromarray(np.clip(np.rint(loo), 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        m = P("mean")
        assert m.size == (W, H) and np.abs(arr(m) - arr(want)).max() <= 1, "LOO mean wrong"
        with_self = (loo * len(others) + arr(gen.resize(B.MEAN_SIZE, Image.BICUBIC))) / len(ids)
        assert np.abs(with_self - loo).mean() > 1, "test images too similar to detect leakage"
        assert np.array_equal(arr(P("mix_a0")), arr(m)), "alpha=0 must equal mean"
        assert np.array_equal(arr(P("mix_a1")), arr(gen)), "alpha=1 must equal gen"
        h = arr(P("mix_a0.5"))
        assert np.abs(h - (arr(m) + arr(gen)) / 2).max() <= 1
        try:
            P("bogus")
            raise AssertionError("unknown cond accepted")
        except ValueError:
            pass


class FakeCache:
    def __init__(self, layers, n):
        self.key_cache = {L: torch.arange(n * 6, dtype=torch.float32).view(n, 2, 3) + L for L in range(layers)}
        self.value_cache = {L: -self.key_cache[L].clone() for L in range(layers)}


def test_knockout():
    cache = FakeCache(4, 50)
    ctx = {"past_key_values": cache, "kv_lens": [50], "ropes": [17]}
    keep = {L: cache.key_cache[L][:30].clone() for L in cache.key_cache}
    ctx = B.knockout(ctx, 30)
    assert ctx["kv_lens"] == [30] and ctx["ropes"] == [17], "rope must be kept"
    for L in cache.key_cache:
        assert cache.key_cache[L].shape[0] == 30 and cache.value_cache[L].shape[0] == 30
        assert torch.equal(cache.key_cache[L], keep[L]) and torch.equal(cache.value_cache[L], -keep[L])


def test_build_inputs():
    rng = np.random.default_rng(1)
    imgs = [rand_img(rng, 64, 64) for _ in range(3)]
    import base64
    import io

    def b64(im):
        buf = io.BytesIO(); im.save(buf, format="PNG"); return base64.b64encode(buf.getvalue()).decode()

    row = {"image": str([b64(i) for i in imgs])}
    out = E.build_inputs(row, "solve this\n\n<TEST-IMAGE>\n\nThink step by step.")
    assert [type(x).__name__ for x in out] == ["Image", "Image", "str", "Image", "str"], out
    assert out[2] == "solve this\n\n" and out[4] == "\n\nThink step by step."
    assert np.array_equal(arr(out[3]), arr(imgs[2])), "test image must be the last one"
    out = E.build_inputs(row, "q?")
    assert len(out) == 4 and out[-1] == "q?" and np.array_equal(arr(out[0]), arr(imgs[0]))
    single = {"image": b64(imgs[0])}
    out = E.build_inputs(single, "q?")
    assert len(out) == 2 and out[1] == "q?"


def test_layer_window_knockout():
    """lko*: the wrapped attention of a cut layer equals attention over the cache without rows [a, b); the rows are
    put back afterwards (and the cache is untouched when update_past_key_values=False)."""
    class Cache:
        def __init__(self, n, d):
            self.key_cache, self.value_cache = {0: torch.randn(n, 1, d)}, {0: torch.randn(n, 1, d)}

    class Attn:  # Bagel PackedAttention.forward_inference merge semantics, plain softmax attention, 1 query
        layer_idx = 0

        def forward_inference(self, *, packed_query_sequence, past_key_values, key_values_lens,
                              packed_key_value_indexes, packed_query_indexes, update_past_key_values=True):
            q, K, V = packed_query_sequence, past_key_values.key_cache[0], past_key_values.value_cache[0]
            mk = torch.zeros(int(key_values_lens.sum()) + q.shape[0], 1, q.shape[-1]); mv = torch.zeros_like(mk)
            mk[packed_query_indexes] = q; mk[packed_key_value_indexes] = K
            mv[packed_query_indexes] = q; mv[packed_key_value_indexes] = V
            out = torch.softmax(q[:, 0] @ mk[:, 0].T, -1) @ mv[:, 0]
            if update_past_key_values:
                past_key_values.key_cache[0], past_key_values.value_cache[0] = mk, mv
            return out, past_key_values

    torch.manual_seed(0)
    n, a, b, d = 12, 4, 9, 8
    c, q = Cache(n, d), torch.randn(1, 1, d)
    K0, V0 = c.key_cache[0].clone(), c.value_cache[0].clone()
    ref = Cache(n, d)
    ref.key_cache[0], ref.value_cache[0] = torch.cat([K0[:a], K0[b:]]), torch.cat([V0[:a], V0[b:]])
    m = n - (b - a)
    r, _ = Attn().forward_inference(packed_query_sequence=q, past_key_values=ref, key_values_lens=torch.tensor([m]),
                                    packed_key_value_indexes=torch.arange(m), packed_query_indexes=torch.tensor([m]))
    at = Attn(); B._wrap_attn(at)
    B.LAYER_CUT.update(layers={0}, a=a, b=b)
    try:
        kw = dict(key_values_lens=torch.tensor([n]), packed_key_value_indexes=torch.arange(n),
                  packed_query_indexes=torch.tensor([n]))
        o, _ = at.forward_inference(packed_query_sequence=q, past_key_values=c, **kw)
        assert torch.allclose(o, r)
        assert c.key_cache[0].shape[0] == n + 1 and torch.equal(c.key_cache[0][:n], K0)
        assert torch.equal(c.value_cache[0][:n], V0) and torch.equal(c.key_cache[0][n], q[0])
        c2 = Cache(n, d); K2 = c2.key_cache[0].clone()
        at.forward_inference(packed_query_sequence=q, past_key_values=c2, update_past_key_values=False, **kw)
        assert torch.equal(c2.key_cache[0], K2)
    finally:
        B.LAYER_CUT["layers"] = ()
    assert B.parse_cond("lkovit8-12") == ("lkovit", (8, 12)) and B.parse_cond("lko0-4") == ("lko", (0, 4))


def test_attention_group_mass():
    """B: group_mass equals the explicit GQA softmax summed over each group's rows (ranges past Lk clipped)."""
    torch.manual_seed(0)
    hq, hkv, d, L = 8, 2, 16, 30
    q, k = torch.randn(1, hq, d), torch.randn(L, hkv, d)
    groups = [[(0, 5), (20, 25)], [(5, 12)], [], [(12, 20)], [(25, 10 ** 9)]]
    m = B.group_mass(q, k, groups)
    for h in range(hq):
        p = torch.softmax(k[:, h // (hq // hkv)] @ q[0, h] / d ** 0.5, -1)
        for i, rs in enumerate(groups):
            assert abs(float(m[i, h]) - sum(float(p[a:min(b, L)].sum()) for a, b in rs)) < 1e-5
    assert torch.allclose(m.sum(0), torch.ones(hq), atol=1e-5)   # the five groups tile [0, L)
    assert B._gaps(0, 20, [(3, 6), (10, 14)]) == [(0, 3), (6, 10), (14, 20)] and B._gaps(0, 5, []) == [(0, 5)]


def test_answer_steps():
    class Tok:
        def decode(self, ids):
            return "".join(VOC[i] for i in ids)
    VOC = {0: "<s>", 1: "think ", 2: "<answer>", 3: "U", 4: ",", 5: "R", 6: "</answer>", 7: " "}

    class Inf:
        tokenizer = Tok()
    ids = [0, 1, 2, 3, 4, 5, 6]          # step j predicts ids[j + 1]: answer content U , R = steps 2, 3, 4
    assert B.answer_steps(Inf(), ids) == [2, 3, 4]
    assert B.answer_steps(Inf(), [0, 1, 7]) == []


def test_state_hooks():
    """D/E: the pre-hook records each layer's input mean over the image rows (start / end markers excluded) and the last
    layer's output; with a mean set it replaces the image rows from layer s on and leaves the markers alone."""
    class Layer(torch.nn.Module):
        def __init__(self, i):
            super().__init__()
            self.i = i

        def forward(self, packed_query_sequence=None, packed_vae_token_indexes=None):
            return packed_query_sequence * 2 + self.i, None

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(i) for i in range(3)])

        def run(self, x, **kw):
            for layer in self.layers:
                x, _ = layer(packed_query_sequence=x, **kw)
            return x

    class Inf:
        class model:
            class language_model:
                model = LM()
    lm = Inf.model.language_model.model
    B.install_state_hooks(Inf)
    x = torch.arange(12.).view(6, 2)                         # rows 0 and 5 = markers, 1..4 = image
    B.HS.update(group="vit", rec={})
    try:
        y = lm.run(x)
        rec = B.HS["rec"]
    finally:
        B.HS.update(group=None, rec=None)
    h = x.clone()
    for i in range(3):
        assert torch.allclose(rec["vit"][i], h[1:5].mean(0))
        h = h * 2 + i
    assert torch.allclose(rec["vit"][3], h[1:5].mean(0)) and torch.equal(y, h) and rec["vit_n"] == 4
    mean = {"vit": torch.full((4, 2), -1.0)}
    B.HS.update({"group": "vit", "mean": mean, "from": 1, "ablate": ("vit",)})
    try:
        y = lm.run(x)
    finally:
        B.HS.update({"group": None, "mean": None, "from": 10 ** 9, "ablate": ()})
    h = x * 2 + 0                                             # layer 0 untouched
    h[1:5] = -1.0
    h = h * 2 + 1
    h[1:5] = -1.0
    h = h * 2 + 2
    assert torch.equal(y, h)
    B.HS.update({"group": "vae", "mean": mean, "from": 0, "ablate": ("vit",)})   # group not ablated: unchanged
    try:
        assert torch.equal(lm.run(x, packed_vae_token_indexes=torch.tensor([2, 3])), lm.run(x))
    finally:
        B.HS.update({"group": None, "mean": None, "from": 10 ** 9, "ablate": ()})


def test_state_means_parity():
    with tempfile.TemporaryDirectory() as td:
        sd = Path(td)
        for idx, v, n in ((0, 1.0, 2), (2, 3.0, 2), (1, 10.0, 1), (3, 20.0, 3)):
            torch.save({"vae": torch.full((2, 3), v).half(), "vae_n": n}, sd / f"{idx:05d}_gen.pt")
        m = B.load_state_means(sd, [0, 1, 2, 3])
        assert torch.allclose(m[0]["vae"], torch.full((2, 3), (10 + 60) / 4))   # even items get the odd mean
        assert torch.allclose(m[1]["vae"], torch.full((2, 3), 2.0))
    assert B.parse_cond("amean8") == ("amean", 8) and B.parse_cond("ameanvit0") == ("ameanvit", 0)


def test_attn_recorder():
    """B: the flash wrapper passes the output through, records only single-query calls while on, one step per
    n_layers calls."""
    import modeling.bagel.qwen2_navit as QN
    saved = (QN.flash_attn_varlen_func, getattr(QN, "_att_rec", False))
    QN.flash_attn_varlen_func, QN._att_rec = (lambda **kw: kw["q"] * 0 + 7), False

    class Inf:
        class model:
            class language_model:
                class model:
                    layers = [0, 1]
    try:
        B.install_attn_recorder(Inf)
        q, k = torch.randn(1, 4, 8), torch.randn(10, 2, 8)
        kw = dict(v=k, cu_seqlens_q=torch.tensor([0, 1]), cu_seqlens_k=torch.tensor([0, 10]), max_seqlen_q=1,
                  max_seqlen_k=10, causal=True)
        B.ATT.update(on=True, groups=[[(0, 4)], [(4, 10 ** 9)]], cur=[], steps=[])
        out = QN.flash_attn_varlen_func(q=q, k=k, **kw)
        assert torch.equal(out, q * 0 + 7) and not B.ATT["steps"]
        QN.flash_attn_varlen_func(q=q, k=k, **kw)
        QN.flash_attn_varlen_func(q=torch.randn(3, 4, 8), k=k, **dict(kw, cu_seqlens_q=torch.tensor([0, 3])))
        assert len(B.ATT["steps"]) == 1 and B.ATT["steps"][0].shape == (2, 2, 4) and not B.ATT["cur"]
        assert torch.allclose(B.ATT["steps"][0][0].float(), B.group_mass(q, k, B.ATT["groups"]), atol=1e-3)
        B.ATT["on"] = False
        QN.flash_attn_varlen_func(q=q, k=k, **kw)
        assert len(B.ATT["steps"]) == 1 and not B.ATT["cur"]
    finally:
        QN.flash_attn_varlen_func, QN._att_rec = saved
        B.ATT.update(on=False, cur=[], steps=[], groups=None)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1; print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
