"""CPU unit tests for the SenseNova intervention port (no model, no GPU). Written BEFORE the
implementation (docs/sn_intervene_port_plan.md); run on the server in the sensenova env:
    python scripts/demystify/test_sn_intervene_unit.py [-k substring]

Modules under test (to be written): intervene_common.py, sn_steps.py, sn_score.py.
Where a function is a refactor of existing code, the test holds a VERBATIM copy of the original
code as the reference (marked "REF, copied from ...") and requires identical output.
"""
import copy
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import intervene_common as C  # noqa: E402
import sn_score as S  # noqa: E402
import sn_steps as T  # noqa: E402


def rand_img(rng, w, h):
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def arr(im):
    return np.asarray(im, np.float64)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


# =============================================================================================
# A. intervene_common: model-free helpers shared with Bagel (moved, behavior must not change)
# =============================================================================================
def test_common_default_conds_match_thinkmorph_run():
    # the TM replay already ran with exactly these 18; SN must use the same ids in the same order
    want = ("gen latent skip knockout black gray noise noise_s0.1 noise_s0.25 noise_s0.5 "
            "steps2 steps5 steps10 input other mean mix_a0.25 mix_a0.5").split()
    assert list(C.DEFAULT_CONDS) == want
    assert C.MEAN_SIZE == (512, 512)


def test_common_select_indices_same_items_as_tm():
    a = C.select_indices(1000, 300)
    assert a == C.select_indices(1000, 300) and len(set(a)) == 300 and a == sorted(a)
    # pinned: same subset the TM trace used (random.Random(0).sample) -> SN rows pair with TM rows
    assert a == sorted(random.Random(0).sample(range(1000), 300))
    assert C.select_indices(150, 300) == list(range(150)) and C.select_indices(150, 0) == list(range(150))
    shards = [a[w::8] for w in range(8)]
    assert sorted(sum(shards, [])) == a


def test_common_derangement():
    for n in range(2, 60):
        ids = list(range(100, 100 + 3 * n, 3))
        d = C.derangement(ids)
        assert sorted(d) == ids and sorted(d.values()) == ids and all(d[i] != i for i in ids)
    assert C.derangement(list(range(10))) == C.derangement(list(range(10)))


def test_common_bagel_reexports_are_the_same_objects():
    # bagel_intervene must import these from intervene_common, not keep private copies
    src = (HERE / "bagel_intervene.py").read_text()
    assert "from intervene_common import" in src or "import intervene_common" in src
    for name in ["def select_indices", "def derangement", "def mean_sum", "def build_pixel_image", "def to_img"]:
        assert name not in src, f"{name} still duplicated in bagel_intervene.py"


def _pixel_fixture(tdir, rng, sizes):
    ids = [3, 7, 11, 20][: len(sizes)]
    for i, (w, h) in zip(ids, sizes):
        rand_img(rng, w, h).save(tdir / f"{i:05d}.png")
    return ids


def test_common_pixel_conditions_bagel_sizes():
    # same assertions as test_intervene_unit.py (Bagel), now against the shared module
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as t:
        tdir = Path(t)
        ids = _pixel_fixture(tdir, rng, [(512, 384), (640, 640), (384, 512), (448, 320)])
        traces = {i: {"idx": i} for i in ids}
        msum = C.mean_sum(tdir, ids)
        other_of = C.derangement(ids)
        idx = 7
        gen = Image.open(tdir / f"{idx:05d}.png").convert("RGB")
        W, H = gen.size
        last_input = rand_img(rng, 300, 200)

        def P(cond, seed=idx):
            return C.build_pixel_image(cond, idx, gen, tdir, traces, msum, other_of, last_input, seed)

        assert np.array_equal(arr(P("gen")), arr(gen))
        for c, v in [("black", 0), ("gray", 128)]:
            assert P(c).size == (W, H) and (arr(P(c)) == v).all()
        nz = P("noise")
        assert nz.size == (W, H) and arr(nz).std() > 60
        assert np.array_equal(arr(P("noise")), arr(nz)) and not np.array_equal(arr(P("noise", seed=8)), arr(nz))
        assert np.array_equal(arr(P("noise_s0")), arr(gen))
        d1, d5 = arr(P("noise_s0.1")) - arr(gen), arr(P("noise_s0.5")) - arr(gen)
        assert 15 < d1.std() < 35 and d5.std() > d1.std() * 2.5
        assert P("input") is last_input
        assert np.array_equal(arr(P("other")), arr(Image.open(tdir / f"{other_of[idx]:05d}.png")))
        others = [i for i in ids if i != idx]
        loo = sum(arr(Image.open(tdir / f"{i:05d}.png").resize(C.MEAN_SIZE, Image.BICUBIC)) for i in others) / len(others)
        want = Image.fromarray(np.clip(np.rint(loo), 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        assert np.abs(arr(P("mean")) - arr(want)).max() <= 1
        assert np.array_equal(arr(P("mix_a0")), arr(P("mean"))) and np.array_equal(arr(P("mix_a1")), arr(gen))
        assert raises(ValueError, P, "bogus")


def test_common_pixel_conditions_sn_1024_square():
    # SN thinking images are all 1024x1024: every pixel cond must come out 1024x1024 RGB uint8
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as t:
        tdir = Path(t)
        ids = _pixel_fixture(tdir, rng, [(1024, 1024)] * 4)
        traces = {i: {} for i in ids}
        msum = C.mean_sum(tdir, ids)
        gen = Image.open(tdir / "00007.png").convert("RGB")
        last_input = T.resize_input_for_feed(rand_img(rng, 640, 480), (1024, 1024))
        for cond in C.DEFAULT_CONDS:
            if cond in ("latent", "skip", "knockout") or cond.startswith("steps"):
                continue
            im = C.build_pixel_image(cond, 7, gen, tdir, traces, msum, C.derangement(ids), last_input, 7)
            assert im.size == (1024, 1024) and im.mode == "RGB", cond


def test_common_parse_cond():
    P = C.parse_cond
    assert P("gen") == ("gen", None) and P("latent") == ("latent", None) and P("knockout") == ("knockout", None)
    assert P("noise_s0.25") == ("noise_s", 0.25) and P("noise") == ("noise", None)
    assert P("steps10") == ("steps", 10) and P("mix_a0.5") == ("mix_a", 0.5)
    for c in C.DEFAULT_CONDS:
        P(c)
    for bad in ["", "gen ", "steps", "steps0", "steps-1", "steps2.5", "noise_s", "noise_s-0.1", "mix_a", "mix_a1.5",
                "mix_a-0.1", "Gen", "foo"]:
        assert raises(ValueError, P, bad), bad


def test_common_claim_release_and_stale_takeover():
    import os
    import subprocess
    with tempfile.TemporaryDirectory() as t:
        lock = Path(t) / "00007.lock"
        assert C.claim(lock) and lock.read_text() == str(os.getpid())
        assert not C.claim(lock), "second claim by a live owner must fail"
        C.release(lock)
        assert not lock.exists() and C.claim(lock)
        C.release(lock)
        C.release(lock)  # releasing twice is harmless
        dead = subprocess.Popen(["true"]); dead.wait()
        lock.write_text(str(dead.pid))  # owner process is gone -> stale
        assert C.claim(lock) and lock.read_text() == str(os.getpid()), "stale lock not taken over"
        lock.write_text("garbage")
        assert C.claim(lock), "unparseable lock treated as stale"


def test_gpu_gate():
    import os
    import subprocess
    import threading
    import time as _t

    def spawn(sec):  # reaped in the background, so it does not linger as a zombie (zombies look alive)
        p = subprocess.Popen(["sleep", str(sec)])
        threading.Thread(target=p.wait, daemon=True).start()
        return p
    os.environ["CUDA_VISIBLE_DEVICES"] = "3"
    with tempfile.TemporaryDirectory() as t:
        g = C.GpuGate(t, poll=0.05)
        # 1. no exclusive holder: item() enters at once and cleans its marker
        with g.item():
            assert g.busy.exists()
        assert not g.busy.exists()
        # 2. a live other process holds the GPU exclusively: item() waits until it is gone
        holder = spawn(1.0)
        g.excl.write_text(str(holder.pid))
        t0 = _t.time()
        with g.item():
            waited = _t.time() - t0
        assert waited >= 0.8, f"item() did not wait for the exclusive holder ({waited:.2f}s)"
        assert not g.excl.exists(), "stale exclusive lock of a dead holder must be cleared"
        # 3. exclusive() waits for other live busy processes on this GPU, ignores dead ones, releases after
        busy_child = spawn(1.0)
        (Path(t) / f"{g.prefix}{busy_child.pid}").touch()
        (Path(t) / f"{g.prefix}999999").touch()  # dead pid: ignored
        t0 = _t.time()
        out = g.exclusive(lambda: _t.time() - t0)
        assert out >= 0.8, f"exclusive() ran while a neighbour was busy ({out:.2f}s)"
        assert not g.excl.exists()
        # 4. own busy marker does not block own exclusive retry; lock released on exception
        with g.item():
            assert g.exclusive(lambda: 7) == 7
            try:
                g.exclusive(lambda: 1 / 0)
            except ZeroDivisionError:
                pass
            assert not g.excl.exists()
        # 5. markers are per GPU: another GPU's busy process does not block this one
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        g1 = C.GpuGate(t, poll=0.05)
        other = spawn(2)
        (Path(t) / f".gpu3.busy.{other.pid}").touch()
        t0 = _t.time()
        g1.exclusive(lambda: None)
        assert _t.time() - t0 < 0.5
        other.kill()


def test_gpu_gate_two_neighbours_oom_together():
    """Two processes on one GPU both OOM inside item() and both ask for exclusive(): they must run one
    after the other, never deadlock (regression test for sequential worker failure)."""
    import multiprocessing as mp
    import os
    import time as _t
    os.environ["CUDA_VISIBLE_DEVICES"] = "5"

    def worker(t, q):
        g = C.GpuGate(t, poll=0.02)
        with g.item():
            _t.sleep(0.2)  # both are inside item() before either asks for the lock
            start = _t.time()
            g.exclusive(lambda: _t.sleep(0.3))
            q.put((start, _t.time()))
    with tempfile.TemporaryDirectory() as t:
        ctx = mp.get_context("fork")
        q = ctx.Queue()
        ps = [ctx.Process(target=worker, args=(t, q)) for _ in range(2)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=10)
        alive = [p.is_alive() for p in ps]
        for p in ps:
            p.kill()
        assert not any(alive), "deadlock: workers still waiting on each other"
        (s1, e1), (s2, e2) = sorted(q.get() for _ in ps)
        assert e1 - s1 >= 0.29 and e2 - s1 >= 0.59, "exclusive sections must not overlap"
        assert not list(Path(t).glob(".gpu5.*")), "markers and lock cleaned up"


def test_work_order_covers_everything_own_shard_first():
    import sn_intervene as I
    ids = list(range(100, 160))
    for n in (1, 3, 8):
        for w in range(n):
            o = I.work_order(ids, w, n)
            assert sorted(o) == ids and len(o) == len(ids), "every item visited exactly once"
            assert o[:len(ids[w::n])] == ids[w::n], "own shard first"


def test_common_load_done_tolerates_partial_lines():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        (d / "replay_worker0.jsonl").write_text(
            json.dumps({"idx": 1, "cond": "gen"}) + "\n" + json.dumps({"idx": 1, "cond": "black"}) + "\n{\"idx\": 2, \"co")
        (d / "replay_worker3.jsonl").write_text(json.dumps({"idx": 2, "cond": "gen"}) + "\n\n" + '{"no_idx": 1}\n')
        (d / "trace_worker0.log").write_text("not jsonl")
        assert C.load_done(d) == {(1, "gen"), (1, "black"), (2, "gen")}
        assert C.load_done(d / "missing") == set()


# =============================================================================================
# B. sn_steps: pure tensor helpers extracted from sensenova_interleave_patched.py
# =============================================================================================
def ref_pixel_pred_img(image_prediction):
    # REF, copied from sensenova_interleave_patched.py feedback_mode == 'pixel'
    arr_ = ((image_prediction[0].float().clamp(-1, 1) + 1) / 2 * 255).round().clamp(0, 255).to(torch.uint8)
    return ((arr_.to(torch.float32) / 255.0) * 2 - 1).to(torch.bfloat16).unsqueeze(0)


def ref_und_flatten(pred_img, ps, device="cpu"):
    # REF, copied from sensenova_interleave_patched.py (re-encode via the understanding branch)
    raw_img = pred_img * 0.5 + 0.5
    img_mean = torch.tensor([0.485, 0.456, 0.406], dtype=raw_img.dtype, device=device).view(1, 3, 1, 1)
    img_std = torch.tensor([0.229, 0.224, 0.225], dtype=raw_img.dtype, device=device).view(1, 3, 1, 1)
    und_img = (raw_img - img_mean) / img_std
    c, h, w = und_img[0].shape
    p_grid_h = h // ps
    p_grid_w = w // ps
    return (und_img[0].view(c, p_grid_h, ps, p_grid_w, ps).permute(1, 3, 0, 2, 4)
            .reshape(p_grid_h * p_grid_w, c * ps ** 2))


def rand_pred(seed, h=64, w=48, scale=1.3):
    g = torch.Generator().manual_seed(seed)
    # includes values outside [-1, 1] (the flow output is not clamped) and exact .5 ties after scaling
    x = (torch.rand(1, 3, h, w, generator=g) * 2 - 1) * scale
    x[0, 0, 0, :4] = torch.tensor([-1.0, 1.0, 1 / 255.0, -1 / 255.0])
    return x.to(torch.bfloat16)


def test_quantize_matches_stage1_pixel_feedback():
    for s in range(5):
        p = rand_pred(s)
        u8 = T.quantize_pred(p)
        assert u8.dtype == torch.uint8 and tuple(u8.shape) == (3, 64, 48)
        assert torch.equal(T.uint8_to_pred(u8), ref_pixel_pred_img(p)), "pixel feed differs from Stage 1"


def test_png_roundtrip_is_bit_exact_with_stage1():
    # replay feeds the saved PNG; it must equal what Stage-1 pixel feedback fed for the same prediction
    with tempfile.TemporaryDirectory() as t:
        for s in range(5):
            p = rand_pred(s, 32, 32)
            f = Path(t) / f"{s}.png"
            T.pred_to_pil(p).save(f)
            back = T.pil_to_pred(Image.open(f), (32, 32))
            assert back.dtype == torch.bfloat16 and tuple(back.shape) == (1, 3, 32, 32)
            assert torch.equal(back, ref_pixel_pred_img(p))


def test_pil_to_pred_resizes_and_rejects_non_rgb_silently_converted():
    rng = np.random.default_rng(0)
    im = rand_img(rng, 300, 200)
    p = T.pil_to_pred(im, (64, 64))
    assert tuple(p.shape) == (1, 3, 64, 64) and float(p.min()) >= -1 and float(p.max()) <= 1
    gray = Image.fromarray(rng.integers(0, 256, (64, 64), dtype=np.uint8), "L")
    assert tuple(T.pil_to_pred(gray, (64, 64)).shape) == (1, 3, 64, 64)
    rgba = Image.new("RGBA", (64, 64), (10, 20, 30, 0))
    assert torch.equal(T.pil_to_pred(rgba, (64, 64)), T.pil_to_pred(Image.new("RGB", (64, 64), (10, 20, 30)), (64, 64)))


def test_und_patches_matches_reference():
    for ps in (16, 8):
        for s in range(3):
            p = ref_pixel_pred_img(rand_pred(s, 64, 48))
            assert torch.equal(T.und_patches(p, ps), ref_und_flatten(p, ps))


def test_resize_input_for_feed():
    rng = np.random.default_rng(0)
    im = rand_img(rng, 640, 480)
    out = T.resize_input_for_feed(im, (1024, 1024))
    assert out.size == (1024, 1024) and out.mode == "RGB"
    same = rand_img(rng, 1024, 1024)
    assert np.array_equal(arr(T.resize_input_for_feed(same, (1024, 1024))), arr(same)), "no-op when already sized"


def ref_append_inputs(t_idx, abs_pos_h, abs_pos_w, N_img_tokens, past_len, device="cpu"):
    # REF, copied from sensenova_interleave_patched.py append_image_to_cache (minus the forward)
    tgt_len = N_img_tokens + 1
    t_indexes = torch.zeros(tgt_len, dtype=torch.long, device=device)
    t_indexes[:N_img_tokens] = t_idx + 1
    t_indexes[N_img_tokens] = t_idx + 2
    h_indexes = torch.zeros(tgt_len, dtype=torch.long, device=device)
    w_indexes = torch.zeros(tgt_len, dtype=torch.long, device=device)
    h_indexes[:N_img_tokens] = abs_pos_h
    w_indexes[:N_img_tokens] = abs_pos_w
    indexes = torch.stack([t_indexes, h_indexes, w_indexes], dim=0)
    mask = torch.zeros(1, 1, tgt_len, past_len + tgt_len, device=device)
    mask[0, 0, :N_img_tokens, past_len + N_img_tokens] = float('-inf')
    return indexes, mask, t_idx + 2


def test_image_append_inputs_match_reference():
    for (gh, gw), t_idx, past in [((4, 4), 37, 120), ((2, 6), 0, 5), ((64, 64), 4000, 9000)]:
        N = gh * gw
        hh = torch.arange(gh).repeat_interleave(gw)
        ww = torch.arange(gw).repeat(gh)
        got = T.image_append_inputs(t_idx, hh, ww, past)
        ref = ref_append_inputs(t_idx, hh, ww, N, past)
        assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1]) and got[2] == ref[2]
        # all image tokens share ONE temporal index; </img> is the next one and sees the image
        assert len(set(got[0][0, :N].tolist())) == 1 and got[0][0, N] == t_idx + 2
        assert (got[1][0, 0, N] == 0).all(), "</img> must attend to every image token"


def test_end_token_inputs():
    idx, mask = T.end_token_inputs(t_pos=42, past_len=100)
    assert idx.tolist() == [[42], [0], [0]] and tuple(mask.shape) == (1, 1, 1, 101) and (mask == 0).all()


def _cache(n_layers=3, S=20, H=2, D=4, seed=0):
    from transformers import DynamicCache
    g = torch.Generator().manual_seed(seed)
    c = DynamicCache()
    for L in range(n_layers):
        c.update(torch.randn(1, H, S, D, generator=g), torch.randn(1, H, S, D, generator=g), L)
    return c


def test_crop_cache_dynamic_cache():
    c = _cache()
    keep = {L: (c.layers[L].keys[:, :, :13].clone(), c.layers[L].values[:, :, :13].clone()) for L in range(3)}
    snap = copy.deepcopy(c)
    T.crop_cache(c, 13)
    assert c.get_seq_length() == 13
    for L in range(3):
        assert torch.equal(c.layers[L].keys, keep[L][0]) and torch.equal(c.layers[L].values, keep[L][1])
        assert c.layers[L].keys.is_contiguous()
    assert snap.get_seq_length() == 20, "deepcopy snapshot mutated by crop"
    assert raises(ValueError, T.crop_cache, c, 14), "cropping beyond the current length must fail loudly"
    T.crop_cache(c, 13)  # no-op crop allowed
    assert c.get_seq_length() == 13


def test_crop_cache_rejects_flash_buffers():
    # crop is only legal outside the denoising loop (flash buffers cleared); catch misuse
    c = _cache()
    c.layers[0].flash_k_cache = torch.zeros(1)
    assert raises(RuntimeError, T.crop_cache, c, 5)


def test_snapshot_independence():
    c = _cache()
    st = {"cache_cond": c, "cache_tu": _cache(seed=1), "t_cond": 30, "t_tu": 25}
    snap = T.snapshot(st)
    T.crop_cache(st["cache_cond"], 3)
    st["t_cond"] = 99
    assert snap["cache_cond"].get_seq_length() == 20 and snap["t_cond"] == 30
    st2 = T.snapshot(snap)
    assert st2["cache_cond"] is not snap["cache_cond"]
    assert torch.equal(st2["cache_cond"].layers[0].keys, snap["cache_cond"].layers[0].keys)


def test_generator_state_restores_noise():
    # the trace saves the generator state after image 1; replay must draw the same noise for image 2
    g = torch.Generator().manual_seed(0)
    torch.randn(4, generator=g)
    state = g.get_state()
    a = torch.randn(1000, generator=g)
    g2 = torch.Generator().manual_seed(123)
    g2.set_state(state)
    assert torch.equal(torch.randn(1000, generator=g2), a)
    with tempfile.TemporaryDirectory() as t:
        torch.save(state, Path(t) / "s.pt")
        g3 = T.restore_generator(Path(t) / "s.pt", device="cpu")
        assert torch.equal(torch.randn(1000, generator=g3), a)


# ---------------------------------------------------------------------------------------------
# CapPicker == the pick() closure of sensenova_interleave_patched.py, on scripted logit streams
# ---------------------------------------------------------------------------------------------
IMG, THINK_END, LT, IMAGE_W, EOS = 100, 101, 102, 103, 0
CUES = {"\n</think>\n\n": [7, THINK_END, 8], "\n\nTherefore, the final answer is": [9, 10, 11, 12],
        "<": [LT], "<image": [LT, IMAGE_W]}


class FakeTok:
    def convert_tokens_to_ids(self, t):
        return {"</think>": THINK_END, "<img>": IMG}[t]

    def encode(self, s, add_special_tokens=False):
        return list(CUES[s])


def make_ref_pick(tokenizer, img_start_token_id, img_cap_policy, max_images, think_mode, device="cpu"):
    """REF: the pick() closure copied from sensenova_interleave_patched.py; the only change is that
    img_count / current_generated_tokens come in as arguments instead of enclosing locals."""
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    lt_id = tokenizer.encode("<", add_special_tokens=False)[0]
    image_word_id = tokenizer.encode("<image", add_special_tokens=False)[-1]
    st = {"n_img_suppressed": 0, "think_closed": not think_mode, "last_tok": None, "forced": [], "concluded_at": None}

    def pick(logits, img_count, current_generated_tokens):
        forced = st["forced"]
        if forced:
            tok = forced.pop(0)
        else:
            tok = torch.argmax(logits, dim=-1)
            if img_cap_policy != "stop" and img_count >= max_images:
                if tok.item() == img_start_token_id:
                    st["n_img_suppressed"] += 1
                    if img_cap_policy == "conclude" and st["concluded_at"] is None:
                        st["concluded_at"] = current_generated_tokens
                        cue = "\n</think>\n\n" if not st["think_closed"] else "\n\nTherefore, the final answer is"
                        forced.extend(torch.tensor([i], device=logits.device)
                                      for i in tokenizer.encode(cue, add_special_tokens=False))
                        tok = forced.pop(0)
                if not forced and tok.item() in (img_start_token_id, image_word_id):
                    logits = logits.clone()
                    logits[:, img_start_token_id] = float("-inf")
                    if st["last_tok"] == lt_id:
                        logits[:, image_word_id] = float("-inf")
                    tok = torch.argmax(logits, dim=-1)
        st["last_tok"] = tok.item()
        st["think_closed"] = st["think_closed"] or st["last_tok"] == think_end_id
        return tok

    return pick, st


def scripted_logits(rng, V=128):
    """Top-1 drawn from a pool heavy in the special ids, distinct top-2 / top-3 so masking matters."""
    pool = [IMG, IMG, IMAGE_W, LT, LT, THINK_END, 5, 6, 7, 8, 9, 10, 11, 12, 20, 21]
    top = rng.sample(pool, 3)
    if len(set(top)) < 3:
        top = [IMG, IMAGE_W, 21]
    lg = torch.randn(1, V) * 0.1
    for rank, t in enumerate(top):
        lg[0, t] = 10.0 - rank
    return lg


def test_cap_picker_matches_reference_closure():
    tok = FakeTok()
    n_cases = 0
    for policy in ("stop", "mask", "conclude"):
        for think_mode in (True, False):
            for max_images in (0, 1, 3):
                for seed in range(40):
                    rng = random.Random(seed)
                    ref, st = make_ref_pick(tok, IMG, policy, max_images, think_mode)
                    new = T.CapPicker(tok, IMG, policy, max_images, think_mode)
                    img_count = 0
                    for step in range(60):
                        lg = scripted_logits(rng)
                        if step % 17 == 16 and img_count < max_images:
                            img_count += 1  # an image was generated in between
                        a = ref(lg.clone(), img_count, step)
                        b = new.pick(lg.clone(), img_count, step)
                        assert a.item() == b.item(), (policy, think_mode, max_images, seed, step)
                        assert (st["n_img_suppressed"], st["concluded_at"], st["think_closed"]) == \
                            (new.n_suppressed, new.concluded_at, new.think_closed), (policy, seed, step)
                    n_cases += 1
    assert n_cases == 3 * 2 * 3 * 40


def test_cap_picker_semantics():
    tok = FakeTok()

    def onehot(t, second=21):
        lg = torch.zeros(1, 128)
        lg[0, t] = 5
        lg[0, second] = 4
        return lg

    # stop: never alters argmax
    p = T.CapPicker(tok, IMG, "stop", 0, True)
    assert p.pick(onehot(IMG), 0, 0).item() == IMG
    # conclude inside think: forces "\n</think>\n\n" then frees; concluded_at recorded once
    p = T.CapPicker(tok, IMG, "conclude", 1, True)
    assert p.pick(onehot(IMG), 0, 0).item() == IMG, "below the cap the image request is honored"
    out = [p.pick(onehot(IMG), 1, k).item() for k in range(1, 5)]
    assert out[:3] == [7, THINK_END, 8] and p.concluded_at == 1 and p.think_closed
    assert out[3] == 21, "after the cue, image requests are masked (next best token)"
    # conclude in direct mode (think block already closed): answer cue
    p = T.CapPicker(tok, IMG, "conclude", 0, False)
    assert [p.pick(onehot(IMG), 0, k).item() for k in range(4)] == [9, 10, 11, 12]
    # mask: "<image" after "<" masked, but a bare IMAGE_W token not after "<" is kept
    p = T.CapPicker(tok, IMG, "mask", 0, True)
    assert p.pick(onehot(LT), 0, 0).item() == LT
    assert p.pick(onehot(IMAGE_W), 0, 1).item() == 21
    p = T.CapPicker(tok, IMG, "mask", 0, True)
    assert p.pick(onehot(IMAGE_W), 0, 0).item() == IMAGE_W
    assert raises(AssertionError, T.CapPicker, tok, IMG, "bogus", 0, True)


# =============================================================================================
# C. sn_score: scoring a replay continuation exactly like Stage 1 (aggregate_sn)
# =============================================================================================
def test_score_reproduces_stage1_on_real_records():
    """191 real Stage-1 SN records (testdata/sn_score_fixture.json: U1-SFT standard, snfix standard,
    U1.5 direct; strict / relax-only / wrong mixed per bench). Scoring the saved tail alone must give
    the same strict and relax verdicts aggregate_sn gave."""
    import aggregate_sn as A
    fx = json.loads((HERE / "testdata" / "sn_score_fixture.json").read_text())
    bad = []
    for r in fx:
        row = A.tsv(r["bench"]).iloc[r["idx"]]
        got = S.score(r["bench"], r["cont"], row)
        if (got.strict, got.relax) != (r["strict"], r["relax"]):
            bad.append((r["src"], r["bench"], r["idx"], r["kind"], got))
    assert len(fx) >= 150
    assert not bad, f"{len(bad)} mismatches, e.g. {bad[:3]}"


def maze_row(grid, size=None):
    return pd.Series({"maze_map": str(grid), "maze_size": size or len(grid), "answer": ""})


def test_score_maze_cases():
    row = maze_row(["SFF", "HHF", "GFF"])   # S(0,0) -> G(2,0): R,R,D,D,L,L
    ok = "...</think>\n\n\\boxed{R,R,D,D,L,L}"
    assert S.score("VSP_maze_task_main_original", ok, row).strict
    lenient = "</think>\n\n<answer>RRDDLL</answer>"
    g = S.score("VSP_maze_task_main_original", lenient, row)
    assert not g.strict and g.relax and g.key == "RRDDLL"
    prose = "</think>\n\nThe sequence of moves is R, R, D, D, L, L."
    assert not S.score("VSP_maze_task_main_original", prose, row).relax, "mid-reasoning prose must not count"
    hole = "\\boxed{D}"
    g = S.score("VSP_maze_task_main_original", hole, row)
    assert not g.relax and g.key == "D"
    assert S.score("VSP_maze_task_main_original", "", row).key == ""


def test_score_chartqa_template_is_fallback_only():
    row = pd.Series({"question": "q", "answer": "21.6"})
    g = S.score("ChartQA_h_bar", "</think>\n\n21.5", row)
    assert not g.strict and g.relax, "5% tolerance / final-line template"
    g = S.score("ChartQA_h_bar", "</think>\n\n<answer>21.6</answer>", row)
    assert g.strict
    g = S.score("ChartQA_h_bar", "</think>\n\nThe answer is 30.", row)
    assert not g.relax
    row = pd.Series({"question": "q", "answer": "Yes"})
    assert S.score("ChartQA_v_bar", "</think>\n\nyes", row).relax


def test_score_mc_and_flip_key():
    row = pd.Series({"question": "q", "A": "red", "B": "blue", "answer": "B"})
    g = S.score("MMVP", "</think>\n\n<answer>B</answer>", row)
    assert g.strict and g.key == "B"
    g = S.score("MMVP", "</think>\n\nThe car is blue.", row)
    assert g.relax and g.key == "B", "prose rescue -> key is the rescued letter"
    g = S.score("MMVP", "</think>\n\n<answer>A</answer>", row)
    assert not g.relax and g.key == "A"
    assert S.score("MMVP", "", row).key == ""


# ---------------------------------------------------------------------------
# D. maze GT oracle (cond gtpath, maze_oracle.py)
# ---------------------------------------------------------------------------
def _maze_rows():
    import aggregate_sn as A
    return A, A.tsv(A.MAZE)


def test_maze_oracle_shortest_path_on_all_rows():
    """Every maze row has a safe path; the BFS path passes the Stage-1 scorer (aggregate_sn.maze_ok) and is
    shortest: no solved path among the model's own answers is shorter (checked via exhaustive BFS distance)."""
    import maze_oracle as M
    A, df = _maze_rows()
    for i in range(len(df)):
        row = df.iloc[i]
        grid, size, start, goal = M.parse_maze(row)
        moves = M.shortest_path(grid, start, goal)
        assert moves is not None, f"row {i}: unreachable goal {row['maze_map']}"
        assert A.maze_ok(row, ",".join(moves)), f"row {i}: BFS path {moves} rejected by maze_ok"
        manhattan = abs(goal[0] - start[0]) + abs(goal[1] - start[1])
        assert len(moves) >= manhattan
        if len(moves) > manhattan:  # detour: no path of manhattan length may be safe
            import itertools
            for cand in itertools.product("UDLR", repeat=manhattan):
                assert not A.maze_ok(row, ",".join(cand)), f"row {i}: shorter path {cand} exists"
    assert M.shortest_path(["SH", "HG"], (0, 0), (1, 1)) is None, "blocked maze -> None"


def test_maze_oracle_render():
    import maze_oracle as M
    _, df = _maze_rows()
    for i in (0, 312, 599):
        row = df.iloc[i]
        grid, size, start, goal = M.parse_maze(row)
        board = M.board_image(row)
        assert board.size == (64 * size, 64 * size), f"row {i}: test board {board.size} for size {size}"
        moves = M.shortest_path(grid, start, goal)
        for out in ((512, 512), (1024, 1024)):
            img = M.gt_path_image(row, out)
            assert img.size == out and img.mode == "RGB"
            a = np.asarray(img).astype(int)
            red = (a[..., 0] > 200) & (a[..., 1] < 60) & (a[..., 2] < 60)
            cw = out[0] / size
            for (r0, c0), (r1, c1) in zip(M.cells_of(start, moves), M.cells_of(start, moves)[1:]):
                y, x = int((r0 + r1 + 1) / 2 * cw), int((c0 + c1 + 1) / 2 * cw)
                assert red[y - 3:y + 4, x - 3:x + 4].any(), f"row {i}: no red at move midpoint {(y, x)}"
            off = np.ones_like(red)
            for r, c in M.cells_of(start, moves):
                off[int(r * cw):int((r + 1) * cw), int(c * cw):int((c + 1) * cw)] = False
            assert not (red & off).any(), f"row {i}: red pixels outside the path cells"
    # via the shared builder, at the model's own image size; other benchmarks are rejected
    row = df.iloc[0]
    gen = Image.new("RGB", (1024, 1024))
    img = C.build_pixel_image("gtpath", 0, gen, None, {}, None, {}, None, seed=0, row=row)
    assert img.size == (1024, 1024)
    assert C.parse_cond("gtpath") == ("gtpath", None) and "gtpath" not in C.DEFAULT_CONDS


if __name__ == "__main__":
    only = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and only in name:
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {str(e)[:300]}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
