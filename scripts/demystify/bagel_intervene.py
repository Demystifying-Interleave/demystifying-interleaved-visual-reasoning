"""Inference-time interventions on the intermediate ("thinking") image of Bagel/ThinkMorph.
Plan: docs/demystify_interleave_plan.md §4.

Two stages, paired by construction:
  trace   Run the model as in the standard eval (same prompt, multi-image inputs, sampling at
          T=0.3, 25 steps + TaylorSeer) up to the FIRST generated image. Save the pre-image text,
          the image (png) and its raw latent (pt). Items whose first round has no <image_start>
          are recorded as no_image and skipped by replay.
  replay  For every traced item rebuild the exact same prefix (system prompt + inputs + pre-image
          text), swap ONLY the first intermediate image according to a condition, then continue
          greedily (later images, if any, are generated normally with a fixed seed). One jsonl
          row per (idx, cond).

Conditions (ids follow the plan):
  gen          C0  generated image, pixel decode -> VAE+ViT re-encode (standard feed-back)
  latent       C1  generated latent fed via vae2llm (latent feed-back)
  skip         C2  no image tokens at all
  knockout     C11 image fed, then its KV rows removed in every layer (rope position kept)
  black, gray  C3
  noise        C4  uniform pixel noise
  noise_s{σ}   C5  generated image + N(0, σ) in [0,1] pixel space
  steps{k}     C6  image regenerated from the same prefix with k timesteps (no TaylorSeer)
  input        C7  copy of the (last) input image
  other        C8  another traced item's generated image, same benchmark (fixed derangement)
  mean         C13 leave-one-out pixel mean of the benchmark's generated images
                   (all resized to MEAN_SIZE, averaged, resized back to this item's size)
  mix_a{α}     C14 mean + α·(gen − mean)
  gt           C9c oracle image (gt_images.py): maze = test maze + shortest S->G path; Jigsaw = first image
               with the correct piece pasted in; VStar = input with the GT box in red (model text kept)
  gt_wrong     C10 maze = path to a wrong cell; Jigsaw = the other piece; VStar = red box at a random place
  gt_crop      C12 VStar: real crop around the GT box; gt_randcrop = the same crop at the random box
  vae_only     generated image (pixels) re-encoded through the VAE path only (no ViT tokens)
  vit_only     ... through the ViT path only (no VAE tokens)
  latent_vit   latent feed-back (as `latent`) plus the ViT tokens of the decoded image: does adding the
               missing ViT group recover `gen`?
  ko_vit       gen fed, then only its ViT KV rows removed (VAE rows kept); ko_vae = the reverse (rope kept)
               (none of these is in the default list; pass --conds)

Stage `probe` (issue #4 A, answer-probability probe; no generation): on the same traced items, force "<answer>" as the
next message (a) right BEFORE the image (prefix + pre-image text without <image_start>) and (b) right AFTER the image
of each condition in --conds (default PROBE_CONDS), and record log p of every option letter as the first answer token.
One row per (idx, pos) in probe_worker<k>.jsonl; MC benchmarks only (the gold is an option letter).

Issue #4 mechanism stages (same traced items, no image generation):
  attn    B  attention mass of each decoded token on input image / pre-image text / the intermediate image's VAE and
             ViT rows / post-image text, per layer (gen, latent, black) -> attn_worker<k>.jsonl
  states  D/E token-mean hidden state of the intermediate image's VAE and ViT rows at every layer (gen, latent)
             -> states/<idx>_<cond>.pt; replay conditions amean{s} / ameanvae{s} / ameanvit{s} then replace the
             image's states from layer s on by the dataset mean (other item parity) of those files
  lko{s}-{e}, lkovit{s}-{e}, lkovae{s}-{e} (replay, C): image rows hidden from layers [s, e) only

  CUDA_VISIBLE_DEVICES=0 python scripts/demystify/bagel_intervene.py --stage trace \
      --benchmarks VSP_maze_task_main_original --out results/demystify/thinkmorph
"""
import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_thinkmorph_fast as E  # noqa: E402  (model building, prompts, multi-image inputs)
from data.data_utils import pil_img2rgb  # noqa: E402  (bagel_repo, on sys.path via E)
from inferencer import GEN_THINK_SYSTEM_PROMPT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from intervene_common import (  # noqa: E402,F401  (shared with sn_intervene.py)
    DEFAULT_CONDS, GT_CONDS, MEAN_SIZE, build_pixel_image, derangement, load_done, mean_sum, maze_oracle_path, parse_cond,
    render_maze_path, select_indices, to_img,
)
import gt_images as G  # noqa: E402
EXTRA_CONDS = ("gt_crop", "gt_randcrop", "vae_only", "vit_only", "latent_vit", "ko_vit", "ko_vae")
HYPER = dict(cfg_text_scale=4.0, cfg_img_scale=2.0, cfg_interval=[0.0, 1.0], timestep_shift=3.0,
             cfg_renorm_min=0.0, cfg_renorm_type="text_channel")


# ---------------------------------------------------------------------------
# Context building (mirrors InterleaveInferencer.interleave_inference, think=True, generation mode)
# NOTE: Bagel's VAE encoder SAMPLES from its posterior (DiagonalGaussian(sample=True)), so every
# image fed through the VAE path draws torch RNG. We keep the official behavior but seed it:
# SEED_PREFIX before prefill (trace and replay build the identical prefix) and SEED_FEED before
# feeding the intermediate image (every condition gets the same encoder noise).
# ---------------------------------------------------------------------------
def SEED_PREFIX(idx):
    torch.manual_seed(idx)


def SEED_FEED(idx):
    torch.manual_seed(1_000_003 + idx)


def prefill(inf, inputs, ranges=None):
    """ranges: optional list, gets the KV rows [a, b) of every input image appended (issue #4 B)."""
    ctx = inf.init_gen_context()
    cfg_text, cfg_img = deepcopy(ctx), deepcopy(ctx)
    ctx = inf.update_context_text(GEN_THINK_SYSTEM_PROMPT, ctx)
    cfg_img = inf.update_context_text(GEN_THINK_SYSTEM_PROMPT, cfg_img)
    shape = (1024, 1024)
    last_input = None
    for term in inputs:
        if isinstance(term, str):
            cfg_text = deepcopy(ctx)
            ctx = inf.update_context_text(term, ctx)
            cfg_img = inf.update_context_text(term, cfg_img)
        else:
            term = inf.vae_transform.resize_transform(pil_img2rgb(term))
            a = ctx["kv_lens"][0]
            ctx = inf.update_context_image(term, ctx, vae=True)
            if ranges is not None:
                ranges.append((a, ctx["kv_lens"][0]))
            shape = term.size[::-1]
            last_input = term
            cfg_text = deepcopy(ctx)
    return ctx, cfg_text, cfg_img, shape, last_input


def gen_latent(inf, shape, ctx, cfg_text, cfg_img, steps=25, taylorseer=True):
    return inf.gen_raw_latent(shape, ctx, cfg_text_precontext=cfg_text, cfg_img_precontext=cfg_img,
                              num_timesteps=steps, enable_taylorseer=taylorseer, **HYPER)


def feed_image(inf, img, ctx, vae=True, vit=True):
    return inf.update_context_image(inf.vae_transform.resize_transform(pil_img2rgb(img)), ctx, vae=vae, vit=vit)


def cut_rows(ctx, a, b):
    """Remove KV rows [a, b) in every layer (rope counter kept, as knockout)."""
    cache = ctx["past_key_values"]
    for L in cache.key_cache:
        cache.key_cache[L] = torch.cat([cache.key_cache[L][:a], cache.key_cache[L][b:]])
        cache.value_cache[L] = torch.cat([cache.value_cache[L][:a], cache.value_cache[L][b:]])
    ctx["kv_lens"] = [ctx["kv_lens"][0] - (b - a)]
    return ctx


def knockout(ctx, kv_before):
    """Drop the KV rows written since kv_before in every layer; keep the rope counter, so later
    tokens sit at the same positions as if the image were there but cannot attend to it."""
    cache = ctx["past_key_values"]
    for L in cache.key_cache:
        cache.key_cache[L] = cache.key_cache[L][:kv_before]
        cache.value_cache[L] = cache.value_cache[L][:kv_before]
    ctx["kv_lens"] = [kv_before]
    return ctx


# ---- issue #4 C: layer-window knockout ------------------------------------------------------------------------
# The image's KV rows [a, b) are hidden from the attention of layers in LAYER_CUT["layers"] only: for those layers
# each forward_inference call runs on the cache without the rows (indices shifted), and the rows are put back
# afterwards, so every other layer, the KV length and the rope positions are untouched. Only single-sequence calls on
# a cache that holds the rows are affected (the CFG pre-contexts are shorter and pass through).
LAYER_CUT = {"layers": (), "a": 0, "b": 0}


def _wrap_attn(attn):
    orig = attn.forward_inference

    def fwd(*, past_key_values=None, key_values_lens=None, packed_key_value_indexes=None, packed_query_indexes=None,
            update_past_key_values=True, **kw):
        L, a, b = attn.layer_idx, LAYER_CUT["a"], LAYER_CUT["b"]
        K = past_key_values.key_cache[L] if past_key_values is not None else None
        if L not in LAYER_CUT["layers"] or K is None or K.shape[0] < b:
            return orig(past_key_values=past_key_values, key_values_lens=key_values_lens,
                        packed_key_value_indexes=packed_key_value_indexes, packed_query_indexes=packed_query_indexes,
                        update_past_key_values=update_past_key_values, **kw)
        n, V = b - a, past_key_values.value_cache[L]
        assert len(key_values_lens) == 1 and int(key_values_lens[0]) == K.shape[0] == len(packed_key_value_indexes), \
            "layer-window knockout supports single-sequence decoding only"
        past_key_values.key_cache[L] = torch.cat([K[:a], K[b:]])
        past_key_values.value_cache[L] = torch.cat([V[:a], V[b:]])
        try:
            out = orig(past_key_values=past_key_values, key_values_lens=key_values_lens - n,
                       packed_key_value_indexes=packed_key_value_indexes[:K.shape[0] - n],
                       packed_query_indexes=packed_query_indexes - n,
                       update_past_key_values=update_past_key_values, **kw)
        finally:
            if update_past_key_values and past_key_values.key_cache[L].shape[0] != K.shape[0] - n:  # merged, cut
                K2, V2 = past_key_values.key_cache[L], past_key_values.value_cache[L]
                past_key_values.key_cache[L] = torch.cat([K2[:a], K[a:b], K2[a:]])
                past_key_values.value_cache[L] = torch.cat([V2[:a], V[a:b], V2[a:]])
            else:
                past_key_values.key_cache[L], past_key_values.value_cache[L] = K, V
        return out
    attn.forward_inference = fwd


def install_layer_cut(inf):
    for layer in inf.model.language_model.model.layers:
        if not getattr(layer.self_attn, "_lko", False):
            _wrap_attn(layer.self_attn)
            layer.self_attn._lko = True


# ---- issue #4 B: attention mass by token group ---------------------------------------------------------------
# Bagel runs flash attention, which returns no weights. The module-level flash_attn_varlen_func of qwen2_navit is
# replaced by a wrapper that, for single-query calls (text decoding) while ATT["on"], recomputes the query's softmax
# over the merged keys it was given (same q, k, scale, GQA grouping as flash) and reduces it to the mass on each KV
# range group: (L, n_groups, n_heads) per decode step in ATT["steps"]. Multi-query calls (prefill, image feed, image
# generation) are not touched.
ATT = {"on": False, "layer": 0, "n_layers": 0, "groups": None, "cur": [], "steps": []}


def group_mass(q, k, groups):
    """q (1, Hq, d), k (Lk, Hkv, d) -> (n_groups, Hq) attention mass of the query on each group's rows.
    groups: list of lists of (a, b) KV row ranges (b may exceed Lk: clipped)."""
    hq, hkv, d = q.shape[1], k.shape[1], q.shape[2]
    qg = q[0].float().view(hkv, hq // hkv, d)                       # flash GQA: q head h reads kv head h // (hq/hkv)
    s = torch.einsum("kgd,lkd->kgl", qg, k.float()) / d ** 0.5
    p = torch.softmax(s, dim=-1).reshape(hq, -1)                   # (Hq, Lk)
    cs = torch.nn.functional.pad(p.cumsum(-1), (1, 0))
    L = p.shape[1]
    out = torch.zeros(len(groups), hq, device=p.device)
    for i, rs in enumerate(groups):
        for a, b in rs:
            a, b = min(a, L), min(b, L)
            if b > a:
                out[i] += cs[:, b] - cs[:, a]
    return out


def install_attn_recorder(inf):
    import modeling.bagel.qwen2_navit as QN
    if getattr(QN, "_att_rec", False):
        return
    orig = QN.flash_attn_varlen_func

    def rec(*args, **kw):
        out = orig(*args, **kw)
        q, k = kw.get("q", args[0] if args else None), kw.get("k", args[1] if len(args) > 1 else None)
        if ATT["on"] and q.shape[0] == 1 and kw["cu_seqlens_k"].numel() == 2:
            ATT["cur"].append(group_mass(q, k, ATT["groups"]))
            if len(ATT["cur"]) == ATT["n_layers"]:
                ATT["steps"].append(torch.stack(ATT["cur"]).half())
                ATT["cur"] = []
        return out
    QN.flash_attn_varlen_func = rec
    QN._att_rec = True
    ATT["n_layers"] = len(inf.model.language_model.model.layers)


@torch.no_grad()
def greedy_ids(inf, ctx, max_tokens):
    """inf.gen_text(do_sample=False) but returning the token ids (ids[0] = start token; decode step j has query ids[j]
    and predicts ids[j + 1], or the end token after the last)."""
    ctx = deepcopy(ctx)
    gi = inf.model.prepare_start_tokens(ctx["kv_lens"], ctx["ropes"], inf.new_token_ids)
    gi = {k: v.to(inf.device) for k, v in gi.items()}  # prepare_start_tokens builds them on the CPU
    seq = inf.model.generate_text(past_key_values=ctx["past_key_values"], max_length=max_tokens, do_sample=False,
                                  end_token_id=inf.new_token_ids["eos_token_id"], **gi)
    return [int(t) for t in seq[:, 0]]


def answer_steps(inf, ids):
    """Decode steps whose predicted token lies inside the last <answer>...</answer> (by character offsets)."""
    pieces = [inf.tokenizer.decode([t]) for t in ids[1:]]          # piece j = token predicted at step j
    starts, pos = [], 0
    for x in pieces:
        starts.append(pos)
        pos += len(x)
    text = "".join(pieces)
    a = text.rfind("<answer>")
    if a < 0:
        return []
    a += len("<answer>")
    b = text.find("</answer>", a)
    b = len(text) if b < 0 else b
    return [j for j, st in enumerate(starts) if a <= st < b and pieces[j].strip()]


# ---- issue #4 D / E: hidden states at the intermediate-image positions --------------------------------------------
# A forward pre-hook on every decoder layer sees the layer's input for the rows being fed. While HS["group"] is set
# (vae / vit, only around our own feed calls) the image rows of that call (packed_vae_token_indexes for the VAE /
# latent feed, else every row but the start / end markers) are
#   recorded:  HS["rec"][group] = per-layer token mean (n_layers + 1 rows: inputs of layers 0..L-1, output of the last)
#   replaced:  for layers >= HS["from"] and groups in HS["ablate"], by HS["mean"][group][layer] (D, activation mean)
HS = {"group": None, "rec": None, "mean": None, "from": 10 ** 9, "ablate": ()}


def _image_rows(x, kw):
    rows = kw.get("packed_vae_token_indexes")
    if rows is None:
        assert x.shape[0] > 2, "image feed with no image rows"
        rows = torch.arange(1, x.shape[0] - 1, device=x.device)
    return rows


def install_state_hooks(inf):
    layers = inf.model.language_model.model.layers
    if getattr(layers[0], "_hs", False):
        return
    n = len(layers)

    def pre(mod, args, kw):
        ATT["layer"] = mod._lidx
        g = HS["group"]
        if g is None or "packed_query_sequence" not in kw:
            return None
        x = kw["packed_query_sequence"]
        rows = _image_rows(x, kw)
        if HS["rec"] is not None:
            HS["rec"].setdefault(g, [None] * (n + 1))[mod._lidx] = x[rows].float().mean(0)
            HS["rec"][g + "_n"] = int(rows.numel())
        if HS["mean"] is not None and mod._lidx >= HS["from"] and g in HS["ablate"]:
            x = x.clone()
            x[rows] = HS["mean"][g][mod._lidx].to(device=x.device, dtype=x.dtype)
            kw = dict(kw, packed_query_sequence=x)
            return args, kw
        return None

    def post(mod, args, kw, out):
        g = HS["group"]
        if g is not None and HS["rec"] is not None and "packed_query_sequence" in kw:
            HS["rec"][g][n] = out[0][_image_rows(kw["packed_query_sequence"], kw)].float().mean(0)
        return None

    for i, layer in enumerate(layers):
        layer._lidx, layer._hs = i, True
        layer.register_forward_pre_hook(pre, with_kwargs=True)
    layers[-1].register_forward_hook(post, with_kwargs=True)


def feed_grouped(inf, ctx, img=None, raw=None, shape=None, vae=True, vit=True):
    """feed_image / latent feed with HS["group"] set around each part; returns ctx and the KV ranges of each part."""
    rng = {}
    a = ctx["kv_lens"][0]
    try:
        if raw is not None:
            HS["group"] = "vae"
            ctx = inf._feed_raw_latent(raw, shape, ctx)
            rng["vae"] = (a, ctx["kv_lens"][0])
        else:
            if vae:
                HS["group"] = "vae"
                ctx = feed_image(inf, img, ctx, vae=True, vit=False)
                rng["vae"], a = (a, ctx["kv_lens"][0]), ctx["kv_lens"][0]
            if vit:
                HS["group"] = "vit"
                ctx = feed_image(inf, img, ctx, vae=False, vit=True)
                rng["vit"] = (a, ctx["kv_lens"][0])
    finally:
        HS["group"] = None
    return ctx, rng


def load_state_means(sdir, ids):
    """Activation means of the gen image's states per group and layer, split by item parity (an item is ablated with
    the mean of the other parity, so its own states never enter it). Token-weighted over items: {parity: {g: (L+1, H)}}."""
    acc = {0: {}, 1: {}}
    for idx in ids:
        f = sdir / f"{idx:05d}_gen.pt"
        if not f.exists():
            continue
        st = torch.load(f)
        for g in ("vae", "vit"):
            if g in st:
                s, n = acc[idx % 2].get(g, (0, 0))
                acc[idx % 2][g] = (s + st[g].float() * st[g + "_n"], n + st[g + "_n"])
    out = {}
    for par in (0, 1):
        other = acc[1 - par]
        assert other, f"no gen states of parity {1 - par} in {sdir}: run --stage states first"
        out[par] = {g: s / n for g, (s, n) in other.items()}
    return out


def continue_greedy(inf, ctx, cfg_text, cfg_img, shape, max_tokens, rounds_left, seed):
    """Greedy continuation after the intervened image; further images generated normally."""
    texts, n_img = [], 0
    for _ in range(rounds_left + 1):
        t = inf.gen_text(ctx, do_sample=False, max_length=max_tokens)
        texts.append(t)
        ctx = inf.update_context_text(t, ctx)
        if "<image_start>" not in t or n_img >= rounds_left:
            break
        torch.manual_seed(seed + 1000 + n_img)
        raw = gen_latent(inf, shape, ctx, cfg_text, cfg_img)
        ctx = feed_image(inf, inf.decode_image(raw, shape), ctx)
        texts.append("[Image]")
        n_img += 1
    return "\n".join(texts), n_img


PROBE_CONDS = ("gen", "latent", "vae_only", "vit_only", "skip", "black", "other")


@torch.no_grad()
def forced_next_logits(inf, ctx, text):
    """Log-probs of the token after a forced new message "<bos>" + text (teacher forcing on a copy of the cache),
    mirroring Bagel.generate_text's packed single-sequence decoding."""
    ctx = deepcopy(ctx)
    m = inf.model
    gi = m.prepare_start_tokens(ctx["kv_lens"], ctx["ropes"], inf.new_token_ids)
    gi = {k: v.to(inf.device) for k, v in gi.items()}
    ids = [int(gi["packed_start_tokens"][0])] + inf.tokenizer.encode(text)
    pkv, idxs, lens, pos = ctx["past_key_values"], gi["packed_key_value_indexes"], gi["key_values_lens"], gi["packed_query_position_ids"]
    logits = None
    for t in ids:
        cur = torch.tensor([t], device=inf.device)
        qidx = torch.cumsum(lens, dim=0) + torch.arange(0, len(lens), device=lens.device, dtype=lens.dtype)
        out = m.language_model.forward_inference(
            packed_query_sequence=m.language_model.model.embed_tokens(cur), query_lens=torch.ones_like(cur),
            packed_query_position_ids=pos, packed_query_indexes=qidx, past_key_values=pkv, key_values_lens=lens,
            packed_key_value_indexes=idxs, update_past_key_values=True, is_causal=True,
            **({"mode": "und"} if m.use_moe else {}))
        pkv = out.past_key_values
        logits = m.language_model.lm_head(out.packed_query_sequence)[0].float()
        idxs = torch.cat([idxs, idxs[-1:] + 1])
        lens, pos = lens + 1, pos + 1
    return torch.log_softmax(logits, dim=-1)


def option_logps(inf, logp, row):
    out = {}
    for L in "ABCDEF":
        if L in row and str(row[L]) not in ("nan", "None", ""):
            tid = inf.tokenizer.encode(L)
            out[L] = float(logp[tid[0]]) if len(tid) == 1 else None
    return out


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------
def item_dir(out, bench):
    d = Path(out) / bench / "trace"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Stage 1: trace
# ---------------------------------------------------------------------------
def run_trace(args, inf):
    for bench in args.benchmarks:
        df = E.load_dataset(bench)
        idxs = select_indices(len(df), args.max_per_bench)[args.worker_id::args.num_workers]
        tdir = item_dir(args.out, bench)
        for k, idx in enumerate(idxs):
            if (tdir / f"{idx:05d}.json").exists():
                continue
            row = df.iloc[idx]
            prompt = E.build_prompt(row)
            t0 = time.time()
            rec = {"idx": idx, "bench": bench, "gold": str(row.get("answer", "")).strip().upper()}
            try:
                with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                    SEED_PREFIX(idx)
                    ctx, cfg_text, cfg_img, shape, _ = prefill(inf, E.build_inputs(row, prompt))
                    torch.manual_seed(idx)
                    text1 = inf.gen_text(ctx, do_sample=True, temperature=0.3, max_length=args.max_think_tokens)
                    rec.update(text1=text1, image_shape=list(shape), has_image="<image_start>" in text1)
                    if rec["has_image"]:
                        ctx = inf.update_context_text(text1, ctx)
                        torch.manual_seed(idx)
                        raw = gen_latent(inf, shape, ctx, cfg_text, cfg_img)
                        inf.decode_image(raw, shape).save(tdir / f"{idx:05d}.png")
                        # full precision: C1 (latent) must feed exactly the latent the png was decoded from
                        torch.save(raw.detach().cpu(), tdir / f"{idx:05d}.pt")
            except Exception as e:  # noqa: BLE001  no json written -> retried on resume
                import traceback
                traceback.print_exc()
                print(f"[trace {bench} idx={idx}] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
                E.reset_taylorseer(inf.model)
                torch.cuda.empty_cache()
                continue
            E.reset_taylorseer(inf.model)
            rec["dt"] = time.time() - t0
            (tdir / f"{idx:05d}.json").write_text(json.dumps(rec, ensure_ascii=False))
            print(f"[trace {bench} {k + 1}/{len(idxs)} idx={idx}] image={rec['has_image']} {rec['dt']:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: replay
# ---------------------------------------------------------------------------
def load_traces(tdir):
    recs = {}
    for f in sorted(tdir.glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("has_image") and (tdir / f"{r['idx']:05d}.png").exists():
            recs[r["idx"]] = r
    return recs


def replay_item(inf, tr, row, tdir, conds, traces, msum, other_of, max_tokens, amean=None):
    """Yield one record per condition for a traced item; every condition starts from a deepcopy of
    the same prefix context (system prompt + inputs + pre-image text)."""
    idx = tr["idx"]
    shape = tuple(tr["image_shape"])
    gen = Image.open(tdir / f"{idx:05d}.png").convert("RGB")
    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        SEED_PREFIX(idx)
        ctx0, cfg_text, cfg_img, _, last_input = prefill(inf, E.build_inputs(row, E.build_prompt(row)))
        ctx0 = inf.update_context_text(tr["text1"], ctx0)
        for cond in conds:
            t0 = time.time()
            ctx = deepcopy(ctx0)
            kv_before = ctx["kv_lens"][0]
            SEED_FEED(idx)
            drawn = None
            if cond in G.KINDS:  # oracle image (gt_images.py); skipped where the family has none
                img = G.gt_image(cond, tr["bench"], row, idx, maze_img=last_input)
                if img is None:
                    continue
                if G.family(tr["bench"]) == "maze":
                    drawn = G.maze_drawn_path(cond, row, idx)
                ctx = feed_image(inf, img, ctx)
            elif cond in ("vae_only", "vit_only"):
                ctx = feed_image(inf, gen, ctx, vae=cond == "vae_only", vit=cond == "vit_only")
            elif cond == "latent_vit":
                raw = torch.load(tdir / f"{idx:05d}.pt").to(inf.device)
                ctx = feed_image(inf, gen, inf._feed_raw_latent(raw, shape, ctx), vae=False, vit=True)
            elif cond in ("ko_vit", "ko_vae"):
                ctx = feed_image(inf, gen, ctx, vae=True, vit=False)
                kv_mid = ctx["kv_lens"][0]
                ctx = feed_image(inf, gen, ctx, vae=False, vit=True)
                a, b = (kv_mid, ctx["kv_lens"][0]) if cond == "ko_vit" else (kv_before, kv_mid)
                ctx = cut_rows(ctx, a, b)
            elif cond.startswith("lko"):  # issue #4 C: standard feed, image rows hidden from layers [s, e) only
                kind, (s0, e0) = parse_cond(cond)
                ctx = feed_image(inf, gen, ctx, vae=True, vit=False)
                kv_mid = ctx["kv_lens"][0]
                ctx = feed_image(inf, gen, ctx, vae=False, vit=True)
                a, b = {"lko": (kv_before, ctx["kv_lens"][0]), "lkovae": (kv_before, kv_mid),
                        "lkovit": (kv_mid, ctx["kv_lens"][0])}[kind]
                install_layer_cut(inf)
                LAYER_CUT.update(layers=set(range(s0, e0)), a=a, b=b)
            elif cond.startswith("amean"):  # issue #4 D: image states = dataset mean (other parity) from layer s on
                kind, s0 = parse_cond(cond)
                install_state_hooks(inf)
                HS.update({"mean": amean[idx % 2], "from": s0,
                           "ablate": {"amean": ("vae", "vit"), "ameanvae": ("vae",), "ameanvit": ("vit",)}[kind]})
                try:
                    ctx, _ = feed_grouped(inf, ctx, gen)
                finally:
                    HS.update({"mean": None, "from": 10 ** 9, "ablate": ()})
            elif cond == "latent":
                raw = torch.load(tdir / f"{idx:05d}.pt").to(inf.device)
                ctx = inf._feed_raw_latent(raw, shape, ctx)
            elif cond == "skip":
                pass
            elif cond == "knockout":
                ctx = knockout(feed_image(inf, gen, ctx), kv_before)
            elif cond.startswith("steps"):
                torch.manual_seed(idx)  # same init noise as the trace image
                raw = gen_latent(inf, shape, ctx, cfg_text, cfg_img, steps=int(cond[5:]), taylorseer=False)
                SEED_FEED(idx)
                ctx = feed_image(inf, inf.decode_image(raw, shape), ctx)
            else:
                img = build_pixel_image(cond, idx, gen, tdir, traces, msum, other_of, last_input, seed=idx, row=row)
                ctx = feed_image(inf, img, ctx)
            kv_image = ctx["kv_lens"][0] - kv_before
            try:
                cont, n_img = continue_greedy(inf, ctx, cfg_text, cfg_img, shape, max_tokens, rounds_left=2, seed=idx)
            finally:
                LAYER_CUT["layers"] = ()
            E.reset_taylorseer(inf.model)
            yield {"idx": idx, "cond": cond, "gold": tr["gold"], "pred": E.extract_answer(cont),
                   "kv_image": kv_image, "n_more_images": n_img, "dt": time.time() - t0, "cont": cont[-2000:],
                   **({"drawn_path": drawn} if drawn is not None else {})}


def run_replay(args, inf):
    for bench in args.benchmarks:
        df = E.load_dataset(bench)
        tdir = item_dir(args.out, bench)
        traces = load_traces(tdir)
        ids = sorted(traces)
        if len(ids) < 2:
            print(f"[replay {bench}] only {len(ids)} traced items with an image; skip", flush=True)
            continue
        other_of = derangement(ids)
        msum = mean_sum(tdir, ids) if any(c == "mean" or c.startswith("mix_a") for c in args.conds) else None
        amean = load_state_means(Path(args.out) / bench / "states", ids) \
            if any(c.startswith("amean") for c in args.conds) else None
        out_file = Path(args.out) / bench / f"replay_worker{args.worker_id}.jsonl"
        done = load_done(Path(args.out) / bench)
        mine = ids[args.worker_id::args.num_workers]
        for k, idx in enumerate(mine):
            todo = [c for c in args.conds if (idx, c) not in done]
            if not todo:
                continue
            try:
                for rec in replay_item(inf, traces[idx], df.iloc[idx], tdir, todo, traces, msum, other_of,
                                       args.max_think_tokens, amean):
                    with open(out_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[replay {bench} {k + 1}/{len(mine)} idx={idx} {rec['cond']}] pred={rec['pred']} "
                          f"gold={rec['gold']} kv_image={rec['kv_image']} {rec['dt']:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001  (e.g. OOM on a huge multi-image item): no row -> retried on resume
                import traceback
                traceback.print_exc()
                print(f"[replay {bench} idx={idx}] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
                E.reset_taylorseer(inf.model)
            torch.cuda.empty_cache()


def run_probe(args, inf):
    conds = [c for c in args.conds if c in PROBE_CONDS or c in G.KINDS] if args.conds != list(DEFAULT_CONDS) \
        else list(PROBE_CONDS)
    for bench in args.benchmarks:
        df = E.load_dataset(bench)
        if not any(L in df.columns for L in "AB"):
            print(f"[probe {bench}] not multiple choice; skip", flush=True)
            continue
        tdir = item_dir(args.out, bench)
        traces = load_traces(tdir)
        ids = sorted(traces)
        other_of = derangement(ids)
        out_file = Path(args.out) / bench / f"probe_worker{args.worker_id}.jsonl"
        done = set()
        for f in (Path(args.out) / bench).glob("probe_worker*.jsonl"):
            done |= {(r["idx"], r["pos"]) for r in map(json.loads, open(f))}
        for k, idx in enumerate(ids[args.worker_id::args.num_workers]):
            todo = [p for p in ["before"] + conds if (idx, p) not in done]
            if not todo:
                continue
            tr, row = traces[idx], df.iloc[idx]
            shape = tuple(tr["image_shape"])
            gen = Image.open(tdir / f"{idx:05d}.png").convert("RGB")
            try:
                with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                    SEED_PREFIX(idx)
                    pre, _, _, _, last_input = prefill(inf, E.build_inputs(row, E.build_prompt(row)))
                    recs = []
                    if "before" in todo:
                        c = inf.update_context_text(tr["text1"].replace("<image_start>", "").rstrip(), deepcopy(pre))
                        recs.append(("before", c))
                    ctx0 = inf.update_context_text(tr["text1"], pre)
                    for cond in [c for c in todo if c != "before"]:
                        ctx = deepcopy(ctx0)
                        SEED_FEED(idx)
                        if cond in G.KINDS:
                            img = G.gt_image(cond, bench, row, idx, maze_img=last_input)
                            if img is None:
                                continue
                            ctx = feed_image(inf, img, ctx)
                        elif cond == "latent":
                            ctx = inf._feed_raw_latent(torch.load(tdir / f"{idx:05d}.pt").to(inf.device), shape, ctx)
                        elif cond in ("vae_only", "vit_only"):
                            ctx = feed_image(inf, gen, ctx, vae=cond == "vae_only", vit=cond == "vit_only")
                        elif cond == "skip":
                            pass
                        else:
                            ctx = feed_image(inf, build_pixel_image(cond, idx, gen, tdir, traces, None, other_of,
                                                                    last_input, seed=idx, row=row), ctx)
                        recs.append((cond, ctx))
                    for pos, c in recs:
                        lp = option_logps(inf, forced_next_logits(inf, c, "<answer>"), row)
                        good = {L: v for L, v in lp.items() if v is not None}
                        rec = {"idx": idx, "pos": pos, "gold": tr["gold"], "logp": lp,
                               "argmax": max(good, key=good.get) if good else None}
                        with open(out_file, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                    print(f"[probe {bench} {k + 1} idx={idx}] {len(recs)} positions", flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                print(f"[probe {bench} idx={idx}] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()


ATTN_CONDS = ("gen", "latent", "black")
STATE_CONDS = ("gen", "latent")


def _stage_conds(args, allowed):
    return [c for c in args.conds if c in allowed] if args.conds != list(DEFAULT_CONDS) else list(allowed)


def _gaps(lo, hi, ranges):
    out, a = [], lo
    for x, y in sorted(ranges):
        if x > a:
            out.append((a, min(x, hi)))
        a = max(a, y)
    if a < hi:
        out.append((a, hi))
    return out


def run_attn(args, inf):
    """Issue #4 B. Per traced item and condition (gen / latent / black): feed the image, decode the first text round
    greedily and record, per decode step and layer, the attention mass of the step's query on
      input_img (all input images) | text_pre (system + question + pre-image text) | mid_vae | mid_vit
      (the intermediate image's VAE / ViT rows; latent has no ViT rows) | text_post (generated after the image,
      including the query itself).
    One row per (idx, cond): head-mean mass (layers x groups) over the first 32 steps, the steps predicting the
    <answer> content and all steps, plus per-head mass (layers x heads) of the answer steps on the image groups."""
    install_attn_recorder(inf)
    install_state_hooks(inf)  # only for the vae / vit split of feed_grouped (no recording or replacement)
    conds = _stage_conds(args, ATTN_CONDS)
    names = ["input_img", "text_pre", "mid_vae", "mid_vit", "text_post"]
    for bench in args.benchmarks:
        df = E.load_dataset(bench)
        tdir = item_dir(args.out, bench)
        traces = load_traces(tdir)
        ids = sorted(traces)
        other_of = derangement(ids)
        out_file = Path(args.out) / bench / f"attn_worker{args.worker_id}.jsonl"
        done = set()
        for f in (Path(args.out) / bench).glob("attn_worker*.jsonl"):
            done |= {(r["idx"], r["cond"]) for r in map(json.loads, open(f))}
        mine = ids[args.worker_id::args.num_workers]
        for k, idx in enumerate(mine):
            todo = [c for c in conds if (idx, c) not in done]
            if not todo:
                continue
            tr, row = traces[idx], df.iloc[idx]
            shape = tuple(tr["image_shape"])
            gen = Image.open(tdir / f"{idx:05d}.png").convert("RGB")
            try:
                with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                    SEED_PREFIX(idx)
                    inp = []
                    ctx0, _, _, _, last_input = prefill(inf, E.build_inputs(row, E.build_prompt(row)), ranges=inp)
                    ctx0 = inf.update_context_text(tr["text1"], ctx0)
                    for cond in todo:
                        t0 = time.time()
                        ctx = deepcopy(ctx0)
                        kv_before = ctx["kv_lens"][0]
                        SEED_FEED(idx)
                        if cond == "latent":
                            ctx, rng = feed_grouped(inf, ctx, raw=torch.load(tdir / f"{idx:05d}.pt").to(inf.device),
                                                    shape=shape)
                        else:
                            img = gen if cond == "gen" else build_pixel_image(cond, idx, gen, tdir, traces, None,
                                                                              other_of, last_input, seed=idx, row=row)
                            ctx, rng = feed_grouped(inf, ctx, img)
                        kv_end = ctx["kv_lens"][0]
                        groups = [inp, _gaps(0, kv_before, inp), [rng["vae"]] if "vae" in rng else [],
                                  [rng["vit"]] if "vit" in rng else [], [(kv_end, 10 ** 9)]]
                        ATT.update(on=True, groups=groups, cur=[], steps=[])
                        try:
                            tok = greedy_ids(inf, ctx, args.max_think_tokens)
                        finally:
                            ATT["on"] = False
                        st = torch.stack(ATT["steps"]).float()          # (T, layers, groups, heads)
                        ATT["steps"] = []
                        T = st.shape[0]
                        ans = [j for j in answer_steps(inf, tok) if j < T]
                        sel = {"post32": list(range(min(32, T))), "answer": ans, "all": list(range(T))}
                        mass = {key: [[round(x, 5) for x in r] for r in st[v].mean((0, 3)).tolist()]
                                for key, v in sel.items() if v}
                        heads = {names[g]: [[round(x, 4) for x in r] for r in st[ans][:, :, g].mean(0).tolist()]
                                 for g in (0, 2, 3) if ans}
                        text = inf.tokenizer.decode(tok[1:])
                        rec = {"idx": idx, "cond": cond, "gold": tr["gold"], "pred": E.extract_answer(text),
                               "groups": names, "rows": {n: sum(b - a for a, b in g) for n, g in zip(names[:4], groups)},
                               "n_steps": T, "n_answer": len(ans), "mass": mass, "heads_answer": heads,
                               "dt": time.time() - t0, "cont": text[-1500:]}
                        with open(out_file, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        m = mass.get("answer") or mass["all"]
                        print(f"[attn {bench} {k + 1}/{len(mine)} idx={idx} {cond}] steps={T} ans={len(ans)} "
                              f"mid_vae={sum(r[2] for r in m) / len(m):.3f} mid_vit={sum(r[3] for r in m) / len(m):.3f} "
                              f"{rec['dt']:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                print(f"[attn {bench} idx={idx}] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
                ATT.update(on=False, cur=[], steps=[])
            torch.cuda.empty_cache()


def run_states(args, inf):
    """Issue #4 D / E: per traced item, feed the intermediate image (gen: VAE + ViT; latent: VAE rows only) and save the
    token-mean hidden state of each group at every layer input and the last layer's output
    -> <out>/<bench>/states/<idx>_<cond>.pt {vae, vit: (layers + 1, hidden) fp16, vae_n, vit_n}. The gen files give
    the activation means of the amean* replay conditions and the features of the linear probes."""
    install_state_hooks(inf)
    conds = _stage_conds(args, STATE_CONDS)
    for bench in args.benchmarks:
        tdir = item_dir(args.out, bench)
        sdir = Path(args.out) / bench / "states"
        sdir.mkdir(parents=True, exist_ok=True)
        traces = load_traces(tdir)
        df = E.load_dataset(bench)
        mine = sorted(traces)[args.worker_id::args.num_workers]
        for k, idx in enumerate(mine):
            todo = [c for c in conds if not (sdir / f"{idx:05d}_{c}.pt").exists()]
            if not todo:
                continue
            tr, row = traces[idx], df.iloc[idx]
            try:
                with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                    SEED_PREFIX(idx)
                    ctx0, _, _, _, _ = prefill(inf, E.build_inputs(row, E.build_prompt(row)))
                    ctx0 = inf.update_context_text(tr["text1"], ctx0)
                    for cond in todo:
                        SEED_FEED(idx)
                        HS["rec"] = {}
                        try:
                            if cond == "latent":
                                feed_grouped(inf, deepcopy(ctx0), raw=torch.load(tdir / f"{idx:05d}.pt").to(inf.device),
                                             shape=tuple(tr["image_shape"]))
                            else:
                                feed_grouped(inf, deepcopy(ctx0), Image.open(tdir / f"{idx:05d}.png").convert("RGB"))
                            rec = HS["rec"]
                        finally:
                            HS["rec"] = None
                        out = {}
                        for g in ("vae", "vit"):
                            if g in rec:
                                t = torch.stack(rec[g]).cpu()
                                h = t.half()
                                out[g] = h if torch.isfinite(h).all() else t
                                out[g + "_n"] = rec[g + "_n"]
                        torch.save(out, sdir / f"{idx:05d}_{cond}.pt")
                print(f"[states {bench} {k + 1}/{len(mine)} idx={idx}] {todo}", flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                print(f"[states {bench} idx={idx}] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["trace", "replay", "probe", "attn", "states"], required=True)
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="e.g. results/demystify/thinkmorph")
    ap.add_argument("--conds", nargs="+", default=list(DEFAULT_CONDS))
    ap.add_argument("--max-per-bench", type=int, default=300, help="fixed random subset (seed 0); <=0 = all")
    ap.add_argument("--max-think-tokens", type=int, default=4096)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--worker-id", type=int, default=0)
    args = ap.parse_args()
    print(f"Config: {vars(args)} multi_image={E.MULTI_IMAGE} model={E.MODEL_PATH}", flush=True)
    assert E.MULTI_IMAGE, "set LUMM_MULTI_IMAGE=1 (multi-image benchmarks must see all their images)"
    inf = E.build_inferencer()
    {"trace": run_trace, "replay": run_replay, "probe": run_probe, "attn": run_attn, "states": run_states}[args.stage](
        args, inf)


if __name__ == "__main__":
    main()
