"""GPU integration tests for the SenseNova intervention port (one model load, one GPU).
    LUMM_MULTI_IMAGE=1 python scripts/demystify/test_sn_intervene_gpu.py --model-path $LUMM_MODELS/SenseNova-U1-8B-MoT-SFT
Checks (docs/sn_intervene_port_plan.md §6):
  G1 sn_steps.run_interleave == sensenova_interleave_patched.interleave_gen_patched (text + images bit-exact)
  G2 trace deterministic; png == quantized saved prediction
  G3 replay gen (restored generator) == the full run_interleave output, prefix reproduced (mismatch 0)
  G4 mix_a1 == gen, mix_a0 == mean, noise_s0 == gen, steps30 == gen; gen twice identical (G7: snapshot intact)
  G5 KV / position bookkeeping per condition, cond and tu caches in lockstep
  G6 knockout == no-image </img> (exact); ~ an attention-mask implementation (bf16 tolerance, relative)
"""
import argparse
import json
import os
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("LUMM_MULTI_IMAGE", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sn_intervene as I  # noqa: E402
import sn_steps as T  # noqa: E402
from eval_common import load_dataset  # noqa: E402
from intervene_common import derangement, mean_sum, select_indices  # noqa: E402
from sensenova_interleave_patched import interleave_gen_patched  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def run_both(model, tok, row, feedback, max_images, policy, max_tokens):
    prompt, imgs = I.item_inputs(row)
    kw = dict(images=imgs, cfg_scale=4.0, img_cfg_scale=1.0, max_images=max_images, enable_timestep_shift=True,
              timestep_shift=3.0, image_size=I.IMAGE_SIZE, num_steps=30, system_message=I.SYSTEM_MESSAGE,
              think_mode=True, seed=0, feedback_mode=feedback, max_new_tokens=max_tokens, img_cap_policy=policy)
    with torch.inference_mode():
        a = interleave_gen_patched(model, tok, prompt, **kw)
        b = T.run_interleave(model, tok, prompt, **kw)
    return a, b


def g1(model, tok, items, max_tokens):
    for bench, row in items:
        for feedback, max_images, policy in [("pixel", 3, "stop"), ("latent", 3, "conclude"), ("native", 1, "conclude")]:
            (ta, ia, ma), (tb, ib, mb) = run_both(model, tok, row, feedback, max_images, policy, max_tokens)
            same_imgs = len(ia) == len(ib) and all(torch.equal(x, y) for x, y in zip(ia, ib))
            meta_keys = ["n_images", "hit_max_tokens", "n_text_tokens", "n_img_suppressed", "concluded"]
            check(f"G1 {bench} {feedback}/{max_images}/{policy}",
                  ta == tb and same_imgs and all(ma[k] == mb[k] for k in meta_keys),
                  f"imgs={ma['n_images']} text_eq={ta == tb} imgs_eq={same_imgs} "
                  f"meta={[(k, ma[k], mb[k]) for k in meta_keys if ma[k] != mb[k]]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--skip-g1", action="store_true")
    args = ap.parse_args()
    model, tok = I.load_model(args.model_path)

    maze = load_dataset("VSP_maze_task_main_original")
    vstar = load_dataset("VStarBench")
    mi, vi = select_indices(len(maze), 300)[:4], select_indices(len(vstar), 300)[:4]
    if not args.skip_g1:
        g1(model, tok, [("VSP_maze", maze.iloc[mi[0]]), ("VStar", vstar.iloc[vi[0]])], args.max_tokens)

    bench = "VSP_maze_task_main_original"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as t:
        outs = [Path(t) / "a", Path(t) / "b"]
        for o in outs:
            # 4 items via the subset size, not sharding: workers also claim items outside their own shard
            I.run_trace(Namespace(benchmarks=[bench], max_per_bench=4, num_workers=1, worker_id=0,
                                  max_think_tokens=args.max_tokens, out=str(o)), model, tok)
        ta, tb = (I.item_dir(o, bench) for o in outs)
        recs = I.load_traces(ta)
        check("G2 traced items with an image", len(recs) >= 2, f"{len(recs)}")
        for i in recs:
            ra, rb = (json.loads((d / f"{i:05d}.json").read_text()) for d in (ta, tb))
            same = ra["text1_ids"] == rb["text1_ids"] and ra["text1"] == rb["text1"]
            pa, pb = torch.load(ta / f"{i:05d}.pt"), torch.load(tb / f"{i:05d}.pt")
            same &= torch.equal(pa, pb)
            same &= np.array_equal(np.asarray(Image.open(ta / f"{i:05d}.png")), np.asarray(Image.open(tb / f"{i:05d}.png")))
            png_ok = np.array_equal(np.asarray(Image.open(ta / f"{i:05d}.png")), np.asarray(T.pred_to_pil(pa)))
            check(f"G2 trace deterministic idx={i}", same)
            check(f"G2 png == quantized pt idx={i}", png_ok)

        ids = sorted(recs)
        i = ids[0]
        row = maze.iloc[i]
        msum = mean_sum(ta, ids)
        conds = ["gen", "gen", "mix_a1", "mean", "mix_a0", "noise_s0", "steps30", "black", "latent", "skip",
                 "knockout", "knockout_keepend", "other", "input", "noise", "steps2"]
        out = list(I.replay_item(model, tok, recs[i], row, ta, conds, recs, msum, derangement(ids), args.max_tokens))
        by = {}
        for r in out:
            by.setdefault(r["cond"], []).append(r)
            print(f"  {r['cond']:<16} kv={r['kv_image']:<5} more={r['n_more_images']} pred={r['pred']!r} relax={r['relax']} "
                  f"mismatch={r['prefix_mismatch']} {r['dt']:.1f}s | {r['cont'][-70:]!r}", flush=True)
        c = lambda k, j=0: by[k][j]  # noqa: E731
        check("G3 prefix reproduced (no forced mismatch)", all(r["prefix_mismatch"] == 0 for r in out))
        # G3: gen replay == the uninterrupted run with the same budget/policy
        prompt, imgs = I.item_inputs(row)
        with torch.inference_mode():
            full, _, _ = T.run_interleave(model, tok, prompt, images=imgs, cfg_scale=4.0, img_cfg_scale=1.0,
                                          max_images=I.MAX_IMAGES, timestep_shift=3.0, image_size=I.IMAGE_SIZE,
                                          num_steps=30, system_message=I.SYSTEM_MESSAGE, think_mode=True, seed=0,
                                          feedback_mode="pixel", max_new_tokens=args.max_tokens,
                                          img_cap_policy=I.CAP_POLICY)
        check("G3 replay gen == full run", full.endswith(c("gen")["cont"]) and full == recs[i]["text1"] + "<image>" + c("gen")["cont"],
              f"full[-60:]={full[-60:]!r}")
        # G4 identities
        for a, b in [("gen", ("gen", 1)), ("mix_a1", "gen"), ("mix_a0", "mean"), ("noise_s0", "gen"), ("steps30", "gen")]:
            rb = c(*b) if isinstance(b, tuple) else c(b)
            check(f"G4 {a} == {b}", c(a)["cont"] == rb["cont"])
        # G5 kv bookkeeping (cond cache rows added by the intervention)
        H, W = I.IMAGE_SIZE
        m = int(1 / model.downsample_ratio)
        n_img = (H // (model.patch_size * m)) * (W // (model.patch_size * m))
        pixel_kv = {c(k)["kv_image"] for k in ["gen", "black", "mean", "other", "input", "noise", "steps2"]}
        check("G5 pixel conds add N+1", pixel_kv == {n_img + 1}, f"{pixel_kv} vs {n_img + 1}")
        check("G5 latent adds N+1", c("latent")["kv_image"] == n_img + 1, f"{c('latent')['kv_image']}")
        for k in ["skip", "knockout", "knockout_keepend"]:
            check(f"G5 {k} adds 1", c(k)["kv_image"] == 1, f"{c(k)['kv_image']}")
        check("G5 knockout informative", True, f"knockout==skip: {c('knockout')['cont'] == c('skip')['cont']}, "
              f"knockout==gen: {c('knockout')['cont'] == c('gen')['cont']}")
        g5_positions(model, tok, recs[i], row, ta, n_img, args.max_tokens)
        g6_knockout(model, tok, recs[i], row, ta, args.max_tokens)
    print("ALL PASS" if all(RESULTS) else f"{RESULTS.count(False)} FAILED", flush=True)
    sys.exit(0 if all(RESULTS) else 1)


def g5_positions(model, tok, tr, row, tdir, n_img, max_tokens):
    gen = T.pil_to_pred(Image.open(tdir / f"{tr['idx']:05d}.png"), I.IMAGE_SIZE).to(model.device)
    with torch.inference_mode():
        base, _, _ = I.build_prefix(model, tok, tr, row, max_tokens)
        L0 = {k: base[k].get_seq_length() for k in ("cache_cond", "cache_tu")}
        t0 = {k: base[k] for k in ("t_cond", "t_tu")}
        for name, fn, dkv, dt in [
            ("pixel", lambda s: T.feed_pixels(model, s, gen, I.IMAGE_SIZE), n_img + 1, 2),
            ("skip", lambda s: T.feed_skip(model, s), 1, 1),
            ("knockout", lambda s: T.feed_knockout(model, s, gen, I.IMAGE_SIZE), 1, 2),
            ("knockout_keepend", lambda s: T.feed_knockout(model, s, gen, I.IMAGE_SIZE, keep_end=True), 1, 2),
        ]:
            s = T.snapshot(base)
            fn(s)
            ok = all(s[k].get_seq_length() - L0[k] == dkv for k in L0) and all(s[k] - t0[k] == dt for k in t0)
            check(f"G5 {name}: cond+tu rows +{dkv}, t +{dt}", ok,
                  str({k: s[k].get_seq_length() - L0[k] for k in L0} | {k: s[k] - t0[k] for k in t0}))
        check("G7 base snapshot untouched", all(base[k].get_seq_length() == L0[k] for k in L0))


def g6_knockout(model, tok, tr, row, tdir, max_tokens):
    """knockout logits vs one forward of [image, </img>] where </img> cannot see the image rows."""
    from sensenova_u1.models.neo_unify.modeling_neo_chat import build_abs_positions_from_grid_hw
    gen = T.pil_to_pred(Image.open(tdir / f"{tr['idx']:05d}.png"), I.IMAGE_SIZE).to(model.device)
    with torch.inference_mode():
        base, _, _ = I.build_prefix(model, tok, tr, row, max_tokens)
        a = T.snapshot(base)
        lens = a["cache_cond"].get_seq_length(), a["cache_tu"].get_seq_length()
        T._append_image(model, a, T._pixel_embeds(model, gen, I.IMAGE_SIZE), I.IMAGE_SIZE)
        T.crop_cache(a["cache_cond"], lens[0])
        T.crop_cache(a["cache_tu"], lens[1])
        a["t_cond"], a["t_tu"] = base["t_cond"], base["t_tu"]
        la = T._append_end_only(model, a, 2).float()
        d = T.snapshot(base)
        ld = T._append_end_only(model, d, 2).float()  # </img> at t+2 with no image ever in the cache
        v = T.snapshot(base)
        lv = T._append_image(model, v, T._pixel_embeds(model, gen, I.IMAGE_SIZE), I.IMAGE_SIZE).float()

        b = T.snapshot(base)
        _, _, _, gh, gw = T.image_grid(model, I.IMAGE_SIZE)
        ghw = torch.tensor([[gh, gw]], device=model.device)
        vit = T._pixel_embeds(model, gen, I.IMAGE_SIZE)
        emb = torch.cat([vit, T._end_embed(model, b)], dim=1)
        aw, ah = build_abs_positions_from_grid_hw(ghw // int(1 / model.downsample_ratio), device=model.device)
        past = b["cache_cond"].get_seq_length()
        idx, mask, _ = T.image_append_inputs(b["t_cond"], ah, aw, past, model.device)
        N = vit.shape[1]
        mask[0, 0, N, past:past + N] = float("-inf")  # </img> may not attend to the image rows
        out = model.language_model(inputs_embeds=emb, indexes=idx, attention_mask={"full_attention": mask},
                                   past_key_values=b["cache_cond"], use_cache=True)
        lb = out.logits[:, -1, :].float()
    cs = lambda x, y: torch.nn.functional.cosine_similarity(x, y).item()  # noqa: E731
    check("G6 knockout == no image ever fed (bit-exact path)", torch.equal(la, ld))
    # the masked version computes </img> inside one 1026-token bf16 forward: not bit-exact (measured
    # cos 0.995-0.996 on 3 items), so require it to be far closer to knockout than to the image-visible logits
    check("G6 knockout ~ masked-attention knockout", la.argmax().item() == lb.argmax().item() and cs(la, lb) > 0.99
          and (1 - cs(la, lb)) < 0.1 * (1 - cs(la, lv)),
          f"cos(ko,masked)={cs(la, lb):.5f} cos(ko,visible)={cs(la, lv):.5f}")


if __name__ == "__main__":
    main()
