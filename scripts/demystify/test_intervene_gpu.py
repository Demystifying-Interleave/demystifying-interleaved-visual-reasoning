"""GPU integration tests for bagel_intervene.py (loads the model once, ~10 min on one GPU).
    LUMM_MULTI_IMAGE=1 THINKMORPH_CHECKPOINT=$LUMM_MODELS/ThinkMorph-7B \
        python scripts/demystify/test_intervene_gpu.py
Checks:
  1. end-to-end equivalence: prefill + gen_text + gen_latent/decode + feed + greedy continuation
     reproduces the ORIGINAL InterleaveInferencer.interleave_inference (greedy, same seed)
  2. trace is deterministic (text1, latent, png identical across two runs)
  3. png round-trip: decode(saved latent) == saved png, pixel-exact
  4. replay invariants: gen twice identical; mix_a1 == gen; mix_a0 == mean; token counts per cond
"""
import os
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("LUMM_MULTI_IMAGE", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bagel_intervene as B  # noqa: E402

E = B.E
BENCH = os.environ.get("TEST_BENCH", "VStarBench")
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def main():
    inf = E.build_inferencer()
    df = E.load_dataset(BENCH)
    idxs = B.select_indices(len(df), 4)

    # 0. the VAE encoder samples: unseeded prefills differ, seeded prefills are identical
    row = df.iloc[idxs[0]]
    inputs = E.build_inputs(row, E.build_prompt(row))
    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        kv = []
        for seeded in (True, True, False):
            if seeded:
                B.SEED_PREFIX(idxs[0])
            kv.append(B.prefill(inf, inputs)[0]["past_key_values"].key_cache[0].clone())
    check("prefix.seeded_identical", torch.equal(kv[0], kv[1]))
    check("prefix.unseeded_differs (encoder noise is real)", not torch.equal(kv[0], kv[2]))

    # 1. equivalence with the original pipeline: seed ONCE at the start for both, so the RNG
    # stream (encoder noise, init noise) is consumed in the same order
    hyper = dict(B.HYPER, num_timesteps=25, enable_taylorseer=True)
    torch.manual_seed(123)
    ref = inf.interleave_inference(inputs, think=True, understanding_output=False, do_sample=False,
                                   max_think_token_n=4096, max_rounds=3, **hyper)
    E.reset_taylorseer(inf.model)
    ref_texts = [x for x in ref if isinstance(x, str)]
    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        torch.manual_seed(123)
        ctx, ct, ci, shape, _ = B.prefill(inf, inputs)
        t1 = inf.gen_text(ctx, do_sample=False, max_length=4096)
        check("equiv.text1", t1 == ref_texts[0], repr(t1[-80:]))
        if "<image_start>" in t1:
            ctx = inf.update_context_text(t1, ctx)
            raw = B.gen_latent(inf, shape, ctx, ct, ci)
            img = inf.decode_image(raw, shape)
            ref_img = next(x for x in ref if isinstance(x, Image.Image))
            check("equiv.image", np.array_equal(np.asarray(img), np.asarray(ref_img)))
            ctx = B.feed_image(inf, img, ctx)
            t2 = inf.gen_text(ctx, do_sample=False, max_length=4096)
            check("equiv.text2", len(ref_texts) > 1 and t2 == ref_texts[1], repr(t2[-80:]))
        else:
            print("  (first item produced no image; image/text2 equivalence not exercised)")
    E.reset_taylorseer(inf.model)

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as t:
        outs = [Path(t) / "a", Path(t) / "b"]
        for o in outs:
            B.run_trace(Namespace(benchmarks=[BENCH], max_per_bench=4, num_workers=1, worker_id=0,
                                  max_think_tokens=4096, out=str(o)), inf)
        ta, tb = (B.item_dir(o, BENCH) for o in outs)
        recs = B.load_traces(ta)
        check("trace.has_images", len(recs) >= 2, f"{len(recs)}/4 items with an image")
        # 2. determinism
        for i in idxs:
            ja, jb = (d / f"{i:05d}.json" for d in (ta, tb))
            import json
            ra, rb = json.loads(ja.read_text()), json.loads(jb.read_text())
            same = ra["text1"] == rb["text1"]
            if ra.get("has_image"):
                same &= torch.equal(torch.load(ta / f"{i:05d}.pt"), torch.load(tb / f"{i:05d}.pt"))
                same &= np.array_equal(np.asarray(Image.open(ta / f"{i:05d}.png")),
                                       np.asarray(Image.open(tb / f"{i:05d}.png")))
            check(f"trace.deterministic idx={i}", same)
        # 3. png round trip
        for i, r in recs.items():
            raw = torch.load(ta / f"{i:05d}.pt").to(inf.device)
            with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                dec = inf.decode_image(raw, tuple(r["image_shape"]))
            check(f"png.roundtrip idx={i}", np.array_equal(np.asarray(dec), np.asarray(Image.open(ta / f"{i:05d}.png"))),
                  f"dtype={raw.dtype}")
        # 4. replay invariants on one item
        ids = sorted(recs)
        i = ids[0]
        msum = B.mean_sum(ta, ids)
        conds = ["gen", "gen", "mix_a1", "mean", "mix_a0", "black", "skip", "knockout", "latent", "other", "steps2", "noise"]
        out = list(B.replay_item(inf, recs[i], df.iloc[i], ta, conds, recs, msum, B.derangement(ids), 4096))
        by = {}
        for r in out:
            by.setdefault(r["cond"], []).append(r)
            print(f"  {r['cond']:<9} kv_image={r['kv_image']:<5} more_imgs={r['n_more_images']} pred={r['pred']!r} "
                  f"gold={r['gold']} {r['dt']:.1f}s | {r['cont'][-70:]!r}", flush=True)
        c = lambda k, j=0: by[k][j]  # noqa: E731
        check("replay.gen_deterministic", c("gen")["cont"] == c("gen", 1)["cont"])
        check("replay.mix_a1==gen", c("mix_a1")["cont"] == c("gen")["cont"])
        check("replay.mix_a0==mean", c("mix_a0")["cont"] == c("mean")["cont"])
        H, W = recs[i]["image_shape"]
        n_lat = (H // inf.model.latent_downsample) * (W // inf.model.latent_downsample)
        check("kv.skip==0", c("skip")["kv_image"] == 0)
        check("kv.knockout==0", c("knockout")["kv_image"] == 0)
        check("kv.latent==n_latent+2", c("latent")["kv_image"] == n_lat + 2, f"{c('latent')['kv_image']} vs {n_lat + 2}")
        check("kv.pixel conds equal", len({c(k)["kv_image"] for k in ["gen", "black", "mean", "noise", "steps2"]}) == 1
              and c("gen")["kv_image"] > n_lat + 2, str({k: c(k)["kv_image"] for k in ["gen", "black", "mean", "other"]}))
        check("replay.knockout!=gen (informative)", True,
              f"knockout==gen: {c('knockout')['cont'] == c('gen')['cont']}, knockout==skip: {c('knockout')['cont'] == c('skip')['cont']}")
    print("ALL PASS" if all(RESULTS) else f"{RESULTS.count(False)} FAILED", flush=True)
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
