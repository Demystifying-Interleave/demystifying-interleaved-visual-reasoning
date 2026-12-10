"""Inference-time interventions on the first thinking image of SenseNova-U1 (Stage 2; port of
bagel_intervene.py, plan docs/sn_intervene_port_plan.md). Same items, condition ids and output
layout as the ThinkMorph run, so rows pair item by item.

  trace   Stage-1 standard settings (think mode, pixel feedback, seed 0, cfg 4.0, 30 steps, shift 3.0,
          1024^2) up to the FIRST thinking image. Saves text1 + its token ids, the float prediction
          (pt, bf16), the png (= what pixel feedback feeds) and the generator state after the image.
  replay  Rebuild the prefix (prefill + teacher-forced text1 ids + <img>), then per condition: deep
          copy, intervene on the cond AND text-uncond caches, continue greedily. Later images are
          generated normally (pixel feedback) from the restored generator; budget 8 images in total,
          conclude at the cap (user 2026-11-10).

Condition implementations on SN (see sn_steps.py): gen = png pixel feed; latent = gen-branch
features of the saved prediction; skip = <img></img>; knockout = image fed then removed, </img>
re-fed alone at its original position; steps{k} = first image regenerated from the same initial
noise; input = last input image stretched to 1024^2; others = intervene_common.build_pixel_image.

  CUDA_VISIBLE_DEVICES=0 LUMM_MULTI_IMAGE=1 python scripts/demystify/sn_intervene.py --stage trace \
      --model-path $LUMM_MODELS/SenseNova-U1-8B-MoT-SFT --benchmarks VSP_maze_task_main_original \
      --out results/demystify/sn_u1sft
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sn_score as S  # noqa: E402
import sn_steps as T  # noqa: E402
from eval_common import MULTI_IMAGE, build_prompt, load_dataset, load_row_images  # noqa: E402
from eval_sensenova_fast import SYSTEM_MESSAGE  # noqa: E402
from intervene_common import (  # noqa: E402
    DEFAULT_CONDS, GpuGate, build_pixel_image, claim, derangement, load_done, mean_sum, parse_cond, release,
    select_indices,
)
import gt_images as G  # noqa: E402

SEED = 0
IMAGE_SIZE = (1024, 1024)
GEN = dict(cfg_scale=4.0, img_cfg_scale=1.0, num_steps=30, enable_timestep_shift=True, timestep_shift=3.0)
MAX_IMAGES = 8
CAP_POLICY = "conclude"


def diffuse_kw():
    return {k: v for k, v in GEN.items() if k != "num_steps"}


def item_inputs(row):
    prompt = build_prompt(row)
    if MULTI_IMAGE:  # as eval_sensenova_fast.py: inline the maze test image at its marker
        prompt = prompt.replace("<TEST-IMAGE>", "<image>")
    return prompt, load_row_images(row)


def prefill(model, tok, row, max_tokens):
    prompt, imgs = item_inputs(row)
    st = T.prefill(model, tok, prompt, imgs, SYSTEM_MESSAGE, think_mode=True, max_images=MAX_IMAGES,
                   img_cap_policy=CAP_POLICY, max_new_tokens=max_tokens)
    return st, imgs


def work_order(ids, worker_id, num_workers):
    """Own shard first, then everyone else's: with claim() locks, a worker that finishes early helps
    the rest instead of idling at the stage barrier."""
    mine = ids[worker_id::num_workers]
    return mine + [i for i in ids if i not in set(mine)]


def item_dir(out, bench):
    d = Path(out) / bench / "trace"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# trace
# ---------------------------------------------------------------------------
def run_trace(args, model, tok):
    gate = GpuGate(args.out)
    for bench in args.benchmarks:
        trace_bench(args, model, tok, bench, gate)


def trace_bench(args, model, tok, bench, gate):
    """Trace every not-yet-traced item of the subset (claimed one at a time across workers). An item
    that fails even after an exclusive-GPU retry gets a .failed marker, so the replay barrier knows it
    is final."""
    df = load_dataset(bench)
    idxs = work_order(select_indices(len(df), args.max_per_bench), args.worker_id, args.num_workers)
    tdir = item_dir(args.out, bench)
    for k, idx in enumerate(idxs):
        failed = tdir / f"{idx:05d}.failed"
        if (tdir / f"{idx:05d}.json").exists() or (failed.exists() and not getattr(args, "retry_failed", False)):
            continue
        lock = tdir / f"{idx:05d}.lock"
        if not claim(lock):
            continue
        if (tdir / f"{idx:05d}.json").exists():  # finished by another worker meanwhile
            release(lock)
            continue
        failed.unlink(missing_ok=True)  # --retry-failed: a new failure writes it again
        try:
            with gate.item():
                trace_item(args, model, tok, df, bench, tdir, idx, k, len(idxs), gate)
        finally:
            release(lock)


def trace_attempt(args, model, tok, row, tdir, idx, rec):
    with torch.inference_mode():
        st, _ = prefill(model, tok, row, args.max_think_tokens)
        reason = T.gen_text(model, tok, st)
        rec.update(text1=st["text"], text1_ids=st["gen_ids"], stop=reason, image_size=list(IMAGE_SIZE),
                   has_image=reason == "img")
        if rec["has_image"]:
            T.feed_img_start(model, st)
            g = torch.Generator(model.device).manual_seed(SEED)
            pred = T.diffuse(model, st, IMAGE_SIZE, GEN["num_steps"], g, **diffuse_kw())
            T.pred_to_pil(pred).save(tdir / f"{idx:05d}.png")
            torch.save(pred.detach().cpu(), tdir / f"{idx:05d}.pt")
            torch.save(g.get_state(), tdir / f"{idx:05d}_gen.pt")
    return rec


def trace_item(args, model, tok, df, bench, tdir, idx, k, n_items, gate):
    """Trace one item up to its first thinking image; on OOM retry once with the GPU to itself."""
    row = df.iloc[idx]
    t0 = time.time()
    base = {"idx": idx, "bench": bench, "gold": str(row.get("answer", "")).strip().upper(),
            "gpu": torch.cuda.get_device_name(0)}  # provenance: never mix hardware within an item
    rec, err = None, None
    try:
        rec = trace_attempt(args, model, tok, row, tdir, idx, dict(base))
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"[trace {bench} idx={idx}] OOM, retrying with the GPU to itself", flush=True)
        try:
            rec = gate.exclusive(lambda: trace_attempt(args, model, tok, row, tdir, idx, dict(base)))
        except Exception as e:  # noqa: BLE001
            err = e
    except Exception as e:  # noqa: BLE001
        err = e
    torch.cuda.empty_cache()
    if rec is None:
        import traceback
        traceback.print_exception(err)
        print(f"[trace {bench} idx={idx}] FAILED {type(err).__name__}: {str(err)[:200]}", flush=True)
        (tdir / f"{idx:05d}.failed").write_text(f"{type(err).__name__}: {str(err)[:500]}")
        return
    rec["dt"] = time.time() - t0
    (tdir / f"{idx:05d}.json").write_text(json.dumps(rec, ensure_ascii=False))
    print(f"[trace {bench} {k + 1}/{n_items} idx={idx}] image={rec['has_image']} stop={rec['stop']} "
          f"{rec['dt']:.1f}s", flush=True)


def wait_traced(args, bench, tdir, poll=20):
    """Replay barrier: every subset item has a trace or a .failed marker and no trace lock is held, so
    all workers see the same item set (derangement / mean image depend on it)."""
    subset = select_indices(len(load_dataset(bench)), args.max_per_bench)
    while True:
        missing = [i for i in subset if not (tdir / f"{i:05d}.json").exists() and not (tdir / f"{i:05d}.failed").exists()]
        locks = list(tdir.glob("*.lock"))
        if not missing and not locks:
            return
        print(f"[replay {bench}] waiting for {len(missing)} traces ({len(locks)} in progress)", flush=True)
        time.sleep(poll)


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------
def load_traces(tdir):
    recs = {}
    for f in sorted(tdir.glob("[0-9]*.json")):
        r = json.loads(f.read_text())
        if r.get("has_image") and (tdir / f"{r['idx']:05d}.png").exists():
            recs[r["idx"]] = r
    return recs


def build_prefix(model, tok, tr, row, max_tokens):
    """prefill + teacher-forced text1 ids + <img> (cond and tu). Returns the state and the inputs."""
    st, imgs = prefill(model, tok, row, max_tokens)
    T.gen_text(model, tok, st, forced_ids=tr["text1_ids"])
    mismatch = st.pop("forced_mismatch") + int(st["next_token"].item() != model.img_start_token_id)
    T.feed_img_start(model, st)
    st["img_count"] = 1  # the intervened image uses one slot of the budget, whatever it is
    return st, imgs, mismatch


def apply_condition(model, st, cond, tr, tdir, gen_png, ctx):
    kind, param = parse_cond(cond)
    idx = tr["idx"]
    if kind in G.KINDS:  # oracle image (gt_images.py), fed as pixels like `gen`; False = not defined here
        img = G.gt_image(cond, tr["bench"], ctx["row"], idx, maze_img=ctx["last_input"])
        if img is None:
            return False
        T.feed_pixels(model, st, T.pil_to_pred(img, IMAGE_SIZE).to(model.device), IMAGE_SIZE)
    elif kind == "latent":
        T.feed_latent(model, st, torch.load(tdir / f"{idx:05d}.pt").to(model.device), IMAGE_SIZE)
    elif kind == "skip":
        T.feed_skip(model, st)
    elif kind in ("knockout", "knockout_keepend"):
        T.feed_knockout(model, st, T.pil_to_pred(gen_png, IMAGE_SIZE).to(model.device), IMAGE_SIZE,
                        keep_end=kind == "knockout_keepend")
    elif kind == "steps":
        g = torch.Generator(model.device).manual_seed(SEED)  # same initial noise as the traced image
        pred = T.diffuse(model, st, IMAGE_SIZE, param, g, **diffuse_kw())
        T.feed_pixels(model, st, T.uint8_to_pred(T.quantize_pred(pred)), IMAGE_SIZE)
    else:
        img = build_pixel_image(cond, idx, gen_png, tdir, ctx["traces"], ctx["msum"], ctx["other_of"],
                                ctx["last_input"], seed=idx, row=ctx.get("row"))
        T.feed_pixels(model, st, T.pil_to_pred(img, IMAGE_SIZE).to(model.device), IMAGE_SIZE)


def replay_item(model, tok, tr, row, tdir, conds, traces, msum, other_of, max_tokens):
    idx = tr["idx"]
    gen_png = Image.open(tdir / f"{idx:05d}.png").convert("RGB")
    with torch.inference_mode():
        base, imgs, mismatch = build_prefix(model, tok, tr, row, max_tokens)
        prefix_len = len(base["text"])
        ctx = {"traces": traces, "msum": msum, "other_of": other_of, "row": row,
               "last_input": T.resize_input_for_feed(imgs[-1], IMAGE_SIZE) if imgs else None}
        for cond in conds:
            t0 = time.time()
            st = T.snapshot(base)
            kv0 = st["cache_cond"].get_seq_length()
            if apply_condition(model, st, cond, tr, tdir, gen_png, ctx) is False:
                del st
                continue
            kv_image = st["cache_cond"].get_seq_length() - kv0
            g = T.restore_generator(tdir / f"{idx:05d}_gen.pt", model.device)
            reason = T.continue_generation(model, tok, st, IMAGE_SIZE, GEN["num_steps"], g, "pixel", **diffuse_kw())
            cont = st["text"][prefix_len:]
            sc = S.score(tr["bench"], cont, row)
            p = st["picker"]
            yield {"idx": idx, "cond": cond, "gold": tr["gold"], "pred": sc.key, "strict": sc.strict,
                   "relax": sc.relax, "kv_image": kv_image, "n_more_images": st["img_count"] - 1,
                   "stop": reason, "concluded": p.concluded_at is not None, "prefix_mismatch": mismatch,
                   "dt": time.time() - t0, "cont": cont[-2000:], "gpu": torch.cuda.get_device_name(0),
                   **({"drawn_path": G.maze_drawn_path(cond, row, idx)}
                      if cond in ("gt", "gt_wrong") and G.family(tr["bench"]) == "maze" else {})}
            del st
            torch.cuda.empty_cache()


def run_replay(args, model, tok):
    gate = GpuGate(args.out)
    for bench in args.benchmarks:
        df = load_dataset(bench)
        tdir = item_dir(args.out, bench)
        trace_bench(args, model, tok, bench, gate)  # items whose trace crashed earlier (e.g. OOM)
        wait_traced(args, bench, tdir)
        traces = load_traces(tdir)
        ids = sorted(traces)
        if len(ids) < 2:
            print(f"[replay {bench}] only {len(ids)} traced items with an image; skip", flush=True)
            continue
        other_of = derangement(ids)
        msum = mean_sum(tdir, ids) if any(c == "mean" or c.startswith("mix_a") for c in args.conds) else None
        out_file = Path(args.out) / bench / f"replay_worker{args.worker_id}.jsonl"
        bdir = Path(args.out) / bench
        done = load_done(bdir)
        mine = work_order(ids, args.worker_id, args.num_workers)
        for k, idx in enumerate(mine):
            if all((idx, c) in done for c in args.conds):
                continue
            lock = bdir / f"replay_{idx:05d}.lock"
            if not claim(lock):
                continue
            done = load_done(bdir)  # refresh: another worker may have finished this item meanwhile
            todo = [c for c in args.conds if (idx, c) not in done]
            if not todo:
                release(lock)
                continue
            def run(conds):
                for rec in replay_item(model, tok, traces[idx], df.iloc[idx], tdir, conds, traces, msum, other_of,
                                       args.max_think_tokens):
                    with open(out_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[replay {bench} {k + 1}/{len(mine)} idx={idx} {rec['cond']}] pred={rec['pred']!r} "
                          f"relax={rec['relax']} kv_image={rec['kv_image']} more={rec['n_more_images']} "
                          f"mismatch={rec['prefix_mismatch']} {rec['dt']:.1f}s", flush=True)

            try:
                with gate.item():
                    try:
                        run(todo)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        print(f"[replay {bench} idx={idx}] OOM, retrying with the GPU to itself", flush=True)
                        left = load_done(bdir)
                        gate.exclusive(lambda: run([c for c in todo if (idx, c) not in left]))
            except Exception as e:  # noqa: BLE001  no row -> retried on resume
                import traceback
                traceback.print_exc()
                print(f"[replay {bench} idx={idx}] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            finally:
                release(lock)
            torch.cuda.empty_cache()


def load_model(path):
    import sensenova_u1  # noqa: F401  (registers the model classes)
    from sensenova_u1.utils import load_model_and_tokenizer
    model, tok = load_model_and_tokenizer(path, dtype=torch.bfloat16, device="cuda:0")
    model.eval()
    model.img_start_token_id = tok.convert_tokens_to_ids(T.IMG_START_TOKEN)
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["trace", "replay"], required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="e.g. results/demystify/sn_u1sft")
    ap.add_argument("--conds", nargs="+", default=list(DEFAULT_CONDS))
    ap.add_argument("--max-per-bench", type=int, default=300, help="fixed random subset (seed 0); <=0 = all")
    ap.add_argument("--max-think-tokens", type=int, default=4096)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--retry-failed", action="store_true",
                    help="trace: redo items with a .failed marker (run with 1 process per GPU so they fit)")
    args = ap.parse_args()
    for c in args.conds:
        parse_cond(c)
    print(f"Config: {vars(args)} multi_image={MULTI_IMAGE} gen={GEN} max_images={MAX_IMAGES}", flush=True)
    assert MULTI_IMAGE, "set LUMM_MULTI_IMAGE=1 (multi-image benchmarks must see all their images)"
    model, tok = load_model(args.model_path)
    (run_trace if args.stage == "trace" else run_replay)(args, model, tok)


if __name__ == "__main__":
    main()
