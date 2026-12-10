"""Pick the packed-token budget for a training variant so that one optimizer step holds as many samples as
the reference (ThinkMorph interleaved at 32768 tokens/GPU), i.e. same samples per step, same epochs over the
data in the same number of steps, same LR schedule per sample.

Exact per-sample sequence plans come from ThinkMorph's own dataset class on the real parquet rows
(tokenizer + ImageTransforms of the training yaml); PackedDataset's packing loop (expected / max tokens,
overflow buffer, prefer_buffer_before, mandatory first sample) is re-run on them with the cond-dropout draws
of pack_sequence (vae 0.3 on enable_cfg images, vit 0, text 0, as train_tm_ablation.sh).

    python scripts/train/tm_pack_budget.py --root $LUMM_DATA/thinkmorph_train_full --ref interleaved --var noimg
Writes <root>/pack_budget.json (pack_budget_<var>.json for other variants) (per-sample token table cached in <root>/<variant>/tokens.npz).
"""
import argparse
import io
import json
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

TM = os.path.join(os.environ["LUMM_ROOT"], "third_party", "ThinkMorph_train")
sys.path.insert(0, TM)
from data.data_utils import add_special_tokens, pil_img2rgb  # noqa: E402
from data.interleave_datasets import UnifiedEditIterableDataset  # noqa: E402
from data.transforms import ImageTransform  # noqa: E402
from modeling.qwen2 import Qwen2Tokenizer  # noqa: E402

FAMS = ("chart", "jigsaw", "nav", "search")
VAE_DROP, VIT_DROP, TEXT_DROP = 0.3, 0.0, 0.0
_DS = None
N_VERIFY = 3  # rows per parquet file also run through the real parse_row + transforms, asserted equal


def _init():
    global _DS
    import torch
    torch.set_num_threads(1)
    tok, _, _ = add_special_tokens(Qwen2Tokenizer.from_pretrained(os.path.join(os.environ["LUMM_MODELS"], "BAGEL-7B-MoT")))
    _DS = UnifiedEditIterableDataset.__new__(UnifiedEditIterableDataset)
    _DS.tokenizer = tok
    _DS.transform = ImageTransform(1024, 512, 16)
    _DS.vit_transform = ImageTransform(518, 224, 14)


def _resized(rt, w, h):
    """MaxLongEdgeMinShortEdgeResize.forward's size arithmetic (img_num=1), without touching pixels."""
    scale = min(rt.max_size / max(w, h), 1.0)
    scale = max(scale, rt.min_size / min(w, h))
    nw, nh = rt._apply_scale(w, h, scale)
    if nw * nh > rt.max_pixels:
        nw, nh = rt._apply_scale(nw, nh, rt.max_pixels / (nw * nh))
    if max(nw, nh) > rt.max_size:
        nw, nh = rt._apply_scale(nw, nh, rt.max_size / max(nw, nh))
    return nw, nh


def _img_tokens(png, tf):
    w, h = Image.open(io.BytesIO(png)).size  # header only
    nw, nh = _resized(tf.resize_transform, w, h)
    return nw * nh // tf.stride ** 2


def _fast_plan(row):
    """Mirror of UnifiedEditIterableDataset.parse_row: problem image (vae+vit, cfg), instruction (no loss),
    then per output segment the text (loss) followed by the next image if any (vae with loss, vae cfg, vit cfg)."""
    imgs, outs = row["image_list"], row["output_text_list"]
    vae = lambda b: _img_tokens(b, _DS.transform)  # noqa: E731
    vit = lambda b: _img_tokens(b, _DS.vit_transform)  # noqa: E731
    items = [("vae", 1, vae(imgs[0]) + 2), ("vit", 1, vit(imgs[0]) + 2),
             ("tex", 1, len(_DS.tokenizer.encode(row["instruction_list"][0])) + 2)]
    for i, t in enumerate(outs):
        items.append(("tex", 1, len(_DS.tokenizer.encode(t)) + 2))
        if i + 1 < len(imgs):
            items += [("vae", 0, vae(imgs[i + 1]) + 2), ("vae", 1, vae(imgs[i + 1]) + 2), ("vit", 1, vit(imgs[i + 1]) + 2)]
    return items


def _slow_plan(row):
    d = _DS.parse_row(row)
    imgs, texts, items = iter(d["image_tensor_list"]), iter(d["text_ids_list"]), []
    for p in d["sequence_plan"]:
        if p["type"] == "text":
            n = len(next(texts))
        else:
            t = next(imgs)
            n = t.shape[1] * t.shape[2] // (16 if p["type"] == "vae_image" else 14) ** 2
        items.append((p["type"][:3], p["enable_cfg"], n + 2))
    return items


def _plan(path):
    """-> list over rows of [(kind, enable_cfg, tokens incl. the 2 delimiters)], kind in tex/vae/vit."""
    rows = pq.read_table(path).to_pylist()
    out = [_fast_plan(r) for r in rows]
    for r, fast in zip(rows[:N_VERIFY], out[:N_VERIFY]):
        slow = _slow_plan(r)
        assert [tuple(x) for x in slow] == [tuple(x) for x in fast], (path, slow, fast)
    return out


def sample_table(root, variant, procs):
    cache = Path(root) / variant / "tokens.json"
    if cache.exists():
        return json.loads(cache.read_text())
    files = []
    for fam in FAMS:
        d = Path(root) / variant / fam
        files += [(fam, str(p)) for p in sorted(d.glob("chunk_*.parquet"), key=lambda p: int(p.stem.split("_")[1]))]
    with Pool(procs, initializer=_init) as pool:
        plans = []
        for k, p in enumerate(pool.imap(_plan, [f for _, f in files], chunksize=1)):
            plans.append(p)
            if k % 25 == 0:
                print(f"{variant}: {k + 1}/{len(files)} files", flush=True)
    table = {fam: [] for fam in FAMS}
    for (fam, _), rows in zip(files, plans):
        table[fam] += rows
    cache.write_text(json.dumps(table))
    return table


def readonly_items(items):
    """T3 (ReadOnlyReasoningEditIterableDataset): the reasoning image is a condition only -- the noisy VAE copy
    with the generation loss (the enable_cfg=0 vae entry of _fast_plan) is not in the sequence."""
    return [x for x in items if not (x[0] == "vae" and x[1] == 0)]


def text_table(root):
    """T2 (vlm_sft JSONL, SftJSONLIterableDataset): problem image through the ViT transform of tm_text.yaml
    (980/378/14, max_pixels 2,007,040), the human turn without the <image> placeholder (no loss) and the gpt
    turn (loss); +2 delimiters each. ViT condition dropout is 0, so the image entry is never dropped."""
    from data.transforms import ImageTransform as IT
    tf = IT(980, 378, 14, max_pixels=2_007_040)
    tok = _DS.tokenizer
    table = {}
    for fam in FAMS:
        d = Path(root) / "text" / fam
        rows = []
        for line in open(d / "train.jsonl"):
            r = json.loads(line)
            w, h = Image.open(d / "images" / r["image"]).size
            nw, nh = _resized(tf.resize_transform, w, h)
            hum = r["conversations"][0]["value"].replace("<image>", "").strip()
            rows.append([("vit", 1, nw * nh // 14 ** 2 + 2), ("tex", 1, len(tok.encode(hum)) + 2),
                         ("tex", 1, len(tok.encode(r["conversations"][1]["value"])) + 2)])
        table[fam] = rows
    return table


def derived_table(root, variant, procs):
    if variant == "readonly":
        return {f: [readonly_items(s) for s in rows] for f, rows in sample_table(root, "interleaved", procs).items()}
    if variant == "text":
        cache = Path(root) / "text" / "tokens.json"
        if not cache.exists():
            _init()
            cache.write_text(json.dumps(text_table(root)))
        return json.loads(cache.read_text())
    return sample_table(root, variant, procs)


def realised(items, rng):
    """Tokens actually packed for one sample (pack_sequence drops cfg-enabled conditions at random)."""
    n = 0
    for kind, cfg, k in items:
        p = {"vae": VAE_DROP, "vit": VIT_DROP, "tex": TEXT_DROP}[kind]
        if cfg and p > 0 and rng.random() < p:
            continue
        n += k
    return n


def simulate(streams, budget, prefer, max_per_sample=16384, max_buffer=50, seed=0):
    """PackedDataset.__iter__ on each worker stream; returns samples per yielded pack and pack lengths."""
    rng = random.Random(seed)
    counts, lens = [], []
    for stream in streams:
        it = iter(stream)
        buf, curr, k = [], 0, 0
        try:
            while True:
                if curr == 0:  # mandatory first sample of the (single) group
                    while True:
                        s = next(it)
                        if sum(x[2] for x in s) < max_per_sample:
                            curr += realised(s, rng); k += 1
                            break
                if curr < prefer and buf:
                    s, from_buf = buf.pop(0), True
                else:
                    s, from_buf = next(it), False
                n = sum(x[2] for x in s)
                if n > max_per_sample:
                    continue
                if curr + n > budget:
                    if len(buf) < max_buffer and not from_buf:
                        buf.append(s)
                    else:
                        counts.append(k); lens.append(curr); curr, k = 0, 0
                    continue
                curr += realised(s, rng); k += 1
                if curr >= budget:
                    counts.append(k); lens.append(curr); curr, k = 0, 0
        except StopIteration:
            pass
    return np.array(counts), np.array(lens)


def streams_for(tables, order, n_streams, reps):
    """Same global shuffled order for every variant (rows are aligned 1:1 across variants)."""
    flat = [s for fam in FAMS for s in tables[fam]]
    per = len(order) // n_streams
    return [[flat[i] for i in order[w * per:(w + 1) * per]] * reps for w in range(n_streams)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ref", default="interleaved")
    ap.add_argument("--var", default="noimg")
    ap.add_argument("--ref-tokens", type=int, default=32768)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--streams", type=int, default=64, help="16 ranks x 4 dataloader workers")
    ap.add_argument("--reps", type=int, default=3, help="passes over each worker's rows")
    args = ap.parse_args()

    tabs = {v: derived_table(args.root, v, args.procs) for v in (args.ref, args.var)}
    for fam in FAMS:
        assert len(tabs[args.ref][fam]) == len(tabs[args.var][fam]), fam
    n = sum(len(tabs[args.ref][f]) for f in FAMS)
    order = list(range(n))
    random.Random(42).shuffle(order)

    def mean_len(v):
        return {f: float(np.mean([sum(x[2] for x in s) for s in tabs[v][f]])) for f in FAMS}

    ref_c, ref_l = simulate(streams_for(tabs[args.ref], order, args.streams, args.reps), args.ref_tokens, args.ref_tokens // 2)
    target = ref_c.mean()
    var_streams = streams_for(tabs[args.var], order, args.streams, args.reps)
    tried = {}

    def at(b):  # samples per pack grow monotonically with the budget -> bisection on a 128-token grid
        if b not in tried:
            c, l = simulate(var_streams, b, b // 2)
            tried[b] = (b, c.mean(), c.std(), l.mean())
            print(f"budget {b}: {c.mean():.3f} samples/pack (target {target:.3f})", flush=True)
        return tried[b]
    lo, hi = 32, args.ref_tokens // 128  # in units of 128 tokens
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if at(mid * 128)[1] < target:
            lo = mid
        else:
            hi = mid
    best = min((at(lo * 128), at(hi * 128)), key=lambda r: abs(r[1] - target))
    res = {
        "n_samples": n,
        "mean_tokens_per_sample": {args.ref: mean_len(args.ref), args.var: mean_len(args.var)},
        "ref": {"tokens": args.ref_tokens, "samples_per_gpu_step": float(target), "std": float(ref_c.std()),
                "mean_pack_len": float(ref_l.mean())},
        "var": {"tokens": best[0], "samples_per_gpu_step": float(best[1]), "std": float(best[2]), "mean_pack_len": float(best[3])},
        "epochs_in_8000_steps_x16gpu": {args.ref: float(target * 16 * 8000 / n), args.var: float(best[1] * 16 * 8000 / n)},
    }
    print(json.dumps(res, indent=1))
    name = "pack_budget.json" if args.var == "noimg" else f"pack_budget_{args.var}.json"  # keep T6's file
    (Path(args.root) / name).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
