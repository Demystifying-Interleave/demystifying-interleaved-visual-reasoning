"""Recover red-box coordinates from ThinkMorph reasoning images (B1 v5 data prep).

The think-image is the problem image at the same size with a red box drawn on it
(verified 2026-11-28 by image diff on visual_search/chart_refocus). This script
diffs each (problem_image, reasoning_image) pair, keeps red-ish changed pixels,
labels connected components and emits the bounding box of the largest one (plus a
second box when its component is comparably large).

Output row: {uid, wh: [W,H] (reasoning frame), boxes: [[x1,y1,x2,y2],...],
             red_px, areas, flag} ; flag != "" marks low-confidence rows.

Usage:
  python3 scripts/data/recover_boxes_thinkmorph.py \
      --dataset-dir data/thinkmorph_raw/visual_search --out boxes_visual_search.jsonl \
      [--workers 16] [--limit 50]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage

DIFF_THR = 30          # per-pixel abs RGB sum difference to count as changed
SECOND_BOX_RATIO = 0.25  # keep a 2nd component if area >= ratio * largest
NOISE_FLOOR = 16       # drop components smaller than this many pixels
RED_FILTER = True      # visual_search draws pure-red strokes; chart_refocus uses
                       # translucent highlight fills too, so it runs with --no-red-filter


def recover_one(args):
    ds_dir, row = args
    uid = row["uid"]
    try:
        p = Image.open(os.path.join(ds_dir, row["problem_image"])).convert("RGB")
        r = Image.open(os.path.join(ds_dir, row["reasoning_image"])).convert("RGB")
        if p.size != r.size:
            p = p.resize(r.size, Image.LANCZOS)
        pa = np.asarray(p, dtype=np.int16)
        ra = np.asarray(r, dtype=np.int16)
        diff = np.abs(ra - pa).sum(axis=2)
        mask = diff > DIFF_THR
        if RED_FILTER:
            mask &= (ra[..., 0] > 140) & (ra[..., 1] < 110) & (ra[..., 2] < 110)
        red_px = int(mask.sum())
        out = {"uid": uid, "wh": list(r.size), "boxes": [], "red_px": red_px,
               "areas": [], "flag": ""}
        if red_px < 20:
            out["flag"] = "no_red_diff"
            return out
        lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        if n == 0:
            out["flag"] = "no_component"
            return out
        areas = ndimage.sum_labels(np.ones_like(lab), lab, index=range(1, n + 1))
        order = [k for k in np.argsort(areas)[::-1] if areas[k] >= NOISE_FLOOR]
        W, H = r.size
        if not order:
            out["flag"] = "no_component"
            return out
        for k in order[:2]:
            if areas[k] < SECOND_BOX_RATIO * areas[order[0]]:
                break
            ys, xs = np.where(lab == (k + 1))
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            out["boxes"].append([x1, y1, x2, y2])
            out["areas"].append(int(areas[k]))
        if not out["boxes"]:
            out["flag"] = "degenerate"
        else:
            bw = out["boxes"][0][2] - out["boxes"][0][0]
            bh = out["boxes"][0][3] - out["boxes"][0][1]
            if bw * bh > 0.95 * W * H:
                out["flag"] = "covers_image"
        return out
    except Exception as e:  # noqa: BLE001 - record and continue
        return {"uid": uid, "wh": None, "boxes": [], "red_px": 0, "areas": [],
                "flag": f"error:{type(e).__name__}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-red-filter", action="store_true",
                    help="use the raw diff mask (for translucent highlight styles)")
    a = ap.parse_args()
    if a.no_red_filter:
        global RED_FILTER
        RED_FILTER = False

    rows = [json.loads(l) for l in open(os.path.join(a.dataset_dir, "annotations.jsonl"))]
    if a.limit:
        rows = rows[: a.limit]
    with Pool(a.workers) as pool, open(a.out, "w") as f:
        n_ok = n_flag = 0
        for i, out in enumerate(pool.imap(recover_one, [(a.dataset_dir, r) for r in rows],
                                          chunksize=32)):
            f.write(json.dumps(out) + "\n")
            if out["flag"]:
                n_flag += 1
            else:
                n_ok += 1
            if (i + 1) % 1000 == 0:
                print(f"{i+1}/{len(rows)} ok={n_ok} flagged={n_flag}", flush=True)
    print(f"DONE {len(rows)} rows: ok={n_ok} ({n_ok/len(rows)*100:.1f}%) flagged={n_flag}")
    from collections import Counter
    flags = Counter(json.loads(l)["flag"] for l in open(a.out) if json.loads(l)["flag"])
    print("flags:", dict(flags))


if __name__ == "__main__":
    main()
