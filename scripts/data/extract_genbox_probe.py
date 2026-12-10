"""Probe: can we extract a usable red box from Show-o2 v4's GENERATED thinking images?

Feasibility check for the genbox-crop idea (2026-11-30): the model generates its usual
ThinkMorph-style thinking image (input + red box); we detect the red box in the
generated pixels, invert the pad_to_square transform back to the original image frame,
and score IoU against the VStar GT boxes.  Unlike recover_boxes_thinkmorph.py there is
no clean diff reference (generation is not pixel-faithful), so detection is a pure
red-stroke filter + connected components on the generated image alone.

Usage (on the box that holds the saved images):
  python scripts/data/extract_genbox_probe.py \
      --imgs-dir results/genbox_smoke_imgs --box-file scripts/data/vstar_boxes.json
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from PIL import Image

try:
    from scipy import ndimage

    def _label(mask):
        return ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
except ImportError:  # tiny fallback: 4-connectivity two-pass via flood fill
    def _label(mask):
        lab = np.zeros(mask.shape, dtype=int)
        cur = 0
        for sy, sx in zip(*np.where(mask)):
            if lab[sy, sx]:
                continue
            cur += 1
            stack = [(sy, sx)]
            lab[sy, sx] = cur
            while stack:
                y, x = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1]
                            and mask[ny, nx] and not lab[ny, nx]):
                        lab[ny, nx] = cur
                        stack.append((ny, nx))
        return lab, cur

NOISE_FLOOR = 12  # px; generated strokes can be thinner/fuzzier than GT renders


def red_mask(arr, loose=False):
    r, g, b = arr[..., 0].astype(int), arr[..., 1].astype(int), arr[..., 2].astype(int)
    if loose:  # generation drifts colors; redder-than-surroundings criterion
        return (r > 120) & (r - g > 40) & (r - b > 40)
    return (r > 140) & (g < 110) & (b < 110)


def largest_box(mask):
    lab, n = _label(mask)
    if n == 0:
        return None, 0
    areas = [(lab == k).sum() for k in range(1, n + 1)]
    k = int(np.argmax(areas))
    if areas[k] < NOISE_FLOOR:
        return None, 0
    ys, xs = np.where(lab == k + 1)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], int(areas[k])


def unpad(box, W, H, res):
    """padded-square (res x res, centered) pixel coords -> original image coords."""
    scale = res / max(W, H)
    offx = (res - int(W * scale)) // 2
    offy = (res - int(H * scale)) // 2
    x1 = (box[0] - offx) / scale
    y1 = (box[1] - offy) / scale
    x2 = (box[2] - offx) / scale
    y2 = (box[3] - offy) / scale
    return [max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2)]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ar_a = (a[2] - a[0]) * (a[3] - a[1])
    ar_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (ar_a + ar_b - inter) if inter else 0.0


def gt_union(entry):
    rects = [[x, y, x + w, y + h] for x, y, w, h in entry["bbox_xywh"]]
    xs1, ys1, xs2, ys2 = zip(*rects)
    return [min(xs1), min(ys1), max(xs2), max(ys2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs-dir", required=True)
    ap.add_argument("--box-file", required=True)
    a = ap.parse_args()
    boxes = {int(k): v for k, v in json.load(open(a.box_file)).items()}

    rows = []
    for f in sorted(glob.glob(os.path.join(a.imgs_dir, "*_think.png"))):
        m = re.search(r"_(\d+)_think\.png$", f)
        idx = int(m.group(1))
        if idx not in boxes:
            continue
        arr = np.asarray(Image.open(f).convert("RGB"))
        res = arr.shape[0]
        W, H = boxes[idx]["img_wh"]
        gt = gt_union(boxes[idx])
        row = {"idx": idx, "res": res}
        for name, loose in (("strict", False), ("loose", True)):
            box, area = largest_box(red_mask(arr, loose))
            if box is None:
                row[name] = {"found": False}
                continue
            ob = unpad(box, W, H, res)
            cx, cy = (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2
            row[name] = {"found": True, "red_px": area, "box_orig": [round(v, 1) for v in ob],
                         "iou": round(iou(ob, gt), 3),
                         "center_in_gt": bool(gt[0] <= cx <= gt[2] and gt[1] <= cy <= gt[3])}
        row["gt"] = [round(v, 1) for v in gt]
        rows.append(row)
        print(json.dumps(row))

    for name in ("strict", "loose"):
        got = [r[name] for r in rows if r[name]["found"]]
        ious = [g["iou"] for g in got]
        print(f"\n[{name}] found {len(got)}/{len(rows)}"
              + (f"  IoU mean={np.mean(ious):.3f} med={np.median(ious):.3f}"
                 f"  IoU>0.1: {sum(i > 0.1 for i in ious)}/{len(rows)}"
                 f"  IoU>0.3: {sum(i > 0.3 for i in ious)}/{len(rows)}"
                 f"  center-hit: {sum(g['center_in_gt'] for g in got)}/{len(rows)}"
                 if got else ""))


if __name__ == "__main__":
    main()
