"""Issue #5 D2: does a red box survive the image codec the model draws through?

ThinkMorph's Visual_Search training pairs are (problem image, same image with a red box). Each image is put through
the model's own preprocessing and an encode -> decode round trip of its image codec:
  vilau  VILA-U's RQ-VAE (SigLIP encoder + residual quantiser, 256 x 256, 16 x 16 codes); runs in envs/vilau
  wan    Show-o2's Wan2.1 VAE at 432 x 432 (continuous latents, 54 x 54); runs in envs/showo2
On the preprocessed frames (reference) and on the round-tripped frames, the red-box detector of
scripts/data/recover_boxes_thinkmorph.py (diff to the problem image, red filter, largest component) gives a box.
Per row: was a box found on the reference / on the reconstruction, IoU between the two, red pixels kept, and the
PSNR of the reconstructed problem image overall and inside the box (how much of the boxed detail the codec keeps).
    python scripts/issue5/d2_codec_ceiling.py vilau|wan OUT_DIR [--n 300] [--model PATH]
-> OUT_DIR/d2_<codec>.jsonl, a summary printed and in d2_<codec>_summary.json, 8 example triplets as PNG.
"""
import argparse
import io
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy import ndimage

LUMM_ROOT = os.environ.get("LUMM_ROOT", str(Path(__file__).resolve().parents[3]))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
import recover_boxes_thinkmorph as RB  # noqa: E402  (same thresholds as the B1 box recovery)

DATA = f"{LUMM_ROOT}/data/thinkmorph_hf/Visual_Search"


def rows(n, seed=0):
    out = []
    for f in sorted(Path(DATA).glob("*.parquet")):
        t = pq.read_table(f, columns=["pid", "problem_image_0", "reasoning_image_0"]).to_pylist()
        out += [r for r in t if r["problem_image_0"] and r["reasoning_image_0"]]
    random.Random(seed).shuffle(out)
    return out[:n]


def box(pa, ra):
    """recover_boxes_thinkmorph.recover_one on two HxWx3 uint8 frames: (largest red box or None, red pixels)."""
    pa, ra = pa.astype(np.int16), ra.astype(np.int16)
    mask = (np.abs(ra - pa).sum(axis=2) > RB.DIFF_THR) & (ra[..., 0] > 140) & (ra[..., 1] < 110) & (ra[..., 2] < 110)
    red = int(mask.sum())
    if red < 20:
        return None, red
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return None, red
    areas = ndimage.sum_labels(np.ones_like(lab), lab, index=range(1, n + 1))
    k = int(np.argmax(areas))
    if areas[k] < RB.NOISE_FLOOR:
        return None, red
    ys, xs = np.where(lab == k + 1)
    b = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return (b if b[2] - b[0] >= 4 and b[3] - b[1] >= 4 else None), red


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    area = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)  # noqa: E731
    return inter / (area(a) + area(b) - inter)


def psnr(x, y):
    mse = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)
    return float(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))


def to_u8(t):  # (3,H,W) in [-1, 1] -> HxWx3 uint8
    return t.float().add(1).mul(127.5).clamp(0, 255).round().permute(1, 2, 0).cpu().numpy().astype(np.uint8)


class VilaU:
    res = 256

    def __init__(self, path):
        sys.path.insert(0, f"{LUMM_ROOT}/third_party/vila-u")
        import vila_u
        from vila_u.mm_utils import process_images
        self.m = vila_u.load(path)
        self.pi = process_images
        self.rq = self.m.vision_tower.vision_tower.rqvaesiglip

    @torch.no_grad()
    def __call__(self, pil):
        x = self.pi([pil], self.m.vision_tower.image_processor, self.m.config)[0]   # normalised (mean = std = .5)
        _, zq = self.rq.encode_image(x[None].to(self.m.dtype).cuda())
        return to_u8(x), to_u8(self.rq.decode(zq.to(self.m.dtype))[0])


class Wan:
    res = 432

    def __init__(self, path):
        sys.path.insert(0, f"{LUMM_ROOT}/third_party/Show-o/show-o2")
        from models import WanVAE
        from datasets.utils import image_transform
        self.vae = WanVAE(vae_pth=path, dtype=torch.bfloat16, device=torch.device("cuda"))
        self.tf = image_transform

    @torch.no_grad()
    def __call__(self, pil):
        x = self.tf(pil, resolution=self.res)                                   # [-1, 1], as eval_showo2_fast
        z = self.vae.sample(x[None, :, None].to("cuda", torch.bfloat16))
        return to_u8(x), to_u8(self.vae.batch_decode(z)[0, :, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("codec", choices=("vilau", "wan"))
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    out = Path(a.out); (out / f"examples_{a.codec}").mkdir(parents=True, exist_ok=True)
    codec = (VilaU(a.model or f"{LUMM_ROOT}/models/vila-u-7b-256") if a.codec == "vilau"
             else Wan(a.model or f"{LUMM_ROOT}/models/wan2.1_vae/Wan2.1_VAE.pth"))
    recs = []
    with open(out / f"d2_{a.codec}.jsonl", "w") as f:
        for i, r in enumerate(rows(a.n)):
            p = Image.open(io.BytesIO(r["problem_image_0"]["bytes"])).convert("RGB")
            q = Image.open(io.BytesIO(r["reasoning_image_0"]["bytes"])).convert("RGB")
            if p.size != q.size:
                p = p.resize(q.size, Image.LANCZOS)
            ref_p, rec_p = codec(p)
            ref_q, rec_q = codec(q)
            gt, red_ref = box(ref_p, ref_q)
            det, red_rec = box(rec_p, rec_q)
            rec = {"pid": r["pid"], "orig_wh": list(q.size), "gt": gt, "det": det, "red_ref": red_ref,
                   "red_rec": red_rec, "iou": iou(gt, det) if gt and det else 0.0,
                   "psnr_full": psnr(ref_p, rec_p)}
            if gt:
                x1, y1, x2, y2 = gt
                rec["box_wh"] = [x2 - x1 + 1, y2 - y1 + 1]
                rec["psnr_box"] = psnr(ref_p[y1:y2 + 1, x1:x2 + 1], rec_p[y1:y2 + 1, x1:x2 + 1])
            recs.append(rec)
            f.write(json.dumps(rec) + "\n")
            if i < 8:
                Image.fromarray(np.concatenate([ref_q, rec_q, rec_p], axis=1)).save(
                    out / f"examples_{a.codec}" / f"{i:02d}_{r['pid']}.png")
            if (i + 1) % 50 == 0:
                print(f"{i + 1} rows", flush=True)
    g = [x for x in recs if x["gt"]]
    s = {"codec": a.codec, "res": codec.res, "n": len(recs), "box_on_reference": len(g),
         "box_found_after_roundtrip_%": 100 * np.mean([bool(x["det"]) for x in g]),
         "iou>=0.5_%": 100 * np.mean([x["iou"] >= 0.5 for x in g]),
         "median_iou": float(np.median([x["iou"] for x in g])),
         "red_px_kept_median_%": float(np.median([100 * x["red_rec"] / max(x["red_ref"], 1) for x in g])),
         "median_box_wh": [float(np.median([x["box_wh"][k] for x in g])) for k in (0, 1)],
         "psnr_full_mean": float(np.mean([x["psnr_full"] for x in recs])),
         "psnr_box_mean": float(np.mean([x["psnr_box"] for x in g]))}
    json.dump(s, open(out / f"d2_{a.codec}_summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
