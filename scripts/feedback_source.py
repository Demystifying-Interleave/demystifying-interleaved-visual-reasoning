"""Oracle / synthetic thinking-image feedback for the B0 crop-feedback intervention
(plan: claude memory project-bc-crop-tile-plan; double-checked specs 2026-11-28).

The eval drivers normally feed the model's own generated thinking image back into the
understanding path.  With --feedback-source, that image is replaced at the moment of
feedback (the text trajectory is untouched, and generation itself is skipped):

    gen        the model's generated image, but with per-row seeding (paired baseline)
    annot      the REAL input image with the ground-truth box(es) drawn in red --
               exactly the ThinkMorph training distribution (input + red box), so this
               isolates "faithful feedback + correct localization" with zero format shift
    crop       a square crop of the REAL input around the ground-truth box(es), resized
               by the model's own preprocessing -- adds true resolution on top of annot
    randannot  annot with a same-size box at a random (IoU<0.1) location: controls for
               "a red box on a real image" without correct localization
    randcrop   crop at that random location: controls for "real pixels" without location

Boxes come from a JSON file keyed by the dataset row index (currently
scripts/data/vstar_boxes.json: 191/191 VStarBench GT boxes from craigwu/vstar_bench,
bbox_xywh in ORIGINAL image pixel coords, verified in-bounds; the TSV images are the
full-resolution originals, so crops carry real detail).

Also hosts the B1 (predicted-box) geometry: <box>[x1,y1,x2,y2]</box> text parsing and
the normalized-coordinate transforms.  VILA-U trains with image_aspect_ratio=resize
(squash), so normalized original-frame coords are frame-invariant; Show-o2 v3/v4 train
with pad_to_square (centered, black fill, scale=res/max(W,H)), so its coords live in
the padded frame and must be inverted before cropping.
"""
import json
import math
import random
import re

# Per-row seeds: round 1 (think text) and the post-feedback answer round.  Seeding makes
# the round-1 trajectory identical across feedback conditions for the same row, so the
# conditions differ ONLY in the fed-back image and McNemar on row pairs is exact.
# The answer round is re-seeded because the `gen` arm consumes extra RNG draws
# (image sampling) that the substitute arms skip.
SEED_ROUND1 = 1_000_003
SEED_ROUND2 = 2_000_003

SOURCES = ("gen", "annot", "crop", "randannot", "randcrop")
_NEED_BOXES = ("annot", "crop", "randannot", "randcrop")

CROP_FACTOR = 3.0      # crop side = CROP_FACTOR * long side of the (union) box
CROP_MIN_SIDE = 64     # px in the original image


def needs_boxes(source):
    return source in _NEED_BOXES


def load_boxes(path):
    """{int row idx: {"bbox_xywh": [[x,y,w,h],...], "img_wh": [W,H], ...}}"""
    raw = json.load(open(path))
    return {int(k): v for k, v in raw.items()}


# ---------------------------------------------------------------- rectangles
def _rects(entry):
    """bbox_xywh -> [(x1,y1,x2,y2), ...]"""
    return [(x, y, x + w, y + h) for x, y, w, h in entry["bbox_xywh"]]


def union_rect(rects):
    return (min(r[0] for r in rects), min(r[1] for r in rects),
            max(r[2] for r in rects), max(r[3] for r in rects))


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / float(area(a) + area(b) - inter)


def expand_square(rect, W, H, factor=CROP_FACTOR, min_side=CROP_MIN_SIDE):
    """Square window of side factor*max(rect sides), centered on rect, shifted (not
    shrunk) to stay inside the image; capped at min(W, H)."""
    x1, y1, x2, y2 = rect
    side = max(min_side, factor * max(x2 - x1, y2 - y1))
    side = int(round(min(side, min(W, H))))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    ox = int(round(cx - side / 2.0))
    oy = int(round(cy - side / 2.0))
    ox = max(0, min(ox, W - side))
    oy = max(0, min(oy, H - side))
    return (ox, oy, ox + side, oy + side)


def rand_rect_like(rects, W, H, idx, max_iou=0.1, tries=200):
    """A rect the size of union(rects) placed uniformly at random (seeded by the row
    idx) with IoU < max_iou against every GT rect; falls back to the least-overlapping
    candidate when the GT covers too much of the image for the threshold."""
    u = union_rect(rects)
    uw, uh = min(u[2] - u[0], W), min(u[3] - u[1], H)
    rng = random.Random(0xB0 ^ idx)
    best, best_score = None, float("inf")
    for _ in range(tries):
        x = rng.randint(0, W - uw) if W > uw else 0
        y = rng.randint(0, H - uh) if H > uh else 0
        cand = (x, y, x + uw, y + uh)
        score = max(iou(cand, r) for r in rects)
        if score < best_score:
            best, best_score = cand, score
        if score < max_iou:
            return cand
    return best


# ------------------------------------------------------------------ drawing
def stroke_width(W, H, res):
    """Red-box stroke that survives the model-side downscale: ~2.5px after resizing the
    long side to `res` (ThinkMorph training boxes are ~3px at 500px, ~1.5px post-resize;
    a fixed 3px stroke on a 2250px VStar original would all but vanish at 256px)."""
    return max(3, math.ceil(2.5 * max(W, H) / res))


def draw_boxes(img, rects, res):
    from PIL import ImageDraw
    out = img.copy()
    d = ImageDraw.Draw(out)
    w = stroke_width(*img.size, res)
    for r in rects:
        d.rectangle([r[0], r[1], r[2] - 1, r[3] - 1], outline=(255, 0, 0), width=w)
    return out


# -------------------------------------------------------------- entry point
def make_feedback(input_pil, entry, idx, source, res):
    """The substitute thinking image for one row. `input_pil` must be the ORIGINAL
    full-resolution image (eval_common.decode_image does not downscale); `res` is the
    model's input resolution (VILA-U 256, Show-o2 432), used only for stroke scaling."""
    if source not in _NEED_BOXES:
        raise ValueError(f"make_feedback called for source={source!r}")
    W, H = input_pil.size
    rects = _rects(entry)
    if source in ("randannot", "randcrop"):
        rects = [rand_rect_like(rects, W, H, idx)]
    if source in ("annot", "randannot"):
        return draw_boxes(input_pil, rects, res)
    return input_pil.crop(expand_square(union_rect(rects), W, H))


# ----------------------------------------------- B1: predicted-box geometry
_BOX_RE = re.compile(r"<box>\s*\[?\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,"
                     r"\s*(\d{1,4})\s*\]?\s*</box>")


def parse_pred_box(text):
    """Last <box>[x1,y1,x2,y2]</box> in `text`, coords normalized 0-999 (clamped).
    None when absent or degenerate (x2<=x1 or y2<=y1 after clamping)."""
    matches = _BOX_RE.findall(text or "")
    if not matches:
        return None
    x1, y1, x2, y2 = (min(999, int(v)) for v in matches[-1])
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def to_norm(rect, W, H):
    """Original-frame px rect -> 0-999 normalized (VILA-U: squash preprocessing keeps
    per-axis normalized coords frame-invariant)."""
    x1, y1, x2, y2 = rect
    n = lambda v, s: max(0, min(999, int(round(v / s * 999))))
    return (n(x1, W), n(y1, H), n(x2, W), n(y2, H))


def from_norm(nrect, W, H):
    x1, y1, x2, y2 = nrect
    f = lambda v, s: v / 999.0 * s
    return (f(x1, W), f(y1, H), f(x2, W), f(y2, H))


def _pad_params(W, H, res):
    """Show-o2 image_transform_pad geometry: aspect-preserving resize onto a centered
    res x res canvas (datasets/utils.py, verified 2026-11-28)."""
    scale = res / float(max(W, H))
    w, h = max(1, round(W * scale)), max(1, round(H * scale))
    return scale, (res - w) // 2, (res - h) // 2


def to_padded_norm(rect, W, H, res):
    """Original-frame px rect -> 0-999 coords in the padded square frame the Show-o2
    v3/v4 models actually see (pad_to_square training + --pad-images eval)."""
    scale, ox, oy = _pad_params(W, H, res)
    n = lambda v, o: max(0, min(999, int(round((v * scale + o) / res * 999))))
    return (n(rect[0], ox), n(rect[1], oy), n(rect[2], ox), n(rect[3], oy))


def from_padded_norm(nrect, W, H, res):
    """Inverse of to_padded_norm, clamped to the image. Used by predbox eval to map a
    Show-o2-predicted box back to original pixels before cropping."""
    scale, ox, oy = _pad_params(W, H, res)
    fx = lambda v: max(0.0, min(float(W), (v / 999.0 * res - ox) / scale))
    fy = lambda v: max(0.0, min(float(H), (v / 999.0 * res - oy) / scale))
    return (fx(nrect[0]), fy(nrect[1]), fx(nrect[2]), fy(nrect[3]))
