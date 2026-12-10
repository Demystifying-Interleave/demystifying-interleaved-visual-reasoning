"""Ground-truth / oracle images for the GT conditions (issue #2: C9c, C10, C12) and the readability check, per
benchmark family. One function, gt_image(kind, bench, row, idx), used by
  * bagel_intervene.py / sn_intervene.py replay: the image that replaces the model's first thinking image;
  * eval_thinkmorph_fast.py / eval_sensenova_fast.py --hint KIND: the same image given as an extra INPUT image
    (readability check: can the model read our rendering at all, before C9/C10 numbers are trusted).

kinds (None = not defined for this item, the condition is skipped):
  maze    gt        test maze + shortest S->G path, ThinkMorph's drawing style (render_maze_path)       C9c
          gt_wrong  test maze + shortest path to a wrong safe cell                                         C10
  Jigsaw  gt        the first image with the CORRECT candidate pasted into the missing corner              C9c
          gt_wrong  ... with the other candidate                                                           C10
  VStar   gt        the input image with the GT box(es) in red (ThinkMorph's visual-search style)          C9c
          gt_wrong  a same-size red box at a random place (IoU < 0.1)                                      C10
          gt_crop   a real crop around the GT box(es) (3x the box, >= 64 px)                               C12
          gt_randcrop  the same crop at the random box                                                     C12 control
Maze images are drawn on the test maze as the model sees it (any size; the grid fills the image).
"""
import json
import re
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import feedback_source as FS  # noqa: E402
from eval_common import load_row_images  # noqa: E402
from intervene_common import maze_oracle_path, render_maze_path  # noqa: E402

KINDS = ("gt", "gt_wrong", "gt_crop", "gt_randcrop")
RES = 1024  # stroke scaling for the red box: ThinkMorph/Bagel and SenseNova both see the image at ~1024 px
_BOXES = None
_CORNER = re.compile(r"(upper|lower|top|bottom)[ -](left|right) corner", re.I)
HINT_TEXT = {
    "maze": "The image after the test maze is a hint: the test maze with a path drawn on it.",
    "jigsaw": "The last image is a hint: the first image with one of the candidate pieces placed in the missing corner.",
    "vstar_box": "The last image is a hint: the image with the relevant region marked by a red box.",
    "vstar_crop": "The last image is a hint: a zoomed-in crop of the relevant region of the image.",
}


def family(bench):
    if "maze" in bench.lower():
        return "maze"
    if bench == "BLINK_Jigsaw":
        return "jigsaw"
    if bench == "VStarBench":
        return "vstar"
    return None


def vstar_boxes():
    global _BOXES
    if _BOXES is None:
        _BOXES = FS.load_boxes(str(HERE.parent / "data" / "vstar_boxes.json"))
    return _BOXES


def jigsaw_assemble(imgs, row, wrong=False):
    """BLINK_Jigsaw: image 1 has one corner missing (named in the question); images 2/3 are the candidates
    (options A = the second image, B = the third). Paste the chosen candidate, resized to the corner quadrant."""
    m = _CORNER.search(str(row["question"]))
    if m is None or len(imgs) < 3:
        return None
    ans = str(row["answer"]).strip().upper()
    if ans not in ("A", "B"):
        return None
    pick = {"A": 1, "B": 2}[ans]
    if wrong:
        pick = 3 - pick
    base = imgs[0].convert("RGB").copy()
    W, H = base.size
    w, h = W // 2, H // 2
    x = W - w if m.group(2).lower() == "right" else 0
    y = H - h if m.group(1).lower() in ("lower", "bottom") else 0
    base.paste(imgs[pick].convert("RGB").resize((w, h), Image.BICUBIC), (x, y))
    return base


def gt_image(kind, bench, row, idx, maze_img=None):
    """The oracle image, or None when `kind` does not apply to this item. maze_img: the test maze as the model
    sees it (required for the maze family; the drivers pass their resized input)."""
    fam = family(bench)
    if fam == "maze":
        if kind not in ("gt", "gt_wrong") or maze_img is None or "maze_map" not in row:
            return None
        path = maze_oracle_path(row, wrong=kind == "gt_wrong", seed=idx)
        return None if path is None else render_maze_path(maze_img, row, path)
    if fam == "jigsaw":
        if kind not in ("gt", "gt_wrong"):
            return None
        return jigsaw_assemble(load_row_images(row), row, wrong=kind == "gt_wrong")
    if fam == "vstar":
        entry = vstar_boxes().get(int(row["index"]))
        if entry is None:
            return None
        src = {"gt": "annot", "gt_wrong": "randannot", "gt_crop": "crop", "gt_randcrop": "randcrop"}.get(kind)
        if src is None:
            return None
        return FS.make_feedback(load_row_images(row)[0], entry, idx, src, RES)
    return None


def hint_text(kind, bench):
    fam = family(bench)
    if fam == "vstar":
        return HINT_TEXT["vstar_crop" if "crop" in kind else "vstar_box"]
    return HINT_TEXT.get(fam)


def maze_drawn_path(kind, row, idx):
    return maze_oracle_path(row, wrong=kind == "gt_wrong", seed=idx) if "maze_map" in row else None


if __name__ == "__main__":  # render a few examples: python scripts/demystify/gt_images.py OUTDIR
    import pandas as pd
    from eval_common import load_dataset
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for bench in ("BLINK_Jigsaw", "VStarBench", "VSP_maze_task_main_original"):
        df = load_dataset(bench)
        for i in range(2):
            row = df.iloc[i]
            mz = load_row_images(row)[-1] if family(bench) == "maze" else None
            for k in KINDS:
                im = gt_image(k, bench, row, i, maze_img=mz)
                if im is not None:
                    im.save(out / f"{bench}_{i}_{k}.png")
                    print(bench, i, k, im.size, json.dumps(hint_text(k, bench)))


# ------------------------------------------------------------------ readability check (--hint KIND)
def hint_for(kind, bench, row, idx, imgs):
    """(image, sentence) to add as an extra input, or (None, None). imgs: the row's input images in order
    (the maze test image is the last one)."""
    img = gt_image(kind, bench, row, idx, maze_img=imgs[-1] if imgs else None)
    return (img, hint_text(kind, bench)) if img is not None else (None, None)


def add_hint_tm(inputs, img, text):
    """Bagel/ThinkMorph input list: the hint image goes right before the last text piece (after the test maze
    for the maze, after all input images elsewhere), and the sentence is prepended to that text."""
    j = max(i for i, x in enumerate(inputs) if isinstance(x, str))
    return inputs[:j] + [img, f"{text}\n{inputs[j]}"] + inputs[j + 1:]


def add_hint_sn(prompt, imgs, img, text):
    """SenseNova prompt with <image> markers (inline markers are filled in order after the images that have
    none are prepended): the hint becomes the last image, its marker after the last inline one."""
    k = prompt.rfind("<image>")
    if k < 0:
        prompt = f"<image>\n{text}\n{prompt}"
    else:
        k += len("<image>")
        prompt = f"{prompt[:k]}\n<image>\n{text}\n{prompt[k:]}"
    return prompt, list(imgs) + [img]
