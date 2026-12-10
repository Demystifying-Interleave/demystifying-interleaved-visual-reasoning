"""Stage 1b: convert dumped ThinkMorph annotations into Show-o2's training format.

Output: one JSON list file, each example (5-slot interleave: text0, image0,
text1, image1, text2 -- image0=input/no-loss, image1=reasoning/loss):
{
  "images": ["<abs path to problem image>", "<abs path to reasoning image>"],
  "texts": ["QUESTION", "THOUGHT_0", "THOUGHT_1\n<answer>ANSWER</answer>"],
  "text_need_loss": [false, true, true],
  "image_need_loss": [false, true],
  "source_dataset": "...", "uid": "..."
}
"""
import argparse
import json
import random
from pathlib import Path

from thinkmorph_common import load_all, DATASET_DIRS


def to_showo2_example(rec, target_style="v3"):
    if target_style == "thinkmorph":
        # v4 (2026-11-25): ThinkMorph's own tag structure -- both thoughts wrapped in <think></think>,
        # answer right after the closing tag. v2/v3 had no <think> tags at all for Show-o2.
        texts = [rec["question"], f"<think>{rec['thought_0']}</think>",
                 f"<think>{rec['thought_1']}</think><answer>{rec['answer']}</answer>"]
    else:
        texts = [rec["question"], rec["thought_0"], f"{rec['thought_1']}\n<answer>{rec['answer']}</answer>"]
    return {
        "images": [rec["problem_image_abs"], rec["reasoning_image_abs"]],
        "texts": texts,
        "text_need_loss": [False, True, True],
        "image_need_loss": [False, True],
        "source_dataset": rec["source_dataset"],
        "uid": rec["uid"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="../../data/thinkmorph_raw")
    ap.add_argument("--datasets", nargs="+", default=DATASET_DIRS)
    ap.add_argument("--out", default="../../data/thinkmorph_showo2/train_annotations.json")
    ap.add_argument("--val-holdout", type=int, default=0)
    ap.add_argument("--limit-per-dataset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-style", choices=["v3", "thinkmorph"], default="v3",
                    help="thinkmorph = v4: ThinkMorph's own tag structure (both thoughts in <think></think>)")
    args = ap.parse_args()

    recs = load_all(args.raw_root, args.datasets, limit_per_dataset=args.limit_per_dataset)
    rng = random.Random(args.seed)

    train_out, val_out = [], []
    if args.val_holdout:
        by_ds = {}
        for r in recs:
            by_ds.setdefault(r["source_dataset"], []).append(r)
        for ds, items in by_ds.items():
            idxs = list(range(len(items)))
            rng.shuffle(idxs)
            val_idxs = set(idxs[: args.val_holdout])
            for i, r in enumerate(items):
                (val_out if i in val_idxs else train_out).append(to_showo2_example(r, args.target_style))
    else:
        train_out = [to_showo2_example(r, args.target_style) for r in recs]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(train_out, f)
    print(f"wrote {len(train_out)} train examples -> {out_path}")

    if val_out:
        val_path = out_path.parent / "val_annotations.json"
        with open(val_path, "w") as f:
            json.dump(val_out, f)
        print(f"wrote {len(val_out)} val examples -> {val_path}")


if __name__ == "__main__":
    main()
