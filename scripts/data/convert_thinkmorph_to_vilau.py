"""Stage 1a: convert dumped ThinkMorph annotations into VILA-U's training format.

Output: one JSON list file, each example:
{
  "images": ["<abs path to problem image>", "<abs path to reasoning image>"],
  "image_roles": ["input", "generation"],
  "conversations": [
    {"from": "human", "value": "<image>\nQUESTION"},
    {"from": "gpt", "value": "<think>THOUGHT_0</think><image>\nTHOUGHT_1\n<answer>ANSWER</answer>"}
  ],
  "source_dataset": "...", "uid": "..."
}

Image paths are stored ABSOLUTE (pointing directly at thinkmorph_raw/), so no
image copy step is needed -- VILA-U's os.path.join(image_folder, path) is a
no-op when `path` is already absolute.
"""
import argparse
import json
import random
from pathlib import Path

from thinkmorph_common import load_all, DATASET_DIRS


def to_vilau_example(rec, target_style="v3"):
    human = f"<image>\n{rec['question']}"
    if target_style == "thinkmorph":
        # v4 (2026-11-25): ThinkMorph's own tag structure -- BOTH thoughts wrapped in <think>, answer
        # immediately after </think> (their released parquet: <think>t0</think><image_start>...
        # <image_end><think>t1</think><answer>X</answer>). Only the image embedding stays VILA-U-native
        # (<image>\n placeholder instead of Bagel's literal <image_start>/<image_end> text tags).
        gpt = f"<think>{rec['thought_0']}</think><image>\n<think>{rec['thought_1']}</think><answer>{rec['answer']}</answer>"
    else:  # v2/v3: t1 bare, not wrapped
        gpt = f"<think>{rec['thought_0']}</think><image>\n{rec['thought_1']}\n<answer>{rec['answer']}</answer>"
    return {
        "images": [rec["problem_image_abs"], rec["reasoning_image_abs"]],
        "image_roles": ["input", "generation"],
        "conversations": [
            {"from": "human", "value": human},
            {"from": "gpt", "value": gpt},
        ],
        "source_dataset": rec["source_dataset"],
        "uid": rec["uid"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="../../data/thinkmorph_raw")
    ap.add_argument("--datasets", nargs="+", default=DATASET_DIRS)
    ap.add_argument("--out", default="../../data/thinkmorph_vilau/train.json")
    ap.add_argument("--val-holdout", type=int, default=0,
                     help="hold out N examples per sub-dataset into a sibling val.json")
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
                (val_out if i in val_idxs else train_out).append(to_vilau_example(r, args.target_style))
    else:
        train_out = [to_vilau_example(r, args.target_style) for r in recs]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(train_out, f)
    print(f"wrote {len(train_out)} train examples -> {out_path}")

    if val_out:
        val_path = out_path.parent / "val.json"
        with open(val_path, "w") as f:
            json.dump(val_out, f)
        print(f"wrote {len(val_out)} val examples -> {val_path}")


if __name__ == "__main__":
    main()
