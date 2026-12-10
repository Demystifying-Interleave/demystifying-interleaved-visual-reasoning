"""Sanity viewer for converted VILA-U / Show-o2 training examples.
Prints the structure and image-file existence/order for a few examples;
does not render images (headless-friendly) -- just reports their file sizes
as a proxy that problem/reasoning images are genuinely different files.
"""
import argparse
import json
import os


def inspect_vilau(path, n):
    data = json.load(open(path))
    print(f"=== VILA-U format: {path}  (n={len(data)}) ===")
    for ex in data[:n]:
        print(f"\nuid={ex['uid']} source={ex['source_dataset']}")
        for img, role in zip(ex["images"], ex["image_roles"]):
            exists = os.path.exists(img)
            size = os.path.getsize(img) if exists else -1
            print(f"  image[{role}] = {img}  exists={exists} size={size}B")
        for turn in ex["conversations"]:
            n_img_tok = turn["value"].count("<image>")
            print(f"  [{turn['from']}] <image>x{n_img_tok} : {turn['value'][:120]!r}")


def inspect_showo2(path, n):
    data = json.load(open(path))
    print(f"=== Show-o2 format: {path}  (n={len(data)}) ===")
    for ex in data[:n]:
        print(f"\nuid={ex['uid']} source={ex['source_dataset']}")
        for i, img in enumerate(ex["images"]):
            exists = os.path.exists(img)
            size = os.path.getsize(img) if exists else -1
            loss = ex["image_need_loss"][i]
            print(f"  image[{i}] need_loss={loss} = {img}  exists={exists} size={size}B")
        for i, (t, nl) in enumerate(zip(ex["texts"], ex["text_need_loss"])):
            print(f"  text[{i}] need_loss={nl}: {t[:120]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vilau", default=None)
    ap.add_argument("--showo2", default=None)
    ap.add_argument("-n", type=int, default=3)
    args = ap.parse_args()
    if args.vilau:
        inspect_vilau(args.vilau, args.n)
    if args.showo2:
        inspect_showo2(args.showo2, args.n)
