"""Stage 0: dump ThinkMorph's published HF training datasets to local disk.

Real (verified) schema, identical across all 4 sub-datasets:
    pid, question, answer, problem_image_0 (PIL), resoning_thought_0 (sic),
    reasoning_image_0 (PIL), resoning_thought_1 (sic), task, full_text_only_thought

CAVEAT (not resolved here, just flagged): ThinkMorph/Visual_Search and
Jigsaw_Assembly may share images with our eval benchmarks VStarBench (V*)
and BLINK_Jigsaw. Not checked/filtered -- revisit if eval numbers look
suspicious after SFT.

Run from a neutral cwd (NOT inside show-o2/, which shadows the `datasets`
package with its own local module of the same name).

Usage:
  python dump_thinkmorph_hf.py --out-root ../../data/thinkmorph_raw
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from datasets import load_dataset

DATASETS = ["Jigsaw_Assembly", "Visual_Search", "Spatial_Navigation", "Chart_Refocus"]
LEAKAGE_CAVEAT = {
    "Visual_Search": "VStarBench (V* = Visual Search) -- unverified image overlap risk",
    "Jigsaw_Assembly": "BLINK_Jigsaw -- unverified image overlap risk",
}


def dump_split(hf_name: str, out_dir: Path, split: str = "train") -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(exist_ok=True)

    ds = load_dataset(f"ThinkMorph/{hf_name}", split=split)
    n = len(ds)

    anno_path = out_dir / "annotations.jsonl"
    uids_for_manifest = []
    with open(anno_path, "w") as f:
        for i in range(n):
            ex = ds[i]
            uid = str(ex["pid"])
            rel0 = f"images/{uid}_problem.png"
            rel1 = f"images/{uid}_reasoning.png"
            ex["problem_image_0"].convert("RGB").save(out_dir / rel0)
            ex["reasoning_image_0"].convert("RGB").save(out_dir / rel1)
            rec = {
                "uid": uid,
                "task": ex["task"],
                "question": ex["question"],
                "answer": ex["answer"],
                "thought_0": ex["resoning_thought_0"],
                "thought_1": ex["resoning_thought_1"],
                # text-only CoT for the same item (kept since 2026-11-22, for text-only mixing)
                "full_text_only_thought": ex.get("full_text_only_thought"),
                "problem_image": rel0,
                "reasoning_image": rel1,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i < 5:
                uids_for_manifest.append(uid)

    manifest = {
        "dataset_name": hf_name,
        "n_examples": n,
        "sha256_of_first_5_uids": hashlib.sha256(
            "".join(uids_for_manifest).encode()
        ).hexdigest(),
        "leakage_caveat": LEAKAGE_CAVEAT.get(hf_name),
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--out-root", default="../../data/thinkmorph_raw")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    total = 0
    for name in args.datasets:
        out_dir = out_root / name.lower()
        n = dump_split(name, out_dir)
        total += n
        caveat = LEAKAGE_CAVEAT.get(name, "")
        print(f"[{name}] wrote {n} examples -> {out_dir}" + (f"  CAVEAT: {caveat}" if caveat else ""))
    print(f"\nTotal: {total} examples across {len(args.datasets)} datasets")


if __name__ == "__main__":
    main()
