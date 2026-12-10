"""Regenerate the 10-example overfit subsets from the freshly converted training data,
keeping the exact (source_dataset, uid) mix of the July run so the overfit sanity check
stays comparable.

    python3 make_overfit10.py --vilau $LUMM_DATA/thinkmorph_vilau/train.json \
                              --showo2 $LUMM_DATA/thinkmorph_showo2/train_annotations.json \
                              --out-root $LUMM_DATA
"""
import argparse
import json
from pathlib import Path

PAIRS = [
    ("jigsaw_assembly", "00001"), ("jigsaw_assembly", "00002"), ("jigsaw_assembly", "00003"),
    ("visual_search", "00001"), ("visual_search", "00002"), ("visual_search", "00003"),
    ("spatial_navigation", "frozenlake_s3_1481_cot"), ("spatial_navigation", "frozenlake_s3_2153"),
    ("chart_refocus", "00001"), ("chart_refocus", "00002"),
]


def pick(path):
    data = json.load(open(path))
    by_key = {(e["source_dataset"], e["uid"]): e for e in data}
    missing = [p for p in PAIRS if p not in by_key]
    # a uid may have landed in the val holdout; fall back to the first example
    # of the same source_dataset deterministically
    out = []
    for p in PAIRS:
        if p in by_key:
            out.append(by_key[p])
        else:
            repl = next(e for e in data if e["source_dataset"] == p[0])
            print(f"  {p} not in train split (val holdout?); using "
                  f"({repl['source_dataset']}, {repl['uid']}) instead")
            out.append(repl)
    if missing:
        print(f"  note: {len(missing)} of the original pairs were substituted")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vilau", required=True)
    ap.add_argument("--showo2", required=True)
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()

    for src, rel in [(args.vilau, "thinkmorph_vilau_dry/overfit10.json"),
                     (args.showo2, "thinkmorph_showo2_dry/overfit10_annotations.json")]:
        out_path = Path(args.out_root) / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        subset = pick(src)
        with open(out_path, "w") as f:
            json.dump(subset, f)
        print(f"wrote {len(subset)} examples -> {out_path}")


if __name__ == "__main__":
    main()
