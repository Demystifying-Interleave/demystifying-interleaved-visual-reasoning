"""Seed a forced-answer re-run of a Show-o2 direct eval (eval_showo2_fast.py, fixed 2026-11-21).

The old direct mode stopped at <|vision_start|> with no answer; the fix only changes those
items (and the <|image_pad|> runs of the first fix). Copy every other row into <dst>/<bench>_worker99.jsonl, so the eval's resume
(eval_common.load_done_idxs) re-runs exactly the items that had stopped at the image token.

Usage: python prep_force_answer_rerun.py <src_dir> <dst_dir>
"""
import collections
import glob
import json
import os
import re
import sys

src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
kept, redo = collections.Counter(), collections.Counter()
rows = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(src, "*_worker*.jsonl"))):
    bench = re.sub(r"_worker\d+\.jsonl$", "", os.path.basename(f))
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        tail = str(r.get("output_tail", "")).rstrip()
        # stopped at the image token (old direct mode), or an <|image_pad|> run (first fix, 2026-11-21)
        if tail.endswith("<|vision_start|>") or "<|image_pad|>" in tail:
            redo[bench] += 1
        else:
            rows[bench].append(line.rstrip("\n"))
            kept[bench] += 1
for bench, lines in rows.items():
    out = os.path.join(dst, f"{bench}_worker99.jsonl")
    assert not os.path.exists(out), f"{out} exists"
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
for bench in sorted(set(kept) | set(redo)):
    print(f"{bench}: kept {kept[bench]}, re-run {redo[bench]}")
