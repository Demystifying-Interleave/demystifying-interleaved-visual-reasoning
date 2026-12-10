"""Thinking-image rate per benchmark (issue #8): the share of items on which the model actually drew at least one
thinking image. A mode comparison on a set where the model rarely draws says nothing about the image.

  SenseNova, Show-o2 and new ThinkMorph rows carry images_generated. VILA-U records image_generated. Older
  ThinkMorph runs only logged "rounds=N" per item in worker_*.log (rounds > 1 <=> at least one image); those are
  recovered from the logs (item header "[<bench> k/n (idx=I)]", then the "pred=... | rounds=N" line; last run wins).
Writes <dir>/ext_imgrate.json {bench: {idx: n_images}} for every given results dir and prints img% per benchmark.
    python3 scripts/ext_img_rate.py results/ext_thinkmorph7b_standard results/ext_sensenovau18bmotsft_latent ...
"""
import glob
import json
import os
import re
import sys

HEAD = re.compile(r"^\[(\S+) \d+/\d+ \(idx=(\d+)\)\]")
ROUNDS = re.compile(r"\| rounds=(\d+)\s*$")


def from_rows(d):
    out = {}
    for f in glob.glob(f"{d}/*_worker*.jsonl"):
        b = re.sub(r"_worker\d+\.jsonl$", "", os.path.basename(f))
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            count = r.get("images_generated", r.get("image_generated"))
            if count is not None and not r.get("error"):
                out.setdefault(b, {})[int(r["idx"])] = int(count)
    return out


def from_logs(d):
    out = {}
    for f in glob.glob(f"{d}/worker_*.log"):
        cur = None
        for line in open(f, errors="ignore"):
            m = HEAD.match(line)
            if m:
                cur = (m.group(1), int(m.group(2)))
                continue
            m = ROUNDS.search(line)
            if m and cur:
                out.setdefault(cur[0], {})[cur[1]] = int(m.group(1)) - 1  # rounds = text + image rounds; >0 <=> drew
                cur = None
    return out


def main():
    for d in sys.argv[1:]:
        rows, logs = from_rows(d), from_logs(d)
        res = {b: {**logs.get(b, {}), **rows.get(b, {})} for b in set(rows) | set(logs)}
        json.dump(res, open(f"{d}/ext_imgrate.json", "w"))
        print(f"\n{d}: {len(res)} benches")
        for b in sorted(res):
            v = res[b]
            print(f"  {b:32s} n={len(v):5d}  img%={100 * sum(x > 0 for x in v.values()) / len(v):5.1f}")


if __name__ == "__main__":
    main()
