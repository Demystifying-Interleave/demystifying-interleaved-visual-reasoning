"""Sanity-check eval result dirs (eval_*_fast.py / sensenova / v2 / bagelfix layout:
<dir>/<bench>_worker<k>.jsonl). One line per (dir, bench); anomalies are flagged with '!'.

  python scripts/checks/sanity_eval.py results/sn_u18bmotsft_standard results/v2_* ...

Columns:
  rows/exp   records vs TSV rows (exp)            ! if short or over
  dup        idx with >1 record                    ! if any (resume double-write); 'dis' = dups disagree on pred
  err        records with an 'error' field         ! if any
  empty      pred empty                            ! if > 10%
  trunc      hit_token_cap / hit_think_cap         ! if > 10%
  img        mean images generated per item (direct should be 0; standard/latent > 0)
  acc        strict eval-time `ok` (dedup, first record) — aggregate_sn.py is the canonical scorer
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aggregate_sn as A  # noqa: E402

CHANCE = {"MMVP": 50, "CV-Bench-3D": 50, "SAT_circular": 50, "BLINK_Jigsaw": 50}


def n_images(r):
    if "images_generated" in r:
        return float(r["images_generated"] or 0)
    if "image_generated" in r:
        return float(bool(r["image_generated"]))
    if "n_images" in r:
        return float(r["n_images"] or 0)
    return None


def check_dir(d):
    by_bench = defaultdict(list)
    bad_json = 0
    for f in glob.glob(os.path.join(d, "*_worker*.jsonl")):
        bench = re.sub(r"_worker\d+\.jsonl$", "", os.path.basename(f))
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                by_bench[bench].append(json.loads(line))
            except json.JSONDecodeError:
                bad_json += 1
    mode = "direct" if "direct" in os.path.basename(d) else "gen"
    print(f"== {os.path.basename(d)}" + (f"   ! {bad_json} truncated json lines" if bad_json else ""))
    for bench in sorted(by_bench):
        recs = by_bench[bench]
        try:
            exp = len(A.tsv(bench))
        except Exception:
            exp = None
        first, cnt, preds = {}, defaultdict(int), defaultdict(set)
        for r in recs:
            first.setdefault(r.get("idx"), r)
            cnt[r.get("idx")] += 1
            preds[r.get("idx")].add(str(r.get("pred")))
        u = list(first.values())
        dup = sum(c > 1 for c in cnt.values())
        dis = sum(len(preds[i]) > 1 for i, c in cnt.items() if c > 1)
        err = sum("error" in r for r in recs)
        empty = sum(not str(r.get("pred") or "").strip() for r in u)
        trunc = sum(bool(r.get("hit_token_cap") or r.get("hit_think_cap")) for r in u)
        imgs = [n_images(r) for r in u]
        imgs = [x for x in imgs if x is not None]
        img = sum(imgs) / len(imgs) if imgs else float("nan")
        acc = 100 * sum(bool(r.get("ok")) for r in u) / max(len(u), 1)
        flags = []
        if exp is not None and len(u) != exp:
            flags.append(f"rows {len(u)}≠{exp}")
        if dup:
            flags.append(f"{dup} dup idx ({dis} disagree)")
        if err:
            flags.append(f"{err} errors")
        if empty > 0.1 * len(u):
            flags.append("many empty preds")
        if trunc > 0.1 * len(u):
            flags.append("many truncated")
        if imgs and mode == "direct" and img > 0:
            flags.append("direct mode generated images")
        if imgs and mode == "gen" and img == 0:
            flags.append("no images generated")
        ch = CHANCE.get(bench)
        if ch and acc < ch - 10:
            flags.append(f"below chance ({ch})")
        print(f"  {bench:<28} {len(u):>5}/{exp if exp is not None else '?':<5} dup {dup:<3} err {err:<3} "
              f"empty {100 * empty / max(len(u), 1):4.1f}% trunc {100 * trunc / max(len(u), 1):4.1f}% "
              f"img {img:4.2f} acc {acc:5.1f}%" + ("   ! " + "; ".join(flags) if flags else ""))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        if os.path.isdir(d):
            check_dir(d)
