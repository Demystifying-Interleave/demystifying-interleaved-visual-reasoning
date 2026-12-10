"""Issue #4 A: answer-probability probe (bagel_intervene.py --stage probe -> <root>/<bench>/probe_worker*.jsonl).

For each bench and position (before = forced <answer> right before the thinking image; gen / latent / skip / ... =
right after the image of that condition), on the items present at every position: accuracy of the argmax option
letter, mean probability of the gold letter renormalised over the options, and the change from `before` and from
`gen` (paired exact McNemar on argmax correctness, mean paired difference of p(gold)). CPU only.

    python scripts/demystify/probe_answer_analyze.py results/stage2_hub/thinkmorph [bench ...]
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def p_gold(row):
    lp = row["logp"]
    m = max(lp.values())
    z = sum(math.exp(v - m) for v in lp.values())
    return math.exp(lp.get(row["gold"], -1e9) - m) / z


def main():
    root = sys.argv[1]
    benches = sys.argv[2:] or sorted(os.path.basename(os.path.dirname(f))
                                     for f in glob.glob(f"{root}/*/probe_worker0.jsonl"))
    for bench in benches:
        rows = defaultdict(dict)
        for f in glob.glob(f"{root}/{bench}/probe_worker*.jsonl"):
            for line in open(f):
                r = json.loads(line)
                rows[r["pos"]].setdefault(r["idx"], r)
        if not rows:
            continue
        order = ["before", "gen"] + sorted(p for p in rows if p not in ("before", "gen"))
        order = [p for p in order if p in rows]
        common = set.intersection(*(set(rows[p]) for p in order))
        if not common:
            continue
        ok = {p: {i: rows[p][i]["argmax"] == rows[p][i]["gold"] for i in common} for p in order}
        pg = {p: {i: p_gold(rows[p][i]) for i in common} for p in order}
        n = len(common)
        print(f"== {bench}: {n} items at all {len(order)} positions")
        print(f"  {'pos':12s} {'acc':>6s} {'p(gold)':>8s}   {'vs before':>22s}   {'vs gen':>22s}")
        for p in order:
            acc = 100 * sum(ok[p].values()) / n
            mp = sum(pg[p].values()) / n
            cols = []
            for ref in ("before", "gen"):
                if p == ref or ref not in ok:
                    cols.append("")
                    continue
                b = sum(ok[ref][i] and not ok[p][i] for i in common)
                c = sum(ok[p][i] and not ok[ref][i] for i in common)
                d = 100 * (c - b) / n
                dp = sum(pg[p][i] - pg[ref][i] for i in common) / n
                cols.append(f"{d:+5.1f} p={mcnemar(b, c):.2g} dP={dp:+.3f}")
            print(f"  {p:12s} {acc:6.1f} {mp:8.3f}   {cols[0]:>22s}   {cols[1]:>22s}")


if __name__ == "__main__":
    main()
