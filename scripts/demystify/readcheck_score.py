"""Score the readability check (inspire/readcheck.sh, issues #2 / #3): per model, accuracy with each oracle
image given as an extra input (--hint KIND) vs the paired control "none" (same harness, no extra image).

Per bench and kind: accuracy on the idx both the kind and "none" have (kinds that do not apply to a bench are
absent there), the paired difference and the exact McNemar p (scripts/score_tm_compare.py correctness rules).
Maze, gt_wrong only: "follow" = share of items whose answer is exactly the drawn wrong path (the model copied
the image), next to "follow" under gt (the drawn correct path).

    python scripts/demystify/readcheck_score.py              # every results/readcheck_<tag>_<kind>/
    python scripts/demystify/readcheck_score.py tm7b u18bmot # chosen tags
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from aggregate_sn import extract_boxed, is_maze, load_records, tsv  # noqa: E402
from score_tm_compare import ORDER, SHORT, correct, mcnemar_p  # noqa: E402

KINDS = ("none", "gt", "gt_wrong", "gt_crop", "gt_randcrop")
RESULTS = os.environ.get("READCHECK_RESULTS") or os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")


def dirs_by_tag():
    out = {}
    for d in sorted(glob.glob(os.path.join(RESULTS, "readcheck_*"))):
        m = re.match(r"readcheck_(.+)_(none|gt|gt_wrong|gt_crop|gt_randcrop)$", os.path.basename(d))
        if m:
            out.setdefault(m.group(1), {})[m.group(2)] = d
    return out


def follow_rate(bench, recs, kind):
    from intervene_common import maze_oracle_path
    df = tsv(bench)
    hit = n = 0
    for i, r in recs.items():
        drawn = maze_oracle_path(df.iloc[i], wrong=kind == "gt_wrong", seed=i)
        if not drawn or "error" in r:
            continue
        n += 1
        hit += (extract_boxed(r.get("output_tail") or "") or "").replace(",", "") == drawn
    return 100 * hit / n if n else float("nan")


def score(tag, kinds):
    recs = {k: load_records(d) for k, d in kinds.items()}
    ok = {k: {b: {i: correct(b, r, tsv(b).iloc[i]) for i, r in by.items()} for b, by in rs.items()}
          for k, rs in recs.items()}
    present = [k for k in KINDS if k in ok]
    print(f"\n== {tag}  ({', '.join(f'{k}: {sum(len(v) for v in ok[k].values())} rows' for k in present)})")
    print(f"{'bench':8s}{'none':>14s}" + "".join(f"{k:>34s}" for k in present if k != "none"))
    for b in [b for b in ORDER if any(b in ok[k] for k in present)]:
        base = ok.get("none", {}).get(b, {})
        line = f"{SHORT[b]:8s}" + (f"{100 * sum(base.values()) / len(base):8.1f} ({len(base):3d})" if base else f"{'—':>14s}")
        for k in present:
            if k == "none":
                continue
            v = ok[k].get(b)
            if not v:
                line += f"{'—':>34s}"
                continue
            common = sorted(set(v) & set(base))
            if not common:
                line += f"{100 * sum(v.values()) / len(v):12.1f} ({len(v):3d}) unpaired     "
                continue
            up = sum(v[i] and not base[i] for i in common)
            down = sum(base[i] and not v[i] for i in common)
            acc = 100 * sum(v[i] for i in common) / len(common)
            d = 100 * (up - down) / len(common)
            line += f"{acc:9.1f} {d:+6.1f} p={mcnemar_p(up, down):<8.2g}(n={len(common):3d})"
        print(line)
        if is_maze(b):
            fl = [f"{k} {follow_rate(b, recs[k][b], k):.1f}" for k in ("gt", "gt_wrong") if b in recs.get(k, {})]
            if fl:
                print(f"{'':8s}  answer == drawn path (%): " + ", ".join(fl))


def main():
    tags = dirs_by_tag()
    for t in (sys.argv[1:] or sorted(tags)):
        if t in tags:
            score(t, tags[t])
        else:
            print(f"no results/readcheck_{t}_*")


if __name__ == "__main__":
    main()
