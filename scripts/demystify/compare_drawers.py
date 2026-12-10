"""Same reader, different drawer: SenseNova U1 base and U1-SFT share bit-identical understanding weights and only
differ in the generation experts, so with the same seed their traces agree up to the thinking image. Pairs the
`gen` replays of two Stage-2 runs by item and reports, per benchmark: does the prefix agree (text before the
image), accuracy of each with its own image, the paired difference (exact McNemar), and the swap check: each
run's accuracy with the other's image is not available, so `other`/`black` Δ are shown for context.
    python3 scripts/demystify/compare_drawers.py <runA dir> <runB dir>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aggregate_sn as A  # noqa: E402
from analyze_intervene import mcnemar_p, sn_key_correct  # noqa: E402


def load(bdir):
    tr = {}
    for f in (bdir / "trace").glob("*.json"):
        t = json.loads(f.read_text())
        tr[int(f.stem)] = t
    rows = defaultdict(dict)
    for f in bdir.glob("replay_worker*.jsonl"):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[r["idx"]].setdefault(r["cond"], r)
    return tr, rows


def main():
    ra, rb = Path(sys.argv[1]), Path(sys.argv[2])
    print(f"A = {ra.name}, B = {rb.name}\n")
    print("| bench | both drew | same prefix text | A gen | B gen | A−B (p) | A−B, A drew & B didn't / B drew & A didn't |")
    print("|---|--:|--:|--:|--:|--:|--|")
    for bdir in sorted(p for p in ra.iterdir() if p.is_dir()):
        b = bdir.name
        if not (rb / b).is_dir():
            continue
        ta, xa = load(bdir)
        tb, xb = load(rb / b)
        df = A.tsv(b)
        both = sorted(i for i in xa if "gen" in xa[i] and i in xb and "gen" in xb[i])
        if not both:
            continue
        def pre(t):
            return t.get("text1") or ""
        same = sum(pre(ta.get(i, {})) == pre(tb.get(i, {})) and pre(ta.get(i, {})) != "" for i in both)
        ca = {i: bool(sn_key_correct(b, xa[i]["gen"], df.iloc[i])[1]) for i in both}
        cb = {i: bool(sn_key_correct(b, xb[i]["gen"], df.iloc[i])[1]) for i in both}
        lost = sum(cb[i] and not ca[i] for i in both); gained = sum(ca[i] and not cb[i] for i in both)
        n = len(both)
        oa = sum(1 for i in xa if "gen" in xa[i] and i not in xb); ob = sum(1 for i in xb if "gen" in xb[i] and i not in xa)
        print(f"| {b} | {n} | {same} | {100 * sum(ca.values()) / n:.1f} | {100 * sum(cb.values()) / n:.1f} | "
              f"{100 * (gained - lost) / n:+.1f} ({mcnemar_p(lost, gained):.2g}) | {oa} / {ob} |")


if __name__ == "__main__":
    main()
