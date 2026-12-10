"""Score bagel_intervene.py replay rows: accuracy and answer-flip rate vs `gen` (C0) per
benchmark x condition, on the items that have every listed condition (paired).

  python scripts/demystify/analyze_intervene.py results/demystify/thinkmorph [--conds gen black ...]

Scoring (from the saved continuation, not the eval-time `pred` regex), --scorer bagel (default):
  VSP_maze  \\boxed{path} simulated on maze_map (aggregate_sn.maze_ok)
  ChartQA   <answer> text: 5% relative tolerance for numbers, else case-insensitive exact
  others    option letter (eval_thinkmorph_fast.extract_answer) == gold
--scorer sn: exactly the Stage-1 SenseNova scoring, relax tier (sn_score.score).
Columns: acc, flip = answer-key change vs gen, ok-flip = correctness change vs gen (use this for
maze, where any different path string counts as a key flip).
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aggregate_sn as A  # noqa: E402  (maze_ok, extract_boxed, num_close, tsv)

_ANS = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S | re.I)
_LETTER = re.compile(r"<answer>\s*([A-Za-z0-9]+)\s*</answer>", re.I)


def answer_key(bench, rec, row):
    """Normalized answer used both for correctness and for flip detection."""
    cont = rec.get("cont", "")
    if A.is_maze(bench):
        return A.extract_boxed(cont) or ""
    if bench.startswith("ChartQA"):
        m = _ANS.findall(cont)
        return m[-1].strip().lower() if m else ""
    m = _LETTER.findall(cont)
    if m:
        return m[-1].strip().upper()
    return (rec.get("pred") or "").upper()


def correct(bench, key, row, gold):
    if not key:
        return False
    if A.is_maze(bench):
        return A.maze_ok(row, key)
    if bench.startswith("ChartQA"):
        return A.num_close(key, gold) or key == str(gold).strip().lower()
    return key == gold


def sn_key_correct(bench, rec, row):
    import sn_score
    sc = sn_score.score(bench, rec.get("cont", ""), row)
    return sc.key, sc.relax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--scorer", choices=["bagel", "sn"], default="bagel")
    ap.add_argument("--conds", nargs="*", default=None, help="order/subset of conditions to report")
    ap.add_argument("--json", default=None, help="also write per bench x cond rows (results page format)")
    args = ap.parse_args()
    root = Path(args.root)
    out_rows = []
    for bdir in sorted(p for p in root.iterdir() if p.is_dir()):
        bench = bdir.name
        traces = [json.loads(f.read_text()) for f in (bdir / "trace").glob("*.json")]
        if not traces:
            continue
        n_img = sum(t.get("has_image", False) for t in traces)
        rows = defaultdict(dict)  # idx -> cond -> rec (first record wins)
        for f in bdir.glob("replay_worker*.jsonl"):
            for line in open(f, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[r["idx"]].setdefault(r["cond"], r)
        conds = args.conds or sorted({c for d in rows.values() for c in d}, key=lambda c: (c != "gen", c))
        paired = [i for i, d in rows.items() if all(c in d for c in conds)]
        print(f"== {bench}: traced {len(traces)}, with image {n_img} ({100 * n_img / len(traces):.0f}%), "
              f"replayed {len(rows)}, paired on {len(conds)} conds: {len(paired)}")
        if not paired:
            continue
        df = A.tsv(bench)
        def key_ok(i, c):
            row = df.iloc[i]
            if args.scorer == "sn":
                return sn_key_correct(bench, rows[i][c], row)
            gold = str(row.get("answer", "")).strip()
            gold = gold if bench.startswith("ChartQA") else gold.upper()
            key = answer_key(bench, rows[i][c], row)
            return key, correct(bench, key, row, gold)

        has_base = all("gen" in rows[i] for i in paired)
        base = {i: key_ok(i, "gen") for i in paired} if has_base else {}
        for c in conds:
            ok = flip = okflip = lost = gained = 0
            for i in paired:
                key, good = key_ok(i, c)
                ok += good
                if has_base and c != "gen":
                    flip += key != base[i][0]
                    okflip += bool(good) != bool(base[i][1])
                    lost += bool(base[i][1]) and not good
                    gained += good and not bool(base[i][1])
            fl = (f"flip {100 * flip / len(paired):5.1f}%  ok-flip {100 * okflip / len(paired):5.1f}%"
                  if c != "gen" and has_base else "")
            print(f"  {c:<16} acc {100 * ok / len(paired):5.1f}%  {fl}")
            n = len(paired)
            out_rows.append({"bench": bench, "cond": c, "n": n, "traced": len(traces), "with_image": n_img,
                             "acc": round(100 * ok / n, 2), "flip": round(100 * flip / n, 2),
                             "ok_flip": round(100 * okflip / n, 2), "lost": lost, "gained": gained,
                             "p": mcnemar_p(lost, gained) if c != "gen" and has_base else None})
    if args.json:
        Path(args.json).write_text(json.dumps(out_rows))


def mcnemar_p(b, c):
    """Exact two-sided McNemar (binomial on the discordant pairs)."""
    from math import comb
    k, m = min(b, c), b + c
    if m == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)


if __name__ == "__main__":
    main()
