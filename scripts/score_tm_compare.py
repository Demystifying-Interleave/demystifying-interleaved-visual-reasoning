"""Paired Stage 1 comparison of Bagel-format checkpoints evaluated with inspire/queue_tm_eval.sh
(e.g. ThinkMorph-7B vs the noimg retrain, docs/tm_noimg_training.md).

Per item correctness, the same rule for every dir:
  MC benches       the eval-time `ok` (<answer>X</answer> letter), as aggregate_sn.py strict
  ChartQA          eval-time ok, or official relaxed accuracy (5% numeric tolerance, else case-insensitive exact) on the eval-time pred or on the last
                   <answer>...</answer> in output_tail, else on the plain final line (aggregate_sn.final_answer_line).
                   The eval-time extraction only accepts [A-Za-z0-9]+ inside the tag, so "50.25", "62:29" or
                   "Over 30 mins" score as empty predictions (~35% of ThinkMorph's ChartQA rows).
  VSP maze (both)  path simulation of the last \\boxed{moves} (rescore_vsp.py strict)
Paired test per bench: exact McNemar (two-sided binomial on the discordant items) over the idx both dirs have.

  python scripts/score_tm_compare.py A=results/tm7b_standard B=results/tm_noimg8000_standard [C=...]
Each dir may be "d1,d2": records are merged (later dirs override earlier for the same bench+idx), e.g.
the 11-bench dir plus the multi-image rerun of BLINK/Jigsaw/SAT ("results/x_standard,results/x_mi_standard").
"""
import os
import re
import sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_sn import chartqa_match, num_close, extract_boxed, final_answer_line, is_maze, load_records, maze_ok, tsv  # noqa: E402

ORDER = ["MMVP", "VStarBench", "VisPuzzle", "ChartQA_h_bar", "ChartQA_v_bar", "CV-Bench-2D", "CV-Bench-3D",
         "BLINK", "BLINK_Jigsaw", "SAT_circular", "VSP_maze_task_main_original", "VSP_maze_trainfmt"]
SHORT = dict(zip(ORDER, ["MMVP", "V*", "VisPz", "ChtH", "ChtV", "CVB2D", "CVB3D", "BLINK", "Jigsaw", "SAT",
                         "Maze", "MazeTF"]))
_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S | re.I)


def correct(bench, rec, row):
    if "error" in rec:
        return False
    tail = rec.get("output_tail") or ""
    if is_maze(bench):
        return maze_ok(row, extract_boxed(tail))
    if bench.startswith("ChartQA"):
        gold = str(row.get("answer", "")).strip()
        tags = _TAG.findall(tail)
        pred = tags[-1].strip().rstrip(".") if tags else final_answer_line(tail)
        return bool(rec.get("ok")) or num_close(rec.get("pred"), gold) or chartqa_match(pred, gold)
    return bool(rec.get("ok"))


def load(spec):
    recs = {}
    for d in spec.split(","):
        for b, by_idx in load_records(d).items():
            recs.setdefault(b, {}).update(by_idx)
    out = {}
    for b, by_idx in recs.items():
        df = tsv(b)
        out[b] = {i: correct(b, r, df.iloc[i]) for i, r in by_idx.items()}
    return out


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    named = [a.split("=", 1) for a in sys.argv[1:]]
    data = {name: load(spec) for name, spec in named}
    names = [n for n, _ in named]
    benches = [b for b in ORDER if any(b in data[n] for n in names)]
    print(f"{'bench':8s}" + "".join(f"{n:>16s}" for n in names) + ("    paired (last - first)" if len(names) > 1 else ""))
    macro = {n: [] for n in names}
    for b in benches:
        cells = []
        for n in names:
            v = data[n].get(b)
            if not v:
                cells.append(f"{'—':>16s}")
                continue
            a = 100 * sum(v.values()) / len(v)
            cells.append(f"{a:10.1f} ({len(v):4d})")
            if not is_maze(b):
                macro[n].append(a)
        line = f"{SHORT[b]:8s}" + "".join(cells)
        A, B = data[names[0]].get(b), data[names[-1]].get(b)
        if len(names) > 1 and A and B:
            common = sorted(set(A) & set(B))
            only_b = sum(B[i] and not A[i] for i in common)
            only_a = sum(A[i] and not B[i] for i in common)
            d = 100 * (only_b - only_a) / len(common)
            line += f"    {d:+5.1f}  (n={len(common)}, +{only_b}/-{only_a}, p={mcnemar_p(only_a, only_b):.3g})"
        print(line)
    print(f"{'macro10':8s}" + "".join(f"{(sum(m) / len(m)) if len(m) == 10 else float('nan'):16.1f}" for m in macro.values()))


if __name__ == "__main__":
    main()
