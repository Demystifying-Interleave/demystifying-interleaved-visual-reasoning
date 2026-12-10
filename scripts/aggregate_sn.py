"""Canonical aggregator for the SenseNova sweep results (results/sn_<tag>_<mode>/).

Per benchmark it reports:
  strict  — the eval-time ok (same extraction the Bagel big table used)
  +relax  — strict, plus two uniform rescues (applied to every dir so
            comparisons stay fair):
            (a) prose: pred EMPTY but output_tail contains exactly one option's
                text (unique substring hit) — rescues models that answer in
                prose without naming a letter (U1.5 direct);
            (b) ChartQA 5% relative tolerance on numeric answers — the official
                ChartQA metric (strict exact match marks 21.5 vs gold 21.6 wrong);
                if that still fails, one extra match template (final_answer_line:
                plain-text answer after </think>, SenseNova's format) — added on top
                of the existing extraction, never replacing it (user 2026-11-10).
VSP_maze is scored by maze simulation. strict = \\boxed{path} (rescore_vsp.py logic,
identical to the 06-22 big-table scoring); +relax additionally accepts the final
<answer>moves</answer> or a bare trailing move sequence (models that ignore \\boxed;
user decision 2026-11-10: report both, lenient is the headline).
Duplicate idx resolve to the first non-error record (sorted file order).

Usage: python aggregate_sn.py results/sn_dir [more dirs...]   (no args: all results/sn_*)
"""
import glob
import json
import os
import re
import sys

import pandas as pd

DATA = os.environ.get("LUMM_DATA", os.path.join(os.environ.get("LUMM_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "data"))
MAZE = "VSP_maze_task_main_original"
MAZE_TF = "VSP_maze_trainfmt"  # same mazes, ThinkMorph training-format prompt (scripts/tm_maze_trainfmt.py)


def is_maze(name):
    return name in (MAZE, MAZE_TF)

_tsv_cache = {}


def tsv(name):
    if name not in _tsv_cache:
        _tsv_cache[name] = pd.read_csv(os.path.join(DATA, "LMUData", f"{name}.tsv"), sep="\t")
    return _tsv_cache[name]


def prose_match(tail, row):
    """Unique option whose text appears in the tail (or vice versa for short tails)."""
    letters = [L for L in ["A", "B", "C", "D", "E", "F"] if pd.notna(row.get(L, None))]
    if not letters:
        return ""
    t = (tail or "").strip().lower()
    if not t:
        return ""
    hits = [L for L in letters if str(row[L]).strip().lower() and str(row[L]).strip().lower() in t]
    return hits[0] if len(hits) == 1 else ""


def num_close(pred, gold, rtol=0.05):
    """Official ChartQA scoring: numeric match within 5% relative tolerance."""
    try:
        p = float(str(pred).replace(",", "").replace("%", "").strip())
        g = float(str(gold).replace(",", "").replace("%", "").strip())
    except (ValueError, TypeError):
        return False
    return abs(p - g) <= rtol * max(abs(g), 1e-9)


# --- maze scoring (same as rescore_vsp.py) ---
def extract_boxed(t):
    t = (t or "").replace("\x08", "\\b")
    m = re.findall(r"\\{1,2}boxed\{([RLUD](?:\s*,\s*[RLUD])*)\}", t)
    return re.sub(r"\s+", "", m[-1].strip()).strip(",") if m else None


def maze_ok(row, path):
    grid = re.findall(r"'([^']+)'", row["maze_map"])
    size = int(row["maze_size"])
    if not path:
        return False
    sp = gp = None
    for r, rw in enumerate(grid):
        for c, ch in enumerate(rw):
            if ch == "S":
                sp = (r, c)
            elif ch == "G":
                gp = (r, c)
    if not sp or not gp:
        return False
    cur = list(sp)
    for mv in path.replace(",", ""):
        r, c = cur
        d = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}.get(mv)
        if d is None:
            return False
        nr, nc = r + d[0], c + d[1]
        if not (0 <= nr < size and 0 <= nc < size):
            return False
        cur = [nr, nc]
        if grid[nr][nc] == "H":
            return False
    return tuple(cur) == gp


# separators as one unambiguous class: the earlier r"[RLUD](?:\s*,?\s*[RLUD])*" backtracked
# exponentially on moves split by several spaces (ThinkMorph outputs; scoring hung for hours)
_MOVES = r"[RLUD](?:[\s,]*[RLUD])*"


def extract_moves_lenient(t):
    """Answers in a final-answer position only, for models that ignore \\boxed:
    \\boxed{moves} (commas optional); else a last non-empty line (think/answer tags stripped) that is nothing
    but moves ("DR", "L, L, U", "<answer>R</answer>"); else the last <answer>moves.
    Prose like "The sequence of moves is U, L." is NOT accepted: it is how outputs cut off
    mid-reasoning (image budget / direct mode) end, i.e. a plan, not a final answer."""
    t = t or ""
    b = re.findall(r"\\{1,2}boxed\{\s*([RLUD][RLUD,\s]*)\}", t.replace("\x08", "\\b"))
    if b:  # also \boxed{RRDRR} / \boxed{DDD,L}, which the strict comma-separated regex rejects
        return re.sub(r"[\s,]", "", b[-1])
    lines = [ln.strip() for ln in re.sub(r"</?(?:think|answer)>", "\n", t).splitlines() if ln.strip()]
    if lines and re.fullmatch(rf"({_MOVES})[\s.]*", lines[-1]):
        return re.sub(r"[\s,.]", "", lines[-1])
    m = re.findall(rf"<answer>\s*({_MOVES})\s*(?:</answer>|$)", t)
    return re.sub(r"[\s,]", "", m[-1]) if m else None


_FINAL_PREFIX = re.compile(r"^(therefore,?\s*)?(the\s+)?(final\s+)?answer\s*(is|:)\s*", re.I)


def final_answer_line(t):
    """Extra match template, tried only after the existing extraction failed: the final answer
    written as plain text after </think> (SenseNova: "</think>\\n\\n2.88"), i.e. the last
    non-empty line of the post-think segment, minus a leading "the final answer is"."""
    seg = re.sub(r"<image\d*>", "", (t or "").split("</think>")[-1])
    lines = [ln.strip() for ln in seg.splitlines() if ln.strip()]
    if not lines:
        return ""
    a = _FINAL_PREFIX.sub("", lines[-1]).strip().rstrip(".").strip().strip('"*')
    return a if len(a) <= 40 else ""


def chartqa_match(pred, gold):
    """Official ChartQA relaxed accuracy: 5% numeric tolerance, else case-insensitive exact."""
    return bool(pred) and (num_close(pred, gold) or pred.strip().lower() == str(gold).strip().lower())


def load_records(d):
    """bench -> idx -> record. Duplicates (worker-count changes) resolve deterministically:
    first non-error record in sorted file order. "base+overlay" (e.g. sn_x_standard+sn_x_standard_img8,
    see sn_capped_rerun.sh): overlay's non-error records replace base's for the same idx."""
    if "+" in os.path.basename(d):
        base, over = d.rsplit("+", 1)
        recs = load_records(base)
        for b, by_idx in load_records(os.path.join(os.path.dirname(base), over)).items():
            recs.setdefault(b, {}).update({i: r for i, r in by_idx.items() if "error" not in r})
        return recs
    recs = {}
    for f in sorted(glob.glob(os.path.join(d, "*_worker*.jsonl"))):
        b = os.path.basename(f).rsplit("_worker", 1)[0]
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cur = recs.setdefault(b, {}).get(rec["idx"])
            if cur is None or ("error" in cur and "error" not in rec):
                recs[b][rec["idx"]] = rec
    return recs


def score_dir(d):
    out = {}
    for b, by_idx in load_records(d).items():
        bench = out.setdefault(b, {"n": 0, "strict": 0, "rescued": 0, "errors": 0})
        df = tsv(b)
        for rec in by_idx.values():
            bench["n"] += 1
            bench["errors"] += "error" in rec
            if is_maze(b):
                row = df.iloc[rec["idx"]]
                if maze_ok(row, extract_boxed(rec.get("output_tail"))):
                    bench["strict"] += 1
                elif maze_ok(row, extract_moves_lenient(rec.get("output_tail"))):
                    bench["rescued"] += 1
                continue
            if rec.get("ok"):
                bench["strict"] += 1
            elif b.startswith("ChartQA"):
                gold = str(df.iloc[rec["idx"]].get("answer", "")).strip()
                if num_close(rec.get("pred"), rec.get("gold")):
                    bench["rescued"] += 1
                elif chartqa_match(final_answer_line(rec.get("output_tail")), gold):
                    bench["rescued"] += 1
            elif not rec.get("pred"):
                row = df.iloc[rec["idx"]]
                gold = str(row.get("answer", "")).strip().upper()
                if gold and prose_match(rec.get("output_tail"), row) == gold:
                    bench["rescued"] += 1
    return out


def main():
    dirs = sys.argv[1:] or sorted(glob.glob("results/sn_*"))
    for d in dirs:
        out = score_dir(d)
        if not out:
            continue
        print(f"== {os.path.basename(d)}  ({sum(v['n'] for v in out.values())} items)")
        s_accs, p_accs = [], []
        for b in sorted(out):
            v = out[b]
            s = 100 * v["strict"] / v["n"]
            p = 100 * (v["strict"] + v["rescued"]) / v["n"]
            s_accs.append(s)
            p_accs.append(p)
            extra = f"  (+relax {p:.1f}%, rescued {v['rescued']})" if v["rescued"] else ""
            extra += f"  ! {v['errors']} error rows" if v["errors"] else ""
            print(f"  {b:<28} {v['strict']:>4}/{v['n']:<4} = {s:5.1f}%{extra}")
        if len(out) == 11:
            print(f"  {'MACRO':<28} strict {sum(s_accs)/11:.2f}%   +relax {sum(p_accs)/11:.2f}%")


if __name__ == "__main__":
    main()
