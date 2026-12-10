"""Post-hoc VSP_maze scorer (port of the 06-22 .rescore_vsp.py used for the Bagel
big table): extract the \\boxed{R,L,U,D} path from output_tail, simulate it on
maze_map. ok stays null in the eval JSONLs for this dataset by design.

Usage: python rescore_vsp.py <results_dir>... [--lenient]
--trainfmt scores VSP_maze_trainfmt_* files instead (same TSV rows, training-format prompt).
--lenient additionally tries the last bare U/D/L/R comma sequence when no \\boxed
is present (diagnostic only — big-table numbers use strict boxed extraction).
"""
import glob
import json
import os
import re
import sys

import pandas as pd

TSV = os.path.join(
    os.environ.get("LUMM_DATA", os.path.join(os.environ.get("LUMM_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "data")),
    "LMUData/VSP_maze_task_main_original.tsv",
)
df = pd.read_csv(TSV, sep="\t")


def extract_boxed(t):
    t = t.replace("\x08", "\\b")
    m = re.findall(r"\\{1,2}boxed\{([RLUD](?:\s*,\s*[RLUD])*)\}", t)
    return re.sub(r"\s+", "", m[-1].strip()).strip(",") if m else None


def extract_bare(t):
    m = re.findall(r"\b([UDLR](?:\s*,\s*[UDLR])+)\b", t)
    return re.sub(r"\s+", "", m[-1].strip()).strip(",") if m else None


def validate(maze_map, path, size):
    grid = re.findall(r"'([^']+)'", maze_map) if isinstance(maze_map, str) else maze_map
    if not path:
        return False
    sp = gp = None
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "S":
                sp = (r, c)
            elif ch == "G":
                gp = (r, c)
    if not sp or not gp:
        return False
    cur = list(sp)
    for mv in path.upper().replace(",", ""):
        r, c = cur
        if mv == "U":
            if r == 0:
                return False
            cur[0] -= 1
        elif mv == "D":
            if r == size - 1:
                return False
            cur[0] += 1
        elif mv == "L":
            if c == 0:
                return False
            cur[1] -= 1
        elif mv == "R":
            if c == size - 1:
                return False
            cur[1] += 1
        else:
            return False
        if grid[cur[0]][cur[1]] == "H":
            return False
    return tuple(cur) == gp


def main():
    lenient = "--lenient" in sys.argv
    bench = "VSP_maze_trainfmt" if "--trainfmt" in sys.argv else "VSP_maze_task_main_original"
    for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
        n = hit = nb = hitl = 0
        by_size = {}  # maze_size -> [n, solved]; the TSV is ordered by size (3..8, 100 rows each), so a
        # MAX_ITEMS-sampled run only covers the small mazes — always read the breakdown before comparing runs
        for f in glob.glob(os.path.join(d, f"{bench}_worker*.jsonl")):
            for line in open(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                txt = rec.get("output_tail") or ""
                row = df.iloc[rec["idx"]]
                size = int(row["maze_size"])
                n += 1
                b = by_size.setdefault(size, [0, 0])
                b[0] += 1
                p = extract_boxed(txt)
                if p is None:
                    nb += 1
                    if lenient:
                        p2 = extract_bare(txt)
                        if p2 and validate(row["maze_map"], p2, size):
                            hitl += 1
                    continue
                if validate(row["maze_map"], p, size):
                    hit += 1
                    b[1] += 1
        acc = 100 * hit / n if n else 0
        line = f"{os.path.basename(d)}: n={n} boxed_ok={hit} acc={acc:.1f}% no_boxed={nb}"
        if lenient:
            line += f" | lenient extra solved={hitl} (acc would be {100 * (hit + hitl) / n:.1f}%)"
        print(line)
        print("  by maze_size: " + "  ".join(
            f"{s}x{s} {100 * v[1] / v[0]:.0f}% ({v[1]}/{v[0]})" for s, v in sorted(by_size.items())))


if __name__ == "__main__":
    main()
