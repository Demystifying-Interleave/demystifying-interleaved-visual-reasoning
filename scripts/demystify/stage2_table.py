"""Markdown tables from analyze_intervene.py --json files, in the docs/results_inspire.md Stage 2 format
(Δ lenient accuracy vs gen, points; * p<0.05 McNemar), plus a cross-model summary of selected conditions.
    python3 scripts/demystify/stage2_table.py NAME=file.json [NAME=file.json ...] [--summary black,gray,skip,other,latent]
"""
import json
import sys
from collections import defaultdict

ORDER = ["MMVP", "VStarBench", "VisPuzzle", "ChartQA_h_bar", "ChartQA_v_bar", "CV-Bench-2D", "CV-Bench-3D",
         "BLINK", "BLINK_Jigsaw", "SAT_circular", "VSP_maze_task_main_original"]
SHORT = {"MMVP": "MMVP", "VStarBench": "V*", "VisPuzzle": "VisPuzzle", "ChartQA_h_bar": "ChartQA h",
         "ChartQA_v_bar": "ChartQA v", "CV-Bench-2D": "CVB 2D", "CV-Bench-3D": "CVB 3D", "BLINK": "BLINK",
         "BLINK_Jigsaw": "Jigsaw", "SAT_circular": "SAT", "VSP_maze_task_main_original": "Maze"}
MAZE = "VSP_maze_task_main_original"


def load(path):
    R = defaultdict(dict)
    for r in json.load(open(path)):
        R[r["bench"]][r["cond"]] = r
    return R


def table(name, R):
    conds = sorted({c for b in R.values() for c in b} - {"gen"})
    out = [f"**Stage 2 {name}** (Δ lenient accuracy vs gen, points; \\* p<0.05 McNemar)", "",
           "| Benchmark | with image / traced | paired | gen | " + " | ".join(conds) + " |",
           "|---|--:|--:|--:|" + "--:|" * len(conds)]
    for b in [b for b in ORDER if b in R] + sorted(set(R) - set(ORDER)):
        g = R[b]["gen"]
        cells = []
        for c in conds:
            r = R[b].get(c)
            cells.append("—" if r is None else f"{r['acc'] - g['acc']:+.1f}" + ("\\*" if r["p"] is not None and r["p"] < 0.05 else ""))
        out.append(f"| {SHORT.get(b, b)} | {g['with_image']} / {g['traced']} | {g['n']} | {g['acc']:.1f} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def summary(models, conds):
    out = ["| model | " + " | ".join(f"{c} (10 non-maze)" for c in conds) + " | " + " | ".join(f"{c} (maze)" for c in conds) + " | maze n |",
           "|---|" + "--:|" * (2 * len(conds) + 1)]
    for name, R in models.items():
        nm = [b for b in R if b != MAZE]
        avg = [sum(R[b][c]["acc"] - R[b]["gen"]["acc"] for b in nm if c in R[b]) / max(1, sum(c in R[b] for b in nm)) for c in conds]
        mz = []
        for c in conds:
            r = R.get(MAZE, {}).get(c)
            mz.append("—" if r is None else f"{r['acc'] - R[MAZE]['gen']['acc']:+.1f}" + ("\\*" if r["p"] < 0.05 else ""))
        out.append(f"| {name} | " + " | ".join(f"{a:+.1f}" for a in avg) + " | " + " | ".join(mz) + f" | {R.get(MAZE, {}).get('gen', {}).get('n', '—')} |")
    return "\n".join(out)


def main():
    args = sys.argv[1:]
    conds = ["black", "skip", "noise", "other", "latent"]
    if "--summary" in args:
        k = args.index("--summary"); conds = args[k + 1].split(","); args = args[:k] + args[k + 2:]
    models = {}
    for a in args:
        name, path = a.split("=", 1)
        models[name] = load(path)
        print(table(name, models[name]), "\n")
    print("Mean Δ vs gen over the 10 non-maze benchmarks, and the maze Δ (\\* p<0.05):\n")
    print(summary(models, conds))


if __name__ == "__main__":
    main()
