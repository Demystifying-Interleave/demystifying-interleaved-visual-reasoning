"""ThinkMorph maze in its training format, for the paper-alignment runs (user 2026-11-19).

The official kit's VSP prompt shows three images (legend, worked example maze, test maze) and ThinkMorph
answers about the example maze (3% on 600). ThinkMorph's Spatial_Navigation training items are one maze
image + the instruction below (verbatim from ThinkMorph/Spatial_Navigation; our prep only prefixes the
think-format system prompt, which the kit's "thinkmorph" model adds itself). The paper's VSP "custom
prompt" is not released; this is the closest reconstruction.

  build: python scripts/tm_maze_trainfmt.py build <LMUData dir>   -> VSP_maze_trainfmt.tsv (test maze only)
  score: python scripts/tm_maze_trainfmt.py score <pred.xlsx> [<pred.xlsx> ...]
         official frozen_lake scoring (\\boxed regex + path simulation; its GPT fallback is commented out
         upstream), run offline so it needs no judge key.
"""
import ast
import sys
from pathlib import Path

import pandas as pd

NAME = "VSP_maze_trainfmt"
SRC = "VSP_maze_task_main_original"
MAZE_Q = ("You are a maze solver. Your goal is to guide a player from the start to the goal on a grid map while "
          "avoiding holes. The player can move one square at a time in the directions left (L), right (R), up (U), "
          "or down (D). The frozen lake is not slippery; the player will always move in the intended direction. "
          "Moving off the edge or falling into a hole results in failure. Reaching the goal means success.\n\n"
          "Provide your solution as a sequence of moves wrapped in \\boxed{{}}, such as \\boxed{L,R,U,D}. "
          "The moves should be comma-separated.")


def build(root):
    root = Path(root)
    df = pd.read_csv(root / f"{SRC}.tsv", sep="\t")
    df["image"] = [ast.literal_eval(x)[-1] if str(x).lstrip().startswith("[") else x for x in df["image"]]
    df["question"] = MAZE_Q
    out = root / f"{NAME}.tsv"
    df.to_csv(out, sep="\t", index=False)
    print(f"wrote {out}: {len(df)} rows, columns {list(df.columns)}")


def score(paths):
    kit = Path(__file__).resolve().parents[2] / "third_party" / "VLMEvalKit_Thinkmorph_upstream"
    sys.path.insert(0, str(kit))
    from vlmeval.dataset.utils.frozen_lake import extract_path_from_response, validate_path
    for p in paths:
        d = pd.read_excel(p)
        hit = no_box = 0
        for _, r in d.iterrows():
            path = extract_path_from_response(str(r["prediction"]))
            no_box += path is None
            hit += bool(path) and validate_path(r["maze_map"], path, int(r["maze_size"]))
        print(f"{p}: {hit}/{len(d)} = {100 * hit / len(d):.1f}%  (no \\boxed path: {no_box})")


if __name__ == "__main__":
    {"build": lambda: build(sys.argv[2]), "score": lambda: score(sys.argv[2:])}[sys.argv[1]]()
