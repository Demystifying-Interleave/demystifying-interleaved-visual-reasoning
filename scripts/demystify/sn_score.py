"""Score a SenseNova replay continuation exactly like Stage 1 (aggregate_sn.score_dir), from the text
alone: strict = eval-time ok, relax = + the uniform rescues, key = normalized answer for flip rates.
"""
import sys
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aggregate_sn as A  # noqa: E402
from eval_sensenova_fast import extract_pred  # noqa: E402

Score = namedtuple("Score", "strict relax key")


def score(bench, cont, row):
    cont = cont or ""
    if A.is_maze(bench):
        strict_path = A.extract_boxed(cont)
        if A.maze_ok(row, strict_path):
            return Score(True, True, strict_path.replace(",", ""))
        path = A.extract_moves_lenient(cont)
        return Score(False, A.maze_ok(row, path), (path or strict_path or "").replace(",", ""))
    gold = str(row.get("answer", "")).strip().upper()
    pred = extract_pred(cont, row)
    strict = bool(gold) and pred == gold
    if strict:
        return Score(True, True, pred)
    if bench.startswith("ChartQA"):
        line = A.final_answer_line(cont)
        relax = A.num_close(pred, gold) or A.chartqa_match(line, str(row.get("answer", "")).strip())
        return Score(False, bool(relax), (pred or line).strip().lower())
    if not pred:
        rescued = A.prose_match(cont, row)
        return Score(False, bool(gold) and rescued == gold, rescued)
    return Score(False, False, pred)
