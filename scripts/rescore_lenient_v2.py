"""Offline lenient re-scoring of MC benchmarks (diagnostic, 2026-11-22). Strict scoring (the
stored `ok`) takes the <answer> tag; two failure modes seen in the v2 Show-o2 / VILA-U runs:
  1. the tag holds a letter that is not an option (VILA-U copies the prompt's example
     "<answer>C</answer>" even on 2-option questions, after writing "the answer is: A");
  2. option texts stored as floats ("3.0") never match a numeric answer ("3").
Lenient: if the strict pred is not a valid option letter, take the last "answer is (X)"
with X a valid letter in output_tail, else map the tag/answer text onto option texts with
numbers normalised. Only output_tail (last 500 chars) is available.

Usage: python rescore_lenient_v2.py <results_dir>...
"""
import collections
import glob
import json
import os
import re
import sys

import pandas as pd

ROOT = os.environ.get("LMUData", os.path.join(os.environ.get("LUMM_ROOT", "."), "data", "LMUData"))
_tsv = {}


def norm(v):
    s = str(v).strip().lower()
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else s
    except ValueError:
        return s.rstrip(".")


def lenient(r, row):
    letters = [L for L in "ABCDEF" if pd.notna(row.get(L, None))]
    pred = str(r.get("pred", "")).strip()
    if pred in letters:
        return pred
    tail = str(r.get("output_tail", ""))
    m = re.findall(r"answer is[:\s]*\(?([A-F])\b[).]?", tail)
    m = [x for x in m if x in letters]
    if m:
        return m[-1]
    texts = {L: norm(row[L]) for L in letters}
    cands = [pred.lower()] + [norm(x) for x in re.findall(r"answer is[:\s]*([^.\n<]+)", tail, re.I)]
    for c in cands:
        c = norm(c)
        hit = [L for L, t in texts.items() if t == c]
        if len(hit) == 1:
            return hit[0]
    return pred


for d in sys.argv[1:]:
    files = collections.defaultdict(list)
    for f in glob.glob(os.path.join(d, "*_worker*.jsonl")):
        files[re.sub(r"_worker\d+\.jsonl$", "", os.path.basename(f))].append(f)
    out = []
    for b in sorted(files):
        if b not in _tsv:
            _tsv[b] = pd.read_csv(os.path.join(ROOT, f"{b}.tsv"), sep="\t")
        df = _tsv[b]
        if not any(pd.notna(df.iloc[0].get(L, None)) for L in "ABCD"):
            continue
        rows = [json.loads(l) for f in files[b] for l in open(f, encoding="utf-8") if l.strip()]
        s = sum(r.get("ok") is True for r in rows)
        l = sum(lenient(r, df.iloc[r["idx"]]) == r["gold"] for r in rows)
        out.append(f"{b} {100*s/len(rows):.1f}->{100*l/len(rows):.1f}")
    print(f"{os.path.basename(d.rstrip('/'))}: " + " | ".join(out))
