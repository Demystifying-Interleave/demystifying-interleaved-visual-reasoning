"""Judge-free answer extraction for VLMEvalKit_Thinkmorph predictions of thinking models.

Without a GPT judge the kit falls back to exact matching on the WHOLE output; for a thinking model the output
starts with a long <think> block full of option letters, so most items "fail in prefetch" and score as wrong
(Bagel think on BLINK_Jigsaw: 72/150 unparsed, 33% on a 2-way task). The paper uses GPT-5 to extract the answer
there. This script keeps the kit's scoring untouched and only changes what it reads: the final answer after the
last </think> (and the content of a final <answer>...</answer> if present), falling back to the full output when
that is empty. The rewritten predictions go to <work_dir>/<model>_postthink/<eval_id>/, then run the kit's eval
(mode eval, --judge exact_matching) on that model name.
  python scripts/kit_postthink.py <work_dir> <model> [<eval_id>]
"""
import glob
import os
import re
import sys

import pandas as pd

_ANS = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S | re.I)


def final_answer(text):
    t = "" if pd.isna(text) else str(text)
    tags = _ANS.findall(t)
    if tags and tags[-1].strip():
        return tags[-1].strip()
    if "</think>" in t:
        tail = t.rsplit("</think>", 1)[1].strip()
        if tail:
            return tail
    return t


def main():
    work, model = sys.argv[1], sys.argv[2]
    roots = sorted(glob.glob(os.path.join(work, model, "T*")))
    src = os.path.join(work, model, sys.argv[3]) if len(sys.argv) > 3 else roots[-1]
    dst = os.path.join(work, model + "_postthink", os.path.basename(src))
    os.makedirs(dst, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(src, f"{model}_*.xlsx"))):
        ds = os.path.basename(f)[len(model) + 1:-5]
        if "_" in ds and any(ds.endswith(s) for s in ("_result", "_results", "_score")):
            continue  # kit's own eval outputs, not predictions
        d = pd.read_excel(f)
        changed = 0
        for i, p in d["prediction"].items():
            a = final_answer(p)
            changed += a != ("" if pd.isna(p) else str(p))
            d.at[i, "prediction"] = a
        out = os.path.join(dst, f"{model}_postthink_{ds}.xlsx")
        d.to_excel(out, index=False)
        print(f"{ds}: {len(d)} rows, {changed} rewritten -> {out}")


if __name__ == "__main__":
    main()
