"""Score VLMEvalKit_Thinkmorph's VQA benches without an OpenAI key (imported by tm_official_bagel.py when
KIT_NOJUDGE=1; the kit's own code is not edited).

- VSP_maze_task_main_original: the kit's scorer is pure regex + maze simulation (its GPT fallback is commented
  out), it only asserts that a judge works. A dummy judge passes that assert -> identical to the paper's scoring.
- ChartQA_h/v_bar: the kit takes the text inside <answer>...</answer> when present (no GPT), else asks GPT to
  extract the answer, then scores relaxed accuracy. The GPT step is replaced by: the final answer after the last
  </think>, its last non-empty line, minus a leading "the (final) answer is". Only items without <answer> tags
  are affected; reported as "no-GPT" numbers.
MCQ benches need nothing here: --judge exact_matching, with kit_postthink.py for thinking outputs.
"""
import re

import vlmeval.dataset.image_vqa as iv
import vlmeval.dataset.utils.refocus as rf

_PREFIX = re.compile(r"^(therefore,?\s*)?(so,?\s*)?(the\s+)?(final\s+)?answer\s*(is|:)\s*", re.I)


class DummyJudge:
    def working(self):
        return True

    def generate(self, *a, **k):
        return ""


def build_judge(**kwargs):
    return DummyJudge()


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_YESNO = re.compile(r"^(yes|no)\b", re.I)
_CUE = re.compile(r".*\b(?:is|was|are|were|be|by|equals|of)\b|.*[:=]", re.I | re.S)
_TCUE = re.compile(r".*\b(?:is|was|are|were|represents?|shows?|corresponds? to)\s+|.*:\s*", re.I | re.S)


def _rule_extract(a):
    """Rule version of the kit's GPT extraction prompt (build_extract_prompt): only the answer, numeric answers
    without units or symbols (%, currency, 'k'). For a sentence: the number after the last is/was/by/of/:/=, else
    the only number, else the last one; a text sentence -> the phrase after the last is/represents/:."""
    m = _YESNO.match(a)
    if m:
        return m.group(1).capitalize()
    nums = _NUM.findall(a)
    if not nums:  # text answer: the phrase after the last "is / represents / :" in a sentence
        cue = _TCUE.match(a) if len(a.split()) > 2 else None
        rest = re.sub(r"^(the|a|an)\s+", "", a[cue.end():].strip(), flags=re.I).strip(" .\"'*") if cue else ""
        return rest or a
    if len(a.split()) > 1:
        cue = _CUE.match(a)
        after = _NUM.findall(a[cue.end():]) if cue else []
        n = after[0] if after else nums[0] if len(nums) == 1 else nums[-1]
    else:
        n = nums[0]
    return n.replace(",", "")


def Refocus_extract_answer(line, model):
    t = str(line["prediction"]).replace("Round_0:", " ").replace("Round_1:", " ")
    if "<answer>" in t and "</answer>" in t:  # kit's own branch, unchanged
        return {"extracted_ans": t.split("<answer>")[1].split("</answer>")[0]}
    seg = t.rsplit("</think>", 1)[-1]
    lines = [ln.strip() for ln in seg.splitlines() if ln.strip()]
    a = _PREFIX.sub("", lines[-1]).strip().rstrip(".").strip().strip('"*') if lines else ""
    return {"extracted_ans": _rule_extract(a)}


Refocus_extract_answer.__module__ = rf.__name__  # pool.map pickles it by reference -> resolve to this patch
DummyJudge.__module__ = __name__
iv.build_judge = build_judge
rf.Refocus_extract_answer = Refocus_extract_answer
