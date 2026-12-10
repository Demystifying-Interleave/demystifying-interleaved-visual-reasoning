"""Score the extended benchmarks (scripts/data/build_bench_tsv.py) from eval_thinkmorph_fast.py result dirs.

Items are scored JUDGE_THREADS (default 16) at a time.
Final answer = the last <answer>...</answer> in the output (else, after </think> if present, the last \\boxed{},
else the last line), then by
answer_type:
  mc              option letter (case-insensitive; "(B)", "B. text" accepted); else the last "answer is (x)" in the
                  whole output (said_letter)
  mc_text         paper-2 protocol (why-grounding parse_mcq_index): option letter, else the exact normalised option text,
                  else (ours, every mode alike) the mc said_letter fallback
  int             first integer of the answer == gold
  yn              yes / no (vlmtunnel's _extract_yes_no_answer rule)
  braced          vlmtunnel: text inside {...} (else the answer) == gold, case-insensitive
  exact           VisWorld ballgame: boxed/answer string == gold
  judge           BabyVision blank answers: exact after normalisation, else the official LLM judge prompt
  visworld_multihop  letter if gold is a letter, else VisWorld's VERIFIER_PROMPT through the LLM judge
  visworld_maze   official wall_judge (score 1.0 = reaches the goal without crossing walls)
  visworld_sokoban  official sokoban_compute_reward == 1
  brickvision_point  official brickvision.evaluate.score_xy_reply on the final answer (exactly one point per target,
                  each inside its mask)
  mira            MIRA acc.py: normalised exact match on the <answer> content, else its LLM judge prompt
LLM judge: the local CLIProxyAPI (OpenAI-compatible, key read at runtime from its config), cached per result dir.

  python scripts/score_ext_bench.py results/<run>_<mode> [more dirs]   # per bench + per category accuracy
"""
import ast
import glob
import json
import os
import re
import sys
import urllib.request
from collections import defaultdict

import pandas as pd

csv = __import__("csv")
csv.field_size_limit(sys.maxsize)
ROOT = os.environ.get("LUMM_ROOT", "./lumm_root")
LMU = os.environ.get("LMUData", f"{ROOT}/data/LMUData")
VW = f"{ROOT}/third_party/bench_code/Reasoning-Visual-World/eval"
CLIPROXY = "./openai_proxy.yaml"
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-6-luna")

BABY_JUDGE = open(f"{ROOT}/third_party/bench_code/BabyVision/babyvision_eval/utils.py").read().split('LLM_JUDGE_PROMPT = """', 1)[1].split('"""', 1)[0]
VW_VERIFIER = ("You are an AI assistant who will help me to tell if a model response matches with the groundtruth answer "
               "of a question. Semantic equivalence and reasonable paraphrases are acceptable. The decision are only Yes / No. \n"
               "If the model response correctly state the groundtruth answer, output Yes. Otherwise, output No. \n"
               "QUESTION: {}\nGROUNDTRUTH ANSWER: {}\nMODEL RESPONSE: {}; \nPlease make your decision based on the above information. ")


def final_answer(text):
    text = text or ""
    m = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    if m:
        return re.sub(r"^(?:\s*<answer>)+", "", m[-1]).strip()  # "<answer><answer>d</answer>"
    if "</think>" in text:  # SenseNova protocol: the final answer follows </think>
        text = text.split("</think>")[-1] or text
    i = text.rfind("\\boxed{")
    if i >= 0:
        d, j = 0, i + 6
        for k in range(j, len(text)):
            d += {"{": 1, "}": -1}.get(text[k], 0)
            if d == 0:
                return text[j + 1:k].strip()
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return lines[-1].strip() if lines else ""


def mc_letter(a):
    """Option letter of a final answer: a bare / leading letter ("B", "(C) text", "B. text"); else the last
    "answer is X" in prose; else the last standalone capital A-P (the pronoun "I" excluded)."""
    a = a.strip()
    m = re.match(r"^\(?([A-Pa-p])\)?(?:[\.\):]|\s*$)", a)
    if m:
        return m.group(1).upper()
    said = re.findall(r"answer\s*(?:is|:)?\s*(?:option\s*)?\(?([A-P])\b", a, re.I)
    if said:
        return said[-1].upper()
    cands = [x.group(1) for x in re.finditer(r"\b([A-P])\b", a) if not (x.group(1) == "I" and re.match(r"I\s+[a-z']", a[x.start():]))]
    return cands[-1] if cands else ""


def said_letter(text):
    """Fallback (every mode alike) when the final-answer region has no option letter, e.g. ThinkMorph --direct writing
    "... the correct answer is: (d) white table.</think><point>...</point>": the last "answer is (x)" / "answer is X"
    anywhere in the output (a lowercase letter only in parentheses, so "the answer is a cup" is not "A")."""
    m = re.findall(r"(?i:answer\s*(?:is|:)\s*:?\s*(?:option\s*)?)(?:\(([A-Pa-p])\)|([A-HJ-P]|I(?!\s+[a-z']))\b)", text or "")
    return (m[-1][0] or m[-1][1]).upper() if m else ""


def answered(row, rec):
    """Did the output contain a parseable final answer (mc letter / integer / yes-no)? Other types: True."""
    at, tail = row["answer_type"], rec.get("output_tail", "") or ""
    a = final_answer(tail)
    if at == "mc":
        return bool(mc_letter(a) or said_letter(tail))
    if at == "mc_text":
        n = max(len(json.loads(row["meta"])["options"]), 2)
        return any(score(dict(row, answer=g), rec) for g in "ABCDEFGHIJKLMNOP"[:n])
    if at == "int":
        return first_int(a) is not None
    if at == "yn":
        return yes_no(a) is not None
    return True


def first_int(a):
    m = re.search(r"-?\d[\d,]*", a)
    return int(m.group(0).replace(",", "")) if m else None


def yes_no(a):
    t = a.lower()
    if re.search(r"\byes\b", t):
        return "yes"
    if re.search(r"\bno\b", t):
        return "no"
    return t.strip()


_judge_cache, _judge_path = {}, None
_judge_lock = __import__("threading").Lock()
THREADS = int(os.environ.get("JUDGE_THREADS", "16"))  # items scored concurrently (LLM judge calls are slow)


class JudgeUnavailable(RuntimeError):
    pass


def llm_yes(prompt, raw=False):
    """True/False from the LLM judge (cached by prompt); raw=True returns the reply text."""
    ck = ("raw:" if raw else "") + prompt
    if ck in _judge_cache:
        return _judge_cache[ck]
    try:
        cfg = open(CLIPROXY).read()
        key = re.search(r"api-keys:\s*\n\s*-\s*\"?([^\"\n]+)\"?", cfg).group(1).strip()
        port = re.search(r"^\s*port:\s*(\d+)", cfg, re.M).group(1)
    except (OSError, AttributeError) as exc:
        raise JudgeUnavailable("Could not load the CLIProxyAPI configuration") from exc
    body = json.dumps({"model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for a in range(6):
        try:
            out = json.load(op.open(req, timeout=300))["choices"][0]["message"]["content"].strip().lower()
            break
        except Exception:
            __import__("time").sleep(5 * (a + 1))
    else:
        raise JudgeUnavailable("CLIProxyAPI did not return a verdict after six attempts")
    v = out if raw else (out.startswith("true") or out.startswith("yes") or ("true" in out and "false" not in out))
    with _judge_lock:
        _judge_cache[ck] = v
        if _judge_path:
            with open(_judge_path, "a") as f:
                f.write(json.dumps({"p": ck, "v": v}) + "\n")
    return v


def norm_blank(s):
    return re.sub(r"[\s\(\)\[\]\{\}\.]", "", s.lower().replace("row", "").replace("column", ","))


def score(row, rec):
    at, gold = row["answer_type"], str(row["answer"])
    tail = rec.get("output_tail", "") or ""
    a = final_answer(tail)
    if at == "mc" or (at == "visworld_multihop" and re.fullmatch(r"[A-D]", gold)):
        return (mc_letter(a) or said_letter(tail)) == gold.upper()
    if at == "mc_text":
        opts = json.loads(row["meta"])["options"]
        c = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\s*\{([^{}]*)\}", r"\1", a).strip().strip("*").strip()
        m = re.match(r"^\(?\s*([a-zA-Z])\s*[\)\.:]?(?:\s+.*)?$", c, re.S) or re.match(r"^\[\s*([a-zA-Z])\s*[,\]]", c)
        if m and 0 <= "abcdefghijklmnop".find(m.group(1).lower()) < max(len(opts), 2):
            return m.group(1).upper() == gold.upper()
        nrm = lambda x: re.sub(r"[^a-z0-9 /]", "", x.lower()).strip()
        hits = [k for k, o in enumerate(opts) if o and nrm(o) == nrm(c)]
        if hits:
            return "ABCDEFGHIJKLMNOP"[hits[0]] == gold.upper()
        s = said_letter(tail)  # same fallback as mc
        return bool(s) and "ABCDEFGHIJKLMNOP".find(s) < max(len(opts), 2) and s == gold.upper()
    if at == "int":
        return first_int(a) == int(float(gold))
    if at == "yn":
        return yes_no(a) == gold.lower()
    if at == "braced":
        m = re.search(r"\{+([^{}]+)\}+", a) or re.search(r"\{+([^{}]+)\}+", tail[-300:])
        v = m.group(1) if m else a
        return v.strip().lower() == gold.strip().lower()
    if at == "exact":
        return a.strip() == gold.strip()
    if at == "judge":
        if not a:
            return False
        if norm_blank(a) == norm_blank(gold):
            return True
        q = row["question"].replace("<IMG>", "") + "\nThink about the question and give your final answer in \\boxed{Answer} format."
        return llm_yes(BABY_JUDGE.format(question=q, groundtruth=gold, modeloutput=a))
    if at == "visworld_multihop":
        q = json.loads(row["meta"])["prompt"]
        return llm_yes(VW_VERIFIER.format(q.replace("\n", " "), gold, a or tail[-500:]))
    if at == "visworld_maze":
        from maze import wall_judge
        resp = a if "<point>" in a else tail
        img = row["image"] if not str(row["image"]).startswith("[") else ast.literal_eval(row["image"])[0]
        return wall_judge(resp, img, gold, maze_size="5")[0] == 1.0
    if at == "visworld_sokoban":
        from sokoban import sokoban_compute_reward
        board = json.loads(json.loads(json.loads(row["meta"])["extra_info"])["board"])
        resp = a if "\\bbox{" in a else tail
        return sokoban_compute_reward(resp, None, board) == 1.0
    if at == "brickvision_point":
        from pathlib import Path
        from brickvision.evaluate import score_xy_reply
        m = json.loads(row["meta"])
        d = Path(f"{ROOT}/data/bench_raw/brickvision/restyled/{m['task']}")
        item = _brick_items(d)[m["scene_id"]]
        return bool(score_xy_reply(a, item, d)["exact_ok"])
    if at == "mira_dice2":  # acc.py parse_rolling_dice_two_answer: (red|black|same, last integer)
        g1, g2 = gold.split("|")
        m = re.search(r"\b(red|black|same)\b", a, re.I)
        nums = re.findall(r"\d+", a)
        return bool(m) and m.group(1).lower() == g1.lower() and bool(nums) and int(nums[-1]) == int(g2)
    if at == "mira":
        if a and a.strip().lower() == gold.strip().lower():
            return True
        if not a:
            return False
        q = row["question"].replace("<IMG>", "").removeprefix("Question: ")
        prompt = MIRA_JUDGE.format(question=q, ground_truth=gold, model_response=tail[-3000:])
        return llm_word(prompt) == "correct"
    raise ValueError(f"unknown answer_type {at}")


_bricks = {}


def _brick_items(d):
    if d not in _bricks:
        _bricks[d] = {json.loads(l)["scene_id"]: json.loads(l) for l in open(d / "items.jsonl")}
    return _bricks[d]


MIRA_JUDGE = """
    You are a strict and precise evaluator. Your task is to determine if the model's final answer is correct based on the ground truth.

    Your evaluation MUST focus EXCLUSIVELY on the final answer provided within the `<answer>` and `</answer>` tags.
    IGNORE all reasoning, explanations, or any other text outside of these tags. The correctness of the reasoning process is not part of your evaluation.

    Here is the data:
    - Question: "{question}"
    - Ground Truth Answer: "{ground_truth}"
    - Model's Full Response:
    ---
    {model_response}
    ---

    Based on the ground truth, is the answer inside the `<answer>` tag correct?
    Please respond with only one word: 'Correct' or 'Incorrect'.
    """


def llm_word(prompt):
    """First word of the judge's reply, lower-cased (MIRA: correct / incorrect)."""
    v = llm_yes(prompt, raw=True)
    return (v or "").strip().strip(".'\"").split()[0] if v else ""


def main():
    global _judge_path
    sys.path.insert(0, VW)
    sys.path.insert(0, f"{ROOT}/third_party/bench_code/why-grounding")
    selected = set(os.environ.get("BENCHES", "").replace(",", " ").split())
    for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
        per_item = {}  # bench -> {idx: ok}, written to <dir>/ext_scores.json (scripts/analyze_ext.py reads it)
        per_ans = {}  # bench -> {idx: a final answer was parseable}, -> <dir>/ext_answered.json
        if selected:
            for name, table in (("ext_scores.json", per_item), ("ext_answered.json", per_ans)):
                existing = os.path.join(d, name)
                if os.path.isfile(existing):
                    with open(existing) as stream:
                        table.update({b: records for b, records in json.load(stream).items()
                                      if b not in selected})
        _judge_path = f"{d}/judge_cache.jsonl"
        _judge_cache.clear()
        if os.path.exists(_judge_path):
            for l in open(_judge_path):
                x = json.loads(l)
                _judge_cache[x["p"]] = x["v"]
        benches = sorted({re.sub(r"_worker\d+\.jsonl$", "", os.path.basename(f))
                          for f in glob.glob(f"{d}/*_worker*.jsonl")})
        print(f"== {d}")
        for b in benches:
            if selected and b not in selected:
                continue
            tsv = f"{LMU}/{b}.tsv"
            if not os.path.exists(tsv):
                continue
            df = pd.read_csv(tsv, sep="\t", engine="python")
            if "answer_type" not in df:
                continue
            recs = {}
            for f in glob.glob(f"{d}/{b}_worker*.jsonl"):
                for l in open(f):
                    try:
                        r = json.loads(l)
                    except json.JSONDecodeError:
                        continue  # a preempted worker may leave an incomplete last line
                    i = int(r["idx"])
                    if i not in recs or recs[i].get("error") or not r.get("error"):  # a retried OOM item: keep the success
                        recs[i] = r
            tot, cat = [], defaultdict(list)

            def one(i):
                try:
                    return bool(score(df.iloc[i], recs[i]))
                except JudgeUnavailable:
                    raise
                except Exception as e:
                    print(f"  {b} #{i}: scoring error {e}")
                    return False
            with __import__("concurrent.futures").futures.ThreadPoolExecutor(THREADS) as ex:
                oks = list(ex.map(one, sorted(recs)))
            for i, ok in zip(sorted(recs), oks):
                tot.append(ok)
                cat[str(df.iloc[i]["category"])].append(ok)
            per_item[b] = {int(i): ok for i, ok in zip(sorted(recs), tot)}
            per_ans[b] = {int(i): answered(df.iloc[i], recs[i]) for i in sorted(recs)}
            acc = 100 * sum(tot) / max(len(tot), 1)
            print(f"{b:34s} {acc:6.1f}  (n={len(tot)}/{len(df)})")
            if len(cat) > 1:
                for c, v in sorted(cat.items()):
                    print(f"    {c[:40]:40s} {100 * sum(v) / len(v):6.1f}  (n={len(v)})")
        json.dump(per_item, open(f"{d}/ext_scores.json", "w"))
        json.dump(per_ans, open(f"{d}/ext_answered.json", "w"))


if __name__ == "__main__":
    main()
