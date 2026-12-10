"""Rewrite ThinkMorph's interleaved thoughts (t0 -> reasoning image -> t1) into ONE pure-text chain of thought,
for the noimg_clean training variant (T6'). T6 (noimg) kept t0/t1 verbatim, so its targets still say "let me
draw the path", "looking at my solution, the red path ...", "the red box highlights ...": the model is trained
to talk about an image that is never there. Here an LLM (via the local CLIProxyAPI, OpenAI-compatible) removes
every reference to creating or viewing the reasoning image and re-attributes what t1 read off that image to
the original problem image or to step-by-step mental checking; reasoning steps, facts, numbers and the final
answer are kept, nothing new is added.

Output: <out>/<family>.jsonl, one line per pid: {pid, family, thought, model, ok, issues}. Resumable (pids
already ok are skipped). Validation per item (rule checks below); failures are retried with the issues fed back.

  python scripts/data/rewrite_textonly_thoughts.py --families nav --limit 8 --out /tmp/x   # trial
  python scripts/data/rewrite_textonly_thoughts.py --workers 32                            # all 24,990
The API key is read at runtime from the CLIProxyAPI config (or $CLIPROXY_KEY) and never written anywhere.
"""
import argparse
import glob
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq

ROOT = os.environ.get("LUMM_ROOT", "./lumm_root")
CLIPROXY_DIR = "./openai_proxy"
FAMILIES = {"chart": "Chart_Refocus", "jigsaw": "Jigsaw_Assembly", "nav": "Spatial_Navigation", "search": "Visual_Search"}

META = """You edit chain-of-thought training data for a vision-language model.

The original reasoning was INTERLEAVED: the model wrote PART 1, then GENERATED AN AUXILIARY IMAGE (a drawn path \
on the maze, an assembled jigsaw, a red box around a chart region, a red box / zoom on an object), then wrote PART \
2 while looking at that generated image. In the new training data the auxiliary image does not exist. The model \
only sees the original problem image and the question, and must reason in text alone.

Rewrite PART 1 + PART 2 into ONE coherent, purely textual chain of thought.

Rules:
1. Remove every mention of creating, drawing, plotting, sketching, visualizing, rendering, generating, \
highlighting, marking, boxing, zooming into or cropping an image, and every mention of looking at, checking, or \
comparing against such a produced image ("my solution image", "the red path", "the red bounding box", "the \
highlighted row", "the assembled image", "the zoomed view", "after checking the path visually", ...).
2. Keep every observation about the ORIGINAL problem image, every reasoning step, every intermediate result, \
every number / coordinate / label / move, the verification, and the conclusion. Do not add any fact, value, or \
step that is not in the original text. Do not drop a fact either: if PART 2 states something that was read off \
the auxiliary image (a value inside the red box, a detail visible in the zoom, the cells the drawn path passes \
through, how the assembled pieces line up), state it as an observation of the original image (e.g. "Looking \
closely at the top row of the chart, the value is 76") or as a mental step-by-step check (e.g. "Tracing the moves \
from the start: R goes to row 1, column 3, which is the goal").
3. Where PART 1 announced the drawing ("it's time to visualize the solution", "a red box should be drawn around \
X"), replace it with the reasoning itself (e.g. "Now I plan the route", "The relevant region is X") or delete it.
4. Merge the two parts into one natural flow: no repeated restatement of the same observation, no mention of \
"part 1 / part 2", no mention of an image being absent. Write in the same voice (first person or impersonal, as \
the original), plain prose paragraphs as the original (no new headings, bullets or bold), similar length or \
shorter (about 60-100% of the original).
5. The final conclusion must give the same answer as the original. If the original ends with a \\boxed{...} \
line, end with exactly the same \\boxed{...}.

Output only the rewritten chain of thought, nothing else."""

HINT = {
    "nav": "Task: frozen-lake maze. The auxiliary image drew the planned path in red on the maze.",
    "jigsaw": "Task: jigsaw. The auxiliary image showed the pieces assembled in the chosen order.",
    "chart": "Task: chart QA. The auxiliary image drew a red box around (or highlighted) the relevant chart region.",
    "search": "Task: visual search. The auxiliary image drew a red box around (or zoomed into) the relevant object.",
}

# words that must not survive (checked on the rewrite only); "image" alone is fine (the problem image exists)
BANNED = re.compile(
    r"\b(draw|drew|drawn|drawing|sketch\w*|visuali[sz]\w*|plot(?:ted|ting)?|render\w*|generat\w*|highlight\w*|"
    r"bounding box\w*|red (?:box|boxes|line|path|outline|rectangle|arrow|border|frame)|zoom\w*|crop\w*|"
    r"assembled image|my solution|visual(?:ly)? (?:check|verif)\w*|emphasi[sz]ed with|outlined in red)\b", re.I)
BOXED = re.compile(r"\\boxed\{+([^{}]*)\}+")


def api_key():
    if os.environ.get("CLIPROXY_KEY"):
        return os.environ["CLIPROXY_KEY"]
    txt = open(f"{CLIPROXY_DIR}/config.yaml").read()
    m = re.search(r"api-keys:\s*\n\s*-\s*\"?([^\"\n]+)\"?", txt)
    return m.group(1).strip()


def port():
    m = re.search(r"^\s*port:\s*(\d+)", open(f"{CLIPROXY_DIR}/config.yaml").read(), re.M)
    return int(m.group(1)) if m else 8317


def chat(model, messages, key, url, timeout=300):
    body = json.dumps({"model": model, "messages": messages}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # localhost, never via http_proxy
    with opener.open(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def check(fam, r, new):
    issues = []
    orig = (r["resoning_thought_0"] or "") + "\n\n" + (r["resoning_thought_1"] or "")
    q = r["question"].lower()
    for m in sorted({m.group(0).lower() for m in BANNED.finditer(new)}):
        if m not in q:  # "generation" / "crop" / "plot" can be part of the chart or question itself
            issues.append(f"still mentions '{m}'")
    if "<" in new and re.search(r"</?(think|answer|image_start|image_end)>", new):
        issues.append("contains tags")
    ob, nb = BOXED.findall(orig), BOXED.findall(new)
    if ob and (not nb or nb[-1].replace(" ", "") != ob[-1].replace(" ", "")):
        issues.append(f"final \\boxed{{}} must be exactly \\boxed{{{ob[-1]}}}")
    ratio = len(new) / max(1, len(orig))
    if ratio < 0.25:
        issues.append(f"too short ({ratio:.0%} of the original): keep every reasoning step and observation")
    if ratio > 1.3:
        issues.append(f"too long ({ratio:.0%} of the original)")
    if fam == "chart" and r["answer"].strip() and r["answer"].strip().lower() not in new.lower():
        issues.append(f"the final answer '{r['answer'].strip()}' must appear in the conclusion")
    return issues


def rewrite(fam, r, model, key, url, tries=3):
    user = (f"{HINT[fam]}\n\nQUESTION:\n{r['question']}\n\nFINAL ANSWER: {r['answer']}\n\n"
            f"PART 1 (written before the auxiliary image):\n{r['resoning_thought_0']}\n\n"
            f"PART 2 (written while looking at the auxiliary image):\n{r['resoning_thought_1']}")
    msgs = [{"role": "system", "content": META}, {"role": "user", "content": user}]
    new, issues = "", ["no output"]
    for t in range(tries):
        for a in range(5):
            try:
                new = chat(model, msgs, key, url)
                break
            except Exception as e:  # transient proxy / upstream errors
                if a == 4:
                    return "", [f"api error: {e}"], t + 1
                time.sleep(5 * (a + 1))
        issues = check(fam, r, new)
        if not issues:
            return new, [], t + 1
        msgs += [{"role": "assistant", "content": new},
                 {"role": "user", "content": "Fix these problems and output the full corrected chain of thought "
                                             "only:\n- " + "\n- ".join(issues)}]
    return new, issues, tries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--out", default=f"{ROOT}/data/thinkmorph_textonly_rewrite")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="first N rows per family (trial)")
    ap.add_argument("--stride", type=int, default=1, help="take every k-th row (trial spread)")
    ap.add_argument("--redo-failed", action="store_true")
    args = ap.parse_args()
    key, url = api_key(), f"http://127.0.0.1:{port()}/v1/chat/completions"
    os.makedirs(args.out, exist_ok=True)
    cols = ["pid", "question", "resoning_thought_0", "resoning_thought_1", "answer"]
    jobs, outs, locks = [], {}, {}
    for fam in args.families:
        rows = []
        for f in sorted(glob.glob(f"{ROOT}/data/thinkmorph_hf/{FAMILIES[fam]}/*.parquet")):
            rows += pq.read_table(f, columns=cols).to_pylist()
        rows = rows[::args.stride][:args.limit or None]
        path = f"{args.out}/{fam}.jsonl"
        done = {}
        if os.path.exists(path):
            for line in open(path):
                d = json.loads(line)
                done[d["pid"]] = d["ok"]
        todo = [r for r in rows if r["pid"] not in done or (args.redo_failed and not done[r["pid"]])]
        print(f"[{fam}] rows {len(rows)}, done {sum(done.values())} ok / {len(done)}, todo {len(todo)}", flush=True)
        outs[fam], locks[fam] = open(path, "a"), threading.Lock()
        jobs += [(fam, r) for r in todo]
    n, nok, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(rewrite, fam, r, args.model, key, url): (fam, r) for fam, r in jobs}
        for fu in as_completed(futs):
            fam, r = futs[fu]
            new, issues, tries = fu.result()
            with locks[fam]:
                outs[fam].write(json.dumps({"pid": r["pid"], "family": fam, "thought": new, "model": args.model,
                                            "ok": not issues, "issues": issues, "tries": tries}, ensure_ascii=False) + "\n")
                outs[fam].flush()
            n += 1; nok += not issues
            if n % 100 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"{n}/{len(jobs)} ok {nok} ({nok / n:.1%})  {n / el:.2f}/s  eta {(len(jobs) - n) / max(n / el, 1e-9) / 60:.0f} min",
                      flush=True)
    for f in outs.values():
        f.close()


if __name__ == "__main__":
    sys.exit(main())
