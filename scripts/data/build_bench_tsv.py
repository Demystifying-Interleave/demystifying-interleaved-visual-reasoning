"""Convert the extra benchmarks ($LUMM_ROOT/data/bench_raw, scripts/data/download_benchmarks.py) into LMUData-style
TSVs that scripts/eval_thinkmorph_fast.py runs unchanged, in $LUMM_DATA/LMUData/<Name>.tsv.

Columns: index, image (base64 or a stringified list of base64), question, answer, answer_type, category, meta (json).
  question     the benchmark's own prompt (options inline as the official code shows them); "<IMG>" marks where each
               image goes (in order). Instructions that ask API models to "answer directly / only the letter" are
               dropped: the eval script appends one <answer></answer> format line per answer_type (EXT_INSTR).
  answer_type  mc | int | yn | braced | exact | judge | visworld_maze | visworld_sokoban | point_mask ...
               -> scoring rule in scripts/score_ext_bench.py (official verifier where one exists).
  meta         whatever the scorer needs (official line for VisWorld, masks for BrickVision, ...).

  python scripts/data/build_bench_tsv.py [names...]     # default: every builder whose raw data is complete
"""
import ast
import base64
import glob
import io
import json
import os
import re
import sys
import zipfile

import pandas as pd
import pyarrow.parquet as pq

csv_limit = __import__("csv").field_size_limit(sys.maxsize)
ROOT = os.environ.get("LUMM_ROOT", "./lumm_root")
RAW = f"{ROOT}/data/bench_raw"
OUT = os.environ.get("LMUData", f"{ROOT}/data/LMUData")
LET = "ABCDEFGHIJKLMNOP"


def b64(x):
    """bytes / {'bytes': ...} / path -> base64 str"""
    if isinstance(x, dict):
        x = x["bytes"]
    if isinstance(x, str):
        x = open(x, "rb").read()
    return base64.b64encode(x).decode()


def img_field(imgs, as_path=False):
    """as_path: keep absolute file paths (large image files; decode_image reads them) instead of base64."""
    imgs = [os.path.abspath(i) for i in imgs] if as_path else [b64(i) for i in imgs]
    return imgs[0] if len(imgs) == 1 else str(imgs)


def opts_text(opts, head="Options:"):
    return head + "\n" + "\n".join(f"{LET[i]}. {o}" for i, o in enumerate(opts))


def write(name, rows):
    df = pd.DataFrame(rows)
    df.insert(0, "index", range(len(df)))
    for c in ("meta",):
        if c in df:
            df[c] = df[c].map(lambda m: json.dumps(m, ensure_ascii=False))
    n_img = df.question.str.count("<IMG>")
    n_have = df.image.map(lambda s: len(ast.literal_eval(s)) if str(s).startswith("[") else 1)
    bad = (n_img > 0) & (n_img != n_have)
    assert not bad.any(), f"{name}: {bad.sum()} rows with <IMG> slots != images"
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/{name}.tsv", sep="\t", index=False)
    print(f"{name}: {len(df)} rows, types {df.answer_type.value_counts().to_dict()}, "
          f"images/row {n_have.min()}-{n_have.max()}", flush=True)


# ------------------------------------------------------------------ paper-2 protocol (elorian-ai/why-grounding
# grounded_reasoning/benchmarks.py): question + "\n(a) opt\n(b) opt"; an answer counts if it is the option letter or
# the exact (normalised) option text -> answer_type "mc_text" with the options in meta.
def p2_mcq(question, options, gold_index, category, images, as_path=False, extra=None):
    opts = list(options)
    block = "" if not any(opts) else "\n" + "\n".join(f"({chr(97 + i)}) {o}" for i, o in enumerate(opts))
    return dict(image=img_field(images, as_path=as_path) if not isinstance(images, str) else images,
                question="<IMG>" + question + block, answer=LET[gold_index], answer_type="mc_text", category=category,
                meta={"options": opts, **(extra or {})})


# ------------------------------------------------------------------ VisWorld-Eval (thuml/Reasoning-Visual-World)
def visworld():
    TYPES = {"paperfolding": "int", "cube": "mc", "multihop": "visworld_multihop", "mmsi": "mc",
             "ballgame": "exact", "maze": "visworld_maze", "sokoban": "visworld_sokoban"}
    for cat, at in TYPES.items():
        rows = []
        for r in pq.read_table(f"{RAW}/visworld/{cat}/{cat}.parquet").to_pylist():
            imgs = r["image"] if isinstance(r["image"], list) else ast.literal_eval(r["image"])
            q = r["prompt"]
            # official additions (eval/evaluate.py), minus the "answer directly" lines
            if cat == "maze":
                q += (" where x and y are normalized pixel coordinates in the range [0, 1000]. x denotes the horizontal "
                      "position from left to right, and y denotes the vertical position from top to bottom.")
            if cat == "sokoban":
                q = q.replace("Present your final movement sequence inside \\bbox{}.\n",
                              "Present your final movement sequence inside \\bbox{}, where each step must be one of the "
                              "following directions: up, down, left, right. Separate the steps with commas.\n")
            rows.append(dict(image=img_field(imgs), question="<IMG>" * len(imgs) + q, answer=str(r["answer"]),
                             answer_type=at, category=cat,
                             meta={"extra_info": r["extra_info"], "prompt": r["prompt"]}))
        write(f"VisWorld_{cat}", rows)


# ------------------------------------------------------------------ BabyVision (UniPat-AI/BabyVision)
def babyvision():
    rows = []
    for r in pq.read_table(f"{RAW}/babyvision/data/train-00000-of-00001.parquet").to_pylist():
        if r["ansType"] == "choice":
            opts = list(r["options"])
            # official evaluate_model.py: question + "\nChoices:\n" + "(A) x" lines
            q = r["question"] + "\nChoices:\n" + "\n".join(f"({LET[i]}) {o}" for i, o in enumerate(opts))
            ans, at = LET[int(r["choiceAns"])], "mc"
        else:
            q, ans, at = r["question"], str(r["blankAns"]), "judge"
        rows.append(dict(image=img_field([r["image"]]), question="<IMG>" + q, answer=ans, answer_type=at,
                         category=f"{r['type']}/{r['subtype']}", meta={"taskId": r["taskId"], "ansType": r["ansType"]}))
    write("BabyVision", rows)


# ------------------------------------------------------------------ VLMs have Tunnel Vision (princeton-vl/vlmtunnel)
def vlmtunnel():
    """Few-shot turns (user: prompt + image, assistant: answer) flattened into one interleaved prompt."""
    t = pq.read_table(f"{RAW}/vlmtunnel/data/train-00000-of-00001.parquet").to_pylist()
    by = {}
    for r in t:
        main = [r[k] for k in ("img_0", "img_1") if r.get(k)]
        fs_imgs = [r[f"few_shot_example_img_{i}"] for i in range(4) if r.get(f"few_shot_example_img_{i}")]
        fs_ans = [r[f"few_shot_answer_{i}"] for i in range(2) if r.get(f"few_shot_answer_{i}")]
        per = len(main)  # objreid examples have 2 images each, the others 1
        q, imgs = "", []
        for k, a in enumerate(fs_ans):
            ex = fs_imgs[k * per:(k + 1) * per]
            q += f"Example {k + 1}:\n" + "<IMG>" * len(ex) + f"{r['prompt']}\nAnswer: {a}\n\n"
            imgs += ex
        q += ("Now your turn:\n" if fs_ans else "") + "<IMG>" * len(main) + r["prompt"]
        imgs += main
        at = "yn" if r["task"] == "object_reid" else "braced"
        by.setdefault(r["task"], []).append(dict(image=img_field(imgs), question=q, answer=str(r["answer"]).strip("{}"),
                                                 answer_type=at, category=r["variant"], meta={}))
    for task, rows in by.items():
        write({"circuit_tracing": "VLMTunnel_circuit", "scavenger_chain": "VLMTunnel_scavenger",
               "object_reid": "VLMTunnel_objreid"}[task], rows)


# ------------------------------------------------------------------ counting
def countqa():
    """Paper 2: all 1,528 questions (gold = integer), one image per parquet row."""
    rows = []
    for f in sorted(glob.glob(f"{RAW}/countqa/data/test-*.parquet")):
        for r in pq.read_table(f).to_pylist():
            for q, a in zip(r["questions"], r["answers"]):
                rows.append(dict(image=img_field([r["image"]]), question="<IMG>" + q.rstrip(), answer=str(int(str(a).strip())),
                                 answer_type="int", category=str(list(r["categories"])[0]) if r["categories"] else "",
                                 meta={"focused": r["is_focused"]}))
    write("CountQA", rows)


def fsc147():
    """Paper 2: FSC-147 test split, "Count the number of {category}.", gold = number of annotated dots."""
    d = f"{RAW}/fsc147"
    test = json.load(open(f"{d}/Train_Test_Val_FSC_147.json"))["test"]
    anno = json.load(open(f"{d}/annotation_FSC147_384.json"))
    classes = dict(l.split("\t") for l in open(f"{d}/ImageClasses_FSC147.txt").read().split("\n") if l.strip())
    rows = [dict(image=img_field([f"{d}/images_384_VarV2/{f}"], as_path=True), question=f"<IMG>Count the number of {classes[f]}.",
                 answer=str(len(anno[f]["points"])), answer_type="int", category=classes[f], meta={"file": f}) for f in test]
    write("FSC147", rows)


def pixmocount():
    rows = []
    for r in pq.read_table(f"{RAW}/pixmocount/data/test-00000-of-00001.parquet").to_pylist():
        n = re.search(r"\d+", r["answer"]).group(0)
        rows.append(dict(image=img_field([r["image"]]), question="<IMG>" + r["question"].replace("\n<image>", "").strip(),
                         answer=n, answer_type="int", category="count", meta={"answer_text": r["answer"]}))
    write("PixmoCount", rows)


def mihbench():
    for f in sorted(glob.glob(f"{RAW}/mihbench/data/*.parquet")):
        rows = []
        for r in pq.read_table(f).to_pylist():
            imgs = r["images"] if isinstance(r["images"], list) else ast.literal_eval(r["images"])
            pre = "".join(f"Image {k + 1}: <IMG>\n" for k in range(len(imgs)))
            rows.append(dict(image=img_field(imgs), question=pre + r["question"], answer=r["label"].lower(),
                             answer_type="yn", category=r["task"], meta={}))
        write("MIHBench_" + os.path.basename(f)[:-8], rows)


# ------------------------------------------------------------------ ready-made TSVs (VLMEvalKit / EASI format)
def _tsv(path):
    return pd.read_csv(path, sep="\t", engine="python")


def _kit_mc(df, name, cat_col=None, q_has_opts=False):
    rows = []
    for _, r in df.iterrows():
        opts = [r[L] for L in LET if L in r and pd.notna(r[L]) and str(r[L]).strip()]
        q = r["question"] if q_has_opts or not opts else r["question"] + "\n" + opts_text(opts)
        imgs = ast.literal_eval(r["image"]) if str(r["image"]).startswith("[") else [r["image"]]
        rows.append(dict(image=r["image"], question="<IMG>" * len(imgs) + q, answer=str(r["answer"]).strip(),
                         answer_type="mc", category=str(r[cat_col]) if cat_col else name, meta={}))
    write(name, rows)


def treebench():
    _kit_mc(_tsv(f"{RAW}/treebench/TreeBench.tsv"), "TreeBench", "category")


def spatialviz():
    _kit_mc(_tsv(f"{RAW}/easi/SpatialVizBench.tsv"), "SpatialViz", "task")


def erqa():
    """Paper 2: options stay in the question, the 'answer directly' line is removed, images interleaved at their
    visual_indices (character offsets; 0 = before the text)."""
    DIRECT = "Please answer directly with only the letter of the correct option and nothing else."
    df = _tsv(f"{RAW}/easi/ERQA.tsv")
    rows = []
    for _, r in df.iterrows():
        imgs = ast.literal_eval(r["image"]) if str(r["image"]).startswith("[") else [r["image"]]
        vi = ast.literal_eval(str(r["visual_indices"])) if pd.notna(r["visual_indices"]) else []
        vi = list(vi) + [0] * (len(imgs) - len(vi))  # empty list (183 single-image rows) = image before the text
        q = r["question"].replace(DIRECT, "").rstrip()
        offs = sorted(zip(vi, range(len(imgs))))
        order, out, last = [], "", 0
        for off, j in offs:
            off = min(int(off), len(q))
            out += q[last:off] + "<IMG>"
            last = off
            order.append(imgs[j])
        out += q[last:]
        rows.append(dict(image=order[0] if len(order) == 1 else str(order), question=out,
                         answer=str(r["answer"]).strip(), answer_type="mc", category=r["question_type"], meta={}))
    write("ERQA", rows)


def embspatial():
    df = _tsv(f"{RAW}/easi/EmbSpatialBench.tsv")
    rows = [p2_mcq(r["question"].strip(), ast.literal_eval(r["options"]), LET.index(str(r["answer"]).strip()),
                   r["relation"], r["image"]) for _, r in df.iterrows()]
    write("EmbSpatial", rows)


def vsr():
    """Paper 2: every zero-shot test caption as 'Is the following statement about the image true or false? "<caption>"'
    with options True / False (the kit TSV holds the same 1,222 captions + COCO images as a yes/no question)."""
    df = _tsv(f"{RAW}/vsr/vsr_zeroshot_dataset_yn_strict.tsv")
    rows = []
    for _, r in df.iterrows():
        cap = re.sub(r"\s*Please answer.*$", "", r["question"]).strip()
        q = f'Is the following statement about the image true or false? "{cap}"'
        rows.append(p2_mcq(q, ["True", "False"], 0 if str(r["answer"]).lower() == "yes" else 1, "vsr", r["image"]))
    write("VSR", rows)


def multihopspatial():
    """Paper 2: rows with a parseable <choice> block and gold letter, then a seed-17 random subset of 1,500 (sorted
    back); the question keeps its <choice> block (no options appended)."""
    import random
    df = _tsv(f"{RAW}/multihopspatial/multihopspatial.tsv")
    choice_re = re.compile(r"<choice>(.*?)</choice>", re.S)
    opt_re = re.compile(r"\(([a-h])\)\s*(.*?)(?=\s*,?\s*\([a-h]\)|$)", re.S)
    items = []
    for i, r in df.iterrows():
        m = choice_re.search(r["question"])
        if not m:
            continue
        found = opt_re.findall(m.group(1))
        letters, opts = [l for l, _ in found], [t.strip().rstrip(",").strip() for _, t in found]
        gm = re.match(r"\s*\(?([a-h])\)?", str(r["answer"]).strip())
        gl = gm.group(1) if gm else None
        if len(opts) < 2 or gl not in letters:
            continue
        it = p2_mcq(r["question"], [], 0, f"{r['hop']}/{r['view']}", r["image"])
        it.update(answer=LET[letters.index(gl)], meta={"options": opts, "idx": int(r["index"])})
        items.append(it)
    random.Random(17).shuffle(items)
    write("MultihopSpatial", sorted(items[:1500], key=lambda x: x["meta"]["idx"]))


# ------------------------------------------------------------------ STARE (STARE-bench/STARE, data kuvvi/STARE)
def stare():
    """Official build_query: "<image>" placeholders (one appended if missing), template "{question}\n\nAnswer with
    the option's letter from the given choices and put the letter in one \\boxed{}." -> our mc <answer> line."""
    for sub in ["2d_text_instruct", "2d_va", "3d_text_instruct", "3d_va", "folding_nets", "tangram_puzzle",
                "perspective", "temporal"]:
        rows = []
        for f in sorted(glob.glob(f"{RAW}/stare/{sub}/*.parquet")):
            for r in pq.read_table(f).to_pylist():
                imgs, q = r["images"], r["question"]
                if "<image>" not in q and imgs:
                    q += "\n<image>"
                k = q.count("<image>")
                if k < len(imgs):  # more images than placeholders: the rest go at the end
                    q += " <image>" * (len(imgs) - k)
                assert q.count("<image>") == len(imgs), (sub, r["qid"])
                rows.append(dict(image=img_field(imgs), question=q.replace("<image>", "<IMG>"),
                                 answer=r["answer"].strip().upper(), answer_type="mc", category=str(r["category"]),
                                 meta={"qid": r["qid"], "other_info": r["other_info"]}))
        write(f"STARE_{sub}", rows)


# ------------------------------------------------------------------ BrickVision (elorian-ai/why-grounding)
def brickvision():
    """Prompts as brickvision.evaluate.model_question (xy 0-1000 contract for non-Gemini models); scored with
    brickvision.evaluate.score_xy_reply on the final answer."""
    sys.path.insert(0, f"{ROOT}/third_party/bench_code/why-grounding")
    TAIL = ("Return only a JSON list", "Instead of naming any color", "Instead of describing them")

    def xy_question(item, n):  # = brickvision.evaluate.xy_question (copied: that module imports the renderer)
        q = item["question"]
        body = q[: min([q.find(m) for m in TAIL if q.find(m) >= 0] or [len(q)])].rstrip()
        what = {1: "exactly one point", 2: "exactly two points, one on each target"}[n]
        return (f"{body}\n\nAnswer by pointing: return {what} and no other points.\n"
                'Return only a JSON list in this exact form: [{"point_2d": [x, y]}'
                + (', {"point_2d": [x, y]}' if n == 2 else "")
                + "]. Coordinates are integers normalized to 0-1000 of image WIDTH (x) and "
                "HEIGHT (y), origin at the top-left corner. No labels, prose, or Markdown.")
    for task in ["crop_id", "counting", "duplicate", "unpaired"]:
        d, rows = f"{RAW}/brickvision/restyled/{task}", []
        for l in open(f"{d}/items.jsonl"):
            it = json.loads(l)
            tl = it.get("target_labels") or ([it["target_label"]] if "target_label" in it else None)
            q = xy_question(it, len(tl)) if "mask" in it else it["question"]
            rows.append(dict(image=img_field([f"{d}/{it['image']}"]), question="<IMG>" + q, answer=str(it.get("answer", "")),
                             answer_type="int" if "mask" not in it else "brickvision_point", category=task,
                             meta={"task": task, "scene_id": it["scene_id"]}))
        write(f"BrickVision_{task}", rows)


# ------------------------------------------------------------------ MIRA (aiming-lab/MIRA)
def mira():
    """Official eval_api.py question text; its "<answer></answer>" contract is the same as ours. Scored as acc.py:
    normalised exact match on the <answer> content, else its LLM judge prompt."""
    rows = []
    for f in sorted(glob.glob(f"{RAW}/mira/*/*.jsonl")):
        task = f.split("/")[-2]
        for l in open(f):
            if not l.strip():
                continue
            it = json.loads(l)
            img = f"{RAW}/mira/{task}/" + it["image_path"].split(f"{task}/", 1)[-1].lstrip("./")
            if not os.path.exists(img):  # some jsonl paths say .png for a .jpg file
                img = (glob.glob(os.path.splitext(img)[0] + ".*") or [img])[0]
            two = "answer1" in it  # rolling_dice_two: path + total sum, both must match (acc.py)
            rows.append(dict(image=img_field([img]), question="<IMG>Question: " + it["question"],
                             answer=f"{it['answer1']}|{it['answer2']}" if two else str(it["answer"]),
                             answer_type="mira_dice2" if two else "mira", category=task, meta={"uid": it["uid"]}))
    write("MIRA", rows)


# ------------------------------------------------------------------ OmniSpatial (EASI / VLMEvalKit direct QA format)
def omnispatial():
    """Paper 2 (official qwenvl_eval layout): Complex_Logic rows have their options drawn in the image (4 empty
    placeholders, no options listed)."""
    d = f"{RAW}/omnispatial/OmniSpatial-test"
    rows = []
    for it in json.load(open(f"{d}/data.json")):
        task, k = it["task_type"], it["id"].split("_")[0]  # id "<image>_<question>" -> <task>/<image>.png
        rows.append(p2_mcq(it["question"].strip(), it["options"] or [""] * 4, int(it["answer"]),
                           f"{task}/{it['sub_task_type']}", [f"{d}/{task}/{k}.png"], as_path=True, extra={"id": it["id"]}))
    write("OmniSpatial", rows)


# ------------------------------------------------------------------ MME-RealWorld-Lite (VLMEvalKit MMERealWorld format)
def mmerw_lite():
    """Paper 2: "(A) " prefixes stripped, options as (a) ... (e)."""
    d = f"{RAW}/mmerw_lite/data"
    rows = []
    for it in json.load(open(f"{d}/MME-RealWorld-Lite.json")):
        opts = [re.sub(r"^\(([A-Za-z])\)\s*", "", o).strip() for o in it["Answer choices"]]
        rows.append(p2_mcq(it["Text"], opts, LET.index(it["Ground truth"].strip().upper()),
                           f"{it['Task']}/{it['Subtask']}/{it['Category']}", [f"{d}/imgs/{it['Image']}"], as_path=True,
                           extra={"id": it["Question_id"]}))
    write("MMERealWorld_Lite", rows)


def spatialmqa():
    """Paper 2: SpatialMQA test, every row; gold = the option equal to the answer text."""
    d = f"{RAW}/spatialmqa"
    rows = []
    for l in open(f"{d}/test.jsonl"):
        r = json.loads(l)
        rows.append(p2_mcq(r["question"], r["options"], r["options"].index(r["answer"]), "spatialmqa",
                           [f"{d}/images/{r['image']}"], as_path=True))
    write("SpatialMQA", rows)


# ------------------------------------------------------------------ diversity additions (2026-12-01)
def visulogic():
    """VisuLogic (abstract visual-logic puzzles, options drawn in the image): data.tsv holds the images (Chinese
    questions), data.jsonl the English questions; aligned row by row (same id and label)."""
    d = f"{RAW}/visulogic"
    rows = []
    for r, j in zip(_tsv(f"{d}/data.tsv").itertuples(), (json.loads(l) for l in open(f"{d}/data.jsonl"))):
        assert int(r.index) == int(j["id"]) and r.answer == j["label"]
        rows.append(dict(image=r.image, question="<IMG>" + j["question"].strip(), answer=j["label"], answer_type="mc",
                         category=j["tag"], meta={"id": j["id"]}))
    write("VisuLogic", rows)


def mathverse(version="Vision Intensive", name="MathVerse_VI"):
    """MathVerse testmini, the Vision Intensive version (diagram carries part of the conditions; 788 problems):
    multi-choice -> mc (options are in the question), free-form -> judge (equivalence by the LLM judge).
    mathverse_td: the Text Dominant version of the same 788 problems (issue #7 control: most conditions are in the
    text, the figure is still there to draw from)."""
    t = pq.read_table(f"{RAW}/mathverse/testmini.parquet").to_pandas()
    rows = []
    for _, r in t[t.problem_version == version].iterrows():
        md = r["metadata"] if isinstance(r["metadata"], dict) else ast.literal_eval(r["metadata"])
        mc = r["question_type"] == "multi-choice"
        rows.append(dict(image=b64(r["image"]), question="<IMG>" + r["question"].strip(), answer=str(r["answer"]).strip(),
                         answer_type="mc" if mc else "judge", category=f"{md['subject']}/{md['subfield']}",
                         meta={"sample_index": r["sample_index"], "question_type": r["question_type"]}))
    write(name, rows)


def mathverse_td():
    mathverse("Text Dominant", "MathVerse_TD")


def hrbench():
    """HR-Bench 4K (high-resolution fine-grained perception; single- and cross-instance), VLMEvalKit question+options."""
    t = pq.read_table(f"{RAW}/hrbench/hr_bench_4k.parquet").to_pandas()
    rows = []
    for _, r in t.iterrows():
        q = r["question"].strip() + "\n" + opts_text([r[L] for L in "ABCD"])
        rows.append(dict(image=r["image"], question="<IMG>" + q, answer=r["answer"], answer_type="mc",
                         category=r["category"], meta={"cycle_category": str(r["cycle_category"])}))
    write("HRBench4K", rows)


def mindcube():
    """MindCube-tiny (EASI's MindCubeBench_tiny_raw_qa: among / around / rotation, 2-4 views); images from MLL-Lab/MindCube
    data.zip (extracted next to it). The question holds <image> slots and inline options."""
    d = f"{RAW}/mindcube"
    rows = []
    for _, r in _tsv(f"{RAW}/easi/MindCubeBench_tiny_raw_qa.tsv").iterrows():
        paths = [f"{d}/{p}" for p in ast.literal_eval(r["image_path"])]
        assert all(os.path.isfile(p) for p in paths), paths
        q = r["question"].replace("<image>", "<IMG>")
        assert q.count("<IMG>") == len(paths)
        rows.append(dict(image=img_field(paths, as_path=True), question=q, answer=str(r["answer"]).strip(),
                         answer_type="mc", category=r["category"], meta={"id": r["index"]}))
    write("MindCube_tiny", rows)


def hallusionbench():
    """HallusionBench (issue #7, hallucination control), the image questions of lmms-lab(-encoder)/HallusionBench
    (data/image-*.parquet; the text-only questions are left out). Yes/no; category VD = visual-dependent (must look),
    VS = visual-supplement (answerable from knowledge; the image can mislead). Scored per question (the official
    question-pair / figure accuracies can be derived from meta)."""
    t = pq.read_table(f"{RAW}/hallusionbench/image-00000-of-00001.parquet").to_pandas()
    rows = []
    for _, r in t.iterrows():
        rows.append(dict(image=b64(r["image"]), question="<IMG>" + str(r["question"]).strip(),
                         answer={"1": "yes", "0": "no"}[str(r["gt_answer"]).strip()], answer_type="yn",
                         category=f"{r['category']}/{r['subcategory']}",
                         meta={k: str(r[k]) for k in ("set_id", "figure_id", "question_id", "visual_input")
                               if k in r}))
    write("HallusionBench", rows)


BUILDERS = {"visworld": visworld, "babyvision": babyvision, "vlmtunnel": vlmtunnel, "countqa": countqa,
            "pixmocount": pixmocount, "mihbench": mihbench, "treebench": treebench, "spatialviz": spatialviz,
            "erqa": erqa, "embspatial": embspatial, "vsr": vsr, "multihopspatial": multihopspatial, "stare": stare,
            "brickvision": brickvision, "mira": mira, "omnispatial": omnispatial,
            "mmerw_lite": mmerw_lite, "fsc147": fsc147, "spatialmqa": spatialmqa,
            "visulogic": visulogic, "mathverse": mathverse, "hrbench": hrbench, "mindcube": mindcube,
            "mathverse_td": mathverse_td, "hallusionbench": hallusionbench}

if __name__ == "__main__":
    for n in sys.argv[1:] or list(BUILDERS):
        try:
            BUILDERS[n]()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"FAILED {n}: {e}", flush=True)
