"""Model-agnostic helpers shared by eval_thinkmorph_fast.py, eval_vilau_fast.py,
and eval_showo2_fast.py: TSV loading, prompt construction, answer extraction,
and the resume-by-idx JSONL bookkeeping. Keeping these identical across the
three drivers is what makes the resulting accuracy numbers directly comparable
in the big-table aggregation scripts.
"""
import ast
import base64
import glob
import io
import json
import os
import re

import pandas as pd
from PIL import Image

LMUDATA_ROOT = os.path.expanduser(os.environ.get("LMUData", "~/LMUData"))

# Multi-image fix gate (2026-11-06). 4 of the 11 TSVs (BLINK, BLINK_Jigsaw,
# VSP_maze, SAT_circular) store `image` as a stringified python list of b64
# images; the legacy path fed only the FIRST one (b64decode silently drops the
# [' ,] chars and PIL stops at the first image's end marker). Gated by env var
# so in-flight sweeps keep the legacy behavior and stay internally comparable.
MULTI_IMAGE = os.environ.get("LUMM_MULTI_IMAGE", "0") == "1"


def load_dataset(name: str) -> pd.DataFrame:
    path = os.path.join(LMUDATA_ROOT, f"{name}.tsv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path, sep="\t")
    print(f"Loaded {name}: {len(df)} samples from {path}", flush=True)
    return df


def decode_image(b64: str) -> Image.Image:
    if b64.startswith("/") and len(b64) < 1024 and os.path.isfile(b64):  # extended benchmarks: an absolute path
        return Image.open(b64).convert("RGB")                             # (base64 JPEG also starts with "/9j/")
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def load_row_images(row) -> list:
    """All images of a TSV row, in order (handles both plain-b64 and
    stringified-list `image` fields)."""
    s = str(row["image"])
    if s.startswith("["):
        return [decode_image(b) for b in ast.literal_eval(s)]
    return [decode_image(s)]


# extended benchmarks (scripts/data/build_bench_tsv.py): the question is the official prompt (options inline, images at
# <IMG> slots), followed by one answer-format instruction per answer_type; scored offline by scripts/score_ext_bench.py
EXT_INSTR = {
    "mc": "Answer with the option's letter. Give the final answer inside <answer></answer> tags, e.g. <answer>B</answer>.",
    "int": "Give the final answer as a single number inside <answer></answer> tags, e.g. <answer>3</answer>.",
    "yn": "Give the final answer, yes or no, inside <answer></answer> tags, e.g. <answer>yes</answer>.",
}
EXT_DEFAULT = "Give the final answer inside <answer></answer> tags."


def is_ext(row) -> bool:
    return "answer_type" in row and pd.notna(row.get("answer_type"))


EXT_COT = "First reason step by step inside <think> </think> tags, then answer."


def ext_prompt(row, text_cot=False) -> str:
    """text_cot: ask for a written chain of thought first (the text-only control of interleaved reasoning)."""
    instr = EXT_INSTR.get(row["answer_type"], EXT_DEFAULT)
    return f"{row['question']}\n\n{EXT_COT + ' ' if text_cot else ''}{instr}"


def ext_answer(text: str) -> str:
    """Raw content of the last <answer>...</answer> (free-form; the scorer re-parses the output tail)."""
    m = re.findall(r"<answer>(.*?)</answer>", text or "", re.S)
    return m[-1].strip()[:300] if m else ""


def ext_image_inputs(row):
    """Return the normal extended prompt and the images for its ordered slots."""
    prompt = ext_prompt(row)
    images = load_row_images(row)
    if prompt.count("<IMG>") != len(images):
        raise ValueError(f"{prompt.count('<IMG>')} image slots for {len(images)} images")
    return images, prompt


def sample_indices(n_rows: int, n: int) -> list:
    """n evenly spaced row indices (smoke runs)."""
    return sorted({round(k * (n_rows - 1) / max(n - 1, 1)) for k in range(n)})


def stitch_images(imgs, sep=8, max_h=768, bg=(255, 255, 255)) -> Image.Image:
    """Horizontal concat at a common height (VLMEvalKit convention for models
    without native multi-image input), thin white separator between images."""
    if len(imgs) == 1:
        return imgs[0]
    h = min(max(im.height for im in imgs), max_h)
    scaled = [im.resize((max(1, round(im.width * h / im.height)), h)) for im in imgs]
    canvas = Image.new("RGB", (sum(im.width for im in scaled) + sep * (len(scaled) - 1), h), bg)
    x = 0
    for im in scaled:
        canvas.paste(im, (x, 0))
        x += im.width + sep
    return canvas


def load_input_image(row) -> Image.Image:
    """Single-canvas entry point for the single-image drivers. Legacy behavior
    (first image only) unless LUMM_MULTI_IMAGE=1."""
    if not MULTI_IMAGE:
        return decode_image(row["image"])
    return stitch_images(load_row_images(row))


# ---------------------------------------------------------------------------
# Prompt construction (identical to eval_thinkmorph_fast.py)
# ---------------------------------------------------------------------------
def build_mc_prompt(row, text_cot=False) -> str:
    q = row["question"]
    option_letters = [L for L in ["A", "B", "C", "D", "E", "F"] if pd.notna(row.get(L, None))]
    options = "\n".join(f"{L}. {row[L]}" for L in option_letters)
    letter_list = ", ".join(option_letters[:-1]) + f", or {option_letters[-1]}"
    if text_cot:
        instr = (
            f"First reason step by step inside <think> </think> tags, then output ONLY the "
            f"answer letter ({letter_list}) inside <answer></answer> tags, "
            f"e.g. <think> your reasoning here </think> <answer>C</answer>."
        )
    else:
        instr = (
            f"Think step by step. At the end output ONLY the answer letter "
            f"({letter_list}) inside <answer></answer> tags, e.g. <answer>C</answer>."
        )
    return f"{q}\n{options}\n\n{instr}"


def build_open_prompt(row, text_cot=False) -> str:
    q = row["question"]
    if text_cot:
        instr = ("First reason step by step inside <think> </think> tags, then provide a concise "
                 "final answer inside <answer></answer> tags.")
    else:
        instr = ("Think step by step. Provide a concise final answer inside "
                 "<answer></answer> tags.")
    return f"{q}\n\n{instr}"


# LUMM_PROMPT=trainfmt (2026-11-22, Show-o2 / VILA-U SFT evals): prompts in the SFT data's own format.
# In the ThinkMorph training data only Jigsaw_Assembly is multiple choice, written as below with no
# answer instruction; Visual_Search / Chart_Refocus questions are the bare question.
PROMPT_STYLE = os.environ.get("LUMM_PROMPT", "default")


def option_text(v) -> str:
    """Option text as written in the question; CV-Bench count options are read by pandas as
    floats ("3.0"), so integral floats print as ints."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def build_trainfmt_prompt(row) -> str:
    q = str(row["question"]).strip()
    letters = [L for L in ["A", "B", "C", "D", "E", "F"] if pd.notna(row.get(L, None))]
    if not letters:
        return q
    q = re.sub(r"\s*Select from the following choices\.?$", "", q)  # BLINK's own option lead-in
    opts = "".join(f"({L}) {option_text(row[L])}\n" for L in letters)
    return f"{q}\n\nSelect the correct answer from the following {len(letters)} choices:\n\n{opts}"


def build_prompt(row, text_cot=False) -> str:
    q = str(row["question"])
    if q.startswith("You are a maze solver.") and "<TEST-IMAGE>" not in q:
        return q  # VSP_maze_trainfmt: the training instruction, verbatim (scripts/tm_maze_trainfmt.py)
    if PROMPT_STYLE == "trainfmt":
        return build_trainfmt_prompt(row)
    if any(pd.notna(row.get(L, None)) for L in ["A", "B", "C", "D"]):
        return build_mc_prompt(row, text_cot)
    return build_open_prompt(row, text_cot)


# ---------------------------------------------------------------------------
# Answer extraction (identical to eval_thinkmorph_fast.py)
# ---------------------------------------------------------------------------
_ANS_RE = re.compile(r"<answer>\s*([A-Za-z0-9]+)\s*</answer>", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{\s*([A-Za-z0-9]+)\s*\}")


def extract_answer(text: str) -> str:
    for rx in (_ANS_RE, _BOXED_RE):
        m = rx.search(text or "")
        if m:
            return m.group(1).strip().upper()
    lines = (text or "").strip().split("\n")
    if lines:
        cands = re.findall(r"\b([A-D])\b", lines[-1])
        if cands:
            return cands[-1].upper()
    return ""


_ANS_FULL_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


def extract_answer_with_options(text: str, row) -> str:
    """extract_answer + two fallbacks for ThinkMorph-SFT'd models: multi-word
    <answer> contents (e.g. '<answer>pale yellow</answer>', which the
    single-word regex misses), and open-text answers mapped to option letters
    via match_option. No-op for models that already emit clean letters."""
    pred = extract_answer(text)
    if not pred:
        m = _ANS_FULL_RE.search(text or "")
        if m:
            pred = m.group(1).strip().upper()
    return match_option(pred, row)


def match_option(pred: str, row) -> str:
    """If `pred` is not already a valid option letter, try matching it against
    the option TEXTS and map to the letter. Needed because ThinkMorph-SFT'd
    models inherit the training data's open-text answer style (e.g. answering
    'red' instead of 'C'). No-op for predictions that are already letters, so
    existing letter-emitting models' scores are unaffected.
    """
    letters = [L for L in ["A", "B", "C", "D", "E", "F"] if pd.notna(row.get(L, None))]
    if not letters:
        return pred
    if pred in letters:
        return pred
    p = (pred or "").strip().lower()
    if not p:
        return pred
    p = option_text(float(p)) if re.fullmatch(r"-?\d+(\.0+)?", p) else p   # "3.0" == "3"
    exact = [L for L in letters if option_text(row[L]).lower() == p]
    if len(exact) == 1:
        return exact[0]
    sub = [L for L in letters
           if p in option_text(row[L]).lower() or option_text(row[L]).lower() in p]
    if len(sub) == 1:
        return sub[0]
    return pred


def join_output(output_list):
    parts = []
    for o in output_list:
        if isinstance(o, str):
            parts.append(o)
        elif isinstance(o, Image.Image):
            parts.append(f"[Image {o.size}]")
        elif isinstance(o, tuple) and o and o[0] == "RAW_LATENT":
            parts.append(f"[RAW_LATENT shape={o[1]}]")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Resume-by-idx JSONL bookkeeping
# ---------------------------------------------------------------------------
def load_done_idxs(out_file) -> set:
    """Idxs already done for this dataset, across ALL worker files in the output
    dir (not just this worker's) — so the worker count can change between
    resumes without redoing or duplicating items. `out_file` is this worker's
    own <ds>_worker<i>.jsonl path."""
    out_file = str(out_file)
    stem = re.sub(r"_worker\d+\.jsonl$", "", os.path.basename(out_file))
    retry_errors = os.environ.get("LUMM_RETRY_EVAL_ERRORS") == "1"
    done = set()
    for f_path in glob.glob(os.path.join(os.path.dirname(out_file) or ".",
                                         f"{stem}_worker*.jsonl")):
        with open(f_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:  # line cut by a kill mid-write; redo that item
                        continue
                    # CUDA OOM is transient (too many procs on one GPU): retry it on resume.
                    # Purge such lines before re-running (aggregators keep the first record per idx).
                    error = rec.get("error")
                    if "out of memory" not in str(error) and not (retry_errors and error):
                        done.add(rec.get("idx"))
    if done:
        print(f"Resuming: {len(done)} samples already done (all workers), skipping.", flush=True)
    return done


def append_result(out_file, record: dict):
    with open(out_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
