"""Stage 2 training data (docs/demystify_interleave_plan.md §3): ThinkMorph's 4 public HF sets -> the
parquet format ThinkMorph's own trainer reads (UnifiedEditIterableDataset), with 400 items per family
held out, plus one variant per ablation. Reads the HF cache parquet directly (pyarrow only).

Formats (official, from ThinkMorph issue #3, process_item verbatim for `interleaved`):
  image_list       [problem_image_0, reasoning_image_0]            (PNG bytes)
  instruction_list [INTERLEAVED_THINK_SYSTEM_PROMPT + question]
  output_text_list ["<think>" + thought_0 + "</think><image_start>",
                    "<image_end><think>" + thought_1 + "</think><answer>" + answer + "</answer>"]

Variants -> $LUMM_DATA/thinkmorph_train/<variant>/<family>/chunk_*.parquet + parquet_info.json
  interleaved  T1 (and T3: same data, read by the read-only dataset class)
  blackimg     T4: reasoning image replaced by a black image of the same size
  meanimg      T4': reasoning image replaced by the family's mean reasoning image (resized to the item)
  answer       T5: problem image + "<answer>..</answer>" only
  text         T2: vlm_sft JSONL (problem image + "<think>full_text_only_thought</think><answer>..</answer>")
  noimg        T6: the interleaved row with the reasoning image removed and nothing else changed: same
               instruction, same problem image, same thought_0 / thought_1 / answer text, as ONE output segment
               "<think>t0</think><think>t1</think><answer>..</answer>" (the official inferencer stops after a
               segment without <image_start>, so two segments would teach the model to stop after t0)
  noimgclean   T6': as noimg, but t0 + t1 replaced by ONE pure-text chain of thought (LLM rewrite without any
               mention of drawing / viewing the reasoning image, scripts/data/rewrite_textonly_thoughts.py):
               "<think>rewrite</think><answer>..</answer>"; rows without a usable rewrite are dropped (rewrite_usable)
  heldout      the 400/family held-out items, interleaved format + heldout_pids.json (never trained on)

  python scripts/train/prep_thinkmorph_train.py --variants interleaved blackimg meanimg answer text heldout
  # full data, no held-out split (as the released ThinkMorph-7B), from plain downloaded parquet dirs:
  python scripts/train/prep_thinkmorph_train.py --n-heldout 0 --hf-dir $LUMM_DATA/thinkmorph_hf \
      --out $LUMM_DATA/thinkmorph_train_full --variants interleaved noimg
"""
import argparse
import glob
import io
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

FAMILIES = {"chart": "Chart_Refocus", "jigsaw": "Jigsaw_Assembly", "nav": "Spatial_Navigation", "search": "Visual_Search"}
N_HELDOUT = 400
INTERLEAVED_THINK_SYSTEM_PROMPT = '''
Let's think step by step to answer the question. For text-based thinking, enclose the process within <think> </think>, e.g. <think> thinking process here </think>. For visual thinking, enclose the content within <image_start> </image_end>, e.g. <image_start> thinking image here </image_end>. Finally conclude with the final answer wrapped in <answer></answer> tags, i.e.<answer> answer here </answer>.
'''
SCHEMA = pa.schema([
    pa.field("image_list", pa.list_(pa.binary())),
    pa.field("instruction_list", pa.list_(pa.string())),
    pa.field("output_text_list", pa.list_(pa.string())),
])
ROWS_PER_GROUP, GROUPS_PER_FILE = 10, 10  # as the official script
MEAN_SIZE = (512, 512)


def hf_rows(hf_cache, name, hf_dir=None):
    if hf_dir:  # plain download: <hf_dir>/<name>/*.parquet (HF shard order = sorted names)
        files = sorted(glob.glob(f"{hf_dir}/{name}/*.parquet"))
    else:
        files = sorted(glob.glob(f"{hf_cache}/hub/datasets--ThinkMorph--{name}/snapshots/*/data/*.parquet"))
    assert files, f"no parquet for ThinkMorph/{name} under {hf_dir or hf_cache}"
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
    return rows


def split_heldout(rows, n=N_HELDOUT, seed=0):
    """Deterministic: sort by pid, sample n with Random(seed). n=0 keeps every row in HF order."""
    pids = sorted(r["pid"] for r in rows)
    assert len(set(pids)) == len(pids), "duplicate pids"
    if n == 0:
        return list(rows), []
    held = set(random.Random(seed).sample(pids, n))
    return [r for r in rows if r["pid"] not in held], [r for r in rows if r["pid"] in held]


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def as_png(cell):
    """HF image cell {bytes, path} -> PNG bytes exactly as the official script would save the PIL image."""
    return png_bytes(Image.open(io.BytesIO(cell["bytes"])))


def interleaved(r, reasoning_png=None):
    return {
        "image_list": [as_png(r["problem_image_0"]), reasoning_png if reasoning_png is not None else as_png(r["reasoning_image_0"])],
        "instruction_list": [INTERLEAVED_THINK_SYSTEM_PROMPT + r["question"]],
        "output_text_list": ["<think>" + r["resoning_thought_0"] + "</think><image_start>",
                             "<image_end><think>" + r["resoning_thought_1"] + "</think><answer>" + r["answer"] + "</answer>"],
    }


def noimg(r):
    """T6: interleaved() minus the reasoning image. Text is byte-identical to interleaved() once the image
    delimiters "<image_start>" / "<image_end>" (and the image itself) are dropped."""
    return {"image_list": [as_png(r["problem_image_0"])],
            "instruction_list": [INTERLEAVED_THINK_SYSTEM_PROMPT + r["question"]],
            "output_text_list": ["<think>" + r["resoning_thought_0"] + "</think><think>" + r["resoning_thought_1"]
                                 + "</think><answer>" + r["answer"] + "</answer>"]}


def noimg_clean(r, thought):
    """T6': noimg() with t0/t1 replaced by the validated pure-text rewrite (same instruction, problem image, answer)."""
    return {"image_list": [as_png(r["problem_image_0"])],
            "instruction_list": [INTERLEAVED_THINK_SYSTEM_PROMPT + r["question"]],
            "output_text_list": ["<think>" + thought + "</think><answer>" + r["answer"] + "</answer>"]}


# rule-check false positives, accepted after reading them (2026-11-30): "the visualization" = the chart itself,
# "revenue generated" / "Second generation" (chart content), "drawing the eye" (jigsaw scene description)
BENIGN = {"still mentions 'visualization'", "still mentions 'generated'", "still mentions 'generation'",
          "still mentions 'drawing'"}


def rewrite_usable(x):
    """ok, or only benign issues: the false positives above, a chart rewrite shorter than 25% but >= 15% of the
    (very redundant) original, or the answer-substring check failing on an answer with a stray quote."""
    if not x["thought"].strip():
        return False
    for i in x["issues"]:
        m = re.match(r"too short \((\d+)%", i)
        if i in BENIGN or (m and int(m.group(1)) >= 15) or i.startswith("the final answer ''"):
            continue
        return False
    return True


def load_rewrites(d, fam):
    out = {}
    for line in open(f"{d}/{fam}.jsonl"):
        x = json.loads(line)
        if rewrite_usable(x):
            out[x["pid"]] = x["thought"].strip()  # later lines (--redo-failed retries) win
    return out


def answer_only(r):
    return {"image_list": [as_png(r["problem_image_0"])],
            "instruction_list": [INTERLEAVED_THINK_SYSTEM_PROMPT + r["question"]],
            "output_text_list": ["<answer>" + r["answer"] + "</answer>"]}


def black_png(r):
    w, h = Image.open(io.BytesIO(r["reasoning_image_0"]["bytes"])).size
    return png_bytes(Image.new("RGB", (w, h), (0, 0, 0)))


def family_mean(rows):
    s = np.zeros((MEAN_SIZE[1], MEAN_SIZE[0], 3), np.float64)
    for r in rows:
        s += np.asarray(Image.open(io.BytesIO(r["reasoning_image_0"]["bytes"])).convert("RGB").resize(MEAN_SIZE, Image.BICUBIC), np.float64)
    return Image.fromarray(np.clip(np.rint(s / len(rows)), 0, 255).astype(np.uint8))


def write_parquet(records, out_dir):
    out_dir = out_dir.resolve()  # parquet_info keys must be absolute: the trainer matches them to data_dir joins
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("chunk_*.parquet"):
        old.unlink()
    info, per_file = {}, ROWS_PER_GROUP * GROUPS_PER_FILE
    for k, i in enumerate(range(0, len(records), per_file)):
        path = out_dir / f"chunk_{k}.parquet"
        with pq.ParquetWriter(path, schema=SCHEMA, version="2.6") as w:
            chunk = records[i:i + per_file]
            for j in range(0, len(chunk), ROWS_PER_GROUP):
                w.write_table(pa.Table.from_pylist(chunk[j:j + ROWS_PER_GROUP], schema=SCHEMA))
        info[str(path)] = {"num_row_groups": pq.ParquetFile(path).num_row_groups}
    (out_dir / "parquet_info.json").write_text(json.dumps(info, indent=1))
    return len(info)


def write_text_jsonl(rows, out_dir):
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "train.jsonl", "w") as f:
        for r in rows:
            name = f"{r['pid']}_problem.png"
            Image.open(io.BytesIO(r["problem_image_0"]["bytes"])).save(img_dir / name)
            f.write(json.dumps({"image": name, "conversations": [
                {"from": "human", "value": "<image>" + INTERLEAVED_THINK_SYSTEM_PROMPT + r["question"]},
                {"from": "gpt", "value": "<think>" + r["full_text_only_thought"] + "</think><answer>" + r["answer"] + "</answer>"},
            ]}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-cache", default=os.environ.get("HF_HOME", ""))
    ap.add_argument("--hf-dir", default=None, help="plain parquet download dir (<dir>/<HF name>/*.parquet)")
    ap.add_argument("--n-heldout", type=int, default=N_HELDOUT, help="per family; 0 = train on everything")
    ap.add_argument("--out", default=os.path.join(os.environ.get("LUMM_DATA", "data"), "thinkmorph_train"))
    ap.add_argument("--variants", nargs="+", default=["interleaved", "blackimg", "meanimg", "answer", "text", "heldout"],
                    choices=["interleaved", "blackimg", "meanimg", "answer", "text", "heldout", "noimg", "noimgclean"])
    ap.add_argument("--rewrite-dir", default=os.path.join(os.environ.get("LUMM_DATA", "data"), "thinkmorph_textonly_rewrite"))
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), help="subset, to run families in parallel")
    args = ap.parse_args()
    out = Path(args.out)
    summary = {}
    for fam, name in ((f, FAMILIES[f]) for f in args.families):
        rows = hf_rows(args.hf_cache, name, args.hf_dir)
        train, held = split_heldout(rows, args.n_heldout)
        summary[fam] = {"total": len(rows), "train": len(train), "heldout": len(held)}
        (out / "heldout").mkdir(parents=True, exist_ok=True)
        (out / "heldout" / f"{fam}_pids.json").write_text(json.dumps(sorted(r["pid"] for r in held)))
        mean = family_mean(train) if "meanimg" in args.variants else None
        for v in args.variants:
            d = out / v / fam
            if v == "interleaved":
                n = write_parquet([interleaved(r) for r in train], d)
            elif v == "blackimg":
                n = write_parquet([interleaved(r, black_png(r)) for r in train], d)
            elif v == "meanimg":
                n = write_parquet([interleaved(r, png_bytes(mean.resize(Image.open(io.BytesIO(r["reasoning_image_0"]["bytes"])).size, Image.BICUBIC)))
                                   for r in train], d)
            elif v == "noimg":
                n = write_parquet([noimg(r) for r in train], d)
            elif v == "noimgclean":
                rw = load_rewrites(args.rewrite_dir, fam)
                keep = [r for r in train if r["pid"] in rw]
                summary[fam]["noimgclean_rows"] = len(keep)
                n = write_parquet([noimg_clean(r, rw[r["pid"]]) for r in keep], d)
            elif v == "answer":
                n = write_parquet([answer_only(r) for r in train], d)
            elif v == "text":
                write_text_jsonl(train, d)
                n = 1
            elif v == "heldout":
                n = write_parquet([interleaved(r) for r in held], d)
            else:
                raise ValueError(v)
            summary[fam][f"{v}_files"] = n  # not summary[fam][v]: "heldout" would clobber the item count
            print(f"[{fam}] {v}: {n} file(s) -> {d}", flush=True)
    for fam, d in summary.items():  # per-family files, then a merge (parallel per-family runs; last one wins)
        (out / f"summary_{fam}.json").write_text(json.dumps({fam: d}, indent=1))
    merged = {}
    for p in sorted(out.glob("summary_*.json")):
        merged.update(json.loads(p.read_text()))
    (out / "summary.json").write_text(json.dumps(merged, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
