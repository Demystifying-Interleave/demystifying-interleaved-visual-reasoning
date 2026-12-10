"""CPU check of the Stage 2 training data (run on vast in the bagel env, from any cwd):
    python scripts/train/check_tm_ablation_data.py
Uses ThinkMorph's own dataset classes (overlay in patches/ThinkMorph) on real rows and asserts, per variant,
the sequence plan (which segments carry loss), image content, held-out disjointness and token budgets."""
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

TM = os.path.join(os.environ["LUMM_ROOT"], "third_party", "ThinkMorph_train")  # the trainer's overlay (has TM_ROOT)
sys.path.insert(0, TM)
from data.data_utils import add_special_tokens  # noqa: E402
from data.dataset_info import DATASET_INFO, DATASET_REGISTRY, TM_ROOT  # noqa: E402
from data.transforms import ImageTransform  # noqa: E402
from modeling.qwen2 import Qwen2Tokenizer  # noqa: E402

MODEL = os.path.join(os.environ["LUMM_MODELS"], "BAGEL-7B-MoT")
FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def plan(data):
    return [(p["type"], p["loss"]) for p in data["sequence_plan"]]


def make(group, tok):
    ds = DATASET_REGISTRY[group].__new__(DATASET_REGISTRY[group])
    ds.tokenizer = tok
    ds.transform = ImageTransform(1024, 512, 16)
    ds.vit_transform = ImageTransform(518, 224, 14)
    return ds


def rows(variant, fam, n=None):
    d = Path(TM_ROOT) / variant / fam
    files = sorted(d.glob("chunk_*.parquet"), key=lambda p: int(p.stem.split("_")[1]))
    out = []
    for f in files:
        out += pq.read_table(f).to_pylist()
        if n and len(out) >= n:
            return out[:n]
    return out


def main():
    tok, _, _ = add_special_tokens(Qwen2Tokenizer.from_pretrained(MODEL))
    summary = json.load(open(Path(TM_ROOT) / "summary.json"))
    T1 = [("vae_image", 0), ("vit_image", 0), ("text", 0), ("text", 1), ("vae_image", 1), ("vae_image", 0),
          ("vit_image", 0), ("text", 1)]
    for fam in ("chart", "jigsaw", "nav", "search"):
        s = summary[fam]
        check(f"{fam}.counts", s["heldout"] == 400 and s["train"] + 400 == s["total"], str(s))
        r1 = rows("interleaved", fam, 50)
        d = make("tm_interleaved", tok).parse_row(r1[0])
        check(f"{fam}.T1 plan", plan(d) == T1, str(plan(d)))
        o = r1[0]["output_text_list"]
        check(f"{fam}.T1 template", o[0].startswith("<think>") and o[0].endswith("</think><image_start>")
              and o[1].startswith("<image_end><think>") and "</think><answer>" in o[1] and o[1].endswith("</answer>"))
        check(f"{fam}.T1 prompt", r1[0]["instruction_list"][0].startswith("\nLet's think step by step"))
        n_tok = [make("tm_interleaved", tok).parse_row(r)["num_tokens"] for r in r1]
        check(f"{fam}.T1 tokens/sample <= 16384 (max_num_tokens_per_sample)", max(n_tok) <= 16384,
              f"min {min(n_tok)} median {int(np.median(n_tok))} max {max(n_tok)}")
        d = make("tm_readonly", tok).parse_row(r1[0])
        check(f"{fam}.T3 no image loss", not any(t == "vae_image" and l for t, l in plan(d))
              and sum(t == "text" and l for t, l in plan(d)) == 2 and sum(t == "vit_image" for t, _ in plan(d)) == 2, str(plan(d)))
        rb = rows("blackimg", fam, 3)
        img = Image.open(io.BytesIO(rb[0]["image_list"][1]))
        ref = Image.open(io.BytesIO(r1[0]["image_list"][1]))
        check(f"{fam}.T4 black", np.asarray(img).max() == 0 and img.size == ref.size
              and rb[0]["output_text_list"] == r1[0]["output_text_list"] and rb[0]["image_list"][0] == r1[0]["image_list"][0])
        rm = rows("meanimg", fam, 3)
        mi = np.asarray(Image.open(io.BytesIO(rm[0]["image_list"][1])).convert("RGB"), np.float64)
        check(f"{fam}.T4' mean image", mi.std() > 1 and Image.open(io.BytesIO(rm[0]["image_list"][1])).size == ref.size
              and not np.array_equal(mi, np.asarray(ref.convert("RGB"), np.float64)))
        ra = rows("answer", fam, 3)
        d = make("tm_answer", tok).parse_row(ra[0])
        check(f"{fam}.T5 plan", plan(d) == [("vae_image", 0), ("vit_image", 0), ("text", 0), ("text", 1)]
              and ra[0]["output_text_list"][0].startswith("<answer>"), str(plan(d)))
        lines = [json.loads(x) for x in open(Path(TM_ROOT) / "text" / fam / "train.jsonl")]
        conv = lines[0]["conversations"]
        check(f"{fam}.T2 jsonl", len(lines) == s["train"] and conv[0]["from"] == "human" and conv[0]["value"].startswith("<image>")
              and conv[1]["value"].startswith("<think>") and conv[1]["value"].endswith("</answer>")
              and (Path(TM_ROOT) / "text" / fam / "images" / lines[0]["image"]).exists())
        # held-out never trained on: compare (question, thought_0) keys
        key = lambda r: (r["instruction_list"][0], r["output_text_list"][0])  # noqa: E731
        train_keys = {key(r) for r in rows("interleaved", fam)}
        held = rows("heldout", fam)
        check(f"{fam}.heldout disjoint", len(held) == 400 and not any(key(r) in train_keys for r in held)
              and len(train_keys) == s["train"], f"train {len(train_keys)} held {len(held)}")
        info = json.load(open(Path(TM_ROOT) / "interleaved" / fam / "parquet_info.json"))
        check(f"{fam}.parquet_info", all(pq.ParquetFile(p).num_row_groups == v["num_row_groups"] for p, v in info.items())
              and DATASET_INFO["tm_interleaved"][f"tm_{fam}"]["num_files"] == len(info))
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
