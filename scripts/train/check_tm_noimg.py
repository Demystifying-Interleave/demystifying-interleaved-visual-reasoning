"""CPU check of the noimg (T6) training data against interleaved (T1), full-data build:
    LUMM_TM_TRAIN=$LUMM_DATA/thinkmorph_train_full python scripts/train/check_tm_noimg.py [--fams nav ...]

1. Row level, every row: same instruction, byte-identical problem image, no reasoning image, and the output
   text equals T1's two segments joined with "<image_start>" / "<image_end>" removed.
2. Pack level, through ThinkMorph's own PackedDataset (real tokenizer, transforms, pack_sequence, to_tensor):
   the CE-supervised tokens of each T6 sample decode to "<think>t0</think><think>t1</think><answer>a</answer>"
   + <|im_end|>, the T1 sample's to the same text split around the image; T6 packs carry no MSE target; the
   supervised text tokens of T6 == T1's minus the image delimiters' tokens.
With --clean: the same checks for T6' (noimgclean) against T6: same rows, instruction and problem image, output
"<think>rewrite</think><answer>a</answer>" with the rewrite from prep_thinkmorph_train.load_rewrites, packs carry
no MSE target and every supervised segment is a full T6' target.
"""
import argparse
import io
import os
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import yaml

TM = os.path.join(os.environ["LUMM_ROOT"], "third_party", "ThinkMorph_train")
sys.path.insert(0, TM)
os.chdir(TM)
from data.data_utils import add_special_tokens  # noqa: E402
from data.dataset_base import DataConfig, PackedDataset  # noqa: E402
from data.dataset_info import TM_ROOT  # noqa: E402
from modeling.qwen2 import Qwen2Tokenizer  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def rows(variant, fam):
    d = Path(TM_ROOT) / variant / fam
    out = []
    for f in sorted(d.glob("chunk_*.parquet"), key=lambda p: int(p.stem.split("_")[1])):
        out += pq.read_table(f).to_pylist()
    return out


def packs(group, fams, tok, ids, n_packs, tokens):
    cfg = yaml.safe_load(open(f"data/configs/{group}_full.yaml"))
    g = cfg[group]
    keep = [i for i, n in enumerate(g["dataset_names"]) if n[3:] in fams]
    g["dataset_names"] = [g["dataset_names"][i] for i in keep]
    g["num_used_data"] = [g["num_used_data"][i] for i in keep]
    dc = DataConfig(grouped_datasets=cfg, text_cond_dropout_prob=0.0, vit_cond_dropout_prob=0.0,
                    vae_cond_dropout_prob=0.3, vae_image_downsample=16, max_latent_size=64,
                    vit_patch_size=14, max_num_patch_per_side=70)
    ds = PackedDataset(dc, tokenizer=tok, special_tokens=ids, local_rank=0, world_size=1, num_workers=1,
                       expected_num_tokens=tokens, max_num_tokens=tokens, prefer_buffer_before=tokens // 2,
                       use_flex=True)
    ds.set_epoch(42)
    it = iter(ds)
    return [next(it) for _ in range(n_packs)]


def supervised_text(p, tok):
    """Decode the CE labels of a pack, split per sample by <|im_end|> boundaries kept as text."""
    return tok.decode(p["packed_label_ids"].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", nargs="+", default=["chart", "jigsaw", "nav", "search"])
    ap.add_argument("--packs", type=int, default=6)
    ap.add_argument("--clean", action="store_true", help="check noimgclean (T6') against noimg (T6)")
    args = ap.parse_args()
    tok, ids, _ = add_special_tokens(Qwen2Tokenizer.from_pretrained(os.path.join(os.environ["LUMM_MODELS"], "BAGEL-7B-MoT")))

    if args.clean:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from prep_thinkmorph_train import load_rewrites
        rw_dir = os.path.join(os.environ["LUMM_DATA"], "thinkmorph_textonly_rewrite")
        for fam in args.fams:
            r6, rc = rows("noimg", fam), rows("noimgclean", fam)
            rw = list(load_rewrites(rw_dir, fam).values())
            check(f"{fam}.rows", len(r6) == len(rc), f"{len(r6)} vs {len(rc)}")
            bad = 0
            for a, b in zip(r6, rc):
                o = b["output_text_list"]
                ok = (a["instruction_list"] == b["instruction_list"] and b["image_list"] == a["image_list"]
                      and len(o) == 1 and o[0].startswith("<think>") and o[0].count("<think>") == 1
                      and "<image_start>" not in o[0]
                      and o[0].split("</think>", 1)[1] == a["output_text_list"][0].rsplit("</think>", 1)[1])
                bad += not ok
            check(f"{fam}.row-level T6' == T6 with one rewritten think segment", bad == 0, f"{bad} mismatching rows")
            thoughts = {o["output_text_list"][0].split("</think>", 1)[0].removeprefix("<think>") for o in rc}
            check(f"{fam}.thoughts are the validated rewrites", thoughts <= set(rw), f"{len(thoughts)} distinct")
            ps = packs("tm_noimgclean", [fam], tok, ids, args.packs, 16384)
            text = "".join(supervised_text(p, tok) for p in ps)
            check(f"{fam}.tm_noimgclean no MSE target", not any(len(p.get("mse_loss_indexes", [])) > 0 for p in ps))
            segs = [s for s in text.split("<|im_end|>") if s]
            exp = {r["output_text_list"][0] for r in rc}
            check(f"{fam}.tm_noimgclean every supervised segment is a full T6' target", bool(segs) and all(s in exp for s in segs),
                  f"{len(segs)} segments")
        print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}", flush=True)
        sys.exit(1 if FAILS else 0)

    for fam in args.fams:
        r1, r6 = rows("interleaved", fam), rows("noimg", fam)
        check(f"{fam}.rows", len(r1) == len(r6) and len(r1) in (6000, 6990), f"{len(r1)} vs {len(r6)}")
        bad = 0
        for a, b in zip(r1, r6):
            o1 = a["output_text_list"]
            want = o1[0].removesuffix("<image_start>") + o1[1].removeprefix("<image_end>")
            ok = (a["instruction_list"] == b["instruction_list"] and len(b["image_list"]) == 1
                  and b["image_list"][0] == a["image_list"][0] and len(a["image_list"]) == 2
                  and o1[0].endswith("</think><image_start>") and o1[1].startswith("<image_end><think>")
                  and b["output_text_list"] == [want])
            bad += not ok
        check(f"{fam}.row-level T6 == T1 minus image", bad == 0, f"{bad} mismatching rows")

        for group in ("tm_interleaved", "tm_noimg"):
            ps = packs(group, [fam], tok, ids, args.packs, 32768 if group == "tm_interleaved" else 16384)
            n_samples = sum(len(p["sample_lens"]) - 1 for p in ps)  # last entry = flex padding
            # to_tensor emits mse_loss_indexes whenever a VAE image is present (conditions carry t=-inf), so
            # "no MSE target" means an empty index set
            has_mse = any(len(p.get("mse_loss_indexes", [])) > 0 for p in ps)
            text = "".join(supervised_text(p, tok) for p in ps)
            if group == "tm_noimg":
                check(f"{fam}.{group} no MSE target", not has_mse)
                check(f"{fam}.{group} no image delimiter text", "<image_start>" not in text and "<image_end>" not in text)
                segs = [s for s in text.split("<|im_end|>") if s]
                exp = {r["output_text_list"][0] for r in r6}
                check(f"{fam}.{group} every supervised segment is a full T6 target", all(s in exp for s in segs),
                      f"{len(segs)} segments in {n_samples} samples")
            else:
                check(f"{fam}.{group} has MSE target", has_mse)
                segs = [s for s in text.split("<|im_end|>") if s]
                exp = {r["output_text_list"][0] for r in r1} | {r["output_text_list"][1] for r in r1}
                check(f"{fam}.{group} every supervised segment is a T1 segment", all(s in exp for s in segs),
                      f"{len(segs)} segments in {n_samples} samples")
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
