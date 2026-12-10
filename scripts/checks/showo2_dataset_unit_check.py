"""Unit check for ThinkMorphCoTDataset (run on the server, env `showo2`):
  1. modality_positions has exactly 2 non-zero-length image slots
  2. image_need_loss == [False, True]
  3. labels contain both masked (-100) and real stretches
  4. NEW (post-diagnostic): the decoded unmasked text of every checked example ends
     with a complete `</answer>` tag -- the 2026-07 run truncated it away in ~35%
     of examples (docs/sft_diagnostic_vilau_showo2.md §1)
  5. NEW: full-dataset length audit (tokenize-only, no image loading): count how many
     examples need thought_0 trimming under the 4096 budget, and assert the
     question+answer segments alone NEVER exceed it.

    ./run.sh h200 check_showo2_ds --env showo2 -- python3 scripts/checks/showo2_dataset_unit_check.py
"""
import json
import os
import sys
from pathlib import Path

LUMM_ROOT = os.environ.get("LUMM_ROOT", str(Path(__file__).resolve().parents[3]))

SHOWO2_ROOT = os.environ.get(
    "SHOWO2_ROOT", f"{LUMM_ROOT}/third_party/Show-o/show-o2")
LUMM_DATA = os.environ.get("LUMM_DATA", f"{LUMM_ROOT}/data")
ANNO = os.environ.get("ANNO", os.path.join(LUMM_DATA, "thinkmorph_showo2/train_annotations.json"))
sys.path.insert(0, SHOWO2_ROOT)

from models.misc import get_text_tokenizer  # noqa: E402
from utils import path_to_llm_name  # noqa: E402
from datasets.thinkmorph_dataset import ThinkMorphCoTDataset  # noqa: E402

LLM_PATH = "Qwen/Qwen2.5-1.5B-Instruct"
tok, showo_token_ids = get_text_tokenizer(LLM_PATH, add_showo_tokens=True,
                                          return_showo_token_ids=True,
                                          llm_name=path_to_llm_name[LLM_PATH])

MAX_SEQ_LEN = 4096
ds = ThinkMorphCoTDataset(
    root="",
    anno_path=ANNO,
    text_tokenizer=tok,
    max_seq_len=MAX_SEQ_LEN, image_size=432, num_image_tokens=729, max_num_images=2,
    showo_token_ids=showo_token_ids,
)
print(f"dataset len = {len(ds)}  text_budget = {ds.text_budget}")

# pick one example per source dataset (incl. a long jigsaw one)
samples = ds.samples
by_src = {}
for k, s in enumerate(samples):
    by_src.setdefault(s.get("source_dataset", "?"), k)
check_idxs = sorted(by_src.values())
print(f"checking idxs {check_idxs} ({list(by_src)})")

for i in check_idxs:
    d = ds[i]
    mp = d["modality_positions"]
    inl = d["image_need_loss"]
    labels = d["text_labels"]
    nonzero = [(off, n) for off, n in mp.tolist() if n > 0]
    assert len(nonzero) == 2, f"expected 2 image slots, got {len(nonzero)}"
    assert inl.tolist()[:2] == [False, True], f"expected [False, True], got {inl.tolist()}"
    n_ignore = (labels == -100).sum().item()
    n_real = (labels != -100).sum().item()
    assert n_ignore > 0 and n_real > 0

    # NEW: the real (unmasked, in-vocab) label text must contain a complete answer tag
    real_ids = [t for t in labels.tolist() if 0 <= t < len(tok)]
    real_text = tok.decode(real_ids)
    assert "</answer>" in real_text, (
        f"example {i}: </answer> missing from supervised text -- truncation bug is back")
    # v4 data (--target-style thinkmorph): both thoughts must survive in the supervised
    # text WITH their tags, question (masked) must contribute none
    if samples[i]["texts"][1].startswith("<think>"):
        assert real_text.count("<think>") == 2 and real_text.count("</think>") == 2, (
            f"example {i}: v4 supervised text must contain exactly 2 <think></think> pairs, "
            f"got {real_text.count('<think>')}/{real_text.count('</think>')}")
        assert "</think><answer>" in real_text, f"example {i}: v4 answer must follow </think>"
    print(f"--- example {i} ({samples[i].get('source_dataset')}): image_need_loss OK, "
          f"n_real={n_real}, supervised text ends ...{real_text[-60:]!r}")

print("\nSTRUCTURAL CHECKS PASSED")

# ---- full-dataset length audit (tokenize-only; no images) ----
n_trim, n_fatal, max_total = 0, 0, 0
for k, s in enumerate(samples):
    toks = [tok(t, add_special_tokens=False).input_ids for t in s["texts"]]
    total = sum(map(len, toks))
    max_total = max(max_total, total)
    if total > ds.text_budget:
        n_trim += 1
        if len(toks[0]) + len(toks[2]) + 8 > ds.text_budget:
            n_fatal += 1
    assert "<answer>" in s["texts"][2], f"raw sample {k} missing <answer>"
print(f"\nLENGTH AUDIT over {len(samples)} samples: max_total_text_tokens={max_total}, "
      f"need thought_0 trim: {n_trim} ({n_trim / len(samples):.2%}), "
      f"q+answer alone over budget (FATAL): {n_fatal}")
assert n_fatal == 0, "some examples cannot fit even with thought_0 fully trimmed"
print("ALL UNIT CHECKS PASSED")
