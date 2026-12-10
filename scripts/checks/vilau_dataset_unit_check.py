"""Unit check for LazyInterleavedThinkMorphDataset (run on the server, env `vilau`):
  1. exactly 2 IMAGE_TOKEN_INDEX occurrences in input_ids
  2. label at the FIRST image (input, human turn) == IGNORE_INDEX
  3. label at the SECOND image (reasoning, gpt turn) != IGNORE_INDEX
  4. NEW (post-diagnostic): the decoded unmasked text contains a complete `</answer>`
     and the sequence is not hitting model_max_length (pre-image-expansion), so
     nothing is silently truncated.

    ./run.sh h200 check_vilau_ds --env vilau --gpus 0 -- python3 scripts/checks/vilau_dataset_unit_check.py
"""
import os
import sys
from pathlib import Path

LUMM_ROOT = os.environ.get("LUMM_ROOT", str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, f"{LUMM_ROOT}/third_party/vila-u")

import torch  # noqa: E402
import vila_u  # noqa: E402
from vila_u.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX  # noqa: E402
from vila_u.data.interleave_dataset import LazyInterleavedThinkMorphDataset  # noqa: E402

model = vila_u.load(f"{LUMM_ROOT}/models/vila-u-7b-256")
tokenizer = model.tokenizer


class DataArgs:
    pass


data_args = DataArgs()
data_args.image_processor = model.get_vision_tower().image_processor
data_args.is_multimodal = True
data_args.mm_use_im_start_end = model.config.mm_use_im_start_end
data_args.image_aspect_ratio = getattr(model.config, "image_aspect_ratio", "resize")

ds = LazyInterleavedThinkMorphDataset(
    data_path=os.environ.get("DATA_PATH", f"{LUMM_ROOT}/data/thinkmorph_vilau/train.json"),
    image_folder="",
    tokenizer=tokenizer,
    data_args=data_args,
    training_args=None,
)
print(f"dataset len = {len(ds)}")

# one example per source dataset
by_src = {}
for k, s in enumerate(ds.list_data_dict):
    by_src.setdefault(s.get("source_dataset", "?"), k)
check_idxs = sorted(by_src.values())
print(f"checking idxs {check_idxs} ({list(by_src)})")

max_len = tokenizer.model_max_length
n_at_cap = 0
for i in check_idxs:
    d = ds[i]
    ids, labels = d["input_ids"], d["labels"]
    img_positions = (ids == IMAGE_TOKEN_INDEX).nonzero().flatten().tolist()
    assert len(img_positions) == 2, f"expected 2 image tokens, got {len(img_positions)}"
    p0, p1 = img_positions
    assert labels[p0].item() == IGNORE_INDEX, "input image position should be masked"
    assert labels[p1].item() != IGNORE_INDEX, "reasoning image position should NOT be masked"

    real_ids = [t for t in labels.tolist() if 0 <= t < len(tokenizer)]
    real_text = tokenizer.decode(real_ids)
    assert "</answer>" in real_text, f"example {i}: </answer> missing from supervised text"
    # v4 data (--target-style thinkmorph): both thoughts tagged in the supervised text
    if ds.list_data_dict[i]["conversations"][1]["value"].count("<think>") == 2:
        assert real_text.count("<think>") == 2 and real_text.count("</think>") == 2, (
            f"example {i}: v4 supervised text must contain 2 <think></think> pairs, "
            f"got {real_text.count('<think>')}/{real_text.count('</think>')}")
        assert "</think><answer>" in real_text, f"example {i}: v4 answer must follow </think>"
    if ids.shape[0] >= max_len:
        n_at_cap += 1
    print(f"--- example {i}: len={ids.shape[0]} (cap {max_len}), labels OK, "
          f"supervised text ends ...{real_text[-60:]!r}")

assert n_at_cap == 0, f"{n_at_cap} checked examples hit model_max_length -- raise it"
print("\nALL UNIT CHECKS PASSED")
