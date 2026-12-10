# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
#
# unified_latent_x overlay: upstream registry + the Stage 2 ablation datasets built by
# unified_latent_x/scripts/train/prep_thinkmorph_train.py under $LUMM_DATA/thinkmorph_train/.
# Group name (top-level yaml key) -> dataset class; one entry per ThinkMorph task family.

import json
import os

from .interleave_datasets import ReadOnlyReasoningEditIterableDataset, UnifiedEditIterableDataset
from .t2i_dataset import T2IIterableDataset
from .vlm_dataset import SftJSONLIterableDataset


DATASET_REGISTRY = {
    't2i_pretrain': T2IIterableDataset,
    'vlm_sft': SftJSONLIterableDataset,
    'unified_edit': UnifiedEditIterableDataset,
    # Stage 2 ablations
    'tm_interleaved': UnifiedEditIterableDataset,               # T1
    'tm_readonly': ReadOnlyReasoningEditIterableDataset,        # T3 (T1 rows, reasoning image not generated)
    'tm_blackimg': UnifiedEditIterableDataset,                  # T4 black
    'tm_meanimg': UnifiedEditIterableDataset,                   # T4 mean
    'tm_answer': UnifiedEditIterableDataset,                    # T5
    'tm_noimg': UnifiedEditIterableDataset,                     # T6 (T1 rows minus the reasoning image)
    'tm_noimgclean': UnifiedEditIterableDataset,                # T6' (T6 with t0/t1 rewritten as pure-text CoT)
    'tm_text': SftJSONLIterableDataset,                         # T2
}

# LUMM_TM_TRAIN overrides the variant root, e.g. $LUMM_DATA/thinkmorph_train_full (no held-out split)
TM_ROOT = os.environ.get("LUMM_TM_TRAIN") or os.path.join(os.environ.get("LUMM_DATA", "/workspace/latent-umm/data"), "thinkmorph_train")
TM_FAMILIES = ("chart", "jigsaw", "nav", "search")


def _parquet_family(variant, fam):
    d = os.path.join(TM_ROOT, variant, fam)
    info_path = os.path.join(d, "parquet_info.json")
    n_files = len(json.load(open(info_path))) if os.path.isfile(info_path) else 0
    return {'data_dir': d, 'num_files': n_files, 'num_total_samples': n_files * 100,  # 100 rows per file
            'parquet_info_path': info_path}


def _text_family(fam):
    d = os.path.join(TM_ROOT, "text", fam)
    jsonl = os.path.join(d, "train.jsonl")
    n = sum(1 for _ in open(jsonl)) if os.path.isfile(jsonl) else 0
    return {'data_dir': os.path.join(d, "images"), 'jsonl_path': jsonl, 'num_total_samples': n}


DATASET_INFO = {
    'unified_edit': {
        'seedxedit_multi': {
            'data_dir': 'your_data_path/bagel_example/editing/seedxedit_multi',
            'num_files': 10,
            'num_total_samples': 1000,
            "parquet_info_path": 'your_data_path/bagel_example/editing/parquet_info/seedxedit_multi_nas.json',
        },
    },
    'vlm_sft': {
        'llava_ov': {
            'data_dir': 'your_data_path/bagel_example/vlm/images',
            'jsonl_path': 'your_data_path/bagel_example/vlm/llava_ov_si.jsonl',
            'num_total_samples': 1000
        },
    },
    'tm_interleaved': {f'tm_{f}': _parquet_family('interleaved', f) for f in TM_FAMILIES},
    'tm_readonly': {f'tm_{f}': _parquet_family('interleaved', f) for f in TM_FAMILIES},
    'tm_blackimg': {f'tm_{f}': _parquet_family('blackimg', f) for f in TM_FAMILIES},
    'tm_meanimg': {f'tm_{f}': _parquet_family('meanimg', f) for f in TM_FAMILIES},
    'tm_answer': {f'tm_{f}': _parquet_family('answer', f) for f in TM_FAMILIES},
    'tm_noimg': {f'tm_{f}': _parquet_family('noimg', f) for f in TM_FAMILIES},
    'tm_noimgclean': {f'tm_{f}': _parquet_family('noimgclean', f) for f in TM_FAMILIES},
    'tm_text': {f'tm_{f}': _text_family(f) for f in TM_FAMILIES},
}
