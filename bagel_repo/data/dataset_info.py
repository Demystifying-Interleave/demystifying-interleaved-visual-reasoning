# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from .interleave_datasets import UnifiedEditIterableDataset
from .t2i_dataset import T2IIterableDataset
from .vlm_dataset import SftJSONLIterableDataset
from .interleaved_reasoning_dataset import InterleavedReasoningDataset


DATASET_REGISTRY = {
    't2i_pretrain': T2IIterableDataset,
    'vlm_sft': SftJSONLIterableDataset,
    'unified_edit': UnifiedEditIterableDataset,
    'interleaved_reasoning': InterleavedReasoningDataset,
}


DATASET_INFO = {
    't2i_pretrain': {
        't2i': {
            'data_dir': 'your_data_path/bagel_example/t2i',
            'num_files': 10,
            'num_total_samples': 1000,
        },
    },
    'unified_edit':{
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
    'interleaved_reasoning': {
        'thinkmorph_spatial': {
            'data_dir': './datasets/thinkmorph/spatial_navigation',
            'num_total_samples': 6000,
        },
        'zebra_cot_mixed': {
            'data_dir': './datasets/zebra_cot/cache/downloads',
            'manifest_path': './datasets/zebra_cot/subset_manifest.json',
            'num_total_samples': 20000,
            'exclude_subsets': ['Visual Logic & Strategic Games - Maze'],
        },
    },
}