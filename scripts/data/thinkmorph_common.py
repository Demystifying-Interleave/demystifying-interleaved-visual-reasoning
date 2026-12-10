"""Shared loader for the stage-0 dumped ThinkMorph annotations.

Each raw dataset dir (unified_latent_x/data/thinkmorph_raw/<name>/) has
annotations.jsonl with pre-split fields (no <think>/<image_start> tag
parsing needed -- the real HF schema already separates them):
    uid, task, question, answer, thought_0, thought_1,
    problem_image (rel path), reasoning_image (rel path)
"""
import json
import os
from pathlib import Path

DATASET_DIRS = ["jigsaw_assembly", "visual_search", "spatial_navigation", "chart_refocus"]


def load_all(raw_root, dataset_dirs=None, limit_per_dataset=None):
    """Returns a list of dicts, each with absolute image paths and a
    `source_dataset` field, pooled across all requested sub-datasets."""
    raw_root = Path(raw_root)
    dataset_dirs = dataset_dirs or DATASET_DIRS
    out = []
    for dname in dataset_dirs:
        ddir = raw_root / dname
        anno_path = ddir / "annotations.jsonl"
        if not anno_path.exists():
            raise FileNotFoundError(f"missing {anno_path} -- run dump_thinkmorph_hf.py first")
        n = 0
        with open(anno_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["source_dataset"] = dname
                rec["problem_image_abs"] = str(ddir / rec["problem_image"])
                rec["reasoning_image_abs"] = str(ddir / rec["reasoning_image"])
                out.append(rec)
                n += 1
                if limit_per_dataset is not None and n >= limit_per_dataset:
                    break
    return out
