# Interleaved visual reasoning SFT dataset for BAGEL.
#
# Loads ThinkMorph (HF arrow) and Zebra-CoT (parquet) data.
# Each sample becomes an interleaved sequence:
#   [vit_image(problem)] [text(question)] [text(thought)] [vae_image(reasoning)] ... [text(answer)]

import io
import json
import os
import random
import re
import traceback

import torch
import pyarrow.parquet as pq
from PIL import Image, ImageFile, PngImagePlugin

from .distributed_iterable_dataset import DistributedIterableDataset
from .interleave_datasets.interleave_t2i_dataset import InterleavedBaseIterableDataset
from .data_utils import pil_img2rgb

Image.MAX_IMAGE_PIXELS = 200000000
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2 ** 20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte


class InterleavedReasoningDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):
    """
    Dataset for interleaved visual reasoning SFT on BAGEL.

    Accepts two kinds of data_dir entries:
      - HF arrow directory (ThinkMorph):  data_dir points to saved arrow dataset
      - Parquet directory (Zebra-CoT):    data_dir points to downloads cache,
                                          with manifest_path in DATASET_INFO
    """

    def __init__(
        self,
        dataset_name,
        transform,
        tokenizer,
        vit_transform,
        data_dir_list,
        num_used_data,
        local_rank=0,
        world_size=1,
        num_workers=8,
        data_status=None,
        **kwargs,  # absorb extra keys from build_datasets
    ):
        DistributedIterableDataset.__init__(
            self, dataset_name, local_rank, world_size, num_workers
        )
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status

        # Resolve data info from DATASET_INFO
        from .dataset_info import DATASET_INFO
        ds_info = DATASET_INFO.get(dataset_name, {})

        self.samples = []
        for data_dir, num_data in zip(data_dir_list, num_used_data):
            # Figure out which entry in DATASET_INFO matches this data_dir
            source_info = None
            for entry_name, entry in ds_info.items():
                if entry.get('data_dir') == data_dir:
                    source_info = entry
                    break

            samples = self._load_source(data_dir, num_data, source_info)
            self.samples.extend(samples)

        self.rng.shuffle(self.samples)
        if local_rank == 0:
            print(f"[{dataset_name}] Loaded {len(self.samples)} total samples")
        self.set_epoch()

    def _load_source(self, data_dir, max_samples, source_info):
        """Load from ThinkMorph arrow dir or Zebra-CoT parquet dir."""
        manifest_path = source_info.get('manifest_path') if source_info else None
        exclude = source_info.get('exclude_subsets', []) if source_info else []

        if manifest_path and os.path.exists(manifest_path):
            return self._load_zebra_cot_manifest(manifest_path, max_samples, exclude)
        elif os.path.isdir(data_dir):
            return self._load_thinkmorph(data_dir, max_samples)
        else:
            print(f"[WARNING] Unknown data source: {data_dir}")
            return []

    # ------------------------------------------------------------------
    # ThinkMorph loading
    # ------------------------------------------------------------------
    def _load_thinkmorph(self, arrow_dir, max_samples):
        from datasets import load_from_disk
        ds = load_from_disk(arrow_dir)
        if hasattr(ds, 'keys') and 'train' in ds:
            ds = ds['train']

        n = min(len(ds), max_samples)
        indices = list(range(len(ds)))
        self.rng.shuffle(indices)
        indices = indices[:n]

        samples = []
        for i in indices:
            row = ds[i]
            samples.append({
                'source': 'thinkmorph',
                'question': row['question'],
                'answer': row['answer'],
                'problem_image': row['problem_image_0'],
                'reasoning_image': row['reasoning_image_0'],
                'thought_0': row.get('resoning_thought_0', ''),
                'thought_1': row.get('resoning_thought_1', ''),
            })
        print(f"  ThinkMorph: loaded {len(samples)} samples from {arrow_dir}")
        return samples

    # ------------------------------------------------------------------
    # Zebra-CoT loading (via manifest)
    # ------------------------------------------------------------------
    def _load_zebra_cot_manifest(self, manifest_path, max_samples, exclude_subsets):
        with open(manifest_path) as f:
            manifest = json.load(f)

        # Collect all parquet files, excluding specified subsets
        all_files = []
        for subset_name, file_list in manifest.items():
            if subset_name in exclude_subsets:
                continue
            all_files.extend([(subset_name, fp) for fp in file_list])

        self.rng.shuffle(all_files)

        samples = []
        for subset_name, parquet_path in all_files:
            if len(samples) >= max_samples:
                break
            try:
                new_samples = self._load_one_parquet(parquet_path, max_samples - len(samples))
                samples.extend(new_samples)
            except Exception as e:
                print(f"  Error loading {parquet_path}: {e}")
                continue

        print(f"  Zebra-CoT: loaded {len(samples)} samples (excl {exclude_subsets})")
        return samples[:max_samples]

    def _load_one_parquet(self, parquet_path, max_rows):
        """Load samples from one parquet file. Only reads text columns first,
        then lazily loads images on iteration to avoid OOM."""
        pf = pq.ParquetFile(parquet_path)
        text_cols = ['Question', 'Text Reasoning Trace', 'Final Answer']

        # Find image column names from schema
        all_cols = [f.name for f in pf.schema_arrow]
        problem_img_cols = sorted([c for c in all_cols if c.startswith('problem_image_')])
        reasoning_img_cols = sorted([c for c in all_cols if c.startswith('reasoning_image_')])

        samples = []
        for rg_idx in range(pf.metadata.num_row_groups):
            if len(samples) >= max_rows:
                break
            # Read text columns only (lightweight)
            text_table = pf.read_row_group(rg_idx, columns=text_cols)
            n_rows = len(text_table)

            for row_idx in range(n_rows):
                if len(samples) >= max_rows:
                    break
                question = text_table.column('Question')[row_idx].as_py() or ''
                trace = text_table.column('Text Reasoning Trace')[row_idx].as_py() or ''
                answer = text_table.column('Final Answer')[row_idx].as_py() or ''
                thoughts = self._parse_thoughts(trace)

                samples.append({
                    'source': 'zebra_cot',
                    'question': question,
                    'answer': answer,
                    'thoughts': thoughts,
                    # Store parquet coordinates for lazy image loading
                    '_parquet_path': parquet_path,
                    '_row_group': rg_idx,
                    '_row_idx': row_idx,
                    '_problem_img_cols': problem_img_cols,
                    '_reasoning_img_cols': reasoning_img_cols,
                })

        return samples

    def _load_zebra_images_lazy(self, sample):
        """Load images from parquet on demand."""
        pf = pq.ParquetFile(sample['_parquet_path'])
        img_cols = sample['_problem_img_cols'] + sample['_reasoning_img_cols']
        table = pf.read_row_group(sample['_row_group'], columns=img_cols)
        row_idx = sample['_row_idx']

        problem_images = []
        for col in sample['_problem_img_cols']:
            val = table.column(col)[row_idx].as_py()
            if val and isinstance(val, dict) and val.get('bytes'):
                problem_images.append(val)

        reasoning_images = []
        for col in sample['_reasoning_img_cols']:
            val = table.column(col)[row_idx].as_py()
            if val and isinstance(val, dict) and val.get('bytes'):
                reasoning_images.append(val)

        return problem_images, reasoning_images

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_thoughts(trace_text):
        if not trace_text:
            return []
        parts = re.split(r'THOUGHT\s+\d+:\s*', trace_text)
        return [p.strip() for p in parts if p.strip()]

    @staticmethod
    def _bytes_to_pil(img_data):
        if isinstance(img_data, Image.Image):
            return pil_img2rgb(img_data)
        if isinstance(img_data, dict) and img_data.get('bytes'):
            return pil_img2rgb(Image.open(io.BytesIO(img_data['bytes'])))
        raise ValueError(f"Cannot convert to PIL: {type(img_data)}")

    # ------------------------------------------------------------------
    # Sample processing
    # ------------------------------------------------------------------
    def _process_thinkmorph(self, sample):
        """
        ThinkMorph: problem_image -> thought_0 -> reasoning_image -> thought_1 -> answer
        """
        data = self._init_data()

        # Problem image (ViT, no loss)
        problem_img = self._bytes_to_pil(sample['problem_image'])
        data = self._add_image(data, problem_img, need_loss=False, need_vae=False, need_vit=True)

        # Question (no loss)
        question = sample['question']
        # Strip image placeholders
        question = re.sub(r'<image_start>\[.*?\]<image_end>', '', question).strip()
        if question:
            data = self._add_text(data, question, need_loss=False)

        # Thought 0 (loss)
        t0 = sample.get('thought_0', '')
        if t0:
            data = self._add_text(data, t0, need_loss=True)

        # Reasoning image (VAE, loss)
        reasoning_img = self._bytes_to_pil(sample['reasoning_image'])
        data = self._add_image(data, reasoning_img, need_loss=True, need_vae=False, need_vit=False)

        # Thought 1 + answer (loss)
        t1 = sample.get('thought_1', '')
        answer = sample.get('answer', '')
        final = t1
        if answer:
            final += f"\n\nThe answer is {answer}."
        if final.strip():
            data = self._add_text(data, final.strip(), need_loss=True)

        return data

    def _process_zebra_cot(self, sample):
        """
        Zebra-CoT: problem_images -> interleaved thoughts + reasoning_images -> answer
        """
        problem_images, reasoning_images = self._load_zebra_images_lazy(sample)
        if not problem_images:
            return self._init_data()

        data = self._init_data()

        # Problem images (ViT, no loss)
        for pimg in problem_images:
            img = self._bytes_to_pil(pimg)
            data = self._add_image(data, img, need_loss=False, need_vae=False, need_vit=True)

        # Question (no loss)
        question = sample['question']
        question = re.sub(r'<image_start>\[.*?\]<image_end>', '', question).strip()
        if question:
            data = self._add_text(data, question, need_loss=False)

        # Interleave thoughts and reasoning images
        thoughts = sample['thoughts']
        n_steps = max(len(thoughts), len(reasoning_images))
        for i in range(n_steps):
            if i < len(thoughts):
                data = self._add_text(data, thoughts[i], need_loss=True)
            if i < len(reasoning_images):
                try:
                    rimg = self._bytes_to_pil(reasoning_images[i])
                    data = self._add_image(data, rimg, need_loss=True, need_vae=False, need_vit=False)
                except Exception:
                    pass

        # Final answer (loss)
        answer = sample.get('answer', '')
        if answer:
            data = self._add_text(data, answer, need_loss=True)

        return data

    # ------------------------------------------------------------------
    # Iterator
    # ------------------------------------------------------------------
    def __iter__(self):
        file_paths_per_worker, worker_id = self.get_data_paths_per_worker()

        if self.data_status is not None:
            row_start_id = self.data_status.get(worker_id, 0) + 1
        else:
            row_start_id = 0

        print(
            f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: "
            f"{len(file_paths_per_worker)} samples, resuming at row#{row_start_id}"
        )

        while True:
            for row_idx, sample in enumerate(
                file_paths_per_worker[row_start_id:], start=row_start_id
            ):
                try:
                    if sample['source'] == 'thinkmorph':
                        data = self._process_thinkmorph(sample)
                    elif sample['source'] == 'zebra_cot':
                        data = self._process_zebra_cot(sample)
                    else:
                        continue

                    if not data or data['num_tokens'] == 0:
                        continue

                    has_loss = any(item['loss'] for item in data['sequence_plan'])
                    if not has_loss:
                        continue

                    data['data_indexes'] = {
                        "data_indexes": row_idx,
                        "worker_id": worker_id,
                        "dataset_name": self.dataset_name,
                    }
                    yield data

                except Exception:
                    traceback.print_exc()
                    continue

            row_start_id = 0
            self.rng.shuffle(file_paths_per_worker)
            print(
                f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}"
            )

    def set_epoch(self, seed=42):
        """Override parent: samples are dicts, not file paths."""
        self.rng.seed(seed)
        self.rng.shuffle(self.samples)
        # Shard across ranks
        n = len(self.samples) // max(self.world_size, 1)
        start = self.local_rank * n
        end = (self.local_rank + 1) * n
        self.num_files_per_rank = n
        self.data_paths_per_rank = self.samples[start:end]

    def get_data_paths_per_worker(self):
        """Override parent for dict-based samples."""
        info = torch.utils.data.get_worker_info()
        if info is None:
            return self.data_paths_per_rank, 0
        worker_id = info.id
        n = len(self.data_paths_per_rank) // info.num_workers
        start = n * worker_id
        end = n * (worker_id + 1)
        return self.data_paths_per_rank[start:end], worker_id
