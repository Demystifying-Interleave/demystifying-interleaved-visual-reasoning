# Interleaved visual chain-of-thought SFT dataset (ThinkMorph-style), parallel
# to vist_dataset.py's VISTDataset but for our fixed
# (question, problem_image, thought_0, reasoning_image, thought_1+answer)
# 3-text/2-image structure, with deterministic need-loss masking (see
# format_interleaved_sequence_masked in datasets/utils.py and the
# prepare_latents_and_labels patch in train_thinkmorph_cot.py).
import collections
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from datasets.utils import image_transform, image_transform_pad, format_interleaved_sequence_masked
from torch.utils.data import Dataset
from torchvision.datasets.folder import default_loader


class ThinkMorphCoTDataset(Dataset):
    def __init__(
            self,
            root: str,
            anno_path: str,
            text_tokenizer: Any,
            max_seq_len: int = 2048,
            image_size: int = 432,
            latent_height: int = 27,
            latent_width: int = 27,
            num_image_tokens: int = 729,
            max_num_images: int = 2,
            loader: Callable[[str], Any] = default_loader,
            showo_token_ids: Optional[Dict[str, int]] = None,
            pad_to_square: bool = False,
    ) -> None:
        self.text_tokenizer = text_tokenizer
        self.pad_id = self.text_tokenizer.pad_token_id
        self.bos_id = showo_token_ids['bos_id']
        self.eos_id = showo_token_ids['eos_id']
        self.boi_id = showo_token_ids['boi_id']
        self.eoi_id = showo_token_ids['eoi_id']
        self.img_pad_id = showo_token_ids['img_pad_id']
        self.max_seq_len = max_seq_len
        self.image_size = image_size
        self.num_image_tokens = num_image_tokens
        self.h = latent_height
        self.w = latent_width
        self.max_num_images = max_num_images
        self.data_type = "thinkmorph_cot"
        # pad_to_square (v3): keep the whole image instead of center-cropping it
        self.transform = image_transform_pad if pad_to_square else image_transform
        self.root = root
        self.loader = loader

        with open(anno_path) as f:
            self.samples: List[Dict[str, Any]] = json.load(f)
        print(f"ThinkMorphCoTDataset loaded. {len(self.samples)} samples!")

        # Text budget shared by the 3 segments after reserving bos/eos and both image
        # blocks. Only thought_0 may be truncated to fit; the question and the
        # thought_1+answer segments are NEVER truncated. (The 2026-07 run split the
        # budget evenly into a 194-token per-segment cap, which cut <answer> out of
        # ~35% of examples -- see docs/sft_diagnostic_vilau_showo2.md.)
        self.text_budget = max_seq_len - 2 - (num_image_tokens + 2) * max_num_images
        assert self.text_budget >= 1024, (
            f"text budget {self.text_budget} is too small; raise max_mixed_modal_seq_length "
            f"(4096 fits every ThinkMorph example: 2x{num_image_tokens + 2} image + <=~930 text tokens)"
        )
        self.n_truncated = 0

    def __len__(self) -> int:
        return len(self.samples)

    def _tok(self, text: str) -> List[int]:
        return self.text_tokenizer(text, add_special_tokens=False).input_ids

    def _load_image(self, rel_or_abs_path: str) -> torch.Tensor:
        full_path = rel_or_abs_path if os.path.isabs(rel_or_abs_path) else os.path.join(self.root, rel_or_abs_path)
        image = self.loader(full_path)
        return self.transform(image, resolution=self.image_size)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        try:
            anno = self.samples[idx]
            images_raw = anno["images"]
            texts_raw = anno["texts"]
            text_need_loss = anno["text_need_loss"]
            image_need_loss = anno["image_need_loss"]
            assert len(images_raw) == 2 and len(texts_raw) == 3

            image_tensors = [self._load_image(p) for p in images_raw]
            # positionally align image_list with text_token_list: [img0, img1, None]
            # (the 3rd text segment -- thought_1+answer -- has no paired image)
            image_list = [image_tensors[0], image_tensors[1], None]
            text_token_list = [self._tok(t) for t in texts_raw]

            # fit the budget by trimming thought_0 only; question + answer stay intact
            over = sum(map(len, text_token_list)) - self.text_budget
            if over > 0:
                keep = len(text_token_list[1]) - over
                assert keep >= 8, (
                    f"sample {idx}: question+answer segments alone exceed the text budget "
                    f"({self.text_budget}); raise max_mixed_modal_seq_length"
                )
                if texts_raw[1].rstrip().endswith("</think>"):
                    # v4 targets wrap thought_0 in <think></think>; keep the closing tag intact
                    suffix = self._tok("</think>")
                    assert keep > len(suffix)
                    text_token_list[1] = text_token_list[1][: keep - len(suffix)] + suffix
                else:
                    text_token_list[1] = text_token_list[1][:keep]
                self.n_truncated += 1
                if self.n_truncated <= 5 or self.n_truncated % 500 == 0:
                    print(f"ThinkMorphCoTDataset: trimmed thought_0 by {over} tokens "
                          f"(sample {idx}, #{self.n_truncated} so far)", flush=True)
            assert "<answer>" in texts_raw[2], f"sample {idx} has no <answer> tag in its final segment"

            (
                text_tokens, text_labels, modality_positions, text_mask, image_mask, img_need_loss,
            ) = format_interleaved_sequence_masked(
                image_list, text_token_list, text_need_loss, image_need_loss,
                self.bos_id, self.eos_id, self.boi_id, self.eoi_id, self.pad_id, self.img_pad_id,
                self.num_image_tokens, self.max_seq_len, self.max_num_images,
            )

            images = torch.stack(image_tensors, dim=0)  # [2, 3, H, W]
            return {
                'text_tokens': text_tokens,
                'text_labels': text_labels,
                'images': images,
                'modality_positions': modality_positions,
                'text_masks': text_mask,
                'image_masks': image_mask,
                'image_need_loss': img_need_loss,
                'texts': texts_raw,
                'data_type': self.data_type,
            }
        except Exception as e:
            # Never silently skip: a systematic assert (e.g. budget too small) must
            # surface, not degrade into training on the neighbouring sample.
            print(f"ThinkMorphCoTDataset: sample {idx} failed ({type(e).__name__}: {e}); "
                  f"substituting {(idx + 1) % len(self.samples)}", flush=True)
            return self.__getitem__((idx + 1) % len(self.samples))

    def collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batched = collections.defaultdict(list)
        for data in batch:
            for key, value in data.items():
                batched[key].append(value)
        for key, value in batched.items():
            if key not in ('texts', 'data_type'):
                batched[key] = torch.stack(value, dim=0)
        return batched
