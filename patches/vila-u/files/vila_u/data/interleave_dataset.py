"""Interleaved visual chain-of-thought dataset (ThinkMorph-style) for VILA-U.

Each training example has 2 images: the real input ("problem") image and a
"reasoning" image the model must learn to generate mid-conversation. Which
image gets the RQ-VAE generation loss is decided by VILA-U's turn-masking
mechanism: an image inside a "human" turn is conditioning-only (labels masked
to IGNORE_INDEX by preprocess_v1's per-round masking); an image inside a
"gpt" turn is unmasked, so vila_u_arch.py swaps its labels for real RQ-VAE
codes and the RQ-transformer CE loss (vila_u_llama.py) picks it up
automatically.

NOTE: upstream's per-image eligibility check in vila_u_arch.py additionally
required the image to be the very last thing in the whole sequence
(`cur_input_ids[-3] == -200`), which only supports a single trailing
generation-target image with nothing after it -- incompatible with our
`<think>...</think><image>...<answer>` layout (reasoning image followed by
more text). This required a small patch to vila_u_arch.py (see its git diff)
that drops that positional constraint and keeps only the per-image
mask-survival check, which is the actual necessary-and-sufficient condition.
Validated via prepare_inputs_labels_for_multimodal label inspection and a
full 10-example overfit training run (image loss 6.28 -> 0.0035).

This dataset class only needs to place images with the correct role/turn and
preprocess them with the matching `generation_mode` flag (input=resize,
reasoning=center-crop, matching how LazyGenerationDataset preprocesses its
generation targets).

LUMM_VILAU_GEN_RESIZE=1 (v3, 2026-11-22): resize the reasoning image to a square the same
way the input is resized (--image_aspect_ratio resize) before the generation-mode
preprocessing, whose crop is then a no-op. v2 center-cropped the target (top square for
portrait images) while squashing the input, so the target was never a geometric copy
of the input it annotates.
"""
import copy
import json
import os

import torch
from PIL import Image
from torch.utils.data import Dataset

from vila_u.data.dataset import preprocess, preprocess_multimodal
from vila_u.mm_utils import process_image


class LazyInterleavedThinkMorphDataset(Dataset):
    def __init__(self, data_path, image_folder, tokenizer, data_args, training_args):
        super().__init__()
        with open(data_path, "r") as fp:
            self.list_data_dict = json.load(fp)
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.image_folder = image_folder
        self.training_args = training_args

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv["value"].split()) for conv in sample["conversations"])
            length_list.append(cur_len)
        return length_list

    def _gen_target(self, img):
        if os.environ.get("LUMM_VILAU_GEN_RESIZE", "0") != "1":
            return img
        path = os.path.join(self.image_folder, img) if self.image_folder is not None else img
        image = Image.open(path).convert("RGB")
        side = max(image.size)
        return image.resize((side, side), Image.BICUBIC)

    def __getitem__(self, i):
        entry = self.list_data_dict[i]
        images = entry["images"]
        roles = entry["image_roles"]
        assert len(images) == len(roles) == 2, "expected exactly (input, generation) image pair"
        assert roles == ["input", "generation"], f"unexpected image_roles order: {roles}"

        image_tensors = [
            process_image(self._gen_target(img) if role == "generation" else img,
                          self.data_args, self.image_folder, generation_mode=(role == "generation"))
            for img, role in zip(images, roles)
        ]
        image_tensor = torch.stack(image_tensors)

        sources = preprocess_multimodal(
            copy.deepcopy([entry["conversations"]]), self.data_args
        )
        data_dict = preprocess(sources, self.tokenizer, has_image=True)
        data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])
        data_dict["image"] = image_tensor
        return data_dict
