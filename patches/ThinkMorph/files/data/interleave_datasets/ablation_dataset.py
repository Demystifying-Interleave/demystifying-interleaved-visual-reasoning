# Stage 2 training ablations (unified_latent_x docs/demystify_interleave_plan.md §3). Not upstream.

import io

from PIL import Image

from .edit_dataset import UnifiedEditIterableDataset
from ..data_utils import pil_img2rgb


class ReadOnlyReasoningEditIterableDataset(UnifiedEditIterableDataset):
    """T3: identical rows to T1 (interleaved), but the intermediate (reasoning) image is a conditioning
    input only: fed through VAE+ViT like the problem image, with no generation (MSE) loss. Text losses
    are unchanged. Upstream parse_row adds images after the first with need_loss=True."""

    def parse_row(self, row):
        data = self._init_data()
        instrs = row["instruction_list"]
        images = row["image_list"]
        outputs = row["output_text_list"]

        data = self._add_image(
            data, pil_img2rgb(Image.open(io.BytesIO(images[0]))), need_loss=False, need_vae=True, need_vit=True,
        )
        data = self._add_text(data, instrs[0], need_loss=False)

        for idx, out_txt in enumerate(outputs):
            data = self._add_text(data, out_txt, need_loss=True)
            img_idx = idx + 1
            if img_idx < len(images):
                data = self._add_image(
                    data, pil_img2rgb(Image.open(io.BytesIO(images[img_idx]))),
                    need_loss=False, need_vae=True, need_vit=True,
                )
        return data
