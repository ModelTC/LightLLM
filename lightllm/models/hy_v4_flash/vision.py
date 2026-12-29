from io import BytesIO

import torch
from PIL import Image
from torch import nn

from lightllm.models.qwen2_vl.model import QWen2VLTokenizer
from lightllm.server.multimodal_params import ImageItem
from .layer_weights.layout import load_tower


class HyFlashTokenizer(QWen2VLTokenizer):
    def __init__(self, tokenizer: object, image_processor: object, model_cfg: dict):
        config = dict(
            model_cfg,
            vision_start_token_id=model_cfg["image_start_token_id"],
            vision_end_token_id=model_cfg["image_end_token_id"],
        )
        super().__init__(tokenizer=tokenizer, image_processor=image_processor, model_cfg=config)

    def get_image_token_length(self, img: ImageItem) -> int:
        h, w = self.image_processor.get_number_of_image_patches(height=img.image_h, width=img.image_w)
        # 每个合并后的图像行有一个可学习的换行向量，计入 M-RoPE 宽度。
        rows, columns = h // self.merge_size, w // self.merge_size + 1
        count = rows * columns
        img.grid_thwd = (1, rows, columns, max(rows, columns) - count)
        return count


class HyFlashVision(nn.Module):
    def load_model(self, weight_dir: str) -> None:
        from accelerate import init_empty_weights
        from transformers import AutoProcessor
        from transformers.models.hy_v4_flash.configuration_hy_v4_flash import HYV4FlashConfig
        from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLVisionModel

        cfg = HYV4FlashConfig.from_pretrained(weight_dir)
        self.processor = AutoProcessor.from_pretrained(weight_dir).image_processor
        with init_empty_weights(include_buffers=False):
            self.tower = HYV4VLVisionModel(config=cfg.vision_config)
        load_tower(module=self.tower, directory=weight_dir, vision=True, rank=0, world=1)

    @torch.no_grad()
    def encode(self, images: list[ImageItem]) -> tuple[torch.Tensor, list, list]:
        from lightllm.server.embed_cache.utils import read_shm, get_shm_name_data

        pixels = []
        for image in images:
            data = read_shm(get_shm_name_data(image.uuid))
            with Image.open(BytesIO(data)) as img:
                pixels.append(img.convert("RGB"))
        inputs = self.processor(images=pixels, return_tensors="pt")
        grids = inputs.image_grid_thw
        output = self.tower(
            pixel_values=inputs.pixel_values.to(device="cuda", dtype=torch.bfloat16),
            grid_thw=grids.cuda(),
            return_dict=True,
        )
        features = output.pooler_output.squeeze(0)
        ranges = []
        cursor = 0
        merge = self.processor.merge_size
        for image, (frames, height, width) in zip(images, grids.tolist()):
            count = frames * (height // merge) * (width // merge + 1)
            if image.token_num and image.token_num != count:
                raise ValueError("HY image grid does not match the reserved token count")
            ranges.append([cursor, cursor + count])
            cursor += count
        if cursor != len(features):
            raise ValueError("HY vision feature count does not match reserved token ranges")
        return features, [img.uuid for img in images], ranges
