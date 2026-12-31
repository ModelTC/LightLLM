import numpy as np

from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.models.qwen2_vl.model import QWen2VLTokenizer
from .vision_process import Glm5NextImageProcessor


class Glm5NextTokenizer(QWen2VLTokenizer):
    def __init__(self, tokenizer, model_cfg, weight_dir):
        BaseMultiModalTokenizer.__init__(self, tokenizer)
        self.image_processor = Glm5NextImageProcessor.from_pretrained(weight_dir)
        self.image_start_id = model_cfg["image_start_token_id"]
        self.image_end_id = model_cfg["image_end_token_id"]
        self.image_token_id = model_cfg["image_token_id"]

    def can_reuse_pd_text_ids(self, token_ids: np.ndarray) -> bool:
        """判断 PD Master 预分词得到的纯文本 token 序列是否可直接复用于 Prefill 首段。

        Args:
            token_ids: PD Master 编码得到的一维 ``np.int64`` 文本 token ID 数组。

        Returns:
            bool: 若序列不含图像起止定界 token 则返回 ``True``，允许直传 Prefill；
            否则返回 ``False``，回退原文本路径以保留多模态标签校验。

        Note:
            - 本能力假定同一部署内的 PD Master 与 Prefill 节点使用同构模型权重与分词器配置。
        """
        # 文本中若出现图像起止定界符，仍回退原文本路径以走完整多模态校验流程。
        return self.image_start_id not in token_ids and self.image_end_id not in token_ids

    def get_image_token_length(self, img):
        height, width = self.image_processor.get_image_size(img.image_h, img.image_w)
        factor = self.image_processor.patch_size * self.image_processor.merge_size
        grid_h, grid_w = height // factor, width // factor
        img.grid_thwd = (1, grid_h, grid_w, 0)
        return grid_h * grid_w
