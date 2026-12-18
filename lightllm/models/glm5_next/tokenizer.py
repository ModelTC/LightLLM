import hashlib
import json
from functools import cached_property

import tokenizers
import transformers
from transformers import PreTrainedTokenizerFast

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

    @cached_property
    def pd_text_tokenizer_signature(self) -> str | None:
        tokenizer = self.tokenizer
        if not isinstance(tokenizer, PreTrainedTokenizerFast):
            return None

        settings = (
            type(tokenizer).__module__,
            type(tokenizer).__qualname__,
            tokenizers.__version__,
            transformers.__version__,
            tokenizer.special_tokens_map,
            tokenizer.split_special_tokens,
            self.image_start_id,
            self.image_end_id,
            self.image_token_id,
        )
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8"))
        digest.update(tokenizer.backend_tokenizer.to_str().encode("utf-8"))
        return digest.hexdigest()

    def encode_pd_text_prompt(self, prompt: str, add_special_tokens: bool) -> tuple[int, list[int] | None]:
        token_ids = self.encode(prompt, add_special_tokens=add_special_tokens)
        if self.image_start_id in token_ids or self.image_end_id in token_ids:
            return len(token_ids), None
        return len(token_ids), token_ids

    def get_image_token_length(self, img):
        height, width = self.image_processor.get_image_size(img.image_h, img.image_w)
        factor = self.image_processor.patch_size * self.image_processor.merge_size
        grid_h, grid_w = height // factor, width // factor
        img.grid_thwd = (1, grid_h, grid_w, 0)
        return grid_h * grid_w
