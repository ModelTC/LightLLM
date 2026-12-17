import numpy as np
from transformers import PreTrainedTokenizerBase

from lightllm.server.tokenizer import encode_to_numpy, validate_int64_token_array


class Qwen4MoeTokenizer:
    """Adapt the checkpoint tokenizer for text and vision requests."""

    def __init__(self, tokenizer, model_path: str, model_cfg: dict):
        self.tokenizer = tokenizer
        self._vision_tokenizer = None
        if model_cfg.get("vision_config") is not None:
            from lightllm.models.qwen2_vl.model import QWen2VLTokenizer
            from lightllm.models.qwen2_vl.vision_process import Qwen2VLImageProcessor

            # from_pretrained tries to serialize the processor's interpolation enum when logging.
            processor_config, overrides = Qwen2VLImageProcessor.get_image_processor_dict(model_path)
            processor_config.update(overrides)
            self._vision_tokenizer = QWen2VLTokenizer(
                tokenizer=tokenizer,
                image_processor=Qwen2VLImageProcessor(**processor_config),
                model_cfg=model_cfg,
            )

    @property
    def supports_thinking(self) -> bool:
        # The shared template check handles thinking support for custom Jinja templates.
        return not self.tokenizer.chat_template

    @property
    def fast_text_tokenizer(self):
        """纯文本模型可直接透传底层快速分词器进行文本编码加速。"""
        return self.tokenizer if self._vision_tokenizer is None else None

    def __getattr__(self, name):
        return getattr(self._vision_tokenizer or self.tokenizer, name)

    def apply_chat_template(self, *args, tokenize=False, **kwargs):
        if self.tokenizer.chat_template:
            # The checkpoint's Python encoder bypasses configured Jinja templates.
            return PreTrainedTokenizerBase.apply_chat_template(self.tokenizer, *args, tokenize=tokenize, **kwargs)

        kwargs.pop("thinking", None)
        if kwargs.get("reasoning_effort") == "none":
            kwargs["reasoning_effort"] = "off"
        # Keep control-token strings in user text literal by encoding the message segments directly.
        return self.tokenizer.apply_chat_template(*args, tokenize=True, **kwargs)

    def encode(self, prompt: str, multimodal_params=None, **kwargs) -> np.ndarray:
        if self._vision_tokenizer is not None:
            return self._vision_tokenizer.encode(prompt=prompt, multimodal_params=multimodal_params, **kwargs)
        return encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, **kwargs)

    def expand_multimodal_token_ids(self, prompt_ids: np.ndarray, multimodal_params=None) -> np.ndarray:
        """为已分词的一维整型 ``np.ndarray`` 插入多媒体虚拟 token ID。"""
        if self._vision_tokenizer is not None:
            return self._vision_tokenizer.expand_multimodal_token_ids(
                prompt_ids=prompt_ids, multimodal_params=multimodal_params
            )
        return validate_int64_token_array(prompt_ids=prompt_ids)
