from transformers import PreTrainedTokenizerBase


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

    def encode(self, prompt: str | list[int], multimodal_params=None, **kwargs):
        if self._vision_tokenizer is not None:
            return self._vision_tokenizer.encode(prompt, multimodal_params, **kwargs)
        if isinstance(prompt, str):
            return self.tokenizer.encode(prompt, **kwargs)
        return list(prompt)
