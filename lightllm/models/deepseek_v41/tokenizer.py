import os

from lightllm.models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer


class DeepSeekV41Tokenizer(DeepSeekV4Tokenizer):
    image_token_alignment = 1
    supports_response_format_in_template = True
    supports_mid_system = True

    def __init__(self, tokenizer, model_dir, model_config):
        self.vision_config = model_config.get("vision_config") or {}
        config = {**model_config["text_config"], **model_config}
        config.setdefault("vision_n_layers", self.vision_config.get("num_hidden_layers", 0))
        super().__init__(tokenizer, model_dir, config)

    def apply_chat_template(
        self,
        conversation=None,
        messages=None,
        tools=None,
        tokenize=False,
        add_generation_prompt=True,
        thinking=None,
        enable_thinking=None,
        **kwargs,
    ):
        # Align API effort aliases with official deepseek-recipe:
        # minimal/low -> low (50), medium/high/xhigh -> high (75), ultra/max -> max (100).
        effort = kwargs.get("reasoning_effort")
        if effort == "minimal":
            kwargs["reasoning_effort"] = "low"
        elif effort in ("medium", "xhigh"):
            kwargs["reasoning_effort"] = "high"
        elif effort == "ultra":
            kwargs["reasoning_effort"] = "max"

        response_format = kwargs.pop("response_format", None)
        starts_in_tool_calls = bool(kwargs.pop("starts_in_tool_calls", False))

        msgs = self._copy_chat_messages(conversation, messages)
        if response_format is not None:
            if msgs and msgs[0].get("role") in ("system", "developer"):
                msgs[0].setdefault("response_format", response_format)
            else:
                msgs.insert(0, {"role": "system", "content": "", "response_format": response_format})

        effective_effort = kwargs.get("reasoning_effort")
        if thinking is None:
            effective_thinking = bool(enable_thinking) if enable_thinking is not None else effective_effort != "none"
        else:
            effective_thinking = bool(thinking)

        append_tool_calls_open = (
            add_generation_prompt and starts_in_tool_calls and bool(tools) and not effective_thinking
        )
        prompt = self._render_chat_template(
            msgs,
            tools=tools,
            tokenize=False if append_tool_calls_open else tokenize,
            add_generation_prompt=add_generation_prompt,
            thinking=thinking,
            enable_thinking=enable_thinking,
            **kwargs,
        )
        if append_tool_calls_open and isinstance(prompt, str):
            prompt = prompt + "\n\n<｜DSML｜ calls>\n"
            if tokenize:
                return self.tokenizer.encode(prompt, add_special_tokens=False)
        return prompt

    def get_image_token_length(self, img):
        from .image_processor import get_image_grid

        cfg = self.vision_config
        _, _, _, _, token_num = get_image_grid(
            img.image_h,
            img.image_w,
            cfg["patch_size"],
            cfg["downsample_ratio"],
            cfg["max_image_tokens"],
            cfg["min_pixels"],
            cfg.get("max_wh_ratio"),
        )
        return token_num

    def _get_encoding_path(self):
        return os.path.join(self.model_dir, "encoding", "encoding.py")
