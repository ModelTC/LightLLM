import copy
import importlib.util
import json
import os


class DeepSeekV4Tokenizer:
    """Tokenizer wrapper for DeepSeek-V4's Python prompt encoding."""

    # DeepSeek-V4 has a per-request thinking mode (<think>...</think>) toggled via
    # chat_template_kwargs={"thinking": true}. It has no Jinja chat_template string,
    # so advertise thinking support explicitly for tokenizer_supports_force_thinking().
    supports_thinking = True
    image_token_alignment = 4

    def __init__(self, tokenizer, model_dir, model_config=None):
        self.tokenizer = tokenizer
        self.model_dir = model_dir
        self.model_config = {} if model_config is None else model_config
        self.has_vision = self.model_config.get("vision_n_layers", 0) > 0
        self.image_token_id = tokenizer.convert_tokens_to_ids("<｜deepseek_image｜>") if self.has_vision else None
        self._encoding_module = None
        self._added_vocab = None

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def get_added_vocab(self):
        if self._added_vocab is None:
            self._added_vocab = self.tokenizer.get_added_vocab()
        return self._added_vocab

    def init_imageitem_extral_params(self, img, multi_params, sampling_params):
        return

    def get_image_token_length(self, img):
        from lightllm.models.deepseek_v4.image_processor import get_image_grid

        cfg = self.model_config
        _, _, _, _, token_num = get_image_grid(
            img.image_h,
            img.image_w,
            cfg["vision_patch_size"],
            cfg["vision_downsample_ratio"],
            cfg["vision_max_n_token"],
            cfg["vision_min_pixels"],
            cfg.get("vision_max_wh_ratio"),
        )
        return token_num

    def encode(self, prompt, multimodal_params=None, **kwargs):
        if isinstance(prompt, str):
            origin_ids = self.tokenizer.encode(prompt, **kwargs)
        elif isinstance(prompt, list):
            origin_ids = prompt
        else:
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")

        images = [] if multimodal_params is None else multimodal_params.images
        if not images:
            return origin_ids

        placeholder_count = sum(token_id == self.image_token_id for token_id in origin_ids)
        if placeholder_count != len(images):
            raise ValueError(f"invalid image placeholder count: {placeholder_count} vs {len(images)}")

        input_ids = []
        image_index = 0
        for token_id in origin_ids:
            if token_id != self.image_token_id:
                input_ids.append(token_id)
                continue

            image = images[image_index]
            image.start_idx = len(input_ids)
            cache_skip = image.start_idx % self.image_token_alignment
            input_ids.extend(range(image.token_id + cache_skip, image.token_id + image.token_num))
            image_index += 1

        return input_ids

    def decode(self, token_ids, **kwargs):
        if self.has_vision:
            # Prompt image embeddings use out-of-vocabulary cache IDs that the HF tokenizer cannot decode.
            vocab_size = self.model_config["vocab_size"]
            token_ids = [
                self.image_token_id if int(token_id) >= vocab_size else int(token_id) for token_id in token_ids
            ]
        return self.tokenizer.decode(token_ids, **kwargs)

    def _get_encoding_path(self):
        # Prefer checkpoint customizations; use the bundled encoder when absent.
        encoding_path = os.path.join(self.model_dir, "encoding", "encoding_dsv4.py")
        if not os.path.exists(encoding_path):
            encoding_path = os.path.join(os.path.dirname(__file__), "encoding", "encoding_dsv4.py")
        return encoding_path

    def _get_encoding_module(self):
        if self._encoding_module is not None:
            return self._encoding_module
        spec = importlib.util.spec_from_file_location("lightllm_deepseek_v4_encoding_dsv4", self._get_encoding_path())
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._encoding_module = module
        return module

    def apply_chat_template(self, conversation=None, messages=None, *args, **kwargs):
        msgs = self._copy_chat_messages(conversation, messages)
        for msg in msgs:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            parts = []
            has_image = False
            for part in content:
                if part["type"] == "text":
                    parts.append(part.get("text") or "")
                elif part["type"] in ("image_url", "image"):
                    has_image = True
                    parts.append("<｜deepseek_image｜>")
                else:
                    raise ValueError(f"Unsupported DeepSeek-V4 content type: {part['type']}")
            # V4 Vision-Exp's checkpoint encoder inserts image placeholders from structured blocks.
            if has_image and callable(getattr(self._get_encoding_module(), "process_image_messages", None)):
                continue
            msg["content"] = "".join(parts)
        return self._render_chat_template(msgs, *args, **kwargs)

    @staticmethod
    def _copy_chat_messages(conversation, messages):
        msgs = conversation if conversation is not None else messages
        if msgs is None:
            raise ValueError("Either 'conversation' or 'messages' must be provided")
        return copy.deepcopy(msgs)

    def _render_chat_template(
        self,
        msgs,
        /,
        tools=None,
        tokenize=False,
        add_generation_prompt=True,
        thinking=None,
        enable_thinking=None,
        **kwargs,
    ):
        # build_prompt normalizes tool arguments to dicts. The DSML encoder needs
        # JSON strings to encode each named argument separately.
        for msg in msgs:
            if msg.get("role") == "developer":
                msg["role"] = "system"
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), dict):
                    fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)

        if tools:
            wrapped_tools = [tool if "function" in tool else {"type": "function", "function": tool} for tool in tools]
            system_message = next((msg for msg in msgs if msg.get("role") == "system"), None)
            if system_message is None:
                msgs.insert(0, {"role": "system", "content": "", "tools": wrapped_tools})
            else:
                system_message["tools"] = (system_message.get("tools") or []) + wrapped_tools

        effort = kwargs.get("reasoning_effort")
        if thinking is None:
            thinking = bool(enable_thinking) if enable_thinking is not None else effort != "none"
        thinking_mode = "thinking" if thinking else "chat"
        if effort == "none":
            effort = None
        if thinking and effort is None:
            effort = os.getenv("LIGHTLLM_DSV4_THINKING_EFFORT", "high")
        encoding = self._get_encoding_module()
        prompt = encoding.encode_messages(
            msgs,
            thinking_mode=thinking_mode,
            drop_thinking=kwargs.get("drop_thinking", True),
            add_default_bos_token=kwargs.get("add_default_bos_token", True),
            reasoning_effort=effort,
        )

        if tokenize:
            return self.tokenizer.encode(prompt, add_special_tokens=False)
        return prompt
