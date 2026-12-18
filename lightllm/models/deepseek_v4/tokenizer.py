import copy
import importlib.util
import json
import os

import numpy as np

from lightllm.server.tokenizer import encode_to_numpy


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

    @property
    def fast_text_tokenizer(self):
        """无视觉分支时可直接透传底层快速分词器进行纯文本加速。"""
        return None if self.has_vision else self.tokenizer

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

    def encode(self, prompt: str, multimodal_params=None, **kwargs) -> np.ndarray:
        origin_ids = encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, **kwargs)
        return self.expand_multimodal_token_ids(prompt_ids=origin_ids, multimodal_params=multimodal_params)

    def expand_multimodal_token_ids(self, prompt_ids: np.ndarray, multimodal_params=None) -> np.ndarray:
        """在已编码的一维 ``np.int64`` ``np.ndarray`` 中按对齐规则替换图像占位 token。"""
        assert isinstance(prompt_ids, np.ndarray)
        origin_ids = prompt_ids

        images = [] if multimodal_params is None else multimodal_params.images
        if not images:
            return origin_ids

        placeholder_indices = np.flatnonzero(origin_ids == self.image_token_id)
        if placeholder_indices.size != len(images):
            raise ValueError(f"invalid image placeholder count: {placeholder_indices.size} vs {len(images)}")

        replacements = []
        src = 0
        dst = 0
        for image, pos in zip(images, placeholder_indices.tolist()):
            dst += pos - src
            image.start_idx = dst
            cache_skip = dst % self.image_token_alignment
            rep_len = max(0, image.token_num - cache_skip)
            replacements.append((pos, pos + 1, image.token_id + cache_skip, rep_len))
            dst += rep_len
            src = pos + 1

        out = np.empty(dst + (origin_ids.size - src), dtype=np.int64)
        src = 0
        dst = 0
        for start, end, token_id, rep_len in replacements:
            prefix_len = start - src
            if prefix_len > 0:
                out[dst : dst + prefix_len] = origin_ids[src:start]
                dst += prefix_len
            if rep_len > 0:
                out[dst : dst + rep_len] = np.arange(token_id, token_id + rep_len, dtype=np.int64)
                dst += rep_len
            src = end
        tail_len = origin_ids.size - src
        if tail_len > 0:
            out[dst : dst + tail_len] = origin_ids[src:]
        return out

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
