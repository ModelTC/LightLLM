import copy
import importlib.util
import json
import os

import numpy as np

from lightllm.server.tokenizer import encode_to_numpy
from lightllm.utils.error_utils import InvalidRequestError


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

    def encode(self, prompt: str, **kwargs) -> np.ndarray:
        return encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, **kwargs)

    def expand_multimodal_token_ids(self, prompt_ids: np.ndarray, multimodal_params=None) -> np.ndarray:
        """将已编码文本中的图像占位 token 展开为连续的虚拟图像 token ID。

        多模态 token 格式与对齐原理（参见 ``image_processor.build_canonical_image_block``）：
        - 文本中每张图像对应单个占位符 ``<｜deepseek_image｜>``（ID 为 ``self.image_token_id``），
          无额外的起止包围标签。
        - DeepSeek-V4 要求 ``IMAGE_START`` 紧后的图像主体从 ``alignment``（默认 4，V4.1 为 1）的整数倍
          位置开始，因此图像前端需要 ``(alignment - 1) - (start_idx % alignment)`` 个 ``IMAGE_PAD``。
        - 为让同一张图的 ViT embedding 缓存与出现位置无关，embed cache 统一按最满情况（``start_idx=0``）
          预先在开头多存了 ``alignment - 1`` 个 ``IMAGE_PAD``，即：
          ``image.token_num = (alignment - 1) 个前端 PAD + core_token_num``，
          缓存中虚拟 ID 为 ``[PAD_0, PAD_1, PAD_2, IMAGE_START, <图像正文...>, IMAGE_END]``。
        - 展开到实际位置 ``start_idx`` 时，只需跳过开头 ``cache_skip = start_idx % alignment`` 个多余 PAD，
          从 ``image.token_id + cache_skip`` 起截取后 ``image.token_num - cache_skip`` 个虚拟 ID 替换占位符。

        样例（假设 ``image_token_id=99``、``alignment=4``、``token_id=1000, token_num=6``）：
        - 缓存 6 个虚拟 ID：``[1000(PAD), 1001(PAD), 1002(PAD), 1003(START), 1004(图), 1005(END)]``
        - 输入 ``prompt_ids``：``[7, 7, 99, 8]``
        - 占位符在下标 2 → ``image.start_idx = 2``，只需保留 ``3 - 2 = 1`` 个 PAD，故跳过开头
          ``cache_skip = 2 % 4 = 2`` 个多余 PAD（丢弃 ``1000, 1001``），截取剩余 ``6 - 2 = 4`` 个 ID：
        - 输出 ``expanded_ids``：
          ``下标: [0, 1,   2,          3,            4,        5,         6]``
          ``ID:  [7, 7, 1002(PAD), 1003(START), 1004(图), 1005(END), 8]``（图像主体 1004 恰好对齐到下标 4）
        """
        assert isinstance(prompt_ids, np.ndarray)
        if multimodal_params is None:
            return prompt_ids
        images = getattr(multimodal_params, "images", ())
        if images and not self.has_vision:
            raise InvalidRequestError("image input is not supported when vision is disabled")
        if not self.has_vision:
            return prompt_ids

        # 阶段 1：定位全部图像占位符并校验数量一致
        placeholder_positions = np.flatnonzero(prompt_ids == self.image_token_id)
        if placeholder_positions.size != len(images):
            raise InvalidRequestError(f"invalid image placeholder count: {placeholder_positions.size} vs {len(images)}")
        if not images:
            return prompt_ids

        # 阶段 2：按顺序计算每张图的展开偏移 image.start_idx 与实际替换区间，同时统计最终总长度
        expand_plans = []
        read_pos = 0
        write_pos = 0
        for image, placeholder_pos in zip(images, placeholder_positions.tolist()):
            write_pos += placeholder_pos - read_pos
            image.start_idx = write_pos
            cache_skip = write_pos % self.image_token_alignment
            virtual_start_id = image.token_id + cache_skip
            virtual_len = max(0, image.token_num - cache_skip)
            expand_plans.append((placeholder_pos, virtual_start_id, virtual_len))
            write_pos += virtual_len
            read_pos = placeholder_pos + 1

        # 阶段 3：一次性预分配目标数组，依次拷贝前置文本段、填入连续虚拟图像 ID、拷贝末尾剩余文本
        total_len = write_pos + (prompt_ids.size - read_pos)
        expanded_ids = np.empty(total_len, dtype=np.int64)
        read_pos = 0
        write_pos = 0
        for placeholder_pos, virtual_start_id, virtual_len in expand_plans:
            text_len = placeholder_pos - read_pos
            if text_len > 0:
                expanded_ids[write_pos : write_pos + text_len] = prompt_ids[read_pos:placeholder_pos]
                write_pos += text_len
            if virtual_len > 0:
                expanded_ids[write_pos : write_pos + virtual_len] = np.arange(
                    virtual_start_id, virtual_start_id + virtual_len, dtype=np.int64
                )
                write_pos += virtual_len
            # 跳过原数组中占 1 位的 image_token_id 占位符
            read_pos = placeholder_pos + 1

        tail_len = prompt_ids.size - read_pos
        if tail_len > 0:
            expanded_ids[write_pos : write_pos + tail_len] = prompt_ids[read_pos:]
        return expanded_ids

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
        # checkpoint 编码器（如 DeepSeek-V4.1）可能返回动态加载模块中的 str 子类（如 _Prompt），
        # 统一转为内置 str，确保 PD 分离与多机 TP 跨进程 pickle 时接收端无需预加载编码器模块。
        # TODO: 当前 LightLLM 仍走 HF tokenizer.encode 编码纯文本，转为内置 str 会丢弃 _Prompt.special_spans，
        # 导致 _Prompt 配合官方 tokenize_prompt 提供的防止控制 token 注入功能处于关闭状态；
        # 后续如需开启，需待 PD Master 与异步分词链路支持预分词 token ID 后再接入 tokenize_prompt。
        if type(prompt) is not str and isinstance(prompt, str):
            prompt = str.__str__(prompt)

        if tokenize:
            return self.tokenizer.encode(prompt, add_special_tokens=False)
        return prompt
