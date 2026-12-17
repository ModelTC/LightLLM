# Adapted from vllm/transformers_utils/tokenizer.py
# of the vllm-project/vllm GitHub repository.
#
# Copyright 2023 ModelTC Team
# Copyright 2023 vLLM Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Union

import numpy as np
from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast
from transformers.configuration_utils import PretrainedConfig
from lightllm.utils.log_utils import init_logger
from .fast_tokenizer import get_fast_tokenizer_accelerator

logger = init_logger(__name__)

# A fast LLaMA tokenizer with the pre-processed `tokenizer.json` file.
_FAST_LLAMA_TOKENIZER = "hf-internal-testing/llama-tokenizer"


def get_tokenizer(
    tokenizer_name: str,
    tokenizer_mode: str = "auto",
    trust_remote_code: bool = False,
    *args,
    **kwargs,
) -> Union[PreTrainedTokenizer, PreTrainedTokenizerFast]:
    """Gets a tokenizer for the given model name via Huggingface."""
    if tokenizer_mode == "slow":
        if kwargs.get("use_fast", False):
            raise ValueError("Cannot use the fast tokenizer in slow tokenizer mode.")
        kwargs["use_fast"] = False

    if "llama" in tokenizer_name.lower() and kwargs.get("use_fast", True):
        logger.info(
            "For some LLaMA-based models, initializing the fast tokenizer may "
            "take a long time. To eliminate the initialization time, consider "
            f"using '{_FAST_LLAMA_TOKENIZER}' instead of the original "
            "tokenizer."
        )
        # tokenizer = LlamaTokenizer.from_pretrained(tokenizer_name)
        # tokenizer = convert_slow_tokenizer(tokenizer)
        # return tokenizer

    model_cfg, _ = PretrainedConfig.get_config_dict(tokenizer_name)
    model_type = model_cfg.get("model_type", "")
    if model_type == "deepseek_v32":
        # Register the custom config for HuggingFace metadata loading.
        from ..models import deepseek3_2  # noqa: F401
        from ..models.deepseek3_2.tokenizer import DeepSeekV32Tokenizer

        if tokenizer_mode == "slow":
            raise ValueError("DeepSeek-V3.2 requires a fast tokenizer loaded from tokenizer.json")
        # checkpoint 声明 LlamaTokenizerFast，但实际使用 ByteLevel；部分 Transformers
        # 版本会按 Llama 类重建 SentencePiece 规则，丢失空格和换行，故直接保留 JSON 中的规则。
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_name, *args, **kwargs)
        logger.info("Using DeepSeek-V3.2 tokenizer mode with Python-based chat template encoding.")
        return DeepSeekV32Tokenizer(tokenizer)
    if model_type in ("deepseek_v4", "deepseek_v41"):
        from ..models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer

        if tokenizer_mode == "slow":
            raise ValueError("DeepSeek-V4 requires a fast tokenizer loaded from tokenizer.json")
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_name, *args, **kwargs)
        logger.info("Using DeepSeek-V4 tokenizer mode with Python-based chat template encoding.")
        if model_type == "deepseek_v41":
            from ..models.deepseek_v41.tokenizer import DeepSeekV41Tokenizer

            return DeepSeekV41Tokenizer(tokenizer, tokenizer_name, model_cfg)
        return DeepSeekV4Tokenizer(tokenizer, tokenizer_name, model_cfg)

    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=trust_remote_code, *args, **kwargs)
    except TypeError as e:
        # The LLaMA tokenizer causes a protobuf error in some environments, using slow mode.
        # you can try pip install protobuf==3.20.0 to try repair
        logger.warning(f"load fast tokenizer fail: {str(e)}")
        kwargs["use_fast"] = False
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=trust_remote_code, *args, **kwargs)

    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        logger.info(
            "Using a slow tokenizer. This might cause a significant "
            "slowdown. Consider using a fast tokenizer instead."
        )

    if model_type == "glm5_next" and model_cfg.get("vision_config") is not None:
        from ..models.glm5_next.tokenizer import Glm5NextTokenizer

        tokenizer = Glm5NextTokenizer(tokenizer, model_cfg, tokenizer_name)
    elif model_type == "qwen" and "visual" in model_cfg:
        from ..models.qwen_vl.model import QWenVLTokenizer

        tokenizer = QWenVLTokenizer(tokenizer, model_cfg)
    elif model_type in ["qwen2_vl", "qwen2_5_vl"] and "vision_config" in model_cfg:
        from ..models.qwen2_vl.model import QWen2VLTokenizer
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(tokenizer_name)
        tokenizer = QWen2VLTokenizer(
            tokenizer=tokenizer, image_processor=processor.image_processor, model_cfg=model_cfg
        )
    elif model_type in ["qwen3_vl", "qwen3_vl_moe"] and "vision_config" in model_cfg:
        from ..models.qwen3_vl.model import QWen3VLTokenizer
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(tokenizer_name)
        tokenizer = QWen3VLTokenizer(
            tokenizer=tokenizer, image_processor=processor.image_processor, model_cfg=model_cfg
        )
    elif model_type in ("qwen4_moe", "qwen4_exp", "qwen4_moe_text", "qwen4_exp_text"):
        from ..models.qwen4_moe.tokenizer import Qwen4MoeTokenizer

        tokenizer = Qwen4MoeTokenizer(tokenizer=tokenizer, model_path=tokenizer_name, model_cfg=model_cfg)
    elif model_type in ["qwen3_5", "sensenova_loop", "qwen3_5_moe"] and "vision_config" in model_cfg:
        from ..models.qwen3_5.model import QWen3_5Tokenizer
        from transformers import AutoImageProcessor

        image_processor = AutoImageProcessor.from_pretrained(tokenizer_name)
        tokenizer = QWen3_5Tokenizer(tokenizer=tokenizer, image_processor=image_processor, model_cfg=model_cfg)
    elif model_cfg.get("thinker_config") is not None:
        from ..models.qwen3_omni_moe_thinker.model import QWen3OmniTokenizer
        from transformers import AutoProcessor

        model_cfg = model_cfg["thinker_config"]
        processor = AutoProcessor.from_pretrained(tokenizer_name)
        tokenizer = QWen3OmniTokenizer(tokenizer, processor=processor, model_cfg=model_cfg)
    elif model_type == "internvl_chat":
        from ..models.internvl.model import InternvlTokenizer

        tokenizer = InternvlTokenizer(tokenizer, model_cfg, weight_dir=tokenizer_name)
    elif model_type == "gemma3":
        from ..models.gemma3.model import Gemma3Tokenizer

        tokenizer = Gemma3Tokenizer(tokenizer, model_cfg)
    elif model_type == "gemma4":
        from ..models.gemma4.tokenizer import Gemma4Tokenizer

        image_processor = None
        if "vision_config" in model_cfg and model_cfg["vision_config"] is not None:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(tokenizer_name)
            image_processor = processor.image_processor
        tokenizer = Gemma4Tokenizer(tokenizer, model_cfg, image_processor=image_processor)
    elif model_type == "neo_chat":
        from ..models.neo_chat_moe.model import NeoChatTokenizer

        tokenizer = NeoChatTokenizer(tokenizer, model_cfg, weight_dir=tokenizer_name)

    return tokenizer


def encode_to_numpy(tokenizer: Any, prompt: str, multimodal_params: Any = None, **kwargs) -> np.ndarray:
    """编码文本 ``prompt``（仅支持 ``str``）并返回连续一维 ``np.int64`` 数组。

    对于仅含标准 ``add_special_tokens`` 参数的纯文本编码，优先尝试
    ``FastTokenizerAccelerator``（分段 LRU 缓存 + 多核分块并行）；否则回退到
    ``tokenizer.encode`` 并统一规整为连续 ``np.int64`` 数组。
    """
    if not isinstance(prompt, str):
        raise ValueError(f"Unsupported prompt type: {type(prompt)}")

    # 1. 纯文本且仅携带标准 add_special_tokens 参数时，优先走快分词器加速路径
    can_use_fast_accel = multimodal_params is None and kwargs.keys() <= {"add_special_tokens"}
    accel = get_fast_tokenizer_accelerator(tokenizer=tokenizer) if can_use_fast_accel else None
    if accel is not None:
        fast_ids = accel.encode_to_numpy(
            prompt=prompt,
            add_special_tokens=kwargs.get("add_special_tokens", True),
        )
        if fast_ids is not None:
            return fast_ids

    # 2. 回退标准分词器编码，并统一规整为连续一维 np.int64 数组（若已是则零拷贝透传）
    if multimodal_params is None:
        token_ids = tokenizer.encode(prompt, **kwargs)
    else:
        token_ids = tokenizer.encode(prompt, multimodal_params, **kwargs)
    return np.ascontiguousarray(token_ids, dtype=np.int64)


def validate_int64_token_array(prompt_ids: np.ndarray) -> np.ndarray:
    """校验输入为一维整型 ``np.ndarray``，统一返回连续一维 ``np.int64`` 数组。"""
    if not isinstance(prompt_ids, np.ndarray):
        raise ValueError(f"Unsupported prompt_ids type: {type(prompt_ids)}")
    if prompt_ids.ndim != 1 or (prompt_ids.size > 0 and not np.issubdtype(prompt_ids.dtype, np.integer)):
        raise ValueError(f"Unsupported np.ndarray prompt_ids: shape={prompt_ids.shape}, dtype={prompt_ids.dtype}")
    return np.ascontiguousarray(prompt_ids, dtype=np.int64)
