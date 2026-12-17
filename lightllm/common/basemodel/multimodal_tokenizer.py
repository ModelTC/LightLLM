"""
BaseMultiModalTokenizer is an abstract base class that defines the interface for a multimodal tokenizer.
This class serves as a blueprint for implementing tokenizers that handle multimodal inputs, such as text,
images, and audio. It provides methods for encoding prompts, initializing extra parameters for image and
audio items, and calculating token lengths for these modalities.

Attributes:
    tokenizer: The underlying tokenizer object that this class wraps. It provides the core text tokenization
               functionality.

Methods:
    encode(prompt, multimodal_params: MultimodalParams = None, **kwargs):
        Abstract method to encode a given prompt with optional multimodal parameters.
    
    init_imageitem_extral_params(img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams):
        Abstract method to initialize extra parameters for an image item in the context of multimodal processing.
    
    init_audioitem_extral_params(audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams):
        Abstract method to initialize extra parameters for an audio item in the context of multimodal processing.
    
    get_image_token_length(img: ImageItem):
        Abstract method to calculate the token length for a given image item.
    
    get_audio_token_length(audio: AudioItem):
        Abstract method to calculate the token length for a given audio item.
"""

from abc import ABC, abstractmethod
from typing import Sequence, Tuple
import numpy as np
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.multimodal_params import AudioItem, ImageItem, MultimodalParams


class BaseMultiModalTokenizer(ABC):
    def __init__(self, tokenizer, **kwargs):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        obj_dict = object.__getattribute__(self, "__dict__")
        if name in obj_dict:
            return obj_dict[name]
        return getattr(self.tokenizer, name)

    @abstractmethod
    def encode(self, prompt: str, multimodal_params: MultimodalParams = None, **kwargs):
        pass

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """在已分词的一维 ``np.ndarray`` 中插入多媒体虚拟 token ID（由需要的子类实现）。"""
        raise NotImplementedError(f"{type(self).__name__} does not support expand_multimodal_token_ids")

    @abstractmethod
    def init_imageitem_extral_params(
        self, img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        pass

    @abstractmethod
    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        pass

    @abstractmethod
    def get_image_token_length(self, img: ImageItem):
        pass

    @abstractmethod
    def get_audio_token_length(self, audio: AudioItem):
        pass


def expand_token_spans(
    origin_ids: np.ndarray,
    replacements: Sequence[Tuple[int, int, int, int]],
) -> np.ndarray:
    """按 ``(replace_start, replace_end, token_id, token_num)`` 展开占位区间并返回新 ``np.int64`` 数组。"""
    if not replacements:
        return origin_ids.copy()

    total_len = origin_ids.size + sum(token_num - (end - start) for start, end, _, token_num in replacements)
    out = np.empty(total_len, dtype=np.int64)
    src = 0
    dst = 0
    for start, end, token_id, token_num in replacements:
        prefix_len = start - src
        if prefix_len > 0:
            out[dst : dst + prefix_len] = origin_ids[src:start]
            dst += prefix_len
        if token_num > 0:
            out[dst : dst + token_num] = np.arange(token_id, token_id + token_num, dtype=np.int64)
            dst += token_num
        src = end
    tail_len = origin_ids.size - src
    if tail_len > 0:
        out[dst : dst + tail_len] = origin_ids[src:]
    return out
