import unicodedata
import numpy as np
from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.server.core.objs import SamplingParams
from lightllm.models.qwen.model import QWenTpPartModel
from .layer_infer.pre_layer_infer import LlamaMultimodalPreLayerInfer
from lightllm.server.multimodal_params import AudioItem, MultimodalParams, ImageItem
from lightllm.utils.error_utils import InvalidRequestError
from .layer_weights.pre_and_post_layer_weight import QwenVLPreAndPostLayerWeight
from .layer_weights.transformer_layer_weight import QwenVLTransformerLayerWeight


# Warp of the origal tokenizer
class QWenVLTokenizer(BaseMultiModalTokenizer):
    def __init__(self, tokenizer, model_cfg):
        super().__init__(tokenizer)
        # <img>: 151857
        self.image_start_tag = tokenizer.image_start_tag
        self.image_start_id = tokenizer.img_start_id
        # </img>: 151858
        self.image_end_tag = tokenizer.image_end_tag
        self.image_end_id = tokenizer.img_end_id
        # <imgpad>: 151859
        self.image_length = model_cfg["visual"].get("n_queries", 256)

    def init_imageitem_extral_params(
        self, img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        return

    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        raise NotImplementedError

    def get_image_token_length(self, img: ImageItem):
        return self.image_length

    def get_audio_token_length(self, audio: AudioItem):
        raise NotImplementedError

    # <img>xxx</img> -> Picture {image_idx}:<img>xxx</img>\n
    def _format_prompt(self, prompt):
        parts = prompt.split(self.image_start_tag)
        prompt = parts[0]
        for idx, part in enumerate(parts[1:]):
            prompt += f"Picture {idx + 1}:" + self.image_start_tag + part
        parts = prompt.split(self.image_end_tag)
        prompt = parts[0]
        for part in parts[1:]:
            prompt += self.image_end_tag + "\n" + part
        return prompt

    # only change the impl of the encode func:
    def encode(self, prompt: str, **kwargs) -> np.ndarray:
        if not isinstance(prompt, str):
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")
        prompt = unicodedata.normalize("NFC", prompt)
        prompt = self._format_prompt(prompt)
        origin_ids = self.tokenizer.tokenizer.encode(prompt, allowed_special="all", disallowed_special=())
        return np.ascontiguousarray(origin_ids, dtype=np.int64)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """校验并将已编码文本中的 ``<img>...</img>`` 区间展开为固定长度的虚拟图像 token ID。

        多模态 token 格式：
        - 原文每个图像区间为 ``[image_start_id, <url_tokens...>, image_end_id]``；
        - 展开时保留左右起止标签，将中间内容替换为长度为 ``self.image_length`` 的连续虚拟 ID。
        """
        assert isinstance(prompt_ids, np.ndarray)
        if multimodal_params is None:
            return prompt_ids
        images = getattr(multimodal_params, "images", ())

        # 阶段 1：扫描全部成对的 [image_start_id, ..., image_end_id] 区间，核对图像数量与长度
        image_spans = self._find_image_spans(token_ids=prompt_ids)
        if len(images) != len(image_spans):
            raise InvalidRequestError(f"invalid image tag num: {len(images)} images vs {len(image_spans)} tags")
        for image in images:
            if image.token_num != self.image_length:
                raise InvalidRequestError(f"invalid token num: {image.token_num} vs {self.image_length}!")
        if not image_spans:
            return prompt_ids

        # 阶段 2：规划每个标签内部区间 [replace_start, end_tag_pos) 的虚拟 ID 替换，回填 image.start_idx
        expand_plans = []
        read_pos = 0
        write_pos = 0
        for image, (start_tag_pos, end_tag_pos) in zip(images, image_spans):
            replace_start = start_tag_pos + 1
            write_pos += replace_start - read_pos
            image.start_idx = write_pos
            expand_plans.append((replace_start, end_tag_pos, image.token_id, image.token_num))
            write_pos += image.token_num
            read_pos = end_tag_pos

        # 阶段 3：一次性预分配目标数组，依次拷贝文本（含起止标签）、写入虚拟 ID、拷贝末尾文本
        total_len = write_pos + (prompt_ids.size - read_pos)
        expanded_ids = np.empty(total_len, dtype=np.int64)
        read_pos = 0
        write_pos = 0
        for replace_start, replace_end, virtual_start_id, virtual_len in expand_plans:
            text_len = replace_start - read_pos
            if text_len > 0:
                expanded_ids[write_pos : write_pos + text_len] = prompt_ids[read_pos:replace_start]
                write_pos += text_len
            if virtual_len > 0:
                expanded_ids[write_pos : write_pos + virtual_len] = np.arange(
                    virtual_start_id, virtual_start_id + virtual_len, dtype=np.int64
                )
                write_pos += virtual_len
            read_pos = replace_end

        tail_len = prompt_ids.size - read_pos
        if tail_len > 0:
            expanded_ids[write_pos : write_pos + tail_len] = prompt_ids[read_pos:]
        return expanded_ids

    def _find_image_spans(self, token_ids: np.ndarray):
        """扫描所有 ``[image_start_id, ..., image_end_id]`` 区间，未闭合时抛出异常。"""
        start_positions = np.flatnonzero(token_ids == self.image_start_id)
        if start_positions.size == 0:
            return []
        end_positions = np.flatnonzero(token_ids == self.image_end_id)
        spans = []
        scan_pos = 0
        for start_pos in start_positions.tolist():
            if start_pos < scan_pos:
                continue
            end_idx = int(np.searchsorted(end_positions, start_pos + 1, side="left"))
            if end_idx >= end_positions.size:
                raise InvalidRequestError("Unclosed image token")
            end_pos = int(end_positions[end_idx])
            spans.append((start_pos, end_pos))
            scan_pos = end_pos + 1
        return spans


class QWenVLTpPartModel(QWenTpPartModel):
    pre_and_post_weight_class = QwenVLPreAndPostLayerWeight
    transformer_weight_class = QwenVLTransformerLayerWeight

    # infer class
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return
