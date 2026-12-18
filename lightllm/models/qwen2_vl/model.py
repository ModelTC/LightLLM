import json
import numpy as np
from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.models.qwen_vl.layer_infer.pre_layer_infer import LlamaMultimodalPreLayerInfer
from lightllm.server.multimodal_params import AudioItem, MultimodalParams, ImageItem
from lightllm.server.core.objs import SamplingParams
from lightllm.common.build_utils import repair_config
from lightllm.models.qwen2_vl.infer_struct import Qwen2VLInferStateInfo
from lightllm.models.qwen2_vl.layer_infer.transformer_layer_infer import Qwen2VLTransformerLayerInfer

from .vision_process import smart_resize
from lightllm.models.qwen2.model import Qwen2TpPartModel
import os
from lightllm.server.tokenizer import encode_to_numpy
from lightllm.utils.error_utils import InvalidRequestError
from .layer_weights.pre_and_post_layer_weight import Qwen2VLPreAndPostLayerWeight
from .layer_weights.transformer_layer_weight import Qwen2VLTransformerLayerWeight


# Warp of the origal tokenizer
class QWen2VLTokenizer(BaseMultiModalTokenizer):
    def __init__(self, tokenizer=None, image_processor=None, **kwargs):
        super().__init__(tokenizer)
        self.image_processor = image_processor
        # 兼容 transformers 4.x（min_pixels/max_pixels）与 5.x（size["shortest_edge"/"longest_edge"]）
        self.min_pixel = getattr(self.image_processor, "min_pixels", None) or self.image_processor.size["shortest_edge"]
        self.max_pixel = getattr(self.image_processor, "max_pixels", None) or self.image_processor.size["longest_edge"]
        self.patch_size = self.image_processor.patch_size
        self.merge_size = self.image_processor.merge_size
        self.image_start_id = kwargs["model_cfg"]["vision_start_token_id"]
        self.image_end_id = kwargs["model_cfg"]["vision_end_token_id"]
        self.image_token_id = kwargs["model_cfg"]["image_token_id"]

    def init_imageitem_extral_params(
        self, img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        return

    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        raise NotImplementedError

    def get_image_token_length(self, img: ImageItem):
        width, height = img.image_w, img.image_h
        factor = self.patch_size * self.merge_size
        resized_height, resized_width = smart_resize(
            height=height, width=width, factor=factor, min_pixels=self.min_pixel, max_pixels=self.max_pixel
        )
        grid_h, grid_w = resized_height // self.patch_size, resized_width // self.patch_size
        token_num = (grid_h * grid_w) // (self.merge_size ** 2)
        position_delta = max(grid_h // self.merge_size, grid_w // self.merge_size) - token_num
        # delta 是为了mrope准备的，记录由于图片引入，position_id 产生的偏移量
        img.grid_thwd = (1, grid_h // self.merge_size, grid_w // self.merge_size, position_delta)
        return token_num

    def get_audio_token_length(self, audio: AudioItem):
        raise NotImplementedError

    def encode(self, prompt: str, **kwargs) -> np.ndarray:
        return encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, **kwargs)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """校验并将已编码文本中的视觉标签区间展开为连续的虚拟图像 token ID。

        多模态 token 格式：
        - 文本中每张图像由成对起止标签包裹 0 个或多个占位符组成：
          ``[image_start_id, image_token_id..., image_end_id]``
          （对应 ``<|vision_start|><|image_pad|>...<|vision_end|>``）。
        - 当 ``multimodal_params is None`` 时直接原样返回 ``prompt_ids``；
          否则保留左右边界标签 ``image_start_id`` 与 ``image_end_id``，将中间内容替换为
          ``[image.token_id, image.token_id + image.token_num)``。

        样例（假设 ``image_start_id=10, image_token_id=12, image_end_id=11``，图片 ``token_id=100, token_num=3``）：
        - 输入 ``[1, 10, 12, 12, 11, 2]`` → ``image.start_idx = 2``，输出 ``[1, 10, 100, 101, 102, 11, 2]``。
        """
        assert isinstance(prompt_ids, np.ndarray)
        if multimodal_params is None:
            return prompt_ids

        images = getattr(multimodal_params, "images", ())

        # 阶段 1：扫描并校验所有成对的 [image_start_id, ..., image_end_id] 区间，核对图像数量
        image_spans = self._find_tagged_spans(
            token_ids=prompt_ids,
            start_id=self.image_start_id,
            end_id=self.image_end_id,
            pad_id=self.image_token_id,
            modality="image",
        )
        if len(images) != len(image_spans):
            raise InvalidRequestError(f"invalid image tag num: {len(images)} images vs {len(image_spans)} tags")
        if not image_spans:
            return prompt_ids

        # 阶段 2：规划每个标签内部区间 [replace_start, end_tag_pos) 的虚拟 ID 替换，回填 image.start_idx
        expand_plans = []
        read_pos = 0
        write_pos = 0
        for image, (start_tag_pos, end_tag_pos) in zip(images, image_spans):
            replace_start = start_tag_pos + 1
            # 保留 prompt_ids[read_pos : replace_start]（含左侧 image_start_id 标签）
            write_pos += replace_start - read_pos
            image.start_idx = write_pos
            expand_plans.append((replace_start, end_tag_pos, image.token_id, image.token_num))
            write_pos += image.token_num
            # 跳过原占位内容，从右侧 image_end_id 位置继续读取
            read_pos = end_tag_pos

        # 阶段 3：一次性预分配目标数组，依次拷贝文本（含起止标签）、填入虚拟图像 ID、拷贝末尾文本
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

    def _find_tagged_spans(
        self,
        token_ids: np.ndarray,
        start_id: int,
        end_id: int,
        pad_id: int,
        modality: str = "image",
    ):
        """扫描并校验全部 ``[start_id, pad_id..., end_id]`` 区间，返回 ``(start_pos, end_pos)`` 列表。

        注：文本中允许出现孤立的 ``end_id``，因此为每个 ``start_id`` 匹配其右侧最近的 ``end_id``。
        """
        start_positions = np.flatnonzero(token_ids == start_id)
        if start_positions.size == 0:
            return []

        end_positions = np.flatnonzero(token_ids == end_id)
        matched_end_indices = np.searchsorted(end_positions, start_positions, side="right")
        if matched_end_indices[-1] >= end_positions.size:
            raise InvalidRequestError(f"invalid {modality} token sequence")

        spans = list(zip(start_positions.tolist(), end_positions[matched_end_indices].tolist()))
        for start_pos, end_pos in spans:
            if not np.all(token_ids[start_pos + 1 : end_pos] == pad_id):
                raise InvalidRequestError(f"invalid {modality} token sequence")
        return spans


class Qwen2VLTpPartModel(Qwen2TpPartModel):
    pre_and_post_weight_class = Qwen2VLPreAndPostLayerWeight
    transformer_weight_class = Qwen2VLTransformerLayerWeight

    pre_layer_infer_class = LlamaMultimodalPreLayerInfer
    transformer_layer_infer_class = Qwen2VLTransformerLayerInfer

    infer_state_class = Qwen2VLInferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return
