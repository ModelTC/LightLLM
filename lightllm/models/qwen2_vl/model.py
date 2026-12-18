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
        self.min_pixel = self.image_processor.min_pixels
        self.max_pixel = self.image_processor.max_pixels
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

    def encode(self, prompt: str, multimodal_params: MultimodalParams = None, **kwargs) -> np.ndarray:
        origin_ids = encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, **kwargs)
        return self.expand_multimodal_token_ids(prompt_ids=origin_ids, multimodal_params=multimodal_params)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """在已编码的一维 ``np.int64`` ``np.ndarray`` 中校验并替换图像占位区间为虚拟 token ID。"""
        assert isinstance(prompt_ids, np.ndarray)
        origin_ids = prompt_ids
        image_spans = self._find_image_spans(token_ids=origin_ids)

        if multimodal_params is not None and len(multimodal_params.images) != len(image_spans):
            raise InvalidRequestError(
                f"invalid image tag num: {len(multimodal_params.images)} images vs {len(image_spans)} tags"
            )

        if not image_spans:
            return origin_ids

        replacements = []
        offset = 0
        dst = 0
        for image_id, (start, end) in enumerate(image_spans):
            # 保留 origin_ids[offset : start + 1]（含 image_start_id），将 [start + 1 : end] 替换为图像占位段
            dst += start + 1 - offset
            if multimodal_params is not None:
                image = multimodal_params.images[image_id]
                image.start_idx = dst
                replacements.append((start + 1, end, image.token_id, image.token_num))
                dst += image.token_num
            else:
                replacements.append((start + 1, end, 0, 0))
            offset = end
        out = np.empty(dst + (origin_ids.size - offset), dtype=np.int64)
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

    def _find_image_spans(self, token_ids: np.ndarray):
        starts = np.flatnonzero(token_ids == self.image_start_id)
        if starts.size == 0:
            return []
        ends = np.flatnonzero(token_ids == self.image_end_id)
        spans = []
        offset = 0
        for start in starts.tolist():
            if start < offset:
                continue
            end_pos = int(np.searchsorted(ends, start + 1, side="left"))
            if end_pos >= ends.size:
                raise InvalidRequestError("invalid image token sequence")
            end = int(ends[end_pos])
            if end > start + 1 and not np.all(token_ids[start + 1 : end] == self.image_token_id):
                raise InvalidRequestError("invalid image token sequence")
            spans.append((start, end))
            offset = end + 1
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
