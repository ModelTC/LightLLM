import os
import json
import librosa
from functools import lru_cache
import numpy as np
from io import BytesIO
from lightllm.common.build_utils import repair_config
from lightllm.models.qwen3_moe.model import Qwen3MOEModel
from lightllm.models.qwen3_vl.layer_infer.pre_layer_infer import Qwen3VLMultimodalPreLayerInfer

from lightllm.models.qwen3_omni_moe_thinker.layer_infer.transformer_layer_infer import Qwen3OmniMOETransformerLayerInfer
from lightllm.models.qwen3_omni_moe_thinker.layer_weights.pre_and_post_layer_weight import (
    Qwen3OmniMOEThinkerPreAndPostLayerWeight,
)
from lightllm.models.qwen3_omni_moe_thinker.layer_weights.transformers_layer_weight import (
    Qwen3OmniMOEThinkerTransformerLayerWeight,
)

from lightllm.models.qwen3_vl_moe.model import Qwen3VLMOETpPartModel
from lightllm.models.qwen3_omni_moe_thinker.audio_process import MAX_AUDIO_DURATION_SECONDS
from lightllm.models.qwen3_omni_moe_thinker.infer_struct import Qwen3OmniMOEInferStateInfo
from lightllm.models.qwen3_vl.model import QWen3VLTokenizer
from lightllm.server.core.objs import SamplingParams
from lightllm.server.multimodal_params import AudioItem, MultimodalParams, ImageItem
from lightllm.utils.error_utils import InvalidRequestError
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

MIN_AUDIO_LEN = 480


class QWen3OmniTokenizer(QWen3VLTokenizer):
    def __init__(self, tokenizer=None, processor=None, **kwargs):
        self.tokenizer = tokenizer
        # image
        self.image_processor = processor.image_processor
        # 兼容 transformers 4.x（min_pixels/max_pixels）与 5.x（size["shortest_edge"/"longest_edge"]）
        self.min_pixel = getattr(self.image_processor, "min_pixels", None) or self.image_processor.size["shortest_edge"]
        self.max_pixel = getattr(self.image_processor, "max_pixels", None) or self.image_processor.size["longest_edge"]
        self.patch_size = self.image_processor.patch_size
        self.merge_size = self.image_processor.merge_size

        # audio
        self.audio_processor = processor.feature_extractor
        self.sampling_rate = self.audio_processor.sampling_rate
        self.n_samples = self.audio_processor.n_samples
        self.hop_length = self.audio_processor.hop_length
        self.max_audio_len = MAX_AUDIO_DURATION_SECONDS * self.sampling_rate

        self.image_start_id = kwargs["model_cfg"]["vision_start_token_id"]
        self.image_end_id = kwargs["model_cfg"]["vision_end_token_id"]
        self.image_token_id = kwargs["model_cfg"]["image_token_id"]

        self.audio_start_id = kwargs["model_cfg"]["audio_start_token_id"]
        self.audio_end_id = kwargs["model_cfg"]["audio_end_token_id"]
        self.audio_token_id = kwargs["model_cfg"]["audio_token_id"]

    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        return

    def get_audio_token_length(self, audio: AudioItem):
        # 这里得处理对应奖语音长度按照 默认值1h 进行限制，后续处理中，超过 1h 的会被截断。
        if audio.audio_length > self.max_audio_len:
            logger.warning(
                f"audio length {audio.audio_length} exceed max length {self.max_audio_len}, will be truncated."
            )

        length = min(audio.audio_length, int(self.max_audio_len))
        token_num = self._caclu_audio_token_num(length)
        return token_num

    @lru_cache(maxsize=128)
    def _encode_prompt_text(self, prompt: str):
        origin_ids = self.tokenizer.encode(prompt)
        return origin_ids

    def _caclu_audio_token_num(self, input_audio_len: int):
        _mel_len = input_audio_len // int(self.hop_length)
        input_lengths_leave = _mel_len % 100
        feat_lengths = (input_lengths_leave - 1) // 2 + 1
        output_lengths = ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (_mel_len // 100) * 13
        return output_lengths

    def encode(self, prompt: str, **kwargs) -> np.ndarray:
        if not isinstance(prompt, str):
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")
        return np.ascontiguousarray(self._encode_prompt_text(prompt), dtype=np.int64)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """校验并将已编码文本中的音频与图像标签区间一次展开为连续的虚拟 token ID。

        多模态 token 格式：
        - 每段音频为 ``[audio_start_id, audio_token_id..., audio_end_id]``；
        - 每张图像为 ``[image_start_id, image_token_id..., image_end_id]``；
        - 展开时保留各自左右起止标签，在单次扫描中按出现顺序同步展开两类模态并直接计算最终 ``start_idx``。

        样例（假设音频标签 ``20/22/21``、图像标签 ``10/12/11``，音频 ``(200, 2)``、图像 ``(100, 3)``）：
        - 输入 ``prompt_ids``：``[1, 20, 22, 21, 2, 10, 12, 11, 3]``
        - 展开后：``[1, 20, 200, 201, 21, 2, 10, 100, 101, 102, 11, 3]``，
          回填 ``audio.start_idx = 2``、``image.start_idx = 7``。
        """
        assert isinstance(prompt_ids, np.ndarray)
        if multimodal_params is None:
            return prompt_ids
        audios = getattr(multimodal_params, "audios", ())
        images = getattr(multimodal_params, "images", ())

        # 阶段 1：分别扫描音频与图像标签区间，并在修改任何 start_idx 之前校验数量一致
        audio_spans = self._find_tagged_spans(
            token_ids=prompt_ids,
            start_id=self.audio_start_id,
            end_id=self.audio_end_id,
            pad_id=self.audio_token_id,
            modality="audio",
        )
        if len(audios) != len(audio_spans):
            raise InvalidRequestError(f"invalid audio tag num: {len(audios)} audios vs {len(audio_spans)} tags")

        image_spans = self._find_tagged_spans(
            token_ids=prompt_ids,
            start_id=self.image_start_id,
            end_id=self.image_end_id,
            pad_id=self.image_token_id,
            modality="image",
        )
        if len(images) != len(image_spans):
            raise InvalidRequestError(f"invalid image tag num: {len(images)} images vs {len(image_spans)} tags")

        if not audio_spans and not image_spans:
            return prompt_ids

        # 阶段 2：将音频与图像区间按起始位置统一排序，单遍规划替换区间并直接算出最终 start_idx
        audio_entries = [(start_pos, end_pos, audio) for (start_pos, end_pos), audio in zip(audio_spans, audios)]
        image_entries = [(start_pos, end_pos, image) for (start_pos, end_pos), image in zip(image_spans, images)]
        media_spans = sorted(audio_entries + image_entries, key=lambda item: item[0])

        expand_plans = []
        read_pos = 0
        write_pos = 0
        for start_tag_pos, end_tag_pos, media_item in media_spans:
            replace_start = start_tag_pos + 1
            write_pos += replace_start - read_pos
            media_item.start_idx = write_pos
            expand_plans.append((replace_start, end_tag_pos, media_item.token_id, media_item.token_num))
            write_pos += media_item.token_num
            read_pos = end_tag_pos

        # 阶段 3：一次性预分配目标数组，依次拷贝文本（含起止标签）、填入虚拟 ID、拷贝末尾文本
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


class Qwen3OmniMOETpPartModel(Qwen3VLMOETpPartModel):

    pre_layer_infer_class = Qwen3VLMultimodalPreLayerInfer
    transformer_layer_infer_class = Qwen3OmniMOETransformerLayerInfer

    pre_and_post_weight_class = Qwen3OmniMOEThinkerPreAndPostLayerWeight
    transformer_weight_class = Qwen3OmniMOEThinkerTransformerLayerWeight

    infer_state_class = Qwen3OmniMOEInferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            all_config = json.load(json_file)
            self.config = all_config["thinker_config"]["text_config"]
        # rename keys
        print(f"self.config is {self.config}")
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return
