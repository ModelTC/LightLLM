from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np
import torch
from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig

from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.models.gemma3.infer_struct import Gemma3InferStateInfo
from lightllm.models.gemma3.layer_infer.post_layer_infer import Gemma3PostLayerInfer
from lightllm.models.gemma3.layer_infer.pre_layer_infer import Gemma3PreLayerInfer
from lightllm.models.gemma3.layer_infer.transformer_layer_infer import Gemma3TransformerLayerInfer
from lightllm.models.gemma3.layer_weights.pre_and_post_layer_weight import Gemma3PreAndPostLayerWeight
from lightllm.models.gemma3.layer_weights.transformer_layer_weight import Gemma3TransformerLayerWeight
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.server.multimodal_params import AudioItem, MultimodalParams, ImageItem
from lightllm.server.core.objs import SamplingParams
from lightllm.utils.error_utils import InvalidRequestError
from lightllm.utils.log_utils import init_logger

if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.common.attention.state.full_att import FullAttentionState


logger = init_logger(__name__)


# Warp of the origal tokenizer
class Gemma3Tokenizer(BaseMultiModalTokenizer):
    def __init__(self, tokenizer, model_cfg):
        super().__init__(tokenizer)
        self.image_token = model_cfg.get("image_token", "<start_of_image>")
        self.boi_token = "<start_of_image>"
        self.eoi_token = "<end_of_image>"
        self.boi_token_index: int = model_cfg.get("boi_token_index", 255_999)
        self.eoi_token_index: int = model_cfg.get("eoi_token_index", 256_000)
        self.image_token_index: int = model_cfg.get("image_token_index", 262_144)
        self.mm_tokens_per_image: int = model_cfg.get("mm_tokens_per_image", 256)

        self.image_length = self.mm_tokens_per_image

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

    # only change the impl of the encode func:
    def encode(self, prompt: str, add_special_tokens=False, **kwargs) -> np.ndarray:
        if not isinstance(prompt, str):
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")
        ids_chunks = [self.tokenizer(chunk).input_ids for chunk in prompt.split(self.boi_token)]
        origin_ids = list(ids_chunks[0])
        for chunk_ids in ids_chunks[1:]:
            origin_ids.append(self.boi_token_index)
            origin_ids.extend(chunk_ids)
        return np.ascontiguousarray(origin_ids, dtype=np.int64)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """校验并将已编码文本中的 ``boi_token_index`` 占位展开为 ``[boi, virtual..., eoi]``。

        多模态 token 格式：
        - ``encode()`` 将每个 ``<start_of_image>`` 转为 ``boi_token_index``；
        - 展开时保留 ``boi_token_index``，紧后插入固定长度 ``self.image_length`` 的虚拟图像 ID，
          并以 ``eoi_token_index`` 结尾（若后侧已有 ``eoi_token_index`` 则消费去重）。
        """
        assert isinstance(prompt_ids, np.ndarray)
        if multimodal_params is None:
            return prompt_ids
        images = getattr(multimodal_params, "images", ())

        # 阶段 1：定位全部 boi_token_index，在修改任何 start_idx 之前校验图片数量与单图 token 长度
        boi_positions = np.flatnonzero(prompt_ids == self.boi_token_index)
        if len(images) != boi_positions.size:
            raise InvalidRequestError(f"invalid image tag num: {len(images)} images vs {boi_positions.size} tags")
        for image in images:
            if image.token_num != self.image_length:
                raise InvalidRequestError(f"invalid token num: {image.token_num} vs {self.image_length}!")
        if not images:
            return prompt_ids

        # 阶段 2：规划每个插入点并回填 image.start_idx
        expand_plans = []
        read_pos = 0
        write_pos = 0
        for image, boi_pos in zip(images, boi_positions.tolist()):
            insert_pos = boi_pos + 1
            write_pos += insert_pos - read_pos
            image.start_idx = write_pos
            write_pos += self.mm_tokens_per_image + 1  # +1 为结尾的 eoi_token_index
            next_read_pos = (
                insert_pos + 1
                if insert_pos < prompt_ids.size and prompt_ids[insert_pos] == self.eoi_token_index
                else insert_pos
            )
            expand_plans.append((insert_pos, next_read_pos, image.token_id, self.mm_tokens_per_image))
            read_pos = next_read_pos

        # 阶段 3：一次性预分配目标数组，依次拷贝前置文本（含 boi）、写入虚拟 ID + eoi、拷贝末尾文本
        total_len = write_pos + (prompt_ids.size - read_pos)
        expanded_ids = np.empty(total_len, dtype=np.int64)
        read_pos = 0
        write_pos = 0
        for insert_pos, next_read_pos, virtual_start_id, virtual_len in expand_plans:
            text_len = insert_pos - read_pos
            if text_len > 0:
                expanded_ids[write_pos : write_pos + text_len] = prompt_ids[read_pos:insert_pos]
                write_pos += text_len
            if virtual_len > 0:
                expanded_ids[write_pos : write_pos + virtual_len] = np.arange(
                    virtual_start_id, virtual_start_id + virtual_len, dtype=np.int64
                )
                write_pos += virtual_len
            expanded_ids[write_pos] = self.eoi_token_index
            write_pos += 1
            read_pos = next_read_pos

        tail_len = prompt_ids.size - read_pos
        if tail_len > 0:
            expanded_ids[write_pos : write_pos + tail_len] = prompt_ids[read_pos:]
        return expanded_ids


class Gemma3TpPartModel(LlamaTpPartModel):
    # weight class
    pre_and_post_weight_class = Gemma3PreAndPostLayerWeight
    transformer_weight_class = Gemma3TransformerLayerWeight

    # infer class
    pre_layer_infer_class = Gemma3PreLayerInfer
    transformer_layer_infer_class = Gemma3TransformerLayerInfer
    post_layer_infer_class = Gemma3PostLayerInfer

    infer_state_class = Gemma3InferStateInfo

    def _verify_params(self):
        # Gemma3TransformerLayerInfer slices k_proj/v_proj via ROWMMWeight without KV-head replication.
        assert self.load_way in ["HF", "DS"], "gemma3 only supports HF and DS format to load Now!"
        assert self.config["num_key_value_heads"] % self.tp_world_size_ == 0
        assert self.config["num_attention_heads"] % self.tp_world_size_ == 0
        return

    @classmethod
    def normalize_model_config(cls, model_config: dict[str, object]) -> dict[str, object]:
        config = super().normalize_model_config(model_config)
        # Transformers fills layer_types and updates nested RoPE parameters in place.
        return Gemma3TextConfig.from_dict(deepcopy(config)).to_dict()

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict[str, object],
        args: "StartArgs | EasyDict",
        *,
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list["FullAttentionState"]:
        """Keep the KV cache in BF16 regardless of weight dtype."""
        from lightllm.common.attention.state.full_att import GQAAttentionConfig, create_gqa_state

        config = cls.normalize_model_config(model_config)
        logical_layer_groups = tuple((layer_id,) for layer_id in model_logical_layer_ids)
        if not logical_layer_groups:
            return []
        state = create_gqa_state(
            config=GQAAttentionConfig(
                logical_layer_groups=logical_layer_groups,
                global_head_num=config["num_key_value_heads"],
                head_dim=config["head_dim"],
                dtype=torch.bfloat16,
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            ),
            kv_type=args.llm_kv_type,
            page_size=args.page_size,
            group_size=args.llm_kv_quant_group_size,
            device="meta",
        )
        return [state]
