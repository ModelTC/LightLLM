import os
import json
import numpy as np
from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.common.build_utils import repair_config
from lightllm.server.core.objs import SamplingParams
from lightllm.server.multimodal_params import AudioItem, MultimodalParams, ImageItem
from lightllm.server.tokenizer import encode_to_numpy
from lightllm.utils.error_utils import InvalidRequestError
from lightllm.models.internlm2.model import Internlm2TpPartModel
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.phi3.model import Phi3TpPartModel
from lightllm.models.qwen2.model import Qwen2TpPartModel
from lightllm.models.qwen3.model import Qwen3TpPartModel
from lightllm.models.qwen3_moe.model import Qwen3MOEModel
from lightllm.models.deepseek2.model import Deepseek2TpPartModel
from lightllm.models.qwen_vl.layer_infer.pre_layer_infer import LlamaMultimodalPreLayerInfer
from .layer_weights.pre_and_post_layer_weight import (
    InternVLPhi3PreAndPostLayerWeight,
    InternVLInternlm2PreAndPostLayerWeight,
    InternVLLlamaPreAndPostLayerWeight,
    InternVLQwen2PreAndPostLayerWeight,
    InternVLDeepSeek2PreAndPostLayerWeight,
    InternVLQwen3PreAndPostLayerWeight,
    InternVLQwen3MOEPreAndPostLayerWeight,
)
from .layer_weights.phi3_transformer_layer_weight import InternVLPhi3TransformerLayerWeight
from .layer_weights.internlm2_transformer_layer_weight import InternVLInternlm2TransformerLayerWeight
from .layer_weights.llama_transformer_layer_weight import InternVLLlamaTransformerLayerWeight
from .layer_weights.qwen2_transformer_layer_weight import InternVLQwen2TransformerLayerWeight
from .layer_weights.deepseek2_transformer_layer_weight import InternVLDeepSeek2TransformerLayerWeight
from .layer_weights.qwen3_transformer_layer_weight import InternVLQwen3TransformerLayerWeight
from .layer_weights.qwen3_moe_transformer_layer_weight import InternVLQwen3MOETransformerLayerWeight
from lightllm.models.vit import get_image_patch_func
from lightllm.models.whisper.defaults import MIN_AUDIO_LEN

IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_TOKEN = "<image>"
AUDIO_START_TOKEN = "<audio>"
AUDIO_END_TOKEN = "</audio>"


# Warp of the origal tokenizer
class InternvlTokenizer(BaseMultiModalTokenizer):
    def __init__(self, tokenizer, model_cfg, **kwargs):
        super().__init__(tokenizer)
        self.llm_model_type = model_cfg.get("llm_config").get("model_type")
        self.image_length = int(os.environ.get("INTERNVL_IMAGE_LENGTH", 256))

        self.image_start_tag = IMG_START_TOKEN
        self.image_start_id = tokenizer.convert_tokens_to_ids(self.image_start_tag)

        self.image_end_tag = IMG_END_TOKEN
        self.image_end_id = tokenizer.convert_tokens_to_ids(self.image_end_tag)

        self.audio_start_tag = AUDIO_START_TOKEN
        self.audio_start_id = tokenizer.convert_tokens_to_ids(self.audio_start_tag)

        self.audio_end_tag = AUDIO_END_TOKEN
        self.audio_end_id = tokenizer.convert_tokens_to_ids(self.audio_end_tag)
        self.get_image_patch_func = get_image_patch_func(kwargs["weight_dir"])

        self.audio_min_length = MIN_AUDIO_LEN
        self.audio_max_length = 16000 * 30

    def init_imageitem_extral_params(
        self, img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        if sampling_params.image_max_patch_num > 0:
            img.extra_params["image_patch_max_num"] = sampling_params.image_max_patch_num
            return
        elif os.getenv("MAX_PATCH_NUM"):
            img.extra_params["image_patch_max_num"] = int(os.getenv("MAX_PATCH_NUM"))
            return
        else:
            num_images = len(multi_params.images)
            if num_images == 1:
                img.extra_params["image_patch_max_num"] = 12
            elif num_images > 1 and num_images <= 6:
                img.extra_params["image_patch_max_num"] = 6
            elif num_images > 6:
                img.extra_params["image_patch_max_num"] = 0
        return

    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        return

    def get_image_token_length(self, img: ImageItem):
        return (
            self.get_image_patch_func(
                img.image_w, img.image_h, max_num=img.extra_params["image_patch_max_num"], use_thumbnail=True
            )
            * self.image_length
        )

    def get_audio_token_length(self, audio: AudioItem):
        L = audio.audio_length
        audio_token_num = 0
        chunk_lens = []
        if L <= self.audio_max_length:
            cur_len = L
            if cur_len < self.audio_min_length:
                cur_len = self.audio_min_length
            chunk_lens.append(cur_len)
        else:
            start = 0
            while start < L:
                end = min(start + self.audio_max_length, L)
                cur_len = end - start

                if cur_len < self.audio_min_length:
                    cur_len = self.audio_min_length

                chunk_lens.append(cur_len)
                start = end
        for chunk_len in chunk_lens:
            mel_len = chunk_len // 160
            dilation = 1
            L_in = mel_len
            for padding, kernel_size, stride in eval("[(1,3,1)] + [(1,3,2)] "):
                L_out = L_in + 2 * padding - dilation * (kernel_size - 1) - 1
                L_out = 1 + L_out // stride
                L_in = L_out
            audio_len_after_cnn = L_out
            chunk_token_num = (audio_len_after_cnn - 2) // 2 + 1
            audio_token_num += int(chunk_token_num)
        return audio_token_num

    # only change the impl of the encode func:
    def encode(self, prompt: str, **kwargs) -> np.ndarray:
        # TEXT<image>TEXT<image>TEXT --> TEXT<img></img>TEXT<img></img>TEXT
        if not isinstance(prompt, str):
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")
        add_special_tokens = kwargs.get("add_special_tokens", True)
        prompt = prompt.replace(IMG_TOKEN, IMG_START_TOKEN + IMG_END_TOKEN)
        return encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, add_special_tokens=add_special_tokens)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """校验并在已编码文本的相邻 ``<img></img>`` 与 ``<audio></audio>`` 标签对之间插入虚拟 token ID。

        多模态 token 格式：
        - 图像占位对为紧邻的 ``[image_start_id, image_end_id]``；
        - 音频占位对为紧邻的 ``[audio_start_id, audio_end_id]``；
        - 展开时保留左右起止标签，在单次扫描中按出现顺序同步插入两类虚拟 ID 并直接回填最终 ``start_idx``。
        """
        assert isinstance(prompt_ids, np.ndarray)
        if multimodal_params is None:
            return prompt_ids
        images = getattr(multimodal_params, "images", ())
        audios = getattr(multimodal_params, "audios", ())

        # 阶段 1：分别扫描图像与音频占位对，在修改任何 start_idx 之前校验数量一致
        image_insert_positions = self._find_adjacent_tag_insert_positions(
            token_ids=prompt_ids,
            start_id=self.image_start_id,
            end_id=self.image_end_id,
            modality="image",
        )
        if len(images) != len(image_insert_positions):
            raise InvalidRequestError(
                f"invalid image tag num: {len(images)} images vs {len(image_insert_positions)} tags"
            )

        audio_insert_positions = self._find_adjacent_tag_insert_positions(
            token_ids=prompt_ids,
            start_id=self.audio_start_id,
            end_id=self.audio_end_id,
            modality="audio",
        )
        if len(audios) != len(audio_insert_positions):
            raise InvalidRequestError(
                f"invalid audio tag num: {len(audios)} audios vs {len(audio_insert_positions)} tags"
            )

        if not image_insert_positions and not audio_insert_positions:
            return prompt_ids

        # 阶段 2：将两类插入点按位置排序，单遍规划替换并直接计算最终 start_idx
        image_entries = [(pos, img) for pos, img in zip(image_insert_positions, images)]
        audio_entries = [(pos, audio) for pos, audio in zip(audio_insert_positions, audios)]
        media_inserts = sorted(image_entries + audio_entries, key=lambda item: item[0])

        insert_plans = []
        read_pos = 0
        write_pos = 0
        for insert_pos, media_item in media_inserts:
            write_pos += insert_pos - read_pos
            media_item.start_idx = write_pos
            insert_plans.append((insert_pos, media_item.token_id, media_item.token_num))
            write_pos += media_item.token_num
            read_pos = insert_pos

        # 阶段 3：一次性预分配目标数组，依次拷贝文本（含起止标签）、插入虚拟 ID、拷贝末尾文本
        total_len = write_pos + (prompt_ids.size - read_pos)
        expanded_ids = np.empty(total_len, dtype=np.int64)
        read_pos = 0
        write_pos = 0
        for insert_pos, virtual_start_id, virtual_len in insert_plans:
            text_len = insert_pos - read_pos
            if text_len > 0:
                expanded_ids[write_pos : write_pos + text_len] = prompt_ids[read_pos:insert_pos]
                write_pos += text_len
            if virtual_len > 0:
                expanded_ids[write_pos : write_pos + virtual_len] = np.arange(
                    virtual_start_id, virtual_start_id + virtual_len, dtype=np.int64
                )
                write_pos += virtual_len
            read_pos = insert_pos

        tail_len = prompt_ids.size - read_pos
        if tail_len > 0:
            expanded_ids[write_pos : write_pos + tail_len] = prompt_ids[read_pos:]
        return expanded_ids

    @staticmethod
    def _find_adjacent_tag_insert_positions(token_ids: np.ndarray, start_id: int, end_id: int, modality: str):
        """扫描所有紧邻的 ``[start_id, end_id]``，返回每个 ``end_id`` 的下标作为插入点。"""
        start_positions = np.flatnonzero(token_ids == start_id)
        insert_positions = []
        scan_pos = 0
        for start_pos in start_positions.tolist():
            if start_pos < scan_pos:
                continue
            if start_pos + 1 >= token_ids.size or token_ids[start_pos + 1] != end_id:
                raise InvalidRequestError(f"invalid {modality} token sequence")
            insert_positions.append(start_pos + 1)
            scan_pos = start_pos + 2
        return insert_positions


class InternVLPhi3TpPartModel(Phi3TpPartModel):
    # weight class
    pre_and_post_weight_class = InternVLPhi3PreAndPostLayerWeight
    transformer_weight_class = InternVLPhi3TransformerLayerWeight

    # infer class
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)["llm_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return


class InternVLInternlm2TpPartModel(Internlm2TpPartModel):
    # weight class
    pre_and_post_weight_class = InternVLInternlm2PreAndPostLayerWeight
    transformer_weight_class = InternVLInternlm2TransformerLayerWeight

    # infer class
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)["llm_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return


class InternVLLlamaTpPartModel(LlamaTpPartModel):
    # weight class
    pre_and_post_weight_class = InternVLLlamaPreAndPostLayerWeight
    transformer_weight_class = InternVLLlamaTransformerLayerWeight

    # infer class
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)["llm_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return


class InternVLQwen2TpPartModel(Qwen2TpPartModel):
    # weight class
    pre_and_post_weight_class = InternVLQwen2PreAndPostLayerWeight
    transformer_weight_class = InternVLQwen2TransformerLayerWeight

    # infer class
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)["llm_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return


class InternVLDeepSeek2TpPartModel(Deepseek2TpPartModel):
    # support Deepseek2,3,R1
    # weight class
    pre_and_post_weight_class = InternVLDeepSeek2PreAndPostLayerWeight
    transformer_weight_class = InternVLDeepSeek2TransformerLayerWeight

    # infer class
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)["llm_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return


class InternVLQwen3TpPartModel(Qwen3TpPartModel):
    # weight class
    pre_and_post_weight_class = InternVLQwen3PreAndPostLayerWeight
    transformer_weight_class = InternVLQwen3TransformerLayerWeight

    # infer class
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)["llm_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return


class InternVLQwen3MOETpPartModel(Qwen3MOEModel):
    # weight class
    pre_and_post_weight_class = InternVLQwen3MOEPreAndPostLayerWeight
    transformer_weight_class = InternVLQwen3MOETransformerLayerWeight

    # infer class
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)["llm_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return
