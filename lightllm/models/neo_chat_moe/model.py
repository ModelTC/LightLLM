import os
import json
import numpy as np
from lightllm.server.tokenizer import encode_to_numpy
from lightllm.common.build_utils import repair_config
from lightllm.models.qwen3_vl.infer_struct import Qwen3VLInferStateInfo
from lightllm.models.qwen3_vl.layer_infer.pre_layer_infer import Qwen3VLMultimodalPreLayerInfer
from lightllm.models.qwen3_vl.layer_infer.transformer_layer_infer import Qwen3VLTransformerLayerInfer
from lightllm.models.qwen2_vl.model import QWen2VLTokenizer
from lightllm.models.qwen3.model import Qwen3TpPartModel
from lightllm.server.core.objs import SamplingParams
from lightllm.models.qwen3_moe.model import Qwen3MOEModel
from lightllm.server.multimodal_params import AudioItem, MultimodalParams, ImageItem
from lightllm.models.neo_chat_moe.vision_process import smart_resize
from lightllm.models.internvl.model import InternvlTokenizer
from lightllm.models.qwen_vl.layer_infer.pre_layer_infer import LlamaMultimodalPreLayerInfer
from lightllm.models.neo_chat_moe.layer_infer.transformer_layer_infer import NeoChatMOETransformerLayerInfer
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.models.neo_chat_moe.layer_weights.transformer_layer_weight import NeoChatMOETransformerLayerWeight
from lightllm.models.neo_chat_moe.layer_weights.pre_and_post_layer_weight import NeoChatMOEPreAndPostLayerWeight
from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.models.neo_chat_moe.infer_struct import NeoChatInferStateInfo
from lightllm.utils.error_utils import InvalidRequestError

IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_TOKEN = "<image>"
AUDIO_START_TOKEN = "<audio>"
AUDIO_END_TOKEN = "</audio>"


class NeoChatTokenizer(BaseMultiModalTokenizer):
    def __init__(self, tokenizer, model_cfg, **kwargs):
        super().__init__(tokenizer)
        self.tokenizer = tokenizer
        self.min_pixel = model_cfg.get("vision_config").get("min_pixels")
        self.max_pixel = model_cfg.get("vision_config").get("max_pixels")
        self.patch_size = model_cfg.get("vision_config").get("patch_size")
        self.downsample_ratio = model_cfg.get("vision_config").get("downsample_ratio")

        self.image_token_id = model_cfg.get("image_token_id")
        self.image_start_tag = IMG_START_TOKEN
        self.image_start_id = tokenizer.convert_tokens_to_ids(self.image_start_tag)
        self.image_end_tag = IMG_END_TOKEN
        self.image_end_id = tokenizer.convert_tokens_to_ids(self.image_end_tag)
        self.image_tag = IMG_TOKEN

    def init_imageitem_extral_params(
        self, img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        img.extra_params["min_pixels"] = (
            sampling_params.min_pixels if sampling_params.min_pixels > 0 else self.min_pixel
        )
        img.extra_params["max_pixels"] = (
            sampling_params.max_pixels if sampling_params.max_pixels > 0 else self.max_pixel
        )
        assert (
            img.extra_params["min_pixels"] <= img.extra_params["max_pixels"]
        ), "min_pixels should be less than or equal to max_pixels"
        return

    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        raise NotImplementedError

    def get_audio_token_length(self, audio: AudioItem):
        raise NotImplementedError

    def get_image_token_length(self, img: ImageItem):
        width, height = img.image_w, img.image_h
        resized_height, resized_width = smart_resize(
            height=height,
            width=width,
            factor=int(self.patch_size // self.downsample_ratio),
            min_pixels=img.extra_params.get("min_pixels", self.min_pixel),
            max_pixels=img.extra_params.get("max_pixels", self.max_pixel),
        )
        grid_h, grid_w = resized_height // self.patch_size, resized_width // self.patch_size
        token_num = int((grid_h * grid_w) * (self.downsample_ratio ** 2))
        # 这里的grid_h和grid_w需要* self.downsample_ratio么？再仔细看下代码
        img.grid_thwd = (1, int(grid_h * self.downsample_ratio), int(grid_w * self.downsample_ratio), 1 - token_num)
        return token_num

    def get_image_token_length_by_size(self, width: int, height: int):
        assert (
            width > 0 and height > 0 and width % self.patch_size == 0 and height % self.patch_size == 0
        ), "width and height should be greater than 0 and divisible by patch_size"

        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        token_num = int((grid_h * grid_w) * (self.downsample_ratio ** 2))
        return token_num

    # only change the impl of the encode func:
    def encode(self, prompt: str, multimodal_params: MultimodalParams = None, **kwargs) -> np.ndarray:
        # TEXT<image>TEXT<image>TEXT --> TEXT<img></img>TEXT<img></img>TEXT
        image_tokens = IMG_START_TOKEN + IMG_END_TOKEN
        add_special_tokens = kwargs.get("add_special_tokens", True)
        if multimodal_params is None:
            return encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, add_special_tokens=add_special_tokens)
        if not isinstance(prompt, str):
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")
        image_count = len(multimodal_params.images)
        prompt = prompt.replace(IMG_TOKEN, image_tokens, image_count)
        origin_ids = encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, add_special_tokens=add_special_tokens)
        return self.expand_multimodal_token_ids(prompt_ids=origin_ids, multimodal_params=multimodal_params)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """在已编码文本的相邻 ``<img></img>`` 标签之间插入连续的虚拟图像 token ID。

        多模态 token 格式：
        - ``encode()`` 阶段已将文本中的 ``<image>`` 替换为紧邻的空标签对 ``<img></img>``，
          对应编码后的相邻 ID 对 ``[image_start_id, image_end_id]``（中间无额外 pad token）。
        - 展开时保留左右标签 ``image_start_id`` 与 ``image_end_id``，在两者之间（``start_tag_pos + 1``）
          直接插入 ``[image.token_id, image.token_id + image.token_num)``。

        样例（假设 ``image_start_id=10, image_end_id=11``，图片 ``token_id=1000, token_num=3``）：
        - 输入 ``prompt_ids``：``[1, 10, 11, 2]``
        - 匹配 ``[10, 11]`` 于下标 1 → 插入点 ``insert_pos = 2``，回填 ``image.start_idx = 2``
        - 输出 ``expanded_ids``：``[1, 10, 1000, 1001, 1002, 11, 2]``
        """
        assert isinstance(prompt_ids, np.ndarray)
        images = () if multimodal_params is None else getattr(multimodal_params, "images", ())

        # 阶段 1：扫描并校验全部成对的 <img></img>，在修改任何 start_idx 之前核对数量一致
        insert_positions = self._find_image_insert_positions(token_ids=prompt_ids)
        if len(images) != len(insert_positions):
            raise InvalidRequestError(f"invalid image tag num: {len(images)} images vs {len(insert_positions)} tags")
        if not insert_positions:
            return prompt_ids

        # 阶段 2：按顺序计算每张图的插入偏移 image.start_idx，同时统计展开后的总长度
        insert_plans = []
        read_pos = 0
        write_pos = 0
        for image, insert_pos in zip(images, insert_positions):
            write_pos += insert_pos - read_pos
            image.start_idx = write_pos
            insert_plans.append((insert_pos, image.token_id, image.token_num))
            write_pos += image.token_num
            read_pos = insert_pos

        # 阶段 3：一次性预分配目标数组，依次拷贝前置文本（含 <img>）、插入虚拟图像 ID、拷贝末尾剩余文本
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

    def _find_image_insert_positions(self, token_ids: np.ndarray):
        """扫描所有成对的 ``<img></img>``，返回每个 ``</img>`` 的下标作为虚拟图像 ID 插入点。"""
        start_tag_positions = np.flatnonzero(token_ids == self.image_start_id)
        insert_positions = []
        scan_pos = 0
        for start_tag_pos in start_tag_positions.tolist():
            if start_tag_pos < scan_pos:
                continue
            # 末尾孤立的 <img>（例如 t2i query 尾部追加的起始标签）不视为图像占位对
            if start_tag_pos + 1 >= token_ids.size:
                break
            if token_ids[start_tag_pos + 1] != self.image_end_id:
                raise InvalidRequestError("invalid image token sequence")
            insert_positions.append(start_tag_pos + 1)
            scan_pos = start_tag_pos + 2
        return insert_positions

    def _build_t2i_query(self, msg, thinking_content=""):
        prompt = self.tokenizer.apply_chat_template(
            conversation=[{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True
        )

        return prompt + thinking_content + IMG_START_TOKEN

    def fix_prompt(self, prompt: str, img_len: int):
        prompt_img_len = prompt.count(IMG_TOKEN)
        assert prompt_img_len <= img_len, f"not enough images provided, need {prompt_img_len}, given {img_len}"
        if prompt_img_len < img_len:
            return f"{IMG_TOKEN}\n" * (img_len - prompt_img_len) + prompt
        return prompt

    def get_query_for_it2i(self, prompt: str):
        image_len = prompt.count(IMG_TOKEN)
        # query_condition = self._build_t2i_query(prompt, thinking_content="<think>\n\n</think>\n\n")
        query_condition = prompt + IMG_START_TOKEN if not prompt.endswith(IMG_START_TOKEN) else prompt
        query_text_uncondition = self._build_t2i_query(IMG_TOKEN * image_len)
        question_img_uncondition = self._build_t2i_query("")
        return query_condition, query_text_uncondition, question_img_uncondition

    def get_query_for_t2i(self, prompt: str, input_image_num: int = 0):
        # prompt is already applied
        image_len = prompt.count(IMG_TOKEN)
        query_condition = prompt + IMG_START_TOKEN if not prompt.endswith(IMG_START_TOKEN) else prompt
        query_uncondition = self._build_t2i_query(
            IMG_TOKEN * input_image_num, thinking_content=IMG_TOKEN * (image_len - input_image_num)
        )
        return query_condition, query_uncondition


class NeoTpMOEPartModel(Qwen3MOEModel):
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer
    transformer_layer_infer_class = NeoChatMOETransformerLayerInfer

    pre_and_post_weight_class = NeoChatMOEPreAndPostLayerWeight
    transformer_weight_class = NeoChatMOETransformerLayerWeight

    infer_state_class = NeoChatInferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_inferstate_cls(self):
        pass

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            all_config = json.load(json_file)
            self.config = all_config["llm_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return
