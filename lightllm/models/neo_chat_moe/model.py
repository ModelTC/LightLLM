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
        if not kwargs.get("already_tokenized", False):
            prompt = prompt.replace(IMG_TOKEN, image_tokens, image_count)
        origin_ids = encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, add_special_tokens=add_special_tokens)
        return self.expand_multimodal_token_ids(prompt_ids=origin_ids, multimodal_params=multimodal_params)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """在已编码的一维 ``np.int64`` ``np.ndarray`` 中将 ``<img></img>`` 占位替换为图像虚拟 token ID。"""
        assert isinstance(prompt_ids, np.ndarray)
        origin_ids = prompt_ids
        if multimodal_params is None:
            return origin_ids

        # <img></img> --> <img>id,id+1...id+num</img>
        starts = np.flatnonzero(origin_ids == self.image_start_id)
        replacements = []
        image_id = 0
        offset = 0
        dst = 0
        for start in starts.tolist():
            if start < offset:
                continue
            if start + 1 >= origin_ids.size:
                break
            if origin_ids[start + 1] != self.image_end_id:
                raise ValueError("image token error")
            dst += start + 1 - offset
            image = multimodal_params.images[image_id]
            image.start_idx = dst
            replacements.append((start + 1, start + 1, image.token_id, image.token_num))
            dst += image.token_num
            image_id += 1
            offset = start + 1
        if not replacements:
            return origin_ids.copy()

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
