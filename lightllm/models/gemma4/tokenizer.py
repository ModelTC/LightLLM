import math

import numpy as np

from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.multimodal_params import AudioItem, ImageItem, MultimodalParams
from lightllm.utils.error_utils import InvalidRequestError


class Gemma4Tokenizer(BaseMultiModalTokenizer):
    def __init__(self, tokenizer, model_cfg, image_processor=None):
        super().__init__(tokenizer)
        self.image_token_index = model_cfg.get("image_token_id", 258880)
        self.boi_token_index = model_cfg.get("boi_token_id", 255999)
        self.eoi_token_index = model_cfg.get("eoi_token_id", 258882)
        self.image_processor = image_processor
        self.image_length = model_cfg.get("vision_soft_tokens_per_image", 280)
        self.patch_size = getattr(self.image_processor, "patch_size", 16)
        self.pooling_kernel_size = getattr(self.image_processor, "pooling_kernel_size", 3)
        self.max_soft_tokens = getattr(self.image_processor, "max_soft_tokens", self.image_length)
        # HF Gemma-4 tokenizer does not prepend BOS even with add_special_tokens=True.
        self.bos_token_id = tokenizer.bos_token_id

    def init_imageitem_extral_params(
        self, img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        return

    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        raise NotImplementedError

    def get_image_token_length(self, img: ImageItem):
        if self.image_processor is None or img.image_w <= 0 or img.image_h <= 0:
            return self.image_length

        patch, kernel = self.patch_size, self.pooling_kernel_size
        unit = patch * kernel
        num_patches_orig = (img.image_h / patch) * (img.image_w / patch)
        scale = math.sqrt(self.max_soft_tokens * kernel ** 2 / num_patches_orig)
        target_h = max(unit, int(math.floor(img.image_h * scale / unit)) * unit)
        target_w = max(unit, int(math.floor(img.image_w * scale / unit)) * unit)
        num_patches = (target_h // patch) * (target_w // patch)
        return min(num_patches // kernel ** 2, self.max_soft_tokens)

    def get_audio_token_length(self, audio: AudioItem):
        raise NotImplementedError

    def encode(self, prompt: str, add_special_tokens=False, **kwargs) -> np.ndarray:
        if not isinstance(prompt, str):
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")
        origin_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        if (
            add_special_tokens
            and self.bos_token_id is not None
            and (len(origin_ids) == 0 or origin_ids[0] != self.bos_token_id)
        ):
            origin_ids = [self.bos_token_id] + origin_ids
        return np.ascontiguousarray(origin_ids, dtype=np.int64)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams = None
    ) -> np.ndarray:
        """校验并将已编码文本中的连续 ``image_token_index`` 占位段展开为 ``[boi, virtual..., eoi]``。

        多模态 token 格式：
        - 每张图像对应一段连续的 ``image_token_index``（前侧可能已带 ``boi_token_index``，后侧可能已带 ``eoi_token_index``）；
        - 展开时若占位段前无 ``boi_token_index`` 则自动补齐，随后填入连续虚拟 ID 并以 ``eoi_token_index`` 结尾
          （若原文后侧已紧跟 ``eoi_token_index`` 则消费去重）。
        """
        assert isinstance(prompt_ids, np.ndarray)
        if multimodal_params is None:
            return prompt_ids
        images = getattr(multimodal_params, "images", ())

        # 阶段 1：定位全部连续的 image_token_index 占位段，核对图像数量一致
        placeholder_runs = self._find_placeholder_runs(token_ids=prompt_ids)
        if len(images) != len(placeholder_runs):
            raise InvalidRequestError(f"invalid image tag num: {len(images)} images vs {len(placeholder_runs)} tags")
        if not placeholder_runs:
            return prompt_ids

        # 阶段 2：规划每张图的替换区间、是否补写 boi_token_index 以及 image.start_idx
        expand_plans = []
        read_pos = 0
        write_pos = 0
        for image, (run_start, run_end) in zip(images, placeholder_runs):
            write_pos += run_start - read_pos
            needs_boi = not (run_start > read_pos and prompt_ids[run_start - 1] == self.boi_token_index)
            if needs_boi:
                write_pos += 1
            image.start_idx = write_pos
            write_pos += image.token_num + 1  # +1 为结尾的 eoi_token_index
            next_read_pos = (
                run_end + 1 if run_end < prompt_ids.size and prompt_ids[run_end] == self.eoi_token_index else run_end
            )
            expand_plans.append((run_start, next_read_pos, needs_boi, image.token_id, image.token_num))
            read_pos = next_read_pos

        # 阶段 3：一次性预分配目标数组，依次拷贝前置文本、写入 [boi?] + 虚拟 ID + eoi、拷贝末尾文本
        total_len = write_pos + (prompt_ids.size - read_pos)
        expanded_ids = np.empty(total_len, dtype=np.int64)
        read_pos = 0
        write_pos = 0
        for run_start, next_read_pos, needs_boi, virtual_start_id, virtual_len in expand_plans:
            text_len = run_start - read_pos
            if text_len > 0:
                expanded_ids[write_pos : write_pos + text_len] = prompt_ids[read_pos:run_start]
                write_pos += text_len
            if needs_boi:
                expanded_ids[write_pos] = self.boi_token_index
                write_pos += 1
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

    def _find_placeholder_runs(self, token_ids: np.ndarray):
        """查找所有连续的 ``image_token_index`` 占位段，返回半开区间 ``(run_start, run_end)`` 列表。

        原理：在布尔掩码首尾各补一个 ``False`` 后做一阶差分，``+1`` 对应每段起点，``-1`` 对应每段终点。

        样例（假设 ``image_token_index=12``）：
        - 输入 ``token_ids``：``[1, 12, 12, 2, 12]``
        - ``is_placeholder``：``[False, True, True, False, True]``
        - ``padded``：``[False, False, True, True, False, True, False]``
        - ``diff``：``[0, +1, 0, -1, +1, -1]``（``+1`` 在下标 ``1, 4``；``-1`` 在下标 ``3, 5``）
        - 输出：``[(1, 3), (4, 5)]``
        """
        is_placeholder = token_ids == self.image_token_index
        if not np.any(is_placeholder):
            return []
        padded = np.concatenate(([False], is_placeholder, [False]))
        diff = np.diff(padded.astype(np.int8))
        return list(zip(np.flatnonzero(diff == 1).tolist(), np.flatnonzero(diff == -1).tolist()))
