import math

import numpy as np
from transformers import PreTrainedTokenizerFast

from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.multimodal_params import AudioItem, ImageItem, MultimodalParams
from lightllm.server.tokenizer import encode_to_numpy
from lightllm.utils.error_utils import InvalidRequestError


class MiniCPMOTokenizer(BaseMultiModalTokenizer):
    """Expand the checkpoint chat template's media markers into LightLLM cache IDs."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast, config: dict):
        super().__init__(tokenizer=tokenizer)
        self.image_start = tokenizer.convert_tokens_to_ids("<image>")
        self.image_end = tokenizer.convert_tokens_to_ids("</image>")
        self.audio_start = tokenizer.convert_tokens_to_ids("<|audio_start|>")
        self.audio_end = tokenizer.convert_tokens_to_ids("<|audio_end|>")
        self.patch_width = config["slice_config"]["patch_size"] * 4
        self.scale = config["slice_config"]["scale_resolution"]
        self.pool_step = config["audio_pool_step"]
        if config["downsample_mode"] != "16x" or config["mrope_mode"] != "canvas":
            raise ValueError("MiniCPM-o 5.5 requires 16x downsampling and canvas positions")

    def init_imageitem_extral_params(
        self, img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ) -> None:
        return

    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ) -> None:
        return

    def get_image_token_length(self, img: ImageItem) -> int:
        # Match the official single-view processor (max_slice_nums=1), including its rounding order.
        rows, cols = image_grid(width=img.image_w, height=img.image_h, scale=self.scale, patch_width=self.patch_width)
        length = rows * cols
        # Canvas includes the opening and closing image tags in its position span.
        img.grid_thwd = (1, rows, cols, max(rows, cols) + 1 - (length + 2))
        return length

    def get_audio_token_length(self, audio: AudioItem) -> int:
        if audio.audio_length > 30 * 16000:
            raise InvalidRequestError("MiniCPM-o accepts at most 30 seconds per audio clip")
        frames = (audio.audio_length + 159) // 160
        length = ((frames + 1) // 2) // self.pool_step
        if length == 0:
            raise InvalidRequestError("Audio clip is too short for MiniCPM-o pooling")
        return length

    def encode(self, prompt: str, add_special_tokens: bool = True) -> np.ndarray:
        prompt = prompt.replace("(<image>./</image>)", "<image>./</image>")
        prompt = prompt.replace("<image>./</image>", "<image></image>")
        prompt = prompt.replace("<audio>./</audio>", "<|audio_start|><|audio_end|>")
        return encode_to_numpy(tokenizer=self.tokenizer, prompt=prompt, add_special_tokens=add_special_tokens)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams | None = None
    ) -> np.ndarray:
        if multimodal_params is None:
            return prompt_ids
        images, audios = multimodal_params.images, multimodal_params.audios
        image_starts = np.flatnonzero((prompt_ids[:-1] == self.image_start) & (prompt_ids[1:] == self.image_end))
        audio_starts = np.flatnonzero((prompt_ids[:-1] == self.audio_start) & (prompt_ids[1:] == self.audio_end))
        if len(image_starts) != len(images) or len(audio_starts) != len(audios):
            raise InvalidRequestError("MiniCPM-o image/audio marker counts do not match the supplied media")
        if not images and not audios:
            return prompt_ids
        spans = [(int(pos), item, i) for i, (pos, item) in enumerate(zip(image_starts, images))]
        spans.extend((int(pos), item, None) for pos, item in zip(audio_starts, audios))
        parts = []
        read = write = 0
        for pos, item, image_index in sorted(spans, key=lambda span: span[0]):
            parts.append(prompt_ids[read:pos])
            write += pos - read
            if image_index is not None:
                ids = self.tokenizer.encode(f"<image_id>{image_index}</image_id>", add_special_tokens=False)
                parts.append(np.asarray(ids, dtype=np.int64))
                write += len(ids)
            parts.append(prompt_ids[pos : pos + 1])
            item.start_idx = write + 1
            parts.append(np.arange(item.token_id, item.token_id + item.token_num, dtype=np.int64))
            write = item.start_idx + item.token_num
            read = pos + 1
        parts.append(prompt_ids[read:])
        return np.concatenate(parts)


def image_grid(width: int, height: int, scale: int, patch_width: int) -> tuple[int, int]:
    ratio = width / height
    h = int(scale / math.sqrt(ratio))
    w = int(h * ratio)
    return max(1, round(h / patch_width)), max(1, round(w / patch_width))
