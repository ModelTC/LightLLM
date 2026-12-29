import numpy as np
from transformers import PreTrainedTokenizerFast

from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.multimodal_params import AudioItem, ImageItem, MultimodalParams
from lightllm.server.tokenizer import encode_to_numpy
from lightllm.models.minicpmo.layout import ImageLayout
from lightllm.utils.error_utils import InvalidRequestError


class MiniCPMOTokenizer(BaseMultiModalTokenizer):
    """Expand the checkpoint chat template's media markers into LightLLM cache IDs."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast, config: dict):
        super().__init__(tokenizer=tokenizer)
        self.image_start = tokenizer.convert_tokens_to_ids("<image>")
        self.image_end = tokenizer.convert_tokens_to_ids("</image>")
        self.audio_start = tokenizer.convert_tokens_to_ids("<|audio_start|>")
        self.audio_end = tokenizer.convert_tokens_to_ids("<|audio_end|>")
        self.slice_config = config["slice_config"]
        self.slice_start = tokenizer.convert_tokens_to_ids("<slice>")
        self.slice_end = tokenizer.convert_tokens_to_ids("</slice>")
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
        layout = ImageLayout.from_image(width=img.image_w, height=img.image_h, config=self.slice_config)
        # The scheduler reads index 3 for decode. Prefill also needs the two-dimensional slice layout.
        img.grid_thwd = (1, *layout.thumbnail, layout.delta, *layout.grid, *layout.tile)
        return layout.tokens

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
            item.start_idx = write + 1
            virtual = np.arange(item.token_id, item.token_id + item.token_num, dtype=np.int64)
            if image_index is None:
                block = np.concatenate(([self.audio_start], virtual, [self.audio_end]))
            else:
                block = self._image_block(virtual=virtual, grid=item.grid_thwd)
            parts.append(block)
            write += len(block)
            read = pos + 2
        parts.append(prompt_ids[read:])
        return np.concatenate(parts)

    def _image_block(self, virtual: np.ndarray, grid: tuple[int, ...]) -> np.ndarray:
        _, height, width, _, rows, cols, sh, sw = grid
        cursor = height * width
        parts = [[self.image_start], virtual[:cursor], [self.image_end]]
        for row in range(rows):
            if row:
                parts.append(self.tokenizer.encode("\n", add_special_tokens=False))
            for _ in range(cols):
                parts.extend(([self.slice_start], virtual[cursor : cursor + sh * sw], [self.slice_end]))
                cursor += sh * sw
        return np.concatenate(parts)
