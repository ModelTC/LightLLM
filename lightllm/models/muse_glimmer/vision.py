import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoImageProcessor, PreTrainedTokenizerBase

from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.embed_cache.utils import get_shm_name_data, read_shm
from lightllm.server.multimodal_params import AudioItem, ImageItem, MultimodalParams
from lightllm.utils.error_utils import InvalidRequestError
from lightllm.utils.torch_dtype_utils import get_torch_dtype


class MuseTokenizer(BaseMultiModalTokenizer):
    def __init__(self, tokenizer: PreTrainedTokenizerBase, model_path: str):
        super().__init__(tokenizer=tokenizer)
        self.processor = AutoImageProcessor.from_pretrained(model_path)
        self.patch, self.start, self.end = tokenizer.convert_tokens_to_ids(
            ["<|patch|>", "<|image_start|>", "<|image_end|>"]
        )

    def get_image_token_length(self, img: ImageItem) -> int:
        patches = self.processor.get_number_of_image_patches(img.image_h, img.image_w, {})
        return patches // self.processor.merge_size**2

    def init_imageitem_extral_params(
        self, img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        return

    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        raise InvalidRequestError("Muse Glimmer does not accept audio")

    def get_audio_token_length(self, audio: AudioItem):
        raise InvalidRequestError("Muse Glimmer does not accept audio")

    def encode(self, prompt: str, add_special_tokens: bool = False, **kwargs) -> np.ndarray:
        ids = self.tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        return np.ascontiguousarray(ids, dtype=np.int64)

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams | None = None
    ) -> np.ndarray:
        images = multimodal_params.images if multimodal_params is not None else []
        slots = np.flatnonzero(prompt_ids == self.patch)
        if len(slots) != len(images):
            raise InvalidRequestError("Provide one Muse patch marker per image")
        if not images:
            return prompt_ids
        result = np.empty(len(prompt_ids) + sum(img.token_num + 1 for img in images), dtype=np.int64)
        src = dst = 0
        for slot, img in zip(slots, images):
            stop = dst + slot - src
            result[dst:stop] = prompt_ids[src:slot]
            result[stop] = self.start
            img.start_idx = int(stop + 1)
            dst = img.start_idx + img.token_num
            result[img.start_idx : dst] = np.arange(img.token_id, img.token_id + img.token_num)
            result[dst] = self.end
            dst += 1
            src = slot + 1
        result[dst:] = prompt_ids[src:]
        return result


class MuseVision(torch.nn.Module):
    def __init__(self, data_type: str | torch.dtype):
        super().__init__()
        self.dtype = data_type if isinstance(data_type, torch.dtype) else get_torch_dtype(data_type)

    def load_model(self, weight_dir: str):
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerVisionAdapter,
            MuseGlimmerVisionModel,
            MuseGlimmerRMSNorm,
        )

        config = AutoConfig.from_pretrained(weight_dir)
        self.processor = AutoImageProcessor.from_pretrained(weight_dir)
        self.vision_tower = MuseGlimmerVisionModel(config.vision_config)
        self.vision_adapter = MuseGlimmerVisionAdapter(config=config)
        self.vision_projection = torch.nn.Linear(
            in_features=config.projector_hidden_size, out_features=config.text_config.hidden_size, bias=False
        )
        self.norm = MuseGlimmerRMSNorm(eps=config.text_config.rms_norm_eps, with_scale=False)
        files = json.loads((Path(weight_dir) / "model.safetensors.index.json").read_text())["weight_map"]
        tensors = {}
        for shard in {f for k, f in files.items() if k.startswith("model.vision_")}:
            with safe_open(str(Path(weight_dir) / shard), framework="pt") as weights:
                for key in weights.keys():
                    if key.startswith("model.vision_"):
                        tensors[key.removeprefix("model.")] = weights.get_tensor(key)
        self.load_state_dict(state_dict=tensors, strict=True)
        self.to(dtype=self.dtype).eval()

    @torch.inference_mode()
    def encode(self, images: list[ImageItem]):
        if not images:
            return None
        pil = []
        for img in images:
            data = read_shm(get_shm_name_data(img.uuid))
            with Image.open(BytesIO(data)) as source:
                pil.append(source.convert("RGB"))
        batch = self.processor(images=pil, return_tensors="pt")
        grid = batch.image_grid_thw
        spans = []
        cursor = 0
        for img, length in zip(images, (grid.prod(dim=-1) // self.processor.merge_size**2).tolist(), strict=True):
            if length != img.token_num:
                raise ValueError("Muse image token count differs from allocated cache span")
            spans.append([cursor, cursor + length])
            cursor += length
        features = self.vision_tower(
            pixel_values=batch.pixel_values.to(device="cuda", dtype=self.dtype), grid_thw=grid.cuda()
        )
        hidden = self.vision_adapter(features.last_hidden_state)
        hidden = self.vision_projection(hidden)
        hidden = self.norm(hidden)
        if hidden.shape[0] != cursor:
            raise ValueError("Muse projection returned an invalid number of rows")
        return hidden, [img.uuid for img in images], spans
