import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from transformers import MistralCommonBackend, PixtralVisionConfig, PixtralVisionModel
from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.embed_cache.utils import get_shm_name_data, read_shm
from lightllm.server.multimodal_params import AudioItem, ImageItem, MultimodalParams
from lightllm.utils.error_utils import InvalidRequestError


class NanoTokenizer(BaseMultiModalTokenizer):
    def __init__(self, model_path: str):
        super().__init__(tokenizer=MistralCommonBackend(tokenizer_path=Path(model_path) / "tekken.json"))
        self.encoder = self.tokenizer.tokenizer.instruct_tokenizer.image_encoder

    def encode(self, prompt: str, add_special_tokens: bool = False, **kwargs) -> np.ndarray:
        ids = self.tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        return np.ascontiguousarray(ids, dtype=np.int64)

    def chat_ids(self, messages: list[dict], tools: list | None, reasoning_effort: str | None) -> list[int]:
        # HTTP 服务已经单独接收图像。模板只需要一个占位网格，不再读取用户提供的 URL。
        conversation = []
        for msg in messages:
            if isinstance(msg.get("content"), list):
                content = []
                for part in msg["content"]:
                    if part["type"] in ("image_url", "image"):
                        buffer = BytesIO()
                        Image.new("RGB", (1, 1)).save(buffer, format="PNG")
                        part = {
                            "type": "image",
                            "base64": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
                        }
                    content.append(part)
                msg = dict(msg, content=content)
            conversation.append(msg)
        return self.tokenizer.apply_chat_template(
            conversation=conversation,
            tools=tools,
            reasoning_effort=reasoning_effort,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
        )

    def get_image_token_length(self, img: ImageItem) -> int:
        width, height = self._grid(img=img)
        return width * height

    def init_imageitem_extral_params(
        self, img: ImageItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        return

    def init_audioitem_extral_params(
        self, audio: AudioItem, multi_params: MultimodalParams, sampling_params: SamplingParams
    ):
        raise InvalidRequestError("NemoChonk does not accept audio")

    def get_audio_token_length(self, audio: AudioItem):
        raise InvalidRequestError("NemoChonk does not accept audio")

    def expand_multimodal_token_ids(
        self, prompt_ids: np.ndarray, multimodal_params: MultimodalParams | None = None
    ) -> np.ndarray:
        images = multimodal_params.images if multimodal_params else []
        special = self.encoder.special_ids
        starts = np.flatnonzero(prompt_ids == special.img)
        if len(starts) != len(images):
            raise InvalidRequestError("Unexpected Mistral image markers")
        if not images:
            return prompt_ids
        parts = []
        pos = offset = 0
        for img, start in zip(images, starts):
            if start + 1 >= len(prompt_ids) or prompt_ids[start + 1] != special.img_end:
                raise InvalidRequestError("Missing Mistral image end token")
            width, height = self._grid(img=img)
            grid = np.empty((height, width + 1), dtype=np.int64)
            grid[:, :width] = np.arange(img.token_id, img.token_id + img.token_num).reshape(height, width)
            grid[:, width] = special.img_break
            grid[-1, width] = special.img_end
            parts.extend((prompt_ids[pos:start], grid.ravel()))
            img.start_idx = int(offset + start - pos)
            offset = img.start_idx + grid.size
            pos = start + 2
        return np.concatenate([*parts, prompt_ids[pos:]])

    def _grid(self, img: ImageItem) -> tuple[int, int]:
        cfg = self.encoder.image_config
        size = cfg.image_patch_size * cfg.spatial_merge_size
        scale = max(img.image_w, img.image_h) / cfg.max_image_size
        w, h = img.image_w, img.image_h
        if scale > 1:
            w, h = max(round(w / scale), 1), max(round(h / scale), 1)
        return (w + size - 1) // size, (h + size - 1) // size


class NanoVision(torch.nn.Module):
    def load_model(self, weight_dir: str):
        root = Path(weight_dir)
        self.encoder = MistralTokenizer.from_file(root / "tekken.json").instruct_tokenizer.image_encoder
        params = json.loads((root / "params.json").read_text())
        cfg = params["vision_encoder"]
        dim = params["dim"]
        self.patch_size = cfg["patch_size"]
        self.merge = cfg["spatial_merge_size"]
        config = PixtralVisionConfig(**cfg)
        self.vision_encoder = PixtralVisionModel(config=config)
        self.pre_mm_projector_norm = torch.nn.RMSNorm(cfg["hidden_size"], eps=1e-5)
        self.merger = torch.nn.Linear(cfg["hidden_size"] * self.merge**2, cfg["hidden_size"], bias=False)
        self.adapter_in = torch.nn.Linear(cfg["hidden_size"], dim, bias=False)
        self.adapter_out = torch.nn.Linear(dim, dim, bias=False)
        mapping = {
            "wq": "q_proj",
            "wk": "k_proj",
            "wv": "v_proj",
            "wo": "o_proj",
            "w1": "gate_proj",
            "w2": "down_proj",
            "w3": "up_proj",
            "patch_merger.merging_layer": "merger",
            "vision_language_adapter.w_in": "adapter_in",
            "vision_language_adapter.w_out": "adapter_out",
        }
        index = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
        keys = [k for k in index if k.startswith(("vision_", "patch_merger.", "pre_mm_projector_norm."))]
        state = {}
        for shard in {index[k] for k in keys}:
            with safe_open(str(root / shard), framework="pt") as f:
                for key in keys:
                    if index[key] != shard:
                        continue
                    value = f.get_tensor(key)
                    if key.endswith((".wq.weight", ".wk.weight")):
                        value = (
                            value.view(cfg["num_attention_heads"], -1, 2, value.size(1))
                            .transpose(1, 2)
                            .reshape_as(value)
                        )
                    for old, new in mapping.items():
                        key = key.replace(old + ".weight", new + ".weight")
                    state[key] = value
        self.load_state_dict(state_dict=state, strict=True)
        self.eval().bfloat16()

    @torch.inference_mode()
    def encode(self, images: list[ImageItem]):
        if not images:
            return None
        outputs = []
        spans = []
        cursor = 0
        for img in images:
            with Image.open(BytesIO(read_shm(get_shm_name_data(img.uuid)))) as pil:
                data = self.encoder(ImageChunk(image=pil.convert("RGB")))
            pixels = torch.as_tensor(data.image, device="cuda", dtype=torch.bfloat16)[None]
            h, w = pixels.shape[-2:]
            sizes = torch.tensor([[h, w]], device=pixels.device)
            hidden = self.vision_encoder(pixel_values=pixels, image_sizes=sizes).last_hidden_state
            hidden = self.pre_mm_projector_norm(hidden)
            patches = (
                hidden.view(
                    h // self.patch_size // self.merge, self.merge, w // self.patch_size // self.merge, self.merge, -1
                )
                .permute(0, 2, 4, 1, 3)
                .reshape(-1, self.merger.in_features)
            )
            hidden = self.merger(patches)
            hidden = self.adapter_in(hidden)
            hidden = self.adapter_out(F.gelu(hidden, approximate="tanh"))
            if len(hidden) != img.token_num:
                raise ValueError("Mismatched Mistral image grid")
            outputs.append(hidden)
            spans.append([cursor, cursor + len(hidden)])
            cursor += len(hidden)
        return torch.cat(outputs), [img.uuid for img in images], spans
