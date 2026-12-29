"""MiniCPM-o 5.5 media towers. Each worker loads only its own checkpoint tensors."""

from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

from lightllm.server.embed_cache.utils import get_shm_name_data, read_shm
from lightllm.server.multimodal_params import AudioItem, ImageItem
from lightllm.models.minicpmo.layout import ImageLayout


def load_tower(module: nn.Module, weight_dir: str) -> None:
    root = Path(weight_dir)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    by_file = {}
    for name in module.state_dict():
        by_file.setdefault(index[name], []).append(name)
    state = {}
    for filename, keys in by_file.items():
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            for key in keys:
                state[key] = shard.get_tensor(key)
    module.load_state_dict(state_dict=state, strict=True)
    module.eval()


class MiniCPMOVision(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        from transformers.models.minicpmv4_7.configuration_minicpmv4_7 import MiniCPMV4_7Config
        from transformers.models.minicpmv4_7.modeling_minicpmv4_7 import MiniCPMV4_7Merger, MiniCPMV4_7VisionModel

        cfg = MiniCPMV4_7Config(
            vision_config=config["vision_config"].copy(),
            text_config={"hidden_size": config["hidden_size"], "model_type": "qwen3_5_text"},
            merge_kernel_size=(2, 2),
            merger_times=1,
        )
        cfg.vision_config._attn_implementation = "sdpa"
        self.vpm = MiniCPMV4_7VisionModel(config=cfg.vision_config)
        self.resampler = MiniCPMV4_7Merger(config=cfg)
        self.patch = cfg.vision_config.patch_size
        self.slice_config = config["slice_config"]

    def load_model(self, weight_dir: str) -> None:
        load_tower(module=self, weight_dir=weight_dir)

    @torch.inference_mode()
    def encode(self, images: list[ImageItem]) -> tuple[torch.Tensor, list, list]:
        embeddings, bounds = [], []
        offset = 0
        for item in images:
            payload = read_shm(name=get_shm_name_data(uid=item.uuid))
            with Image.open(BytesIO(payload)) as image:
                emb = self.forward(image=image)
            if item.token_num is not None and len(emb) != item.token_num:
                raise ValueError("MiniCPM-o image embedding length does not match its token allocation")
            embeddings.append(emb)
            bounds.append([offset, offset + len(emb)])
            offset += len(emb)
        return torch.cat(embeddings), [item.uuid for item in images], bounds

    def forward(self, image: Image.Image) -> torch.Tensor:
        layout = ImageLayout.from_image(width=image.width, height=image.height, config=self.slice_config)
        image = image.convert("RGB")
        h, w = layout.thumbnail
        factor = self.patch * 4
        thumb = image.resize((w * factor, h * factor), resample=Image.Resampling.BICUBIC)
        thumbnail = self._encode_view(resized=thumb)
        rows, cols = layout.grid
        if not rows:
            return thumbnail
        sh, sw = layout.tile
        height, width = sh * factor, sw * factor
        full = image.resize((cols * width, rows * height), resample=Image.Resampling.BICUBIC)
        parts = [thumbnail]
        for y in range(0, full.height, height):
            for x in range(0, full.width, width):
                view = full.crop((x, y, x + width, y + height))
                embedding = self._encode_view(resized=view)
                parts.append(embedding)
        return torch.cat(parts)

    def _encode_view(self, resized: Image.Image) -> torch.Tensor:
        p = self.patch
        pixels = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255
        patches = F.unfold(input=pixels * 2 - 1, kernel_size=p, stride=p)
        packed = patches.reshape(3, p, p, -1).transpose(2, 3).reshape(1, 3, p, -1)
        packed = packed.to(next(self.vpm.parameters()))
        sizes = torch.tensor([[resized.height // p, resized.width // p]], dtype=torch.int32, device=packed.device)
        features = self.vpm(pixel_values=packed, target_sizes=sizes, use_vit_merger=True)
        outputs = self.resampler(hidden_states=features.last_hidden_state, target_sizes=sizes // 2)
        return outputs[0]


class MiniCPMOAudio(nn.Module):
    def load_model(self, weight_dir: str, config: dict) -> None:
        from transformers import WhisperConfig, WhisperFeatureExtractor
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        cfg = WhisperConfig.from_dict(config["audio_config"])
        cfg._attn_implementation = "sdpa"
        self.apm = WhisperEncoder(config=cfg)
        self.processor = WhisperFeatureExtractor(feature_size=cfg.num_mel_bins)
        width = config["hidden_size"]
        self.audio_projection_layer = nn.ModuleDict(
            {"linear1": nn.Linear(cfg.d_model, width), "linear2": nn.Linear(width, width)}
        )
        self.pool_step = config["audio_pool_step"]
        self.bfloat16()
        load_tower(module=self, weight_dir=weight_dir)

    @torch.inference_mode()
    def check_long_audio_infer(self) -> None:
        self.forward(waveform=np.zeros(30 * 16000, dtype=np.float32))

    @torch.inference_mode()
    def encode(self, audios: list[AudioItem]) -> tuple[list[torch.Tensor], list[AudioItem]]:
        outputs = []
        for audio in audios:
            waveform = audio.load_audio_from_shm_payload()
            features = self.forward(waveform=waveform)
            if len(features) != audio.token_num:
                raise ValueError("MiniCPM-o audio embedding length does not match its token allocation")
            outputs.append(features)
        return outputs, audios

    def forward(self, waveform: np.ndarray) -> torch.Tensor:
        features = self.processor(waveform, sampling_rate=16000, padding="max_length", return_tensors="pt")
        frames = (len(waveform) + self.processor.hop_length - 1) // self.processor.hop_length
        mel = features.input_features[..., :frames].to(self.apm.conv1.weight)
        # The standard Whisper forward requires a full 30-second input. MiniCPM-o uses only live frames.
        conv = self.apm.conv1(mel)
        conv = self.apm.conv2(F.gelu(conv))
        hidden = F.gelu(conv).transpose(1, 2)
        hidden = hidden + self.apm.embed_positions.weight[: hidden.shape[1]]
        for layer in self.apm.layers:
            hidden = layer(hidden_states=hidden, attention_mask=None)
        hidden = self.apm.layer_norm(hidden)
        hidden = self.audio_projection_layer["linear1"](hidden)
        hidden = self.audio_projection_layer["linear2"](F.relu(hidden))
        pooled = F.avg_pool1d(hidden.transpose(1, 2), kernel_size=self.pool_step)
        return pooled[0].T.contiguous()
