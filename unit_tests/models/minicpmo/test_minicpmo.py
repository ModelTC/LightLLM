from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightllm.models.minicpmo.model import MiniCPMOTpPartModel
from lightllm.models.minicpmo.positions import MiniCPMOInferState
from lightllm.models.minicpmo.tokenizer import MiniCPMOTokenizer
from lightllm.models.registry import ModelRegistry
from lightllm.utils.error_utils import InvalidRequestError


def test_model_normalizes_root_moe_config_without_mutating_checkpoint():
    config = {
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "version": "5.5",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
    }
    model = ModelRegistry.get_model_class(model_cfg=config)
    assert model is MiniCPMOTpPartModel
    effective = model.normalize_model_config(model_config=config)
    assert effective["full_attention_interval"] == 4
    assert effective["norm_topk_prob"] is True
    assert "full_attention_interval" not in config
    config["layer_types"][5] = "full_attention"
    with pytest.raises(ValueError, match="periodic"):
        model.normalize_model_config(model_config=config)
    with pytest.raises(ValueError, match="5.5"):
        model.normalize_model_config(model_config=dict(config, version="4.5"))


@pytest.mark.parametrize("prefix", [0, 3, 6, 9, 10])
def test_packed_canvas_preserves_absolute_positions_across_prefix_hits(prefix: int):
    state = MiniCPMOInferState()
    state.position_ids = torch.cat([torch.arange(prefix, 12), torch.arange(3)])
    state.b_q_start_loc = torch.tensor([0, 12 - prefix])
    state.b_q_seq_len = torch.tensor([12 - prefix, 3])
    # Two text tokens, opening tag, 2x3 image, closing tag, two text tokens.
    params = [{"images": [{"start_idx": 3, "token_num": 6, "grid_thwd": (1, 2, 3, -4, 0, 0, 0, 0)}]}, {"images": []}]
    actual = state.get_mrope_position(multimodal_params=params)
    expected = torch.tensor(
        [
            [0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 6, 7, 0, 1, 2],
            [0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 6, 7, 0, 1, 2],
            [0, 1, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 0, 1, 2],
        ]
    )
    assert torch.equal(actual, expected[:, prefix:])


class _MediaTags:
    def convert_tokens_to_ids(self, token: str) -> int:
        return {
            "<slice>": 12,
            "</slice>": 13,
            "<image>": 10,
            "</image>": 11,
            "<|audio_start|>": 20,
            "<|audio_end|>": 21,
        }[token]

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        if text == "\n":
            return [19]
        assert text == "<image_id>0</image_id>"
        return [4, 5, 6]


@pytest.fixture
def tokenizer():
    return MiniCPMOTokenizer(
        tokenizer=_MediaTags(),
        config={
            "slice_config": {"patch_size": 14, "scale_resolution": 448, "max_slice_nums": 9},
            "audio_pool_step": 5,
            "downsample_mode": "16x",
            "mrope_mode": "canvas",
        },
    )


def test_mixed_media_cache_offsets_and_validation(tokenizer):
    image = SimpleNamespace(image_w=448, image_h=448, token_id=300000)
    audio = SimpleNamespace(audio_length=16000, token_id=300100)
    image.token_num = tokenizer.get_image_token_length(img=image)
    audio.token_num = tokenizer.get_audio_token_length(audio=audio)
    assert image.token_num == 64 and image.grid_thwd == (1, 8, 8, -57, 0, 0, 0, 0)
    assert audio.token_num == 10
    media = SimpleNamespace(images=[image], audios=[audio])
    ids = np.array([1, 20, 21, 2, 10, 11, 3])
    expanded = tokenizer.expand_multimodal_token_ids(prompt_ids=ids, multimodal_params=media)
    assert audio.start_idx == 2 and image.start_idx == 18
    assert expanded.tolist() == [1, 20, *range(300100, 300110), 21, 2, 4, 5, 6, 10, *range(300000, 300064), 11, 3]
    with pytest.raises(InvalidRequestError, match="marker"):
        tokenizer.expand_multimodal_token_ids(prompt_ids=ids[:4], multimodal_params=media)
    with pytest.raises(InvalidRequestError, match="30 seconds"):
        tokenizer.get_audio_token_length(audio=SimpleNamespace(audio_length=480001))


def test_sliced_canvas_across_row_break_and_cached_prefix(tokenizer):
    image = SimpleNamespace(image_w=800, image_h=600, token_id=300000)
    image.token_num = tokenizer.get_image_token_length(img=image)
    assert image.token_num == 315 and image.grid_thwd == (1, 7, 9, -307, 2, 2, 7, 9)
    ids = tokenizer.expand_multimodal_token_ids(
        prompt_ids=np.array([10, 11, 8]), multimodal_params=SimpleNamespace(images=[image], audios=[])
    )
    # Three image ID tokens, a thumbnail, four bordered tiles, a row separator and a trailing text token.
    assert len(ids) == 330 and image.start_idx == 4
    assert ids[196:201].tolist() == [300188, 13, 19, 12, 300189]
    assert np.array_equal(ids[ids >= 300000], np.arange(300000, 300315))
    state = MiniCPMOInferState()
    state.position_ids = torch.arange(198, len(ids))
    state.b_q_start_loc = torch.tensor([0])
    state.b_q_seq_len = torch.tensor([len(ids) - 198])
    positions = state.get_mrope_position(multimodal_params=[{"images": [vars(image)]}])
    assert positions[:, 0].tolist() == [3, 9, 21]
    assert positions[:, 1].tolist() == [3, 10, 3]
    assert positions[:, -1].tolist() == [22, 22, 22]
