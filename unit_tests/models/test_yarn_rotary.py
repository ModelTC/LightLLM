import json

import pytest
import torch
from transformers.modeling_rope_utils import _compute_yarn_parameters
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from lightllm.common.rope import MRope
from lightllm.models.qwen3_5.layer_infer.transformer_layer_infer import Qwen35TransformerLayerInfer
from lightllm.models.qwen3_5.model import Qwen3_5TpPartModel


@pytest.fixture
def qwen35_model(tmp_path):
    # Qwen3.5-27B with the documented 4x YaRN extension.
    text_config = {
        "hidden_size": 5120,
        "head_dim": 256,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "num_hidden_layers": 64,
        "max_position_embeddings": 262144,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "rope_type": "yarn",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "factor": 4.0,
            "original_max_position_embeddings": 262144,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text_config, "vision_config": {}}))
    model = Qwen3_5TpPartModel.__new__(Qwen3_5TpPartModel)
    model.weight_dir_ = str(tmp_path)
    model.finetune_config = None
    model.tp_world_size_ = 1
    model._init_config()
    model.head_dim_ = model.config["head_dim"]
    model.max_seq_length = 262148
    model.data_type = torch.float32
    model.is_mtp_draft_model = False
    layers = []
    for idx, is_linear in [(0, False), (1, True)]:
        layer = Qwen35TransformerLayerInfer.__new__(Qwen35TransformerLayerInfer)
        layer.layer_num_ = idx
        layer.network_config_ = model.config
        layer.head_dim_ = model.head_dim_
        layer.is_linear_attention_layer = is_linear
        layer.rope = None
        layers.append(layer)
    model.layers_infer = layers
    return model


@pytest.mark.parametrize("type_key", ["rope_type", "type"])
@pytest.mark.parametrize("rope_type,expected", [("default", "default"), ("mrope", "default"), ("yarn", "yarn")])
def test_mrope_respects_explicit_scaling_type(qwen35_model, type_key, rope_type, expected):
    rope_scaling = qwen35_model.config["rope_scaling"]
    rope_scaling.pop("rope_type")
    rope_scaling[type_key] = rope_type

    qwen35_model._init_rope(device="cpu")
    cfg = qwen35_model.layers_infer[0].rope.config

    assert cfg.scaling_type == expected
    assert cfg.mrope_section == (11, 11, 10) and cfg.mrope_interleaved
    assert cfg.rotary_dim == 64 and cfg.max_position == qwen35_model.max_seq_length


def test_linear_attention_layers_have_no_rope(qwen35_model):
    qwen35_model._init_rope(device="cpu")
    assert qwen35_model.layers_infer[1].rope is None


def _reference_yarn_cache(model, position_ids):
    config = Qwen3_5TextConfig(
        hidden_size=model.config["hidden_size"],
        head_dim=model.head_dim_,
        num_attention_heads=model.config["num_attention_heads"],
        max_position_embeddings=model.config["max_position_embeddings"],
        rope_parameters=model.config["rope_parameters"].copy(),
        partial_rotary_factor=model.config["partial_rotary_factor"],
    )
    # HF computes the frequencies on the CPU when the rotary embedding is created; so do the RoPE tables.
    inv_freq, attention_factor = _compute_yarn_parameters(config, "cpu")
    freqs = position_ids.cpu().float().unsqueeze(-1) * inv_freq
    cos, sin = freqs.cos() * attention_factor, freqs.sin() * attention_factor
    return cos.to(position_ids.device, model.data_type), sin.to(position_ids.device, model.data_type)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for rotary caches")
@pytest.mark.parametrize("data_type", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("partial_rotary_factor", [0.25, 1.0])
@pytest.mark.parametrize("factor", [1.0, 4.0])
def test_yarn_cache_matches_transformers(qwen35_model, data_type, partial_rotary_factor, factor):
    model = qwen35_model
    model.data_type = data_type
    model.config["partial_rotary_factor"] = partial_rotary_factor
    model.config["rope_scaling"]["partial_rotary_factor"] = partial_rotary_factor
    model.config["rope_scaling"]["factor"] = factor

    model._init_rope()
    rope = model.layers_infer[0].rope

    assert isinstance(rope, MRope)
    half_rotary_dim = int(model.head_dim_ * partial_rotary_factor) // 2
    assert rope.cos_cached.shape == (model.max_seq_length, half_rotary_dim)
    assert rope.sin_cached.shape == rope.cos_cached.shape
    # Include both sides of the original context boundary.
    positions = torch.tensor([0, 1, 127, 8191, 262143, 262144, 262147], device="cuda")
    expected_cos, expected_sin = _reference_yarn_cache(model, positions)
    torch.testing.assert_close(rope.cos_cached[positions], expected_cos, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(rope.sin_cached[positions], expected_sin, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the MRoPE kernel")
@pytest.mark.parametrize("data_type", [torch.float32, torch.bfloat16])
def test_qwen35_yarn_interleaved_mrope_matches_reference(qwen35_model, data_type):
    model = qwen35_model
    model.data_type = data_type
    model._init_rope()
    rope = model.layers_infer[0].rope
    position_ids = torch.tensor(
        [[0, 1, 127, 8191, 262143, 262147], [0, 7, 83, 8189, 262144, 262145], [0, 5, 61, 8190, 262145, 262146]],
        device="cuda",
    )
    cos, sin = _reference_yarn_cache(model, position_ids)
    half_rotary_dim = cos.shape[-1]
    rotary_dim = 2 * half_rotary_dim
    channels = torch.arange(half_rotary_dim, device="cuda")
    # [11, 11, 10] assigns the 32 frequencies to repeating T/H/W axes.
    cos = cos[channels % 3, :, channels].T.unsqueeze(1).float()
    sin = sin[channels % 3, :, channels].T.unsqueeze(1).float()
    cos = torch.cat((cos, cos), dim=-1)
    sin = torch.cat((sin, sin), dim=-1)

    def rotate_reference(x):
        result = x.clone()
        rotary = x[..., :rotary_dim].float()
        rotated_half = torch.cat((-rotary[..., half_rotary_dim:], rotary[..., :half_rotary_dim]), dim=-1)
        result[..., :rotary_dim] = (rotary * cos + rotated_half * sin).to(data_type)
        return result

    torch.manual_seed(0)
    q = torch.randn((position_ids.shape[1], 24, 256), dtype=data_type, device="cuda")
    k = torch.randn((position_ids.shape[1], 4, 256), dtype=data_type, device="cuda")
    expected_q, expected_k = rotate_reference(q), rotate_reference(k)

    rope(position_ids, q, k)

    tolerance = 1e-5 if data_type == torch.float32 else 2e-2
    torch.testing.assert_close(q, expected_q, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(k, expected_k, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(q[..., rotary_dim:], expected_q[..., rotary_dim:], rtol=0, atol=0)
    torch.testing.assert_close(k[..., rotary_dim:], expected_k[..., rotary_dim:], rtol=0, atol=0)
