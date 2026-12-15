import math
from typing import Optional

import pytest
import torch

from lightllm.common.rope import RopeConfig, get_rope


def _tables(config, head_dim=128, max_position=4096):
    rope_config = RopeConfig.from_hf_config(config, head_dim=head_dim, max_position=max_position)
    return rope_config.build_cos_sin()


def _inv_freq_and_attention_factor(cos, sin):
    return torch.atan2(sin[1].double(), cos[1].double()), cos[0].double()


PHI3_SHORT = [1.0 + 0.05 * i for i in range(48)]
PHI3_LONG = [1.5 + 0.5 * i for i in range(48)]


@pytest.mark.parametrize(
    "config, head_dim, rotary_dim",
    [
        ({"rope_theta": 10000.0}, 128, 128),
        ({"rope_theta": 10000.0, "partial_rotary_factor": 0.25}, 128, 32),
        (
            {
                "rope_theta": 10000.0,
                "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 1024},
            },
            64,
            64,
        ),
        (
            {"rope_parameters": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25}},
            512,
            512,
        ),
    ],
)
def test_tables_are_float32_with_one_row_per_position(config, head_dim, rotary_dim):
    rope_config = RopeConfig.from_hf_config(config, head_dim=head_dim, max_position=100)
    rope = get_rope(rope_config, dtype=torch.bfloat16, device="cpu")
    cos, sin = rope_config.build_cos_sin()
    assert cos.shape == sin.shape == (100, rotary_dim // 2)
    assert cos.dtype == sin.dtype == torch.float32
    assert rope.cos_cached.dtype == rope.sin_cached.dtype == torch.bfloat16
    assert cos.device.type == "cpu"


def test_position_zero_is_identity_rotation():
    cos, sin = _tables({"rope_theta": 10000.0})
    assert torch.equal(cos[0], torch.ones_like(cos[0]))
    assert torch.equal(sin[0], torch.zeros_like(sin[0]))


def test_default_rope_matches_closed_form():
    cos, sin = _tables({"rope_theta": 10000.0}, head_dim=64, max_position=512)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    angles = torch.arange(512, dtype=torch.float64)[:, None] * inv_freq
    torch.testing.assert_close(cos.double(), torch.cos(angles), atol=1e-4, rtol=0)
    torch.testing.assert_close(sin.double(), torch.sin(angles), atol=1e-4, rtol=0)


@pytest.mark.parametrize("partial, rope_angles", [(0.0, 0), (0.25, 64), (1.0, 256)])
def test_proportional_rope_rotates_only_selected_channels(partial, rope_angles):
    config = {"rope_parameters": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": partial}}
    cos, sin = _tables(config, head_dim=512, max_position=64)
    expected_cos, expected_sin = _tables({"rope_theta": 1e6}, head_dim=512, max_position=64)
    assert torch.equal(cos[:, :rope_angles], expected_cos[:, :rope_angles])
    assert torch.equal(sin[:, :rope_angles], expected_sin[:, :rope_angles])
    assert torch.all(cos[:, rope_angles:] == 1)
    assert torch.all(sin[:, rope_angles:] == 0)


@pytest.mark.parametrize(
    "max_position_embeddings, expected_alphas",
    [(1024, (1,)), (2048, (1,)), (2049, (1, 3)), (8192, (1, 3, 7))],
)
def test_ntk_alpha_set_stacks_one_block_per_alpha(max_position_embeddings, expected_alphas):
    config = {
        "rotary_emb_base": 10000.0,
        "use_dynamic_ntk": True,
        "use_logn_attn": True,
        "seq_length": 2048,
        "max_position_embeddings": max_position_embeddings,
    }
    cos, sin = _tables(config, head_dim=128, max_position=300)
    assert cos.shape == sin.shape == (len(expected_alphas) * 300, 64)
    for i, alpha in enumerate(expected_alphas):
        base = 10000.0 * alpha ** (128 / 126)
        block_cos, block_sin = _tables({"rope_theta": base}, head_dim=128, max_position=300)
        assert torch.equal(cos[i * 300 : (i + 1) * 300], block_cos)
        assert torch.equal(sin[i * 300 : (i + 1) * 300], block_sin)


def test_dynamic_ntk_keeps_training_context_unscaled():
    config = {
        "rope_theta": 10000.0,
        "rope_scaling": {"type": "dynamic", "factor": 4.0},
        "max_position_embeddings": 256,
    }
    dynamic_cos, _ = _tables(config, head_dim=64, max_position=512)
    plain_cos, _ = _tables({"rope_theta": 10000.0}, head_dim=64, max_position=512)
    assert torch.equal(dynamic_cos[:256], plain_cos[:256])
    assert not torch.allclose(dynamic_cos[300], plain_cos[300])


def test_longrope_stacks_short_and_long_blocks():
    config = {
        "rope_theta": 10000.0,
        "max_position_embeddings": 4096,
        "original_max_position_embeddings": 128,
        "rope_scaling": {"type": "longrope", "short_factor": PHI3_SHORT, "long_factor": PHI3_LONG},
    }
    cos, sin = _tables(config, head_dim=96, max_position=256)
    assert cos.shape == (128 + 256, 48) and sin.shape == (128 + 256, 48)
    scale = 4096 / 128
    attention_factor = math.sqrt(1 + math.log(scale) / math.log(128))
    exponents = torch.arange(0, 96, 2, dtype=torch.float64) / 96
    for row, p, factors in [
        (0, 0, PHI3_SHORT),
        (127, 127, PHI3_SHORT),
        (128 + 0, 0, PHI3_LONG),
        (128 + 127, 127, PHI3_LONG),
        (128 + 128, 128, PHI3_LONG),
        (128 + 255, 255, PHI3_LONG),
    ]:
        inv_freq = 1.0 / (torch.tensor(factors, dtype=torch.float64) * 10000.0 ** exponents)
        torch.testing.assert_close(cos[row].double(), torch.cos(p * inv_freq) * attention_factor, atol=1e-4, rtol=0)
        torch.testing.assert_close(sin[row].double(), torch.sin(p * inv_freq) * attention_factor, atol=1e-4, rtol=0)


def _hf_inv_freq(config: dict, head_dim: int, seq_len: Optional[int] = None):
    transformers = pytest.importorskip("transformers")
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    params = dict(config.get("rope_parameters") or config.get("rope_scaling"))
    params.setdefault("rope_type", params.pop("type", None))
    if "rope_theta" not in params:
        params["rope_theta"] = config["rope_theta"]
    hf_config = transformers.PretrainedConfig()
    hf_config.head_dim = head_dim
    hf_config.hidden_size = head_dim * 4
    hf_config.num_attention_heads = 4
    hf_config.max_position_embeddings = config.get("max_position_embeddings", 4096)
    if "original_max_position_embeddings" in config:
        hf_config.original_max_position_embeddings = config["original_max_position_embeddings"]
    hf_config.rope_parameters = params
    inv_freq, attention_factor = ROPE_INIT_FUNCTIONS[params["rope_type"]](hf_config, device="cpu", seq_len=seq_len)
    return inv_freq.double(), float(attention_factor)


HF_CASES = {
    "linear": ({"rope_theta": 10000.0, "rope_scaling": {"rope_type": "linear", "factor": 4.0}}, 128),
    "yarn_qwen2_5": (
        {
            "rope_theta": 1000000.0,
            "max_position_embeddings": 32768,
            "rope_scaling": {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768},
        },
        128,
    ),
    "yarn_deepseek_v3": (
        {
            "rope_theta": 10000.0,
            "max_position_embeddings": 163840,
            "rope_scaling": {
                "type": "yarn",
                "factor": 40,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
            },
        },
        64,
    ),
    "yarn_mscale_only": (
        {
            "rope_theta": 10000.0,
            "max_position_embeddings": 163840,
            "rope_scaling": {"type": "yarn", "factor": 40, "original_max_position_embeddings": 4096, "mscale": 0.707},
        },
        64,
    ),
    "yarn_no_truncate": (
        {
            "rope_theta": 150000.0,
            "max_position_embeddings": 131072,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 32.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "truncate": False,
                "original_max_position_embeddings": 4096,
            },
        },
        64,
    ),
    "llama3": (
        {
            "rope_theta": 500000.0,
            "max_position_embeddings": 131072,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
        },
        128,
    ),
    "longrope_short": (
        {
            "rope_theta": 10000.0,
            "max_position_embeddings": 131072,
            "original_max_position_embeddings": 4096,
            "rope_scaling": {"type": "longrope", "short_factor": PHI3_SHORT, "long_factor": PHI3_LONG},
        },
        96,
    ),
    "longrope_explicit_factor": (
        {
            "rope_theta": 10000.0,
            "max_position_embeddings": 8192,
            "original_max_position_embeddings": 4096,
            "rope_scaling": {"type": "longrope", "factor": 8.0, "short_factor": PHI3_SHORT, "long_factor": PHI3_LONG},
        },
        96,
    ),
    "proportional": (
        {"rope_parameters": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}},
        512,
    ),
    "proportional_scaled": (
        {
            "rope_parameters": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
                "factor": 8.0,
            }
        },
        512,
    ),
}


@pytest.mark.parametrize("name", sorted(HF_CASES))
def test_inv_freq_and_attention_factor_match_hf(name):
    config, head_dim = HF_CASES[name]
    hf_inv_freq, hf_attention_factor = _hf_inv_freq(config, head_dim=head_dim)
    cos, sin = _tables(config, head_dim=head_dim, max_position=8)
    inv_freq, attention_factor = _inv_freq_and_attention_factor(cos, sin)
    torch.testing.assert_close(inv_freq, hf_inv_freq, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        attention_factor, torch.full_like(attention_factor, hf_attention_factor), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("position", [255, 256, 300, 511])
def test_dynamic_ntk_row_matches_hf_for_sequence_ending_there(position):
    config = {
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
        "rope_scaling": {"rope_type": "dynamic", "factor": 4.0},
    }
    hf_inv_freq, _ = _hf_inv_freq(config, head_dim=64, seq_len=position + 1)
    cos, sin = _tables(config, head_dim=64, max_position=512)
    torch.testing.assert_close(cos[position].double(), torch.cos(position * hf_inv_freq), atol=2e-4, rtol=0)
    torch.testing.assert_close(sin[position].double(), torch.sin(position * hf_inv_freq), atol=2e-4, rtol=0)


def test_longrope_short_and_long_blocks_match_hf():
    config, head_dim = HF_CASES["longrope_short"]
    original = config["original_max_position_embeddings"]
    max_position = 5001
    cos, sin = _tables(config, head_dim=head_dim, max_position=max_position)
    assert cos.shape == (original + max_position, head_dim // 2)
    assert sin.shape == (original + max_position, head_dim // 2)

    short_inv_freq, short_attn = _hf_inv_freq(config, head_dim=head_dim, seq_len=original)
    for pos in (0, 1, 100, original - 1):
        torch.testing.assert_close(cos[pos].double(), torch.cos(pos * short_inv_freq) * short_attn, atol=2e-3, rtol=0)
        torch.testing.assert_close(sin[pos].double(), torch.sin(pos * short_inv_freq) * short_attn, atol=2e-3, rtol=0)

    long_inv_freq, long_attn = _hf_inv_freq(config, head_dim=head_dim, seq_len=max_position)
    for pos in (0, 1, 100, original - 1, original, max_position - 1):
        row = original + pos
        torch.testing.assert_close(cos[row].double(), torch.cos(pos * long_inv_freq) * long_attn, atol=2e-3, rtol=0)
        torch.testing.assert_close(sin[row].double(), torch.sin(pos * long_inv_freq) * long_attn, atol=2e-3, rtol=0)


def test_yarn_ignores_llama3_options():
    params = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 128}
    config = {"rope_theta": 10000.0, "rope_parameters": params}
    expected = _tables(config, max_position=256)
    params.update(low_freq_factor=2.0, high_freq_factor=8.0)
    torch.testing.assert_close(_tables(config, max_position=256), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "options",
    [
        {"mscale_all_dim": 0.707},
        {"mscale": 0.0, "mscale_all_dim": 1.0},
        {"mscale": 0.707, "mscale_all_dim": 0.0},
        {"mscale": 0.707, "mscale_all_dim": 1.0},
        {"mscale": 0.707, "mscale_all_dim": 1.0, "attention_factor": 1.5},
    ],
)
def test_yarn_attention_factor_matches_hf(options):
    config = {
        "rope_theta": 10000.0,
        "max_position_embeddings": 163840,
        "rope_scaling": {
            "type": "yarn",
            "factor": 40.0,
            "original_max_position_embeddings": 4096,
            **options,
        },
    }
    _, expected = _hf_inv_freq(config, head_dim=64)
    cos, _ = _tables(config, head_dim=64, max_position=8)
    torch.testing.assert_close(cos[0], torch.full_like(cos[0], expected), atol=1e-6, rtol=0)
