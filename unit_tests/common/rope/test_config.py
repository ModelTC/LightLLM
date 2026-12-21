import math

import pytest
import torch

from lightllm.common.rope import Rope, RopeConfig, get_rope
from lightllm.common.rope.scaling import (
    DefaultRopeConfig,
    LongRopeConfig,
    NTKAlphaRopeConfig,
    ProportionalRopeConfig,
    YarnRopeConfig,
)


def _cfg(config, head_dim=128, layer_type=None):
    return RopeConfig.from_hf_config(config, head_dim=head_dim, max_position=16, layer_type=layer_type)


def test_plain_config_is_default_rope():
    cfg = _cfg({"rope_theta": 500000.0})
    assert cfg.head_dim == cfg.rotary_dim == 128
    assert cfg.base == 500000.0 and cfg.max_position == 16
    assert isinstance(cfg, DefaultRopeConfig) and cfg.factor == 1.0


def test_missing_theta_is_rejected():
    with pytest.raises(AssertionError, match="rope_theta or rotary_emb_base"):
        _cfg({})


def test_unknown_scaling_type_is_rejected():
    with pytest.raises(KeyError, match="bogus"):
        _cfg({"rope_theta": 10000.0, "rope_scaling": {"rope_type": "bogus"}})


@pytest.mark.parametrize("type_key", ["rope_type", "type"])
def test_both_type_keys_are_accepted(type_key):
    cfg = _cfg({"rope_theta": 10000.0, "rope_scaling": {type_key: "linear", "factor": 4.0}})
    assert isinstance(cfg, DefaultRopeConfig) and cfg.factor == 4.0


@pytest.mark.parametrize("layer_type", [None, "full_attention"])
def test_rope_parameters_take_precedence_and_carry_theta(layer_type):
    config = {
        "rope_theta": 1.0,
        "rope_scaling": {"rope_type": "linear", "factor": 2.0},
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
    }
    cfg = _cfg(config, layer_type=layer_type)
    assert isinstance(cfg, DefaultRopeConfig) and cfg.factor == 1.0
    assert cfg.base == 1000000.0


def test_partial_rotary_factor_from_top_level_or_rope_parameters():
    assert _cfg({"rope_theta": 10000.0, "partial_rotary_factor": 0.25}).rotary_dim == 32
    params = {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5}
    assert _cfg({"rope_parameters": params}).rotary_dim == 64


@pytest.mark.parametrize("partial", [0.0, 0.25])
def test_proportional_uses_layer_factor_with_full_head_dim(partial):
    params = {"rope_type": "proportional", "partial_rotary_factor": partial}
    cfg = _cfg({"rope_theta": 10000.0, "partial_rotary_factor": 0.5, "rope_parameters": params})
    assert cfg.base == 10000.0 and cfg.rotary_dim == cfg.head_dim
    assert isinstance(cfg, ProportionalRopeConfig) and cfg.partial_rotary_factor == partial
    assert "rope_theta" not in params


def test_mrope_is_default_rope_with_sections():
    config = {
        "rope_theta": 10000.0,
        "rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24]},
    }
    cfg = _cfg(config)
    assert isinstance(cfg, DefaultRopeConfig) and cfg.factor == 1.0
    assert cfg.mrope_section == (16, 24, 24)


def test_yarn_params_and_original_max_position():
    config = {
        "rope_theta": 10000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 40.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    }
    cfg = _cfg(config, head_dim=64)
    assert isinstance(cfg, YarnRopeConfig)
    assert cfg.factor == 40.0
    assert cfg.original_max_position_embeddings == 4096
    assert cfg.attention_factor == 1.0
    assert cfg.softmax_scale_factor == pytest.approx((1.0 + 0.1 * math.log(40.0)) ** 2)


@pytest.fixture(params=["yarn", "longrope"])
def scaling_params(request):
    if request.param == "longrope":
        return {"rope_type": "longrope", "short_factor": [1.0] * 64, "long_factor": [2.0] * 64}
    return {"rope_type": "yarn"}


def test_explicit_scaling_factor_overrides_context_ratio(scaling_params):
    config = {
        "rope_theta": 10000.0,
        "max_position_embeddings": 16384,
        "original_max_position_embeddings": 4096,
        "rope_scaling": dict(scaling_params, factor=8.0),
    }
    assert _cfg(config).factor == 8.0


def test_original_length_precedence_for_shared_and_grouped_rope(scaling_params):
    params = dict(scaling_params, original_max_position_embeddings=8192)
    config = {
        "rope_theta": 10000.0,
        "max_position_embeddings": 32768,
        "original_max_position_embeddings": 4096,
        "layer_types": ["full_attention", "sliding_attention"],
        "rope_parameters": params,
    }
    shared = _cfg(config, layer_type="full_attention")
    assert shared.original_max_position_embeddings == 4096
    assert shared.factor == 8.0

    config["rope_parameters"] = {"full_attention": params, "sliding_attention": scaling_params}
    full = _cfg(config, layer_type="full_attention")
    sliding = _cfg(config, layer_type="sliding_attention")
    assert full.original_max_position_embeddings == 8192
    assert full.factor == 4.0
    assert sliding.original_max_position_embeddings == 32768
    assert sliding.factor == 1.0


def test_table_key_includes_mrope_section():
    params = {"rope_type": "linear", "factor": 4.0}
    config = {"rope_theta": 10000.0, "rope_parameters": params}
    key = _cfg(config).table_key()
    params["mrope_section"] = [16, 24, 24]
    assert _cfg(config).table_key() != key


def test_longrope_cache_key_uses_immutable_factors():
    params = {"rope_type": "longrope", "short_factor": [1.0, 1.0], "long_factor": [2.0, 3.0]}
    config = {"rope_theta": 10000.0, "original_max_position_embeddings": 16, "rope_parameters": params}
    cfg = _cfg(config, head_dim=4)
    keys = {cfg.table_key()}
    assert _cfg(config, head_dim=4).table_key() in keys
    params["long_factor"][1] = 4.0
    assert cfg.long_factor == (2.0, 3.0)
    assert _cfg(config, head_dim=4).table_key() not in keys


@pytest.mark.parametrize("factor", [8.0, 32.0])
def test_llama3_uses_checkpoint_factor(factor):
    config = {
        "rope_theta": 500000.0,
        "max_position_embeddings": 131072,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": factor,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    }
    assert _cfg(config).factor == factor


def test_llama3_requires_explicit_factor():
    config = {
        "rope_theta": 500000.0,
        "max_position_embeddings": 131072,
        "rope_scaling": {"rope_type": "llama3", "original_max_position_embeddings": 8192},
    }
    with pytest.raises(AssertionError, match="llama3.*factor"):
        _cfg(config)


def test_su_is_longrope_with_top_level_original_max_position():
    config = {
        "rope_theta": 10000.0,
        "max_position_embeddings": 131072,
        "original_max_position_embeddings": 4096,
        "rope_scaling": {"type": "su", "short_factor": [1.0] * 48, "long_factor": [2.0] * 48},
    }
    cfg = _cfg(config, head_dim=96)
    assert isinstance(cfg, LongRopeConfig)
    assert cfg.original_max_position_embeddings == 4096
    assert cfg.factor == 32.0
    assert cfg.short_factor == (1.0,) * 48


def test_rope_parameters_grouped_by_layer_type():
    config = {
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
        }
    }
    sliding = _cfg(config, head_dim=256, layer_type="sliding_attention")
    full = _cfg(config, head_dim=512, layer_type="full_attention")
    assert isinstance(sliding, DefaultRopeConfig)
    assert (sliding.base, sliding.rotary_dim) == (10000.0, 256)
    assert (full.base, full.rotary_dim) == (1000000.0, 512)
    assert isinstance(full, ProportionalRopeConfig) and full.partial_rotary_factor == 0.25


def test_qwen_dynamic_ntk_is_independent_of_logn():
    config = {
        "use_dynamic_ntk": True,
        "use_logn_attn": True,
        "rotary_emb_base": 10000,
        "seq_length": 8192,
        "max_position_embeddings": 32768,
    }
    cfg = _cfg(config)
    assert cfg.base == 10000.0
    assert isinstance(cfg, NTKAlphaRopeConfig)
    assert cfg.seq_length == 8192 and cfg.alphas == (1, 3, 7)
    assert _cfg(dict(config, use_logn_attn=False)) == cfg
    assert isinstance(_cfg(dict(config, use_dynamic_ntk=False)), DefaultRopeConfig)


def test_dynamic_ntk_table_key_includes_training_context_length():
    config = {
        "rope_theta": 10000.0,
        "max_position_embeddings": 1024,
        "rope_parameters": {"rope_type": "dynamic", "factor": 4.0},
    }
    first = _cfg(config).table_key()
    config["max_position_embeddings"] = 2048
    assert first != _cfg(config).table_key()


def test_config_compares_by_value():
    config = {
        "rope_theta": 10000.0,
        "rope_scaling": {"type": "su", "short_factor": [1.0, 2.0], "long_factor": [3.0, 4.0]},
        "original_max_position_embeddings": 16,
    }
    assert _cfg(config, head_dim=4) == _cfg(config, head_dim=4)


@pytest.mark.parametrize("rotary_dim", [0, 3, 256])
def test_invalid_rotary_dim_is_rejected(rotary_dim):
    with pytest.raises(AssertionError, match="rotary_dim"):
        DefaultRopeConfig(head_dim=128, rotary_dim=rotary_dim, base=10000.0, max_position=16)


def test_table_cache_keeps_the_original_key_when_config_changes():
    cfg = DefaultRopeConfig(head_dim=128, rotary_dim=128, base=10000.0, max_position=16)
    original = Rope(cfg, dtype=torch.float32, device="cpu")
    cfg.factor = 4.0
    scaled = Rope(cfg, dtype=torch.float32, device="cpu")
    assert scaled.cos_cached is not original.cos_cached
    assert scaled.sin_cached is not original.sin_cached

    fresh = get_rope(_cfg({"rope_theta": 10000.0}), dtype=torch.float32, device="cpu")
    assert fresh.cos_cached is original.cos_cached
    assert fresh.sin_cached is original.sin_cached
