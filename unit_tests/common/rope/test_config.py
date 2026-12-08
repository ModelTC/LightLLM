import pytest

from lightllm.common.rope import RopeConfig


def _cfg(config, head_dim=128, max_position=4096, **kwargs):
    return RopeConfig.from_hf_config(config, head_dim=head_dim, max_position=max_position, **kwargs)


def test_plain_config_is_default_rope():
    cfg = _cfg({"rope_theta": 500000.0})
    assert cfg == RopeConfig(head_dim=128, rotary_dim=128, base=500000.0, max_position=4096)
    assert cfg.scaling_type == "default" and cfg.scaling_factor == 1.0 and cfg.scaling_params == {}


def test_missing_theta_falls_back_to_10000():
    assert _cfg({}).base == 10000.0


@pytest.mark.parametrize("type_key", ["rope_type", "type"])
def test_both_type_keys_are_accepted(type_key):
    cfg = _cfg({"rope_scaling": {type_key: "linear", "factor": 4.0}})
    assert cfg.scaling_type == "linear"
    assert cfg.scaling_factor == 4.0


def test_rope_parameters_take_precedence_and_carry_theta():
    config = {
        "rope_theta": 1.0,
        "rope_scaling": {"rope_type": "linear", "factor": 2.0},
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
    }
    cfg = _cfg(config)
    assert cfg.scaling_type == "default"
    assert cfg.base == 1000000.0


def test_partial_rotary_factor_from_top_level_or_rope_parameters():
    assert _cfg({"partial_rotary_factor": 0.25}).rotary_dim == 32
    assert _cfg({"rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5}}).rotary_dim == 64


def test_mrope_is_default_rope_with_sections():
    config = {"rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24], "mrope_interleaved": True}}
    cfg = _cfg(config)
    assert cfg.scaling_type == "default"
    assert cfg.mrope_section == (16, 24, 24)
    assert cfg.mrope_interleaved is True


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
    assert cfg.scaling_type == "yarn"
    assert cfg.scaling_factor == 40.0
    assert cfg.scaling_params["original_max_position_embeddings"] == 4096
    assert cfg.scaling_params["mscale_all_dim"] == 1.0


def test_llama3_defaults_factor_to_8():
    cfg = _cfg({"rope_scaling": {"rope_type": "llama3", "original_max_position_embeddings": 8192}})
    assert cfg.scaling_type == "llama3"
    assert cfg.scaling_factor == 8.0


def test_su_is_longrope_with_top_level_original_max_position():
    config = {
        "max_position_embeddings": 131072,
        "original_max_position_embeddings": 4096,
        "rope_scaling": {"type": "su", "short_factor": [1.0] * 48, "long_factor": [2.0] * 48},
    }
    cfg = _cfg(config, head_dim=96)
    assert cfg.scaling_type == "longrope"
    assert cfg.scaling_params["original_max_position_embeddings"] == 4096
    assert cfg.scaling_params["max_position_embeddings"] == 131072
    assert cfg.scaling_params["short_factor"] == [1.0] * 48


def test_rope_parameters_grouped_by_layer_type():
    config = {
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
        }
    }
    sliding = _cfg(config, head_dim=256, layer_type="sliding_attention")
    full = _cfg(config, head_dim=512, layer_type="full_attention")
    assert (sliding.base, sliding.rotary_dim, sliding.scaling_type) == (10000.0, 256, "default")
    assert (full.base, full.rotary_dim, full.scaling_type) == (1000000.0, 512, "proportional")
    assert full.scaling_params["partial_rotary_factor"] == 0.25


def test_grouped_rope_parameters_require_a_known_layer_type():
    config = {"rope_parameters": {"sliding_attention": {"rope_theta": 1.0}, "full_attention": {"rope_theta": 2.0}}}
    with pytest.raises(ValueError, match="pass layer_type"):
        _cfg(config)
    with pytest.raises(ValueError, match="linear_attention"):
        _cfg(config, layer_type="linear_attention")


def test_gemma3_sliding_layers_use_local_base_without_scaling():
    config = {
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "rope_scaling": {"rope_type": "linear", "factor": 8.0},
    }
    sliding = _cfg(config, head_dim=256, layer_type="sliding_attention")
    full = _cfg(config, head_dim=256, layer_type="full_attention")
    assert (sliding.base, sliding.scaling_type, sliding.scaling_factor) == (10000.0, "default", 1.0)
    assert (full.base, full.scaling_type, full.scaling_factor) == (1000000.0, "linear", 8.0)


def test_qwen1_dynamic_ntk_flags_select_ntk_alpha_set():
    config = {
        "use_dynamic_ntk": True,
        "use_logn_attn": True,
        "rotary_emb_base": 10000,
        "seq_length": 2048,
        "max_position_embeddings": 8192,
    }
    cfg = _cfg(config)
    assert cfg.scaling_type == "ntk_alpha_set"
    assert cfg.base == 10000.0
    assert cfg.scaling_params["seq_length"] == 2048
    assert cfg.scaling_params["max_position_embeddings"] == 8192
    assert _cfg(dict(config, use_logn_attn=False)).scaling_type == "default"


def test_ntk_alpha_rescales_base_of_default_rope_only():
    rotary_dim = 128
    cfg = _cfg({"rope_theta": 10000.0}, ntk_alpha=4.0)
    assert cfg.base == pytest.approx(10000.0 * 4.0 ** (rotary_dim / (rotary_dim - 2)))
    llama3 = {"rope_theta": 10000.0, "rope_scaling": {"rope_type": "llama3", "factor": 8.0}}
    assert _cfg(llama3, ntk_alpha=4.0).base == 10000.0


def test_config_compares_by_value():
    config = {
        "rope_scaling": {"type": "su", "short_factor": [1.0, 2.0], "long_factor": [3.0, 4.0]},
        "original_max_position_embeddings": 16,
    }
    assert _cfg(config, head_dim=4) == _cfg(config, head_dim=4)


@pytest.mark.parametrize("rotary_dim", [0, 3, 256])
def test_invalid_rotary_dim_is_rejected(rotary_dim):
    with pytest.raises(ValueError, match="rotary_dim"):
        RopeConfig(head_dim=128, rotary_dim=rotary_dim, base=10000.0, max_position=16)
