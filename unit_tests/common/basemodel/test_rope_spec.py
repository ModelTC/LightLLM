import pytest

from lightllm.common.basemodel.layer_infer.ops.rope import RopeScaling, RopeSpec


def _spec(config, head_dim=128, max_position=4096, **kwargs):
    return RopeSpec.from_hf_config(config, head_dim=head_dim, max_position=max_position, **kwargs)


def test_plain_config_is_default_rope():
    spec = _spec({"rope_theta": 500000.0})
    assert spec == RopeSpec(head_dim=128, rotary_dim=128, base=500000.0, max_position=4096)
    assert spec.scaling == RopeScaling()


def test_missing_theta_falls_back_to_10000():
    assert _spec({}).base == 10000.0


@pytest.mark.parametrize("type_key", ["rope_type", "type"])
def test_both_type_keys_are_accepted(type_key):
    spec = _spec({"rope_scaling": {type_key: "linear", "factor": 4.0}})
    assert spec.scaling.type == "linear"
    assert spec.scaling.factor == 4.0


def test_rope_parameters_take_precedence_and_carry_theta():
    config = {
        "rope_theta": 1.0,
        "rope_scaling": {"rope_type": "linear", "factor": 2.0},
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
    }
    spec = _spec(config)
    assert spec.scaling.type == "default"
    assert spec.base == 1000000.0


def test_partial_rotary_factor_from_top_level_or_rope_parameters():
    assert _spec({"partial_rotary_factor": 0.25}).rotary_dim == 32
    assert _spec({"rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5}}).rotary_dim == 64


def test_mrope_is_default_rope_with_sections():
    config = {"rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24], "mrope_interleaved": True}}
    spec = _spec(config)
    assert spec.scaling.type == "default"
    assert spec.mrope_section == (16, 24, 24)
    assert spec.mrope_interleaved is True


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
    scaling = _spec(config, head_dim=64).scaling
    assert scaling.type == "yarn"
    assert scaling.factor == 40.0
    assert scaling.get("original_max_position_embeddings") == 4096
    assert scaling.get("mscale_all_dim") == 1.0
    assert scaling.get("missing", "fallback") == "fallback"


def test_llama3_defaults_factor_to_8():
    spec = _spec({"rope_scaling": {"rope_type": "llama3", "original_max_position_embeddings": 8192}})
    assert spec.scaling.type == "llama3"
    assert spec.scaling.factor == 8.0


def test_su_is_longrope_with_top_level_original_max_position():
    config = {
        "max_position_embeddings": 131072,
        "original_max_position_embeddings": 4096,
        "rope_scaling": {"type": "su", "short_factor": [1.0] * 48, "long_factor": [2.0] * 48},
    }
    scaling = _spec(config, head_dim=96).scaling
    assert scaling.type == "longrope"
    assert scaling.get("original_max_position_embeddings") == 4096
    assert scaling.get("max_position_embeddings") == 131072
    assert scaling.get("short_factor") == (1.0,) * 48


def test_rope_parameters_grouped_by_layer_type():
    config = {
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
        }
    }
    sliding = _spec(config, head_dim=256, layer_type="sliding_attention")
    full = _spec(config, head_dim=512, layer_type="full_attention")
    assert (sliding.base, sliding.rotary_dim, sliding.scaling.type) == (10000.0, 256, "default")
    assert (full.base, full.rotary_dim, full.scaling.type) == (1000000.0, 512, "proportional")
    assert full.scaling.get("partial_rotary_factor") == 0.25


def test_grouped_rope_parameters_require_a_known_layer_type():
    config = {"rope_parameters": {"sliding_attention": {"rope_theta": 1.0}, "full_attention": {"rope_theta": 2.0}}}
    with pytest.raises(ValueError, match="pass layer_type"):
        _spec(config)
    with pytest.raises(ValueError, match="linear_attention"):
        _spec(config, layer_type="linear_attention")


def test_gemma3_sliding_layers_use_local_base_without_scaling():
    config = {
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "rope_scaling": {"rope_type": "linear", "factor": 8.0},
    }
    sliding = _spec(config, head_dim=256, layer_type="sliding_attention")
    full = _spec(config, head_dim=256, layer_type="full_attention")
    assert (sliding.base, sliding.scaling) == (10000.0, RopeScaling())
    assert (full.base, full.scaling.type, full.scaling.factor) == (1000000.0, "linear", 8.0)


def test_qwen1_dynamic_ntk_flags_select_ntk_alpha_set():
    config = {
        "use_dynamic_ntk": True,
        "use_logn_attn": True,
        "rotary_emb_base": 10000,
        "seq_length": 2048,
        "max_position_embeddings": 8192,
    }
    spec = _spec(config)
    assert spec.scaling.type == "ntk_alpha_set"
    assert spec.base == 10000.0
    assert spec.scaling.get("seq_length") == 2048
    assert spec.scaling.get("max_position_embeddings") == 8192
    # Without logn attention the legacy model falls back to plain RoPE; keep that behavior.
    assert _spec(dict(config, use_logn_attn=False)).scaling.type == "default"


def test_ntk_alpha_rescales_base_of_default_rope_only():
    rotary_dim = 128
    spec = _spec({"rope_theta": 10000.0}, ntk_alpha=4.0)
    assert spec.base == pytest.approx(10000.0 * 4.0 ** (rotary_dim / (rotary_dim - 2)))
    llama3 = {"rope_theta": 10000.0, "rope_scaling": {"rope_type": "llama3", "factor": 8.0}}
    assert _spec(llama3, ntk_alpha=4.0).base == 10000.0


def test_spec_is_hashable_and_compares_by_value():
    config = {
        "rope_scaling": {"type": "su", "short_factor": [1.0, 2.0], "long_factor": [3.0, 4.0]},
        "original_max_position_embeddings": 16,
    }
    a, b = _spec(config, head_dim=4), _spec(config, head_dim=4)
    assert a == b and hash(a) == hash(b)
    assert len({a, b}) == 1


@pytest.mark.parametrize("rotary_dim", [0, 3, 256])
def test_invalid_rotary_dim_is_rejected(rotary_dim):
    with pytest.raises(ValueError, match="rotary_dim"):
        RopeSpec(head_dim=128, rotary_dim=rotary_dim, base=10000.0, max_position=16)
