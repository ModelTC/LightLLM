import importlib
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

from lightllm.common.basemodel.layer_infer.ops.rope import (
    RopeScaling,
    RopeSpec,
    build_cos_sin,
    qwen_ntk_alphas,
    register,
    registered_types,
)


def _spec(config, head_dim=128, max_position=4096, **kwargs):
    return RopeSpec.from_hf_config(config, head_dim=head_dim, max_position=max_position, **kwargs)


def _inv_freq_and_attention_factor(cos, sin):
    """Recovers the per-channel frequency (angle of row 1) and magnitude (row 0) of a table."""
    return torch.atan2(sin[1].double(), cos[1].double()), cos[0].double()


PHI3_SHORT = [1.0 + 0.05 * i for i in range(48)]
PHI3_LONG = [1.5 + 0.5 * i for i in range(48)]


# --------------------------------------------------------------------------------------------
# Registry and table layout
# --------------------------------------------------------------------------------------------


def test_registry_lists_all_scaling_types():
    expected = {"default", "linear", "dynamic", "yarn", "llama3", "longrope", "proportional", "ntk_alpha_set"}
    assert set(registered_types()) == expected


def test_registering_an_existing_type_is_rejected():
    with pytest.raises(ValueError, match="already registered"):
        register("yarn")(lambda spec: None)


def test_unknown_type_lists_supported_types():
    spec = RopeSpec(head_dim=8, rotary_dim=8, base=10000.0, max_position=4, scaling=RopeScaling(type="bogus"))
    with pytest.raises(ValueError, match="supported"):
        build_cos_sin(spec)


@pytest.mark.parametrize(
    "config, head_dim, rotary_dim",
    [
        ({}, 128, 128),
        ({"partial_rotary_factor": 0.25}, 128, 32),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 1024}}, 64, 64),
        (
            {"rope_parameters": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25}},
            512,
            512,
        ),
    ],
)
def test_tables_are_float32_with_one_row_per_position(config, head_dim, rotary_dim):
    cos, sin = build_cos_sin(_spec(config, head_dim=head_dim, max_position=100))
    assert cos.shape == sin.shape == (100, rotary_dim // 2)
    assert cos.dtype == sin.dtype == torch.float32
    assert cos.device.type == "cpu"


def test_position_zero_is_identity_rotation():
    cos, sin = build_cos_sin(_spec({"rope_theta": 10000.0}))
    assert torch.equal(cos[0], torch.ones_like(cos[0]))
    assert torch.equal(sin[0], torch.zeros_like(sin[0]))


def test_default_rope_matches_closed_form():
    spec = _spec({"rope_theta": 10000.0}, head_dim=64, max_position=512)
    cos, sin = build_cos_sin(spec)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    angles = torch.arange(512, dtype=torch.float64)[:, None] * inv_freq
    torch.testing.assert_close(cos.double(), torch.cos(angles), atol=1e-4, rtol=0)
    torch.testing.assert_close(sin.double(), torch.sin(angles), atol=1e-4, rtol=0)


def test_proportional_rope_leaves_nope_channels_unrotated():
    config = {"rope_parameters": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25}}
    cos, sin = build_cos_sin(_spec(config, head_dim=512, max_position=64))
    rope_angles = int(0.25 * 512 // 2)
    assert torch.equal(cos[:, rope_angles:], torch.ones_like(cos[:, rope_angles:]))
    assert torch.equal(sin[:, rope_angles:], torch.zeros_like(sin[:, rope_angles:]))
    assert not torch.equal(sin[1:, :rope_angles], torch.zeros_like(sin[1:, :rope_angles]))


def test_ntk_alpha_set_stacks_one_block_per_alpha():
    config = {"use_dynamic_ntk": True, "use_logn_attn": True, "seq_length": 2048, "max_position_embeddings": 8192}
    spec = _spec(config, head_dim=128, max_position=300)
    alphas = qwen_ntk_alphas(8192, 2048)
    assert alphas == (1, 2, 4, 8)
    cos, sin = build_cos_sin(spec)
    assert cos.shape == (len(alphas) * 300, 64)
    # Each block is plain RoPE with the NTK-scaled base of its alpha.
    for i, alpha in enumerate(alphas):
        base = 10000.0 * alpha ** (128 / 126)
        block = build_cos_sin(RopeSpec(head_dim=128, rotary_dim=128, base=base, max_position=300))
        assert torch.equal(cos[i * 300 : (i + 1) * 300], block[0])
        assert torch.equal(sin[i * 300 : (i + 1) * 300], block[1])


def test_dynamic_ntk_rows_inside_trained_range_are_plain_rope():
    config = {"rope_scaling": {"type": "dynamic", "factor": 4.0}, "max_position_embeddings": 256}
    dyn = build_cos_sin(_spec(config, head_dim=64, max_position=512))
    plain = build_cos_sin(_spec({}, head_dim=64, max_position=256))
    assert torch.equal(dyn[0][:256], plain[0])
    assert not torch.allclose(dyn[0][300], build_cos_sin(_spec({}, head_dim=64, max_position=512))[0][300])


def test_longrope_switches_factor_at_original_max_position():
    config = {
        "max_position_embeddings": 4096,
        "original_max_position_embeddings": 128,
        "rope_scaling": {"type": "longrope", "short_factor": PHI3_SHORT, "long_factor": PHI3_LONG},
    }
    cos, sin = build_cos_sin(_spec(config, head_dim=96, max_position=256))
    scale = 4096 / 128
    attention_factor = math.sqrt(1 + math.log(scale) / math.log(128))
    exponents = torch.arange(0, 96, 2, dtype=torch.float64) / 96
    for p, factors in [(127, PHI3_SHORT), (128, PHI3_LONG)]:
        inv_freq = 1.0 / (torch.tensor(factors, dtype=torch.float64) * 10000.0 ** exponents)
        torch.testing.assert_close(cos[p].double(), torch.cos(p * inv_freq) * attention_factor, atol=1e-4, rtol=0)


# --------------------------------------------------------------------------------------------
# Parity with the HF reference implementations (transformers.modeling_rope_utils)
# --------------------------------------------------------------------------------------------


def _hf_inv_freq(config: dict, head_dim: int, seq_len: Optional[int] = None):
    transformers = pytest.importorskip("transformers")
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    params = dict(config.get("rope_parameters") or config.get("rope_scaling"))
    params.setdefault("rope_type", params.pop("type", None))
    params.setdefault("rope_theta", config.get("rope_theta", 10000.0))
    hf_config = transformers.PretrainedConfig()
    hf_config.head_dim = head_dim
    hf_config.hidden_size = head_dim * 4
    hf_config.num_attention_heads = 4
    hf_config.max_position_embeddings = config.get("max_position_embeddings", 4096)
    if "original_max_position_embeddings" in config:
        hf_config.original_max_position_embeddings = config["original_max_position_embeddings"]
    hf_config.rope_parameters = params
    inv_freq, attention_factor = ROPE_INIT_FUNCTIONS[params["rope_type"]](hf_config, "cpu", seq_len=seq_len)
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
    "proportional": (
        {"rope_parameters": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}},
        512,
    ),
}


@pytest.mark.parametrize("name", sorted(HF_CASES))
def test_inv_freq_and_attention_factor_match_hf(name):
    config, head_dim = HF_CASES[name]
    hf_inv_freq, hf_attention_factor = _hf_inv_freq(config, head_dim)
    cos, sin = build_cos_sin(_spec(config, head_dim=head_dim, max_position=8))
    inv_freq, attention_factor = _inv_freq_and_attention_factor(cos, sin)
    if name == "linear":
        # LightLLM divides positions by the factor; HF divides the frequencies. Same angles.
        assert _spec(config).scaling.factor == 4.0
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
    hf_inv_freq, _ = _hf_inv_freq(config, 64, seq_len=position + 1)
    cos, sin = build_cos_sin(_spec(config, head_dim=64, max_position=512))
    torch.testing.assert_close(cos[position].double(), torch.cos(position * hf_inv_freq), atol=2e-4, rtol=0)
    torch.testing.assert_close(sin[position].double(), torch.sin(position * hf_inv_freq), atol=2e-4, rtol=0)


@pytest.mark.parametrize("position", [4095, 4096, 5000])
def test_longrope_row_matches_hf_for_sequence_ending_there(position):
    config, head_dim = HF_CASES["longrope_short"]
    hf_inv_freq, hf_attention_factor = _hf_inv_freq(config, head_dim, seq_len=position + 1)
    cos, _ = build_cos_sin(_spec(config, head_dim=head_dim, max_position=5001))
    expected = torch.cos(position * hf_inv_freq) * hf_attention_factor
    torch.testing.assert_close(cos[position].double(), expected, atol=2e-3, rtol=0)


# --------------------------------------------------------------------------------------------
# Bit-level equivalence with the builders currently defined on the model classes. These import
# the full model stack and build tables with ``.cuda()``, so they need a GPU environment. They
# guard the migration and go away together with the legacy builders.
# --------------------------------------------------------------------------------------------


@dataclass
class LegacyCase:
    target: str  # "module:Class.method"
    config: dict
    head_dim: int
    legacy_attr: str = "_cos_cached"
    layer_type: Optional[str] = None
    rows: int = 4096
    exact: bool = True  # False where the legacy builder computes frequencies on the GPU or in another order
    stub: dict = field(default_factory=dict)


LEGACY_CASES = {
    "llama_default": LegacyCase(
        "lightllm.models.llama.model:LlamaTpPartModel._init_to_get_rotary",
        {"rope_theta": 500000.0, "max_position_embeddings": 8192},
        128,
    ),
    "llama_partial_with_factor": LegacyCase(
        "lightllm.models.llama.model:LlamaTpPartModel._init_to_get_rotary",
        {
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "max_position_embeddings": 2048,
            "rope_scaling": {"type": "default", "factor": 2.0},
        },
        128,
    ),
    "llama_dynamic": LegacyCase(
        "lightllm.models.llama.model:LlamaTpPartModel._init_to_get_dynamic_ntk_rotary",
        {"rope_theta": 10000.0, "max_position_embeddings": 512, "rope_scaling": {"type": "dynamic", "factor": 4.0}},
        64,
        rows=1024,
        exact=False,
    ),
    "llama_yarn": LegacyCase(
        "lightllm.models.llama.model:LlamaTpPartModel._init_to_get_yarn_rotary",
        {
            "rope_theta": 1000000.0,
            "max_position_embeddings": 32768,
            "rope_scaling": {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768},
        },
        128,
        exact=False,
    ),
    "llama3": LegacyCase(
        "lightllm.models.llama.model:LlamaTpPartModel._init_to_get_llama3_rotary",
        HF_CASES["llama3"][0],
        128,
    ),
    "phi3_su": LegacyCase(
        "lightllm.models.llama.model:LlamaTpPartModel._init_to_su_rotary",
        {
            "rope_theta": 10000.0,
            "max_position_embeddings": 131072,
            "original_max_position_embeddings": 4096,
            "rope_scaling": {"type": "su", "short_factor": PHI3_SHORT, "long_factor": PHI3_LONG},
        },
        96,
        rows=8192,
    ),
    "mistral_default": LegacyCase(
        "lightllm.models.mistral.model:MistralTpPartModel._init_to_get_rotary",
        {"rope_theta": 1000000.0, "max_position_embeddings": 32768},
        128,
    ),
    "deepseek_v3_yarn": LegacyCase(
        "lightllm.models.deepseek2.model:Deepseek2TpPartModel._init_to_get_yarn_rotary",
        dict(HF_CASES["yarn_deepseek_v3"][0], qk_rope_head_dim=64),
        64,
        exact=False,
        stub={"qk_rope_head_dim": 64},
    ),
    "glm4_moe_lite_plain": LegacyCase(
        "lightllm.models.glm4_moe_lite.model:Glm4MoeLiteTpPartModel._init_glm4_standard_rotary",
        {"rope_theta": 1000000.0, "qk_rope_head_dim": 64, "max_position_embeddings": 4096},
        64,
    ),
    "gemma3_local": LegacyCase(
        "lightllm.models.gemma3.model:Gemma3TpPartModel._init_to_get_rotary",
        {
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0,
            "max_position_embeddings": 1024,
            "rope_scaling": {"rope_type": "linear", "factor": 8.0},
        },
        256,
        legacy_attr="_cos_cached_local",
        layer_type="sliding_attention",
        exact=False,
    ),
    "gemma3_global": LegacyCase(
        "lightllm.models.gemma3.model:Gemma3TpPartModel._init_to_get_rotary",
        {
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0,
            "max_position_embeddings": 1024,
            "rope_scaling": {"rope_type": "linear", "factor": 8.0},
        },
        256,
        legacy_attr="_cos_cached_global",
        layer_type="full_attention",
        exact=False,
    ),
    "gemma4_sliding": LegacyCase(
        "lightllm.models.gemma4.model:Gemma4TpPartModel._init_to_get_rotary_gemma4",
        {
            "head_dim": 256,
            "global_head_dim": 512,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            },
        },
        256,
        legacy_attr="_cos_cached_sliding",
        layer_type="sliding_attention",
        stub={"args": SimpleNamespace(enable_dp_prefill_balance=False)},
    ),
    "gemma4_full": LegacyCase(
        "lightllm.models.gemma4.model:Gemma4TpPartModel._init_to_get_rotary_gemma4",
        {
            "head_dim": 256,
            "global_head_dim": 512,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            },
        },
        512,
        legacy_attr="_cos_cached_full",
        layer_type="full_attention",
        stub={"args": SimpleNamespace(enable_dp_prefill_balance=False)},
    ),
    "qwen1_ntk_alpha_set": LegacyCase(
        "lightllm.models.qwen.model:QWenTpPartModel._init_qwen_dynamic_ntk",
        {
            "use_dynamic_ntk": True,
            "use_logn_attn": True,
            "rotary_emb_base": 10000,
            "seq_length": 2048,
            "max_position_embeddings": 8192,
        },
        128,
    ),
}


def run_legacy_builder(case: LegacyCase, max_seq_length: int = 4096):
    """Runs a legacy model-class builder on a stub object and returns the stub."""
    module_name, qualname = case.target.split(":")
    class_name, method_name = qualname.split(".")
    cls = getattr(importlib.import_module(module_name), class_name)
    stub = SimpleNamespace(
        config=case.config, head_dim_=case.head_dim, data_type=torch.float32, max_seq_length=max_seq_length, **case.stub
    )
    if hasattr(cls, "_init_nkt_alpha"):
        stub._init_nkt_alpha = lambda n: cls._init_nkt_alpha(stub, n)
    getattr(cls, method_name)(stub)
    return stub


def compare_with_legacy(case: LegacyCase, legacy_cos: torch.Tensor):
    legacy_cos = legacy_cos.float().cpu()
    if legacy_cos.dim() == 3:  # Qwen1: [n_alpha, rows, d / 2] -> rows of each alpha block
        n_alpha = legacy_cos.shape[0]
        legacy_cos = legacy_cos[:, : case.rows].reshape(n_alpha * case.rows, -1)
    else:
        legacy_cos = legacy_cos[: case.rows]
    cos, _ = build_cos_sin(
        _spec(case.config, head_dim=case.head_dim, max_position=case.rows, layer_type=case.layer_type)
    )
    if case.exact:
        assert torch.equal(cos, legacy_cos)
    else:
        # Frequencies differ in the last ulp; the angle error grows linearly with the position.
        torch.testing.assert_close(cos, legacy_cos, atol=5e-4, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="legacy builders allocate tables on CUDA")
@pytest.mark.parametrize("name", sorted(LEGACY_CASES))
def test_tables_match_legacy_model_builders(name):
    case = LEGACY_CASES[name]
    stub = run_legacy_builder(case)
    compare_with_legacy(case, getattr(stub, case.legacy_attr))
