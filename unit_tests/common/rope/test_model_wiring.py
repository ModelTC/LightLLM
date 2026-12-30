"""Layer layouts and table sharing across target and draft models."""

import pytest
import torch

from lightllm.common.rope import MRope, MultiAxisRope, Rope, RopeConfig, get_rope
from lightllm.common.rope.scaling import DefaultRopeConfig, ProportionalRopeConfig
from lightllm.models.gemma3.model import Gemma3TpPartModel
from lightllm.models.gemma4.model import Gemma4TpPartModel
from lightllm.models.glm4_moe_lite.model import Glm4MoeLiteTpPartModel
from lightllm.models.glm5_next.model import Glm5NextTpPartModel
from lightllm.models.internlm.model import InternlmTpPartModel
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.mistral.model import MistralTpPartModel
from lightllm.models.mistral_mtp.model import MistralMTPModel
from lightllm.models.neo_chat.model import NeoTpPartModel
from lightllm.models.neo_chat_moe.model import NeoTpMOEPartModel
from lightllm.models.qwen2_vl.model import Qwen2VLTpPartModel
from lightllm.models.qwen3_5.model import Qwen3_5TpPartModel
from lightllm.models.qwen3_5_dflash.model import Qwen3_5DFlashModel
from lightllm.models.qwen3_5_dspark.model import Qwen3_5DSparkModel
from lightllm.models.qwen3_5_mtp.model import Qwen3_5MTPModel
from lightllm.models.qwen3_dflash2.model import Qwen3DFlash2Model
from lightllm.models.qwen3_eagle.model import Qwen3EagleModel
from lightllm.models.qwen3_vl.model import Qwen3VLTpPartModel
from lightllm.models.qwen3_vl_moe.model import Qwen3VLMOETpPartModel
from lightllm.models.qwen3next.model import Qwen3NextTpPartModel
from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from lightllm.models.qwen4_moe_mtp.model import Qwen4MoeMTPModel
from lightllm.server.core.objs.start_args_type import StartArgs

from .helpers import MLA_CONFIG, make_draft, make_model, same_tables


def test_legacy_llama_uses_default_rope_base(cpu_rope):
    config = LlamaTpPartModel.normalize_model_config(
        {"model_type": "llama", "hidden_size": 256, "num_attention_heads": 4, "num_hidden_layers": 1}
    )
    model = make_model(LlamaTpPartModel, config, num_layers=1)
    assert model.layers_infer[0].rope.config.base == 10000.0


def test_internlm_reads_rotary_base(cpu_rope):
    config = InternlmTpPartModel.normalize_model_config(
        {"hidden_size": 256, "num_attention_heads": 4, "num_hidden_layers": 1, "rotary": {"base": 20000.0}}
    )
    model = make_model(InternlmTpPartModel, config, num_layers=1)
    assert model.layers_infer[0].rope.config.base == 20000.0


@pytest.mark.parametrize("max_position_embeddings", [64, 4096])
def test_layers_of_one_type_share_one_table(cpu_rope, max_position_embeddings):
    model = make_model(
        LlamaTpPartModel,
        {"rope_theta": 10000.0, "max_position_embeddings": max_position_embeddings},
        max_seq_length=128,
    )

    rope = model.layers_infer[0].rope
    assert all(same_tables(layer.rope, rope) for layer in model.layers_infer)
    assert rope.config.max_position == 128 and rope.cos_cached.shape == (128, 32)


def test_layer_types_select_the_rope_of_each_type(cpu_rope):
    config = {
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "linear", "rope_theta": 1000000.0, "factor": 8.0},
        },
    }
    model = make_model(LlamaTpPartModel, config)

    sliding, full = model.layers_infer[0].rope, model.layers_infer[1].rope
    assert sliding.config.base == 10000.0 and full.config.base == 1000000.0
    assert isinstance(full.config, DefaultRopeConfig) and full.config.factor == 8.0
    assert same_tables(model.layers_infer[2].rope, sliding)
    assert not same_tables(sliding, full)


@pytest.mark.parametrize(
    "model_class,interleaved",
    [
        (Qwen2VLTpPartModel, False),
        (Qwen3VLTpPartModel, True),
        (Qwen3VLMOETpPartModel, True),
        (Qwen3_5TpPartModel, True),
    ],
)
def test_vl_and_text_draft_share_tables_with_different_rotations(cpu_rope, model_class, interleaved):
    config = {
        "full_attention_interval": 1,
        "rope_parameters": {"rope_theta": 123456.0, "rope_type": "default", "mrope_section": [8, 8, 16]},
    }
    main = make_model(model_class, config, num_layers=1)
    # DFlash rotates K alone when committing target hidden states.
    draft = make_draft(main, model_class=Qwen3_5DFlashModel)
    mrope = main.layers_infer[0].rope
    rope = draft.layers_infer[0].rope
    assert type(mrope) is MRope and type(rope) is Rope
    assert mrope.config.mrope_interleaved is interleaved
    assert same_tables(mrope, rope)


@pytest.mark.parametrize("rope_cls", [Rope, MRope])
def test_clear_cache_rebuilds_shared_rope_tables(rope_cls):
    model_config = {"rope_theta": 123456.0, "rope_parameters": {"mrope_section": [8, 8, 16]}}
    config = RopeConfig.from_hf_config(model_config, head_dim=64, max_position=32)
    rope = get_rope(config, dtype=torch.float32, device="cpu")
    mrope = get_rope(config, dtype=torch.float32, device="cpu", rope_cls=MRope)
    assert same_tables(rope, mrope)

    rope_cls.clear_cache()
    fresh = get_rope(config, dtype=torch.float32, device="cpu")
    assert not same_tables(rope, fresh)


def test_mrope_rejects_invalid_section():
    for bad in ([8, 8], [8, -1, 8]):
        model_config = {"rope_theta": 10000.0, "rope_scaling": {"type": "mrope", "mrope_section": bad}}
        config = RopeConfig.from_hf_config(model_config, head_dim=64, max_position=32)
        with pytest.raises(AssertionError, match="mrope_section"):
            get_rope(config, dtype=torch.float32, device="cpu", rope_cls=MRope)


def test_models_without_rope_bind_none():
    config = dict(
        MLA_CONFIG,
        layer_types=["linear_attention"],
        linear_attn_config={"num_heads": 2, "head_dim": 64},
        swiglu_limit=7.0,
    )
    model = make_model(Glm5NextTpPartModel, config, num_layers=1)

    assert all(layer.rope is None for layer in model.layers_infer)


@pytest.mark.parametrize(
    "main_class,draft_class",
    [(LlamaTpPartModel, LlamaTpPartModel), (MistralTpPartModel, MistralMTPModel)],
)
def test_draft_model_with_matching_config_shares_target_rope_via_cache(cpu_rope, main_class, draft_class):
    main = make_model(main_class, {"rope_theta": 10000.0})
    draft = make_draft(main, model_class=draft_class)

    assert same_tables(draft.layers_infer[0].rope, main.layers_infer[0].rope)


@pytest.mark.parametrize("draft_class", [LlamaTpPartModel, Qwen3EagleModel])
def test_1d_draft_and_mrope_target_cache_equal_tables_separately(cpu_rope, draft_class):
    vl_config = {
        "rope_theta": 1000000.0,
        "rope_scaling": {"rope_type": "mrope", "mrope_section": [16, 8, 8], "mrope_interleaved": True},
    }
    main = make_model(Qwen3VLTpPartModel, vl_config)
    draft = make_draft(main, model_class=draft_class, config={"rope_theta": 1000000.0})

    rope, main_rope = draft.layers_infer[0].rope, main.layers_infer[0].rope
    assert type(main_rope) is MRope and type(rope) is Rope
    assert not same_tables(rope, main_rope)
    assert torch.equal(rope.cos_cached, main_rope.cos_cached)
    assert torch.equal(rope.sin_cached, main_rope.sin_cached)


@pytest.mark.parametrize("draft_class", [Qwen3_5DFlashModel, Qwen3_5DSparkModel, Qwen3DFlash2Model])
def test_draft_model_with_different_config_builds_its_own_rope(cpu_rope, draft_class):
    main = make_model(LlamaTpPartModel, {"rope_theta": 10000.0})
    draft_config = {
        "rope_theta": 500000.0,
        "partial_rotary_factor": 0.5,
        "block_size": 2,
        "conv_group_size": 1,
        # Draft layer IDs can exceed the checkpoint's local layer count.
        "layer_types": ["linear_attention", "full_attention"],
    }
    draft = make_draft(main, model_class=draft_class, config=draft_config, start_layer_index=64)

    rope = draft.layers_infer[0].rope
    assert not same_tables(rope, main.layers_infer[0].rope)
    assert type(rope) is Rope and rope.config.base == 500000.0 and rope.config.rotary_dim == 32


def test_qwen3next_linear_attention_layers_have_no_rope(cpu_rope):
    config = {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "full_attention_interval": 4}
    model = make_model(Qwen3NextTpPartModel, config, num_layers=4, head_dim=256)

    assert [layer.rope is None for layer in model.layers_infer] == [True, True, True, False]
    assert model.layers_infer[3].rope.config.rotary_dim == 64


def test_qwen35_requires_mrope_section(cpu_rope):
    config = {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "full_attention_interval": 1}
    with pytest.raises(AssertionError, match="mrope_section"):
        make_model(Qwen3_5TpPartModel, config, num_layers=1, head_dim=256)


@pytest.mark.parametrize(
    "main_class,mtp_class",
    [(Qwen3_5TpPartModel, Qwen3_5MTPModel), (Qwen4MoeTpPartModel, Qwen4MoeMTPModel)],
)
@pytest.mark.parametrize("checkpoint_interleaved", [True, False])
@pytest.mark.parametrize("grouped", [True, False])
def test_qwen_mrope_layout_and_shared_mtp_tables(cpu_rope, main_class, mtp_class, checkpoint_interleaved, grouped):
    # The model uses interleaved axes even if a checkpoint says otherwise.
    params = {"mrope_section": [11, 11, 10], "mrope_interleaved": checkpoint_interleaved}
    config = {
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {"full_attention": params} if grouped else params,
        "full_attention_interval": 2,
        "indexer_head_dim": 128,
        "indexer_n_heads": 4,
        "indexer_budget": 8,
        "indexer_compress_ratio": 4,
        "hc_count": 2,
        "layer_types": ["linear_attention", "full_attention"],
    }
    main = make_model(main_class, config, num_layers=2, head_dim=256)

    assert main.layers_infer[0].rope is None
    full = main.layers_infer[1].rope
    assert type(full) is MRope
    assert full.config.rotary_dim == 64 and full.config.mrope_section == (11, 11, 10)
    assert full.config.mrope_interleaved

    mtp = make_draft(
        main,
        model_class=mtp_class,
        config={**config, "full_attention_interval": 1, "layer_types": ["full_attention"]},
        start_layer_index=2,
        head_dim=256,
    )
    draft = mtp.layers_infer[0].rope
    assert type(draft) is MRope and same_tables(draft, full)
    assert draft.config.mrope_interleaved


@pytest.mark.parametrize("key", ["rope_parameters", "rope_scaling"])
@pytest.mark.parametrize("grouped", [False, True])
def test_qwen4_qsa_and_mrope_use_the_same_rotary_dim(cpu_rope, key, grouped):
    params = {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}
    config = {
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hidden_size": 1024,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 1,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        key: {"full_attention": params} if grouped else params,
        "indexer_head_dim": 128,
        "indexer_n_heads": 4,
        "indexer_budget": 8,
        "indexer_compress_ratio": 4,
        "hc_count": 2,
    }
    normalized = Qwen4MoeTpPartModel.normalize_model_config(config)
    assert normalized["rope_theta"] == config["rope_theta"] == 10000.0
    assert normalized["partial_rotary_factor"] == config["partial_rotary_factor"] == 0.5

    # The CPU cache service computes the layout before any inference layer exists.
    (state,) = Qwen4MoeTpPartModel.create_bounded_att_states(
        model_config=normalized, args=StartArgs(data_type="bfloat16"), model_logical_layer_ids=(0,), device="meta"
    )
    model = make_model(Qwen4MoeTpPartModel, normalized, num_layers=1)
    layer = model.layers_infer[0]
    assert layer.rope.config.base == 10000000.0
    assert layer.rope.config.rotary_dim == layer.indexer.rotary_dim == 64
    assert state.config.state_dim == config["indexer_head_dim"] + 2 * layer.indexer.rotary_dim
    assert layer.rope.config.mrope_interleaved


def test_gemma3_global_layers_use_full_attention_rope(cpu_rope):
    config = {
        "hidden_size": 2560,
        "num_attention_heads": 8,
        "num_hidden_layers": 6,
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "rope_scaling": {"rope_type": "linear", "factor": 8.0},
    }
    normalized = Gemma3TpPartModel.normalize_model_config({"text_config": config})
    model = make_model(Gemma3TpPartModel, normalized, num_layers=6)

    sliding, full = model.layers_infer[0].rope, model.layers_infer[5].rope
    assert sliding.config.base == 10000.0
    assert isinstance(sliding.config, DefaultRopeConfig) and sliding.config.factor == 1.0
    assert sliding.config.head_dim == 256
    assert full.config.base == 1000000.0
    assert isinstance(full.config, DefaultRopeConfig) and full.config.factor == 8.0
    assert all(same_tables(layer.rope, sliding) for layer in model.layers_infer[:5])
    assert not same_tables(sliding, full)


def test_gemma4_uses_per_layer_head_dims_and_capped_max_position(cpu_rope):
    config = {
        "head_dim": 256,
        "global_head_dim": 512,
        "max_position_embeddings": 262144,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
        },
    }
    model = make_model(Gemma4TpPartModel, config, num_layers=2, max_seq_length=4096)

    sliding, full = model.layers_infer[0].rope, model.layers_infer[1].rope
    assert sliding.config.head_dim == 256 and sliding.config.rotary_dim == 256
    assert full.config.head_dim == 512 and full.config.rotary_dim == 512
    assert isinstance(full.config, ProportionalRopeConfig) and full.config.partial_rotary_factor == 0.25
    assert sliding.config.max_position == 16384 and full.config.max_position == 16384


@pytest.mark.parametrize(
    "config,expected_base",
    [
        ({"rope_theta": 1000000.0, "rope_scaling": None}, 1000000.0),
        ({"rope_theta": 500000.0}, 500000.0),
        (
            {"max_position_embeddings": 32768, "rope_scaling": {"type": "yarn", "factor": 4.0, "rope_theta": 10000.0}},
            10000.0,
        ),
    ],
)
def test_glm4_moe_lite_uses_checkpoint_rope_theta(cpu_rope, config, expected_base):
    model = make_model(Glm4MoeLiteTpPartModel, {**MLA_CONFIG, **config}, num_layers=1, head_dim=256)

    cfg = model.layers_infer[0].rope.config
    assert cfg.base == expected_base and cfg.rotary_dim == 64 and not cfg.is_neox_style


@pytest.mark.parametrize("model_class", [NeoTpPartModel, NeoTpMOEPartModel])
def test_neo_chat_builds_multi_axis_rope_with_shared_spatial_table(cpu_rope, model_class):
    config = {
        "rope_theta": 1000000.0,
        "rope_theta_hw": 20000.0,
        "max_position_embeddings_hw": 256,
        "partial_rotary_factor": 0.5,
        "rope_scaling": {"rope_type": "linear", "factor": 4.0},
    }
    model = make_model(model_class, config, num_layers=2, head_dim=128)

    rope0, rope1 = model.layers_infer[0].rope, model.layers_infer[1].rope
    assert type(rope0) is MultiAxisRope and rope0.head_dim == 128
    assert len(rope0.axes) == 3
    temporal, h_rope, w_rope = rope0.axes
    assert temporal.config.head_dim == 64 and temporal.config.base == 1000000.0
    assert h_rope is w_rope
    assert h_rope.config.head_dim == 32 and h_rope.config.base == config["rope_theta_hw"]
    assert temporal.config.max_position == 128 and h_rope.config.max_position == 256
    assert temporal.config.rotary_dim == 32 and h_rope.config.rotary_dim == 16
    assert temporal.config.factor == h_rope.config.factor == 4.0
    assert same_tables(rope1.axes[0], temporal) and same_tables(rope1.axes[1], h_rope)


@pytest.mark.parametrize("key", ["rope_parameters", "rope_scaling"])
def test_neo_chat_spatial_rope_theta_hw_overrides_nested_rope_theta(cpu_rope, key):
    config = {
        "rope_theta": 5000000.0,
        "rope_theta_hw": 10000.0,
        key: {"rope_type": "default", "rope_theta": 5000000.0},
    }
    model = make_model(NeoTpPartModel, config, num_layers=1, head_dim=128)

    temporal, h_rope, w_rope = model.layers_infer[0].rope.axes
    assert temporal.config.base == 5000000.0
    assert h_rope is w_rope and h_rope.config.base == 10000.0
    assert config[key]["rope_theta"] == 5000000.0


def test_gemma3_grouped_rope_uses_explicit_layer_types_and_head_dim(cpu_rope):
    config = {
        "hidden_size": 5376,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "num_hidden_layers": 2,
        "head_dim": 128,
        "query_pre_attn_scalar": 168,
        "sliding_window": 1024,
        "layer_types": ["full_attention", "sliding_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "linear", "rope_theta": 1000000.0, "factor": 8.0},
        },
    }
    normalized = Gemma3TpPartModel.normalize_model_config(config)
    args = StartArgs(data_type="bfloat16", llm_kv_type="None", page_size=1)
    model = make_model(Gemma3TpPartModel, normalized, num_layers=2, args=args, data_type=torch.bfloat16)
    (state,) = Gemma3TpPartModel.create_full_att_states(config, args, model_logical_layer_ids=(0, 1))

    full_layer, sliding_layer = model.layers_infer
    full, sliding = full_layer.rope, sliding_layer.rope
    assert state.config.head_dim == full.config.head_dim == sliding.config.head_dim == 128
    assert sliding.config.base == 10000.0
    assert isinstance(sliding.config, DefaultRopeConfig) and sliding.config.factor == 1.0
    assert full.config.base == 1000000.0
    assert isinstance(full.config, DefaultRopeConfig) and full.config.factor == 8.0
    for layer, window in [(full_layer, (-1, -1)), (sliding_layer, (1023, 0))]:
        attention = layer.attention_config(model)
        assert attention.prefill == attention.decode
        assert attention.prefill.head_dim == 128
        assert attention.prefill.softmax_scale == pytest.approx(168 ** -0.5)
        assert attention.prefill.sliding_window == window


def test_rope_cache_separates_devices():
    config = RopeConfig.from_hf_config({"rope_theta": 10000.0}, head_dim=64, max_position=16)
    cpu = get_rope(config, dtype=torch.float32, device="cpu")
    meta = get_rope(config, dtype=torch.float32, device=torch.device("meta"))

    assert cpu.config is meta.config is config
    assert cpu.cos_cached.device.type == "cpu"
    assert meta.cos_cached.device.type == "meta"
    assert not same_tables(cpu, meta)
