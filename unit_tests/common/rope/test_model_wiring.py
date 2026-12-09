"""How model families and lightllm.common.rope.build_ropes wire ``model.ropes`` and ``layer.rope`` (CPU-only)."""
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.rope import MRope, MultiAxisRope, Rope
from lightllm.models.bloom.model import BloomTpPartModel
from lightllm.models.deepseek2.model import Deepseek2TpPartModel
from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
from lightllm.models.gemma3.model import Gemma3TpPartModel
from lightllm.models.gemma4.model import Gemma4TpPartModel
from lightllm.models.glm4_moe_lite.model import Glm4MoeLiteTpPartModel
from lightllm.models.glm5_next.model import Glm5NextTpPartModel
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.mistral.model import MistralTpPartModel
from lightllm.models.mistral_mtp.model import MistralMTPModel
from lightllm.models.neo_chat.model import NeoTpPartModel
from lightllm.models.qwen3_5.model import Qwen3_5TpPartModel
from lightllm.models.qwen3_5_dflash.model import Qwen3_5DFlashModel
from lightllm.models.qwen3_5_dspark.model import Qwen3_5DSparkModel
from lightllm.models.qwen3_5_mtp.model import Qwen3_5MTPModel
from lightllm.models.qwen3_dflash2.model import Qwen3DFlash2Model
from lightllm.models.qwen3_eagle.model import Qwen3EagleModel
from lightllm.models.qwen3_vl.model import Qwen3VLTpPartModel
from lightllm.models.qwen3next.model import Qwen3NextTpPartModel
from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from lightllm.models.qwen4_moe_mtp.model import Qwen4MoeMTPModel


def _model(model_class, config, num_layers=3, layer_fields=None, **attrs):
    model = model_class.__new__(model_class)
    model.config = config
    model.head_dim_ = 64
    model.max_seq_length = 128
    model.data_type = torch.float32
    model.is_mtp_draft_model = False
    model.layers_infer = [
        SimpleNamespace(**{"layer_num_": i, "rope": None, **(layer_fields(i) if layer_fields else {})})
        for i in range(num_layers)
    ]
    for name, value in attrs.items():
        setattr(model, name, value)
    return model


def _draft(main_model, model_class=LlamaTpPartModel, config=None, num_layers=1, **attrs):
    draft = _model(model_class, config or {"rope_theta": 500000.0}, num_layers=num_layers, **attrs)
    draft.is_mtp_draft_model = True
    draft.main_model = main_model
    return draft


def test_layers_of_one_type_share_one_rope():
    model = _model(LlamaTpPartModel, {"rope_theta": 10000.0, "max_position_embeddings": 64})

    model._init_rope(device="cpu")

    rope = model.ropes["full_attention"]
    assert list(model.ropes) == ["full_attention"]
    assert all(layer.rope is rope for layer in model.layers_infer)
    # Tables cover the longer of the served length and the trained context.
    assert rope.config.max_position == 128 and rope.cos_cached.shape == (128, 32)


def test_layer_types_select_the_rope_of_each_type():
    config = {
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "linear", "rope_theta": 1000000.0, "factor": 8.0},
        },
    }
    model = _model(LlamaTpPartModel, config)

    model._init_rope(device="cpu")

    sliding, full = model.ropes["sliding_attention"], model.ropes["full_attention"]
    assert sliding.config.base == 10000.0 and full.config.base == 1000000.0 and full.config.scaling_type == "linear"
    assert [layer.rope for layer in model.layers_infer] == [sliding, full, sliding]


def test_layer_types_with_equal_specs_share_tables():
    config = {"layer_types": ["sliding_attention", "full_attention"], "rope_theta": 10000.0}
    model = _model(LlamaTpPartModel, config, num_layers=2)

    model._init_rope(device="cpu")

    assert model.ropes["sliding_attention"] is model.ropes["full_attention"]


@pytest.mark.parametrize("model_class", [BloomTpPartModel, DeepseekV4TpPartModel, Glm5NextTpPartModel])
def test_models_without_rope_bind_none(model_class):
    model = _model(model_class, {"rope_theta": 10000.0})

    model._init_rope()

    assert all(layer.rope is None for layer in model.layers_infer)


@pytest.mark.parametrize(
    "main_class,draft_class",
    [(LlamaTpPartModel, LlamaTpPartModel), (MistralTpPartModel, MistralMTPModel)],
)
def test_draft_model_shares_the_target_rope(main_class, draft_class):
    main = _model(main_class, {"rope_theta": 10000.0})
    main._init_rope(device="cpu")
    draft = _draft(main, model_class=draft_class)

    draft._init_rope(device="cpu")

    assert draft.layers_infer[0].rope is main.ropes["full_attention"]


@pytest.mark.parametrize("draft_class", [LlamaTpPartModel, Qwen3EagleModel])
def test_1d_draft_model_reuses_mrope_target_tables(draft_class):
    vl_config = {
        "rope_theta": 1000000.0,
        "rope_scaling": {"rope_type": "mrope", "mrope_section": [16, 8, 8]},
    }
    main = _model(Qwen3VLTpPartModel, vl_config)
    main._init_rope(device="cpu")
    draft = _draft(main, model_class=draft_class)

    draft._init_rope(device="cpu")

    rope, main_rope = draft.layers_infer[0].rope, main.ropes["full_attention"]
    assert type(main_rope) is MRope and type(rope) is Rope
    assert rope.config == main_rope.config
    assert rope.cos_cached is main_rope.cos_cached and rope.sin_cached is main_rope.sin_cached


@pytest.mark.parametrize("draft_class", [Qwen3_5DFlashModel, Qwen3_5DSparkModel, Qwen3DFlash2Model])
def test_non_sharing_draft_model_builds_its_own_rope_ignoring_layer_types(draft_class):
    main = _model(LlamaTpPartModel, {"rope_theta": 10000.0})
    main._init_rope(device="cpu")
    draft_config = {
        "rope_theta": 500000.0,
        "partial_rotary_factor": 0.5,
        # Intentionally shorter than draft layer_num_ to verify drafts resolve to full_attention.
        "layer_types": ["linear_attention", "full_attention"],
    }
    draft = _draft(
        main,
        model_class=draft_class,
        config=draft_config,
        layer_fields=lambda i: {"layer_num_": 64 + i},
    )

    draft._init_rope(device="cpu")

    rope = draft.layers_infer[0].rope
    assert rope is not main.ropes["full_attention"]
    assert type(rope) is Rope and rope.config.base == 500000.0 and rope.config.rotary_dim == 32


def test_qwen3next_linear_attention_layers_have_no_rope():
    config = {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
    model = _model(
        Qwen3NextTpPartModel,
        config,
        num_layers=4,
        layer_fields=lambda i: {"is_linear_attention_layer": (i + 1) % 4 != 0},
        head_dim_=256,
    )

    model._init_rope(device="cpu")

    assert model.ropes["linear_attention"] is None
    assert [layer.rope is None for layer in model.layers_infer] == [True, True, True, False]
    assert model.layers_infer[3].rope.config.rotary_dim == 64


@pytest.mark.parametrize(
    "main_class,mtp_class",
    [(Qwen3_5TpPartModel, Qwen3_5MTPModel), (Qwen4MoeTpPartModel, Qwen4MoeMTPModel)],
)
def test_qwen35_uses_interleaved_mrope_and_mtp_shares_it(main_class, mtp_class):
    config = {
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "layer_types": ["linear_attention", "full_attention"],
    }
    main = _model(
        main_class,
        config,
        num_layers=2,
        layer_fields=lambda i: {"is_linear_attention_layer": i == 0},
        head_dim_=256,
    )

    main._init_rope(device="cpu")

    assert main.ropes["linear_attention"] is None
    full = main.ropes["full_attention"]
    assert type(full) is MRope
    assert full.config.rotary_dim == 64 and full.config.mrope_section == (11, 11, 10) and full.config.mrope_interleaved

    mtp = _draft(main, model_class=mtp_class, config={"layer_types": ["full_attention"]}, head_dim_=256)
    mtp._init_rope(device="cpu")
    assert mtp.layers_infer[0].rope is full


def test_gemma3_global_layers_use_full_attention_rope():
    config = {
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "rope_scaling": {"rope_type": "linear", "factor": 8.0},
    }
    model = _model(Gemma3TpPartModel, config, num_layers=6, layer_fields=lambda i: {"sliding_window_pattern": 6})

    model._init_rope(device="cpu")

    sliding, full = model.ropes["sliding_attention"], model.ropes["full_attention"]
    assert sliding.config.base == 10000.0 and sliding.config.scaling_type == "default" and sliding.config.head_dim == 256
    assert full.config.base == 1000000.0 and full.config.scaling_type == "linear"
    assert [layer.rope for layer in model.layers_infer] == [sliding] * 5 + [full]


def test_gemma4_uses_per_layer_head_dims_and_capped_max_position():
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
    model = _model(Gemma4TpPartModel, config, num_layers=2, max_seq_length=4096)

    model._init_rope(device="cpu")

    sliding, full = model.ropes["sliding_attention"], model.ropes["full_attention"]
    assert sliding.config.head_dim == 256 and sliding.config.rotary_dim == 256
    assert full.config.head_dim == 512 and full.config.rotary_dim == 512
    assert full.config.scaling_type == "proportional"
    assert sliding.config.max_position == 16384 and full.config.max_position == 16384


@pytest.mark.parametrize(
    "rope_scaling", [None, {"type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096}]
)
def test_deepseek2_rotates_its_rope_part_in_gptj_layout(rope_scaling):
    config = {"rope_theta": 10000.0, "max_position_embeddings": 163840, "rope_scaling": rope_scaling}
    model = _model(Deepseek2TpPartModel, config, num_layers=1, qk_rope_head_dim=64, head_dim_=192)

    model._init_rope(device="cpu")

    cfg = model.ropes["full_attention"].config
    assert cfg.head_dim == 64 and cfg.rotary_dim == 64 and not cfg.is_neox_style
    assert cfg.scaling_type == ("yarn" if rope_scaling else "default")


@pytest.mark.parametrize(
    "config,expected_base",
    [
        ({}, 1000000.0),
        ({"rope_theta": 500000.0}, 500000.0),
        ({"rope_scaling": {"type": "yarn", "factor": 4.0}}, 10000.0),
    ],
)
def test_glm4_moe_lite_unscaled_rope_defaults_to_theta_1e6(config, expected_base):
    model = _model(Glm4MoeLiteTpPartModel, dict(config), num_layers=1, qk_rope_head_dim=64, head_dim_=256)

    model._init_rope(device="cpu")

    cfg = model.ropes["full_attention"].config
    assert cfg.base == expected_base and cfg.rotary_dim == 64 and not cfg.is_neox_style
    assert "rope_theta" not in model.config or config.get("rope_theta") == model.config["rope_theta"]


def test_neo_chat_builds_multi_axis_rope_with_shared_spatial_table():
    config = {"rope_theta": 1000000.0, "rope_theta_hw": 10000.0}
    model = _model(NeoTpPartModel, config, num_layers=2, head_dim_=128)

    model._init_rope(device="cpu")

    rope = model.ropes["full_attention"]
    assert type(rope) is MultiAxisRope and rope.head_dim == 128
    assert len(rope.axes) == 3
    temporal, h_rope, w_rope = rope.axes
    assert temporal.config.head_dim == 64 and temporal.config.base == 1000000.0
    assert h_rope is w_rope
    assert h_rope.config.head_dim == 32 and h_rope.config.base == 10000.0
    assert all(layer.rope is rope for layer in model.layers_infer)
