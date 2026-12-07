"""How TpPartBaseModel builds ``model.ropes`` and binds ``layer.rope`` (no GPU needed)."""
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.rope import Rope
from lightllm.models.deepseek2.model import Deepseek2TpPartModel
from lightllm.models.gemma3.model import Gemma3TpPartModel
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.qwen3next.model import Qwen3NextTpPartModel


class RecordingRope(Rope):
    """Rope whose tables are built on the CPU so the wiring can be checked without a GPU."""

    @classmethod
    def build(cls, spec, dtype, device="cpu"):
        return super().build(spec, dtype, device="cpu")


class OtherRope(RecordingRope):
    pass


def _model(model_class, config, num_layers=3, layer_fields=None, **attrs):
    class Model(model_class):
        rope_class = RecordingRope

    model = Model.__new__(Model)
    model.config = config
    model.head_dim_ = 64
    model.max_seq_length = 128
    model.data_type = torch.float32
    model.is_mtp_draft_model = False
    model.layers_infer = [
        SimpleNamespace(layer_num_=i, rope=None, **(layer_fields(i) if layer_fields else {})) for i in range(num_layers)
    ]
    for name, value in attrs.items():
        setattr(model, name, value)
    return model


def test_layers_of_one_type_share_one_rope():
    model = _model(LlamaTpPartModel, {"rope_theta": 10000.0, "max_position_embeddings": 64})

    model._init_rope()

    rope = model.ropes["full_attention"]
    assert list(model.ropes) == ["full_attention"]
    assert all(layer.rope is rope for layer in model.layers_infer)
    # Tables cover the longer of the served length and the trained context.
    assert rope.spec.max_position == 128 and rope.cos_cached.shape == (128, 32)


def test_layer_types_select_the_rope_of_each_type():
    config = {
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "linear", "rope_theta": 1000000.0, "factor": 8.0},
        },
    }
    model = _model(LlamaTpPartModel, config)

    model._init_rope()

    sliding, full = model.ropes["sliding_attention"], model.ropes["full_attention"]
    assert sliding.spec.base == 10000.0 and full.spec.base == 1000000.0 and full.spec.scaling.type == "linear"
    assert [layer.rope for layer in model.layers_infer] == [sliding, full, sliding]


def test_layer_types_with_equal_specs_share_tables():
    config = {"layer_types": ["sliding_attention", "full_attention"], "rope_theta": 10000.0}
    model = _model(LlamaTpPartModel, config, num_layers=2)

    model._init_rope()

    assert model.ropes["sliding_attention"] is model.ropes["full_attention"]


def test_models_without_rope_bind_none():
    model = _model(LlamaTpPartModel, {"rope_theta": 10000.0})
    model.rope_class = None

    model._init_rope()

    assert model.ropes == {"full_attention": None}
    assert all(layer.rope is None for layer in model.layers_infer)


def _draft(main_model, model_class=LlamaTpPartModel, **attrs):
    draft = _model(model_class, {"rope_theta": 500000.0}, num_layers=1, **attrs)
    draft.is_mtp_draft_model = True
    draft.main_model = main_model
    return draft


def test_draft_model_shares_the_target_rope():
    main = _model(LlamaTpPartModel, {"rope_theta": 10000.0})
    main._init_rope()
    draft = _draft(main)

    draft._init_rope()

    assert draft.layers_infer[0].rope is main.ropes["full_attention"]


def test_draft_model_with_another_rope_class_reuses_the_target_tables():
    main = _model(LlamaTpPartModel, {"rope_theta": 10000.0})
    main._init_rope()
    draft = _draft(main)
    draft.rope_class = OtherRope

    draft._init_rope()

    rope, main_rope = draft.layers_infer[0].rope, main.ropes["full_attention"]
    assert type(rope) is OtherRope and rope.spec == main_rope.spec
    assert rope.cos_cached is main_rope.cos_cached and rope.sin_cached is main_rope.sin_cached


def test_draft_model_can_build_its_own_rope():
    main = _model(LlamaTpPartModel, {"rope_theta": 10000.0})
    main._init_rope()
    draft = _draft(main)
    draft.share_main_model_rope = False

    draft._init_rope()

    assert draft.layers_infer[0].rope is not main.ropes["full_attention"]
    assert draft.layers_infer[0].rope.spec.base == 500000.0


def test_qwen3next_linear_attention_layers_have_no_rope():
    config = {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
    model = _model(
        Qwen3NextTpPartModel,
        config,
        num_layers=4,
        layer_fields=lambda i: {"is_linear_attention_layer": (i + 1) % 4 != 0},
        head_dim_=256,
    )

    model._init_rope()

    assert model.ropes["linear_attention"] is None
    assert [layer.rope is None for layer in model.layers_infer] == [True, True, True, False]
    assert model.layers_infer[3].rope.spec.rotary_dim == 64


def test_gemma3_global_layers_use_full_attention_rope():
    config = {
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "rope_scaling": {"rope_type": "linear", "factor": 8.0},
    }
    model = _model(Gemma3TpPartModel, config, num_layers=6, layer_fields=lambda i: {"sliding_window_pattern": 6})

    model._init_rope()

    sliding, full = model.ropes["sliding_attention"], model.ropes["full_attention"]
    assert sliding.spec.base == 10000.0 and sliding.spec.scaling.type == "default" and sliding.spec.head_dim == 256
    assert full.spec.base == 1000000.0 and full.spec.scaling.type == "linear"
    assert [layer.rope for layer in model.layers_infer] == [sliding] * 5 + [full]


@pytest.mark.parametrize(
    "rope_scaling", [None, {"type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096}]
)
def test_deepseek2_rotates_its_rope_part_in_gptj_layout(rope_scaling):
    config = {"rope_theta": 10000.0, "max_position_embeddings": 163840, "rope_scaling": rope_scaling}
    model = _model(Deepseek2TpPartModel, config, num_layers=1, qk_rope_head_dim=64, head_dim_=192)

    spec = model._rope_spec("full_attention")

    assert spec.head_dim == 64 and spec.rotary_dim == 64 and not spec.is_neox_style
    assert spec.scaling.type == ("yarn" if rope_scaling else "default")


@pytest.mark.parametrize(
    "config,expected_base",
    [
        ({}, 1000000.0),
        ({"rope_theta": 500000.0}, 500000.0),
        ({"rope_scaling": {"type": "yarn", "factor": 4.0}}, 10000.0),
    ],
)
def test_glm4_moe_lite_unscaled_rope_defaults_to_theta_1e6(config, expected_base):
    from lightllm.models.glm4_moe_lite.model import Glm4MoeLiteTpPartModel

    model = _model(Glm4MoeLiteTpPartModel, dict(config), num_layers=1, qk_rope_head_dim=64, head_dim_=256)

    spec = model._rope_spec("full_attention")

    assert spec.base == expected_base and spec.rotary_dim == 64 and not spec.is_neox_style
    assert "rope_theta" not in model.config or config.get("rope_theta") == model.config["rope_theta"]
