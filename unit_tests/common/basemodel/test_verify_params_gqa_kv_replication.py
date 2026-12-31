from types import SimpleNamespace

import pytest

from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.models.gemma3.model import Gemma3TpPartModel
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.mistral.model import MistralTpPartModel
from lightllm.models.mixtral.model import MixtralTpPartModel


def _make_model_stub(num_kv_heads: int, tp_world_size: int, num_attention_heads: int = 32):
    return SimpleNamespace(
        load_way="HF",
        tp_world_size_=tp_world_size,
        config={
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_kv_heads,
            "n_embed": num_attention_heads * 128,
            "n_layer": 2,
            "vocab_size": 32000,
        },
    )


@pytest.mark.parametrize("model_cls", [TpPartBaseModel, LlamaTpPartModel, MistralTpPartModel, MixtralTpPartModel])
@pytest.mark.parametrize(
    "num_kv_heads,tp_world_size",
    [
        (8, 8),
        (16, 8),
        (4, 8),
        (2, 8),
        (1, 8),
        (2, 4),
    ],
)
def test_verify_params_accepts_sharded_and_replicated_kv_heads(model_cls, num_kv_heads, tp_world_size):
    model = _make_model_stub(num_kv_heads=num_kv_heads, tp_world_size=tp_world_size)
    model_cls._verify_params(model)


@pytest.mark.parametrize("model_cls", [TpPartBaseModel, LlamaTpPartModel, MistralTpPartModel, MixtralTpPartModel])
@pytest.mark.parametrize(
    "num_kv_heads,tp_world_size",
    [
        (6, 8),
        (3, 8),
        (5, 4),
        (0, 8),
    ],
)
def test_verify_params_rejects_non_divisible_kv_heads(model_cls, num_kv_heads, tp_world_size):
    model = _make_model_stub(num_kv_heads=num_kv_heads, tp_world_size=tp_world_size)
    with pytest.raises(AssertionError):
        model_cls._verify_params(model)


@pytest.mark.parametrize(
    "num_kv_heads,tp_world_size,expected_tp_kv_heads",
    [
        (16, 8, 2),
        (8, 8, 1),
        (4, 8, 1),
        (1, 8, 1),
    ],
)
def test_basemodel_init_some_value_clamps_replicated_kv_heads(num_kv_heads, tp_world_size, expected_tp_kv_heads):
    model = _make_model_stub(num_kv_heads=num_kv_heads, tp_world_size=tp_world_size)
    TpPartBaseModel._init_some_value(model)
    assert model.tp_k_head_num_ == expected_tp_kv_heads
    assert model.tp_v_head_num_ == expected_tp_kv_heads


def test_gemma3_verify_params_keeps_strict_kv_head_divisibility():
    valid_model = _make_model_stub(num_kv_heads=8, tp_world_size=8)
    Gemma3TpPartModel._verify_params(valid_model)

    replicated_model = _make_model_stub(num_kv_heads=4, tp_world_size=8)
    with pytest.raises(AssertionError):
        Gemma3TpPartModel._verify_params(replicated_model)
