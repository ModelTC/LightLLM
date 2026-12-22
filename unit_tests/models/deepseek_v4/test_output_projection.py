from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightllm.common.basemodel.layer_weights.meta_weights.mm_weight.mm_weight import BMMWeightTpl
from lightllm.models.deepseek_v4.layer_infer import transformer_layer_infer


@pytest.mark.parametrize("rows", [1, 128])
@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.float32),
        pytest.param(
            "cuda",
            torch.bfloat16,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_grouped_output_projection_writes_directly_to_token_major_buffer(monkeypatch, rows, device, dtype):
    groups, width, rank = 4, 32, 16
    attention_output = torch.randn(rows, groups, width, device=device, dtype=dtype)
    projection = BMMWeightTpl.__new__(BMMWeightTpl)
    projection.weight = torch.randn(groups, width, rank, device=device, dtype=dtype)
    expected = torch.bmm(attention_output.transpose(0, 1), projection.weight).transpose(0, 1).reshape(rows, -1)

    output_buffer = torch.empty(rows, groups, rank, device=device, dtype=dtype)
    layer = transformer_layer_infer.DeepseekV4TransformerLayerInfer.__new__(
        transformer_layer_infer.DeepseekV4TransformerLayerInfer
    )
    layer.tp_groups = groups
    layer.qk_rope_head_dim = 4
    layer.rope = Mock()
    layer._tpsp_reduce = lambda input, infer_state: input
    layer.alloc_tensor = Mock(return_value=output_buffer)
    monkeypatch.setattr(transformer_layer_infer, "inverse_rotary_emb", Mock())
    weights = SimpleNamespace(o_proj_use_mm=False, wo_a_=projection, wo_b_=SimpleNamespace(mm=lambda value: value))

    state = SimpleNamespace(position_ids=torch.arange(rows, device=device))
    actual = layer._get_o(attention_output, state, weights)

    assert actual.is_contiguous()
    assert actual.data_ptr() == output_buffer.data_ptr()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
