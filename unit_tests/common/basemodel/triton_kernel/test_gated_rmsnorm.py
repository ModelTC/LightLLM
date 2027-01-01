import pytest
import torch

from lightllm.common.basemodel.triton_kernel.norm.gated_rmsnorm import gated_rmsnorm_forward


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "before, rounded, gate", [(False, False, "silu"), (True, False, "sigmoid"), (True, True, "silu")]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gated_rmsnorm_partial_rows_and_strided_gate(before, rounded, gate, dtype):
    torch.manual_seed(17)
    tokens, heads, width, group = 683, 3, 160, 80
    rows = tokens * heads
    x = torch.randn(rows, width + 8, device="cuda", dtype=dtype)[:, :width]
    z = torch.randn(tokens, heads + 1, width, device="cuda", dtype=dtype)[:, :heads]
    w, bias = torch.randn(2, width, device="cuda", dtype=dtype)
    out = torch.empty(rows, width + 16, device="cuda", dtype=dtype)[:, :width]
    gate_value = z.float().reshape(rows, width)
    gate_value = torch.sigmoid(gate_value) if gate == "sigmoid" else torch.nn.functional.silu(gate_value)
    value = x.float() if before else x.float() * gate_value
    value = value.view(rows, -1, group)
    norm = (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)).view(rows, width)
    if rounded:
        norm = norm.to(dtype).float()
    ref = norm * w.float() + bias.float()
    if rounded:
        ref = ref.to(dtype).float()
    if before:
        ref *= gate_value
    result = gated_rmsnorm_forward(
        x,
        w,
        bias,
        1e-6,
        z,
        out=out,
        group_size=group,
        norm_before_gate=before,
        gate_type=gate,
        round_before_gate=rounded,
    )
    assert result is out
    torch.testing.assert_close(result, ref.to(dtype), rtol=0.02 if dtype == torch.bfloat16 else 0.003, atol=0.0005)
