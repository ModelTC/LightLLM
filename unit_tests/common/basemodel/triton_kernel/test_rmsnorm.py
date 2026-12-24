import pytest
import torch

from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward


def torch_rmsnorm(x, weight, eps):
    x_fp32 = x.to(torch.float32)
    y = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.to(torch.float32)
    return y.to(x.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("has_weight", [True, False])
def test_rmsnorm_forward_non_unit_column_stride(has_weight):
    torch.manual_seed(0)
    base = torch.randn((16, 2 * 256), device="cuda", dtype=torch.float32)
    x = base[:, ::2]
    assert x.stride(1) == 2
    weight = torch.randn((256,), device="cuda", dtype=torch.float32) if has_weight else None

    y = rmsnorm_forward(x, weight, eps=1e-6)

    torch.testing.assert_close(y, torch_rmsnorm(x, weight, 1e-6), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_rmsnorm_forward_row_offset_beyond_int32():
    M, N = 262145, 8192
    if torch.cuda.mem_get_info()[0] < 3 * M * N * 2:
        pytest.skip("not enough free GPU memory")
    x = torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
    x[-1].fill_(2.0)
    weight = torch.ones((N,), device="cuda", dtype=torch.bfloat16)

    y = rmsnorm_forward(x, weight, eps=1e-6)
    torch.cuda.synchronize()

    assert (M - 1) * x.stride(0) >= 2**31
    torch.testing.assert_close(y[-1], torch.ones((N,), device="cuda", dtype=torch.bfloat16))
