import pytest
import torch

from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward, torch_rms_norm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rmsnorm_forward_strided_weight():
    x = torch.arange(1, 129, device="cuda", dtype=torch.float16).view(2, 64)
    weight = torch.arange(128, device="cuda", dtype=x.dtype)[::2]

    actual = rmsnorm_forward(x=x, weight=weight, eps=1e-6)
    expected = torch_rms_norm(x=x.float(), weight=weight.float(), eps=1e-6).to(x.dtype)
    torch.testing.assert_close(actual, expected)
